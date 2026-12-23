# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm_flash_attn.flash_attn_interface import (
    flash_attn_varlen_func,
    get_scheduler_metadata,
    is_fa_version_supported,
)

pytestmark = pytest.mark.skipif(
    not is_fa_version_supported(3)
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires Hopper SM90 CUDA GPU with FlashAttention 3",
)


def _alloc_paged_kv(
    seq_lens: list[int],
    page_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks_per_req = [math.ceil(L / page_size) for L in seq_lens]
    total_blocks = sum(blocks_per_req) + 8
    k_cache = torch.randn(
        total_blocks, page_size, num_kv_heads, head_size, dtype=dtype, device="cuda", generator=g
    )
    v_cache = torch.randn(
        total_blocks, page_size, num_kv_heads, head_size, dtype=dtype, device="cuda", generator=g
    )
    max_blocks = max(blocks_per_req)
    block_table = torch.zeros(len(seq_lens), max_blocks, dtype=torch.int32, device="cuda")
    perm = torch.randperm(total_blocks - 1, device="cuda", generator=g) + 1
    offset = 0
    for b, nb in enumerate(blocks_per_req):
        block_table[b, :nb] = perm[offset : offset + nb]
        offset += nb
    return k_cache, v_cache, block_table


def _raw_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.uint32)
    raise AssertionError(f"Unexpected dtype for raw comparison: {t.dtype}")


def _run(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    num_splits: int = 0,
    batch_invariant: bool = False,
    fixed_split_size: int = 0,
    aot_schedule: bool = False,
    split_workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sched = None
    if aot_schedule:
        sched = get_scheduler_metadata(
            batch_size=int(seqused_k.numel()),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_heads_q=q.shape[1],
            num_heads_kv=k_cache.shape[2],
            headdim=q.shape[2],
            cache_seqlens=seqused_k,
            qkv_dtype=q.dtype,
            cu_seqlens_q=cu_seqlens_q,
            page_size=k_cache.shape[1],
            causal=True,
            num_splits=num_splits,
            batch_invariant=batch_invariant,
            fixed_split_size=fixed_split_size,
        )
    out, lse = flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        block_table=block_table,
        softmax_scale=1.0 / math.sqrt(q.shape[-1]),
        causal=True,
        num_splits=num_splits,
        scheduler_metadata=sched,
        return_softmax_lse=True,
        fa_version=3,
        batch_invariant=batch_invariant,
        split_workspace=split_workspace,
        fixed_split_size=fixed_split_size,
    )
    return out, lse


@torch.inference_mode()
def test_schema_tail_coordinates_batch_invariant_and_fixed_split() -> None:
    meta_names = [a.name for a in torch.ops._vllm_fa3_C.get_scheduler_metadata.default._schema.arguments]
    fwd_names = [a.name for a in torch.ops._vllm_fa3_C.fwd.default._schema.arguments]
    sm_idx = meta_names.index("sm_margin")
    assert meta_names[sm_idx + 1 :] == ["batch_invariant", "fixed_split_size"]
    cp_idx = fwd_names.index("cp_tot_seqused_k")
    assert fwd_names[cp_idx + 1 :] == [
        "batch_invariant",
        "out_accum",
        "softmax_lse_accum",
        "fixed_split_size",
    ]


@pytest.mark.parametrize("stride", [512, 1024])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("aot_schedule", [False, True])
@torch.inference_mode()
def test_fixed_split_prefill_eq_decode_and_chunks_raw_bits(
    stride: int, page_size: int, aot_schedule: bool
) -> None:
    num_heads, num_kv_heads, head_size = 32, 8, 128
    L = 2200
    g = torch.Generator(device="cuda").manual_seed(42 + stride + page_size)
    q = torch.randn(L, num_heads, head_size, dtype=torch.bfloat16, device="cuda", generator=g)
    k_cache, v_cache, block_table = _alloc_paged_kv(
        [L], page_size, num_kv_heads, head_size, torch.bfloat16, seed=99
    )
    cu_full = torch.tensor([0, L], dtype=torch.int32, device="cuda")
    seq_full = torch.tensor([L], dtype=torch.int32, device="cuda")
    num_splits = math.ceil(L / stride)

    out_p, lse_p = _run(
        q, k_cache, v_cache, cu_full, seq_full, block_table, L, L,
        num_splits=num_splits, fixed_split_size=stride, aot_schedule=aot_schedule,
    )
    positions = [0, 1, 15, 16, 17, stride - 1, stride, stride + 1, 2 * stride, L - 1]
    cu_1 = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    for t in positions:
        seq_t = torch.tensor([t + 1], dtype=torch.int32, device="cuda")
        out_t, lse_t = _run(
            q[t : t + 1], k_cache, v_cache, cu_1, seq_t, block_table, 1, t + 1,
            num_splits=max(1, math.ceil((t + 1) / stride)),
            fixed_split_size=stride,
            aot_schedule=aot_schedule,
        )
        assert torch.equal(_raw_view(out_p[t : t + 1]), _raw_view(out_t))
        assert torch.equal(_raw_view(lse_p[:, t : t + 1]), _raw_view(lse_t))


@torch.inference_mode()
def test_fixed_split_signed_zero_and_poisoned_workspace() -> None:
    num_heads, num_kv_heads, head_size = 4, 4, 128
    page_size = 16
    stride = 1024
    seqlen = 1500
    row = 127
    num_splits = 2
    k_cache, v_cache, block_table = _alloc_paged_kv(
        [seqlen], page_size, num_kv_heads, head_size, torch.bfloat16, seed=7
    )
    # Construct a real -0.0f partial entering FlashAttnFwdCombine:
    # q=0, k=0, v[0]=-2^-126 (smallest negative normal BF16, 0x8080), v[1:]=0.
    # For causal row=127 (128 keys), inv_sum=2^-7 and (-2^-126)*2^-7=-2^-133
    # flushes to exact -0.0f (0x80000000) under --use_fast_math (FTZ), while
    # split 1 is causally masked (lse_accum[1, :, row] == -inf, max_valid_m == 0).
    k_cache.zero_()
    v_cache.zero_()
    neg_min_normal = torch.tensor(0x8080, dtype=torch.uint16, device="cuda").view(
        torch.bfloat16
    )
    v_cache[block_table[0, 0], 0] = neg_min_normal
    q = torch.zeros(seqlen, num_heads, head_size, dtype=torch.bfloat16, device="cuda")
    cu_q = torch.tensor([0, seqlen], dtype=torch.int32, device="cuda")
    seq_k = torch.tensor([seqlen], dtype=torch.int32, device="cuda")

    out_accum = torch.full(
        (num_splits, num_heads, seqlen, head_size),
        float("nan"),
        dtype=torch.float32,
        device="cuda",
    )
    lse_accum = torch.full(
        (num_splits, num_heads, seqlen),
        float("nan"),
        dtype=torch.float32,
        device="cuda",
    )
    out_split, lse_split = _run(
        q, k_cache, v_cache, cu_q, seq_k, block_table, seqlen, seqlen,
        num_splits=num_splits, fixed_split_size=stride, aot_schedule=True,
        split_workspace=(out_accum, lse_accum),
    )
    assert torch.isfinite(out_split).all()
    assert torch.isfinite(lse_split).all()
    assert (out_accum[0, :, row, :].view(torch.uint32) == 0x80000000).all()
    assert torch.isneginf(lse_accum[1, :, row]).all()

    out_unsplit, lse_unsplit = _run(
        q[row : row + 1],
        k_cache,
        v_cache,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        torch.tensor([row + 1], dtype=torch.int32, device="cuda"),
        block_table[:1],
        1,
        row + 1,
        num_splits=1,
        fixed_split_size=stride,
        aot_schedule=True,
    )
    # Raw uint16 equality catches -0.0 vs +0.0.
    assert (_raw_view(out_unsplit) == 0x8000).all()
    assert (_raw_view(out_split[row : row + 1]) == 0x8000).all()
    assert torch.equal(_raw_view(out_split[row : row + 1]), _raw_view(out_unsplit))
    assert torch.equal(_raw_view(lse_split[:, row : row + 1]), _raw_view(lse_unsplit))

    # Reuse poisoned workspace on second call with default path (preserve_single_split_bits=False).
    out_accum.fill_(12345.0)
    lse_accum.fill_(12345.0)
    out_def, lse_def = _run(
        q, k_cache, v_cache, cu_q, seq_k, block_table, seqlen, seqlen,
        num_splits=num_splits, fixed_split_size=0, aot_schedule=True,
        split_workspace=(out_accum, lse_accum),
    )
    assert out_def.shape == (seqlen, num_heads, head_size)
    assert lse_def.shape == (num_heads, seqlen)
    assert torch.isfinite(out_def).all()
    assert torch.isfinite(lse_def).all()
    assert (out_accum[0, :, row, :].view(torch.uint32) == 0x80000000).all()
    assert torch.isneginf(lse_accum[1, :, row]).all()
    # Default path retains original += scale * partial behavior (+0.0 for -0.0 input).
    assert (_raw_view(out_def[row : row + 1]) == 0x0000).all()


@torch.inference_mode()
def test_invalid_arguments_rejected() -> None:
    q = torch.randn(4, 8, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(2, 16, 8, 128, dtype=torch.bfloat16, device="cuda")
    cu_q = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
    seq_k = torch.tensor([16], dtype=torch.int32, device="cuda")
    bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")

    with pytest.raises(RuntimeError, match="non-negative"):
        _run(q, k, k, cu_q, seq_k, bt, 4, 16, fixed_split_size=-1)

    with pytest.raises(RuntimeError, match="num_splits <= 1"):
        _run(q, k, k, cu_q, seq_k, bt, 4, 16, num_splits=2, batch_invariant=True)

    ws_out = torch.empty((2, 8, 4, 128), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="both split accumulators"):
        flash_attn_varlen_func(
            q=q, k=k, v=k, max_seqlen_q=4, cu_seqlens_q=cu_q, max_seqlen_k=16,
            seqused_k=seq_k, block_table=bt, causal=True, num_splits=2,
            fa_version=3, split_workspace=(ws_out, None),  # type: ignore[arg-type]
        )
