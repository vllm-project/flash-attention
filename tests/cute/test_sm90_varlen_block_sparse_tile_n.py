"""Check SM90's contiguous varlen sparse index-list row stride."""

from itertools import accumulate

import pytest
import torch

from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import _flash_attn_fwd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires the SM90 CuTe forward kernel",
)


def _sparse_lists(qlen, klen, query_tile, tile_n, layout):
    """Each query tile selects a different subset of logical KV tiles."""
    n_rows = (qlen + query_tile - 1) // query_tile
    n_cols = (klen + tile_n - 1) // tile_n
    mask_cnt = torch.zeros((1, n_rows), device="cuda", dtype=torch.int32)
    mask_idx = torch.zeros((1, n_rows, n_cols), device="cuda", dtype=torch.int32)
    full_cnt = torch.zeros_like(mask_cnt)
    full_idx = torch.zeros_like(mask_idx)
    support = torch.zeros((qlen, klen), device="cuda", dtype=torch.bool)

    for row in range(n_rows):
        # Keep the final (partial) KV tile in the mask list for mixed lists.
        selected = sorted({(2 * row + 1) % (n_cols - 1), n_cols - 1})
        if n_cols == 64:
            selected = ([1, 3, 4, 9, 20, 44], [0], [63])[row]
        masked = selected if layout == "masked" else []
        full = selected if layout == "full" else []
        if layout == "mixed":
            full, masked = selected[:-1], selected[-1:]
        for count, index, blocks in (
            (mask_cnt, mask_idx, masked),
            (full_cnt, full_idx, full),
        ):
            count[0, row] = len(blocks)
            for col, tile in enumerate(blocks):
                index[0, row, col] = tile
                support[
                    row * query_tile : (row + 1) * query_tile,
                    tile * tile_n : (tile + 1) * tile_n,
                ] = True

    return (mask_cnt, mask_idx, full_cnt, full_idx), support


def _cumulative(lengths):
    return torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)


def _run_case(head_dim, dtype, ragged, ratio, pack_gqa, layout, causal):
    tile_m, tile_n = {
        64: (128, 128),
        128: (128, 128),
        256: (128, 64),
        512: (64, 64),
    }[head_dim]
    query_tile = tile_m
    qlens = [2 * query_tile + 7]
    klens = [4096 if head_dim == 512 and not ragged else 7 * tile_n - 3]
    if ragged:
        qlens.append(query_tile + 9)
        klens.append(6 * tile_n - 11)
    generator = torch.Generator(device="cuda").manual_seed(42)
    q = (
        torch.randn(
            sum(qlens),
            2 * ratio,
            head_dim,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        * 0.5
    )
    k = torch.randn(
        sum(klens), 2, head_dim, device="cuda", dtype=dtype, generator=generator
    )
    v = torch.randn(
        sum(klens), 2, head_dim, device="cuda", dtype=dtype, generator=generator
    )
    sparse, support = zip(
        *(
            _sparse_lists(qlen, klen, query_tile, tile_n, layout)
            for qlen, klen in zip(qlens, klens)
        )
    )
    mask_cnt, mask_idx, full_cnt, full_idx = (
        torch.cat([entry[i].flatten(1) for entry in sparse], dim=1) for i in range(4)
    )
    # Represent a masked-only list with zero full-block counts.
    varlen = BlockSparseTensorsTorch(
        mask_cnt,
        mask_idx,
        full_cnt,
        full_idx,
        _cumulative([entry[0].shape[-1] for entry in sparse]),
        _cumulative([entry[1].numel() for entry in sparse]),
        block_size=(tile_m, tile_n),
    )
    kwargs = dict(num_splits=1, pack_gqa=pack_gqa, causal=causal)
    if layout == "masked":
        # Exercise the alternate varlen representation with padded K/V.
        k_arg = torch.nn.utils.rnn.pad_sequence(k.split(klens), batch_first=True)
        v_arg = torch.nn.utils.rnn.pad_sequence(v.split(klens), batch_first=True)
        kv_lengths = dict(
            seqused_k=torch.tensor(klens, device="cuda", dtype=torch.int32)
        )
    else:
        k_arg, v_arg = k, v
        kv_lengths = dict(cu_seqlens_k=_cumulative(klens))
    actual = _flash_attn_fwd(
        q,
        k_arg,
        v_arg,
        cu_seqlens_q=_cumulative(qlens),
        max_seqlen_q=max(qlens),
        max_seqlen_k=max(klens),
        block_sparse_tensors=varlen,
        **kv_lengths,
        **kwargs,
    )[0]
    max_error = 0.0
    fixed_equal = True
    for got, qs, ks, vs, entry, allowed in zip(
        actual.split(qlens),
        q.split(qlens),
        k.split(klens),
        v.split(klens),
        sparse,
        support,
    ):
        mask_cnt, mask_idx, full_cnt, full_idx = entry
        fixed = BlockSparseTensorsTorch(
            mask_cnt[None],
            mask_idx[None],
            full_cnt[None],
            full_idx[None],
            block_size=(tile_m, tile_n),
        )
        fixed_out = _flash_attn_fwd(
            qs[None], ks[None], vs[None], block_sparse_tensors=fixed, **kwargs
        )[0][0]
        fixed_equal &= torch.equal(got.view(torch.int16), fixed_out.view(torch.int16))
        if causal:
            qpos = (
                torch.arange(qs.shape[0], device=q.device) + ks.shape[0] - qs.shape[0]
            )
            allowed &= torch.arange(ks.shape[0], device=q.device) <= qpos[:, None]
        logits = torch.einsum(
            "qhd,khd->hqk", qs.float(), ks.float().repeat_interleave(ratio, dim=1)
        ) * (head_dim**-0.5)
        probabilities = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        reference = torch.einsum(
            "hqk,khd->qhd", probabilities, vs.float().repeat_interleave(ratio, dim=1)
        )
        error = (got.float() - reference).abs().max().item()
        max_error = max(max_error, error) if torch.isfinite(got).all() else float("inf")
    return max_error, fixed_equal


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "ragged,ratio,pack_gqa,layout,causal",
    [
        (False, 8, False, "full", False),
        (True, 4, False, "masked", False),
        (True, 8, False, "mixed", True),
        (True, 4, True, "mixed", False),
    ],
)
def test_varlen_block_sparse_tile_n(
    record_property,
    head_dim,
    dtype,
    ragged,
    ratio,
    pack_gqa,
    layout,
    causal,
):
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        max_error, fixed_equal = _run_case(
            head_dim, dtype, ragged, ratio, pack_gqa, layout, causal
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    record_property("fp32_max_abs_error", max_error)
    record_property("fixed_bitwise_equal", fixed_equal)
    assert max_error <= (1e-2 if dtype == torch.bfloat16 else 2e-3)
    assert fixed_equal
