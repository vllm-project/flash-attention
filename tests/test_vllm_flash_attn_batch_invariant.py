import pytest
import torch

from vllm_flash_attn.flash_attn_interface import (
    flash_attn_varlen_func,
    get_scheduler_metadata,
    is_fa_version_supported,
)

pytestmark = pytest.mark.skipif(
    not is_fa_version_supported(3), reason="FlashAttention 3 is not supported"
)

SEQ_LEN = 1600
# Decode rows around the 128- and 192-key block edges.
POSITIONS = [0, 1, 63, 64, 127, 128, 129, 191, 192, 193, 255, 256, 383, 384, 1000, 1599]


def _run(q, k, v, segments, sinks, block_size=None, aot_schedule=False, **kwargs):
    """segments: (start, n) pairs; rows q[start:start + n] attend causally to keys
    [0, start + n). k, v: paged caches if block_size is set, else (SEQ_LEN, ...) tensors."""
    q_lens = [n for _, n in segments]
    kv_lens = [start + n for start, n in segments]
    cu_seqlens_q = torch.tensor([0] + q_lens).cumsum(0).to(torch.int32)
    if block_size is None:
        kv = dict(
            k=torch.cat([k[:n] for n in kv_lens]),
            v=torch.cat([v[:n] for n in kv_lens]),
            cu_seqlens_k=torch.tensor([0] + kv_lens).cumsum(0).to(torch.int32),
        )
    else:
        kv = dict(
            k=k,
            v=v,
            seqused_k=torch.tensor(kv_lens, dtype=torch.int32),
            block_table=torch.arange(k.shape[0], dtype=torch.int32).repeat(
                len(segments), 1
            ),
        )
    if aot_schedule:
        kv["scheduler_metadata"] = get_scheduler_metadata(
            batch_size=len(segments),
            max_seqlen_q=max(q_lens),
            max_seqlen_k=max(kv_lens),
            num_heads_q=q.shape[1],
            num_heads_kv=k.shape[-2],
            headdim=q.shape[-1],
            cache_seqlens=kv["seqused_k"],
            qkv_dtype=q.dtype,
            cu_seqlens_q=cu_seqlens_q,
            page_size=block_size,
            causal=True,
            batch_invariant=kwargs.get("batch_invariant", False),
        )
    return flash_attn_varlen_func(
        q=torch.cat([q[start:start + n] for start, n in segments]),
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        softmax_scale=q.shape[-1] ** -0.5,
        causal=True,
        s_aux=sinks,
        fa_version=3,
        **kv,
        **kwargs,
    )


@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("num_heads", [(64, 8), (8, 8)])
@pytest.mark.parametrize(
    "block_size,aot_schedule", [(16, False), (16, True), (128, False), (None, False)]
)
@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_batch_invariant_decode_matches_prefill(
    head_size, num_heads, block_size, aot_schedule, use_sinks, dtype
):
    """With batch_invariant=True a row's output does not depend on the batch: a decode
    alone (one-MMA-warpgroup kernel), the same decode next to a long extend
    (two-warpgroup kernel), short extends and the full prefill give the same bits."""
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    num_q_heads, num_kv_heads = num_heads
    q = torch.randn(SEQ_LEN, num_q_heads, head_size, dtype=dtype)
    if block_size is None:
        k = torch.randn(SEQ_LEN, num_kv_heads, head_size, dtype=dtype)
    else:
        num_blocks = (SEQ_LEN + block_size - 1) // block_size
        k = torch.randn(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    v = torch.randn_like(k)
    sinks = torch.randn(num_q_heads, dtype=torch.bfloat16) if use_sinks else None

    def run(segments):
        return _run(
            q, k, v, segments, sinks, block_size, aot_schedule, batch_invariant=True
        )

    prefill = run([(0, SEQ_LEN)])
    for t in POSITIONS:
        torch.testing.assert_close(run([(t, 1)]), prefill[t:t + 1], atol=0, rtol=0)
        mixed = run([(t, 1), (SEQ_LEN - 300, 300)])[:1]
        torch.testing.assert_close(mixed, prefill[t:t + 1], atol=0, rtol=0)
    for t in (5, 130, 700):
        torch.testing.assert_close(run([(t, 4)]), prefill[t:t + 4], atol=0, rtol=0)


@torch.inference_mode()
def test_batch_invariant_rejects_splits():
    torch.set_default_device("cuda")
    q = torch.randn(8, 8, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 8, 64, dtype=torch.bfloat16)
    match = "batch_invariant currently requires num_splits <= 1"
    with pytest.raises(RuntimeError, match=match):
        _run(q, k, k, [(0, 8)], None, 16, num_splits=2, batch_invariant=True)
