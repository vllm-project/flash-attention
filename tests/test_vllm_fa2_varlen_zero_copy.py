import pytest
import torch
from vllm_flash_attn.flash_attn_interface import (
    flash_attn_varlen_func,
    is_fa_version_supported,
)

VERSIONS = [2] if is_fa_version_supported(2) else []


def _ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _, block_size, num_kv_heads, head_size = key_cache.shape
    block_tables_np = block_tables.cpu().numpy()
    outputs = []
    for i, kv_len in enumerate(kv_lens):
        q = query[i : i + 1] * scale
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_np[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        mask = torch.triu(
            torch.ones(1, kv_len, device=q.device, dtype=torch.bool),
            diagonal=kv_len,
        )
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        outputs.append(torch.einsum("hqk,khd->qhd", attn, v))
    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_heads", [(14, 2), (16, 2)])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("q_mode", ["packed", "unaligned_stride", "unaligned_ptr"])
@pytest.mark.parametrize(
    "out_mode",
    ["none", "aligned", "padded", "unaligned_stride", "unaligned_ptr"],
)
@pytest.mark.parametrize("seqlen_k", [128, 2048])
@torch.inference_mode()
def test_varlen_seqlenq_ngroups_swapped_zero_copy_and_fallbacks(
    dtype: torch.dtype,
    num_heads: tuple[int, int],
    head_size: int,
    q_mode: str,
    out_mode: str,
    seqlen_k: int,
) -> None:
    if 2 not in VERSIONS:
        pytest.skip("FA2 is not supported on this device")
    torch.set_default_device("cuda")
    torch.manual_seed(0)

    batch_size = 8
    num_q, num_k = num_heads
    block_size = 16
    num_blocks = 1024
    scale = head_size**-0.5

    if q_mode == "packed":
        qkv = torch.randn(batch_size, (num_q + 2 * num_k) * head_size, dtype=dtype)
        query = qkv[:, : num_q * head_size].view(batch_size, num_q, head_size)
        assert query.stride(0) % 8 == 0 and query.data_ptr() % 16 == 0
    elif q_mode == "unaligned_stride":
        pad = torch.randn(batch_size, num_q * head_size + 1, dtype=dtype)
        query = pad[:, : num_q * head_size].view(batch_size, num_q, head_size)
        assert query.stride(0) % 8 != 0
    else:
        pad = torch.randn(batch_size, num_q * head_size + 8, dtype=dtype)
        query = pad[:, 1 : 1 + num_q * head_size].view(batch_size, num_q, head_size)
        assert query.data_ptr() % 16 != 0

    if out_mode == "none":
        out_buf = None
    elif out_mode == "aligned":
        out_buf = torch.empty(batch_size, num_q, head_size, dtype=dtype)
    elif out_mode == "padded":
        big = torch.empty(batch_size, (num_q + 2 * num_k) * head_size, dtype=dtype)
        out_buf = big[:, : num_q * head_size].view(batch_size, num_q, head_size)
    elif out_mode == "unaligned_stride":
        big = torch.empty(batch_size, num_q * head_size + 1, dtype=dtype)
        out_buf = big[:, : num_q * head_size].view(batch_size, num_q, head_size)
    else:
        big = torch.empty(batch_size, num_q * head_size + 8, dtype=dtype)
        out_buf = big[:, 1 : 1 + num_q * head_size].view(batch_size, num_q, head_size)

    key_cache = torch.randn(num_blocks, block_size, num_k, head_size, dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    kv_lens = [seqlen_k] * batch_size
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    cu_query_lens = torch.arange(0, batch_size + 1, dtype=torch.int32)
    max_num_blocks = (seqlen_k + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (batch_size, max_num_blocks), dtype=torch.int32
    )

    output = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_query_lens,
        seqused_k=seqused_k,
        max_seqlen_q=1,
        max_seqlen_k=seqlen_k,
        softmax_scale=scale,
        causal=True,
        block_table=block_tables,
        out=out_buf,
        fa_version=2,
    )
    if out_buf is not None:
        assert output.data_ptr() == out_buf.data_ptr()

    ref_output = _ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
    )
    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=1e-2)
