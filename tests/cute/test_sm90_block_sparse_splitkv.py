"""Hopper forward parity for contiguous block-sparse SplitKV."""

import math
from unittest.mock import patch

import pytest
import torch
from cutlass import cute

from flash_attn.cute import interface
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 block-sparse SplitKV",
)


@pytest.fixture(autouse=True)
def ieee_reference(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


@cute.jit
def even_keys(batch, head, q_idx, kv_idx, seqlen_info, aux_data):
    return kv_idx % 2 == 0


def reference(q, k, v, keep, sink):
    repeats = q.shape[2] // k.shape[2]
    logits = torch.einsum(
        "bqhd,bkhd->bhqk", q.float(), k.float().repeat_interleave(repeats, dim=2)
    ) / math.sqrt(q.shape[-1])
    logits = logits.masked_fill(~keep, -torch.inf)
    if sink is not None:
        sink_logits = sink.float()[None, :, None, None].expand(*logits.shape[:-1], 1)
        logits = torch.cat((logits, sink_logits), dim=-1)
    lse = logits.logsumexp(dim=-1)
    weights = logits.softmax(dim=-1).nan_to_num()[..., : k.shape[1]]
    out = torch.einsum(
        "bhqk,bkhd->bqhd", weights, v.float().repeat_interleave(repeats, dim=2)
    )
    return out, lse


def check_results(out, lse, expected_o, expected_lse):
    torch.testing.assert_close(lse, expected_lse, atol=9e-4, rtol=0)
    torch.testing.assert_close(out.float(), expected_o.float(), atol=2e-3, rtol=8e-3)
    empty = expected_lse.transpose(1, 2).isneginf()
    assert (out[empty] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim,h_kv", [(128, 4), (512, 2)])
@pytest.mark.parametrize(
    "lists,layout,has_sink,overlap",
    [
        ("masked", "batch_broadcast", False, True),
        ("full", "head_broadcast", True, True),
        ("mixed", "per_head", True, True),
        ("three_and_empty", "head_broadcast", False, True),
        ("three_and_empty", "head_broadcast", True, True),
        ("mixed", "head_broadcast", True, False),
    ],
)
@pytest.mark.parametrize("splits", [0, 1, 2, 4, 8])
def test_sm90_sparse_splitkv(
    dtype, dim, h_kv, lists, layout, has_sink, overlap, splits
):
    torch.manual_seed(42)
    batch, heads, q_len = 2, 16, 65
    tile_n = 128 if dim == 128 else 64
    k_len = tile_n * 8 + 13
    q = torch.randn(batch, q_len, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, k_len, h_kv, dim, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    sink = torch.linspace(4, 8, heads, device="cuda", dtype=dtype) if has_sink else None

    b_mask = 1 if layout == "batch_broadcast" else batch
    h_mask = 1 if layout == "head_broadcast" else heads
    counts = torch.zeros(b_mask, h_mask, 2, 2, dtype=torch.int32)
    indices = torch.full((b_mask, h_mask, 2, 2, 5), -1, dtype=torch.int32)
    keep = torch.zeros(b_mask, h_mask, q_len, k_len, dtype=torch.bool)
    for b in range(b_mask):
        for h in range(h_mask):
            shift = (b + h) % 2
            for m in range(2):
                rows = slice(m * 64, (m + 1) * 64)
                if lists == "masked":
                    masked, full = [shift, 3, 6, 8], []
                elif lists == "full":
                    masked, full = [], [shift, 3, 6, 8]
                elif lists == "mixed":
                    # Six blocks split two ways straddles the list boundary.
                    masked, full = [shift, 5], [2, 4, 6, 8]
                else:
                    masked, full = ([shift, 8], [4]) if m == 0 else ([], [])
                for kind, tiles in enumerate((masked, full)):
                    counts[b, h, m, kind] = len(tiles)
                    indices[b, h, m, kind, : len(tiles)] = torch.tensor(
                        tiles, dtype=torch.int32
                    )
                    for tile in tiles:
                        keys = slice(
                            tile * tile_n, (tile + 1) * tile_n, 2 if kind == 0 else 1
                        )
                        keep[b, h, rows, keys] = True
    mask_cnt, full_cnt = counts.cuda().unbind(dim=-1)
    mask_idx, full_idx = indices.cuda().unbind(dim=-2)
    sparse = BlockSparseTensorsTorch(
        mask_cnt.contiguous(),
        mask_idx.contiguous(),
        full_cnt.contiguous(),
        full_idx.contiguous(),
        block_size=(64, tile_n),
    )
    if lists == "masked":
        sparse = sparse._replace(full_block_cnt=None, full_block_idx=None)
    kwargs = {
        "mask_mod": even_keys,
        "block_sparse_tensors": sparse,
        "learnable_sink": sink,
        "return_lse": True,
        "pack_gqa": layout == "head_broadcast",
    }

    def run(num_splits):
        if overlap:
            return flash_attn_func(q, k, v, num_splits=num_splits, **kwargs)
        return interface._flash_attn_fwd(
            q, k, v, num_splits=num_splits, intra_wg_overlap=False, **kwargs
        )[:2]

    if splits == 0:
        with patch.object(
            interface, "select_fwd_config", wraps=interface.select_fwd_config
        ) as pick:
            out, lse = run(splits)
            requested = pick.call_args.args[0]
        assert interface.select_fwd_config(requested).num_splits > 1
    else:
        out, lse = run(splits)
    ref_o, ref_lse = reference(q, k, v, keep.cuda(), sink)
    check_results(out, lse, ref_o, ref_lse)
    if splits != 1:
        check_results(out, lse, *run(1))
    if lists == "three_and_empty":
        assert (out[:, 64:] == 0).all()
        if sink is not None:
            torch.testing.assert_close(lse[:, :, 64], sink.float().expand(batch, -1))


def test_sm90_sparse_splitkv_varlen_q_subtile():
    torch.manual_seed(7)
    # Varlen metadata has one entry per kernel Q tile. The fixed-length call
    # below uses a sparse Q block spanning two kernel tiles.
    heads, h_kv, dim, tile_n = 4, 1, 128, 128
    q_lens, k_lens = (65, 33), (1031, 581)
    q = torch.randn(sum(q_lens), heads, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(sum(k_lens), h_kv, dim, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    cu_q = torch.tensor([0, q_lens[0], sum(q_lens)], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, k_lens[0], sum(k_lens)], device="cuda", dtype=torch.int32)
    n_tiles = [math.ceil(n / tile_n) for n in k_lens]
    rows = [[0, n_tiles[0] - 1], [], [1, n_tiles[1] - 1]]
    counts = torch.tensor(
        [[len(row) for row in rows]], device="cuda", dtype=torch.int32
    )
    widths = [n_tiles[0], n_tiles[0], n_tiles[1]]
    padded = [
        tile
        for row, width in zip(rows, widths)
        for tile in row + [-1] * (width - len(row))
    ]
    indices = torch.tensor([padded], device="cuda", dtype=torch.int32)
    sparse = BlockSparseTensorsTorch(
        counts,
        indices,
        torch.zeros_like(counts),
        torch.zeros_like(indices),
        cu_total_m_blocks=torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32),
        cu_block_idx_offsets=torch.tensor(
            [0, 2 * n_tiles[0], sum(widths)], device="cuda", dtype=torch.int32
        ),
        block_size=(64, tile_n),
    )
    kwargs = {
        "block_sparse_tensors": sparse,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "max_seqlen_q": max(q_lens),
        "max_seqlen_k": max(k_lens),
        "pack_gqa": False,
        "return_lse": True,
    }
    out, lse = flash_attn_varlen_func(q, k, v, num_splits=8, **kwargs)
    out_one, lse_one = flash_attn_varlen_func(q, k, v, num_splits=1, **kwargs)
    check_results(out[None], lse[None], out_one[None], lse_one[None])
    assert (out[64:65] == 0).all()
    assert lse[:, 64:65].isneginf().all()

    q_fixed, k_fixed, v_fixed = q[None, :65], k[None, :1031], v[None, :1031]
    fixed_sparse = BlockSparseTensorsTorch(
        counts[:, None, :1],
        indices[:, None, None, :2],
        torch.zeros_like(counts[:, None, :1]),
        torch.zeros_like(indices[:, None, None, :2]),
        block_size=(128, tile_n),
    )
    keep = torch.zeros((1, 1, 65, 1031), dtype=torch.bool, device="cuda")
    keep[..., :tile_n] = True
    keep[..., 1024:] = True
    ref = reference(q_fixed, k_fixed, v_fixed, keep, None)
    out, lse = interface._flash_attn_fwd(
        q_fixed,
        k_fixed,
        v_fixed,
        tile_mn=(64, tile_n),
        pack_gqa=False,
        num_splits=8,
        block_sparse_tensors=fixed_sparse,
        return_lse=True,
    )[:2]
    check_results(out, lse, *ref)
