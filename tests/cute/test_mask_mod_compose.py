"""Causal and local (window) masking are applied together with a mask_mod, on every arch."""
import math

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import utils
from flash_attn.cute.interface import flash_attn_func

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
BLOCK, S, H, D = 96, 256, 2, 64


@cute.jit
def block_diagonal_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    # Blocks of 96 do not line up with the tiles, so keys are also rejected inside causal tiles.
    block = utils.scalar_to_ssa(BLOCK, cutlass.Int32)
    return (m_idx // block) == (n_idx // block)


def _reference(q, k, v, causal, window):
    """FP reference of the intersection of the mask_mod with causal / window, for q, k, v (s, h, d)."""
    i = torch.arange(S, device=q.device)[:, None]
    j = torch.arange(S, device=q.device)[None, :]
    left, right = window
    keep = (i // BLOCK) == (j // BLOCK)
    if causal:
        right = 0
    if left is not None:
        keep &= j >= i - left
    if right is not None:
        keep &= j <= i + right
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(D)
    p = torch.softmax(scores.masked_fill(~keep, float("-inf")), -1)
    return torch.einsum("hqk,khd->qhd", p, v)


@pytest.mark.parametrize("backward", [False, pytest.param(True, marks=pytest.mark.skipif(not IS_SM90, reason="SM90 backward"))])
@pytest.mark.parametrize("causal,window", [(True, (None, None)), (False, (16, 0)), (True, (24, None))], ids=str)
def test_mask_mod_composes_with_causal_and_window(causal, window, backward):
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, g = (
        torch.randn(1, S, H, D, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=backward)
        for _ in range(4)
    )
    out = flash_attn_func(q, k, v, causal=causal, window_size=window, mask_mod=block_diagonal_mask)
    out = out[0] if isinstance(out, tuple) else out
    qd, kd, vd = (t.detach()[0].double().requires_grad_(backward) for t in (q, k, v))
    out_ref = _reference(qd, kd, vd, causal, window)
    assert (out[0].double() - out_ref).abs().max().item() < 2e-2
    if backward:
        grads = torch.autograd.grad(out, (q, k, v), g.detach())
        grads_ref = torch.autograd.grad(out_ref, (qd, kd, vd), g.detach()[0].double())
        for name, a, r in zip(("dQ", "dK", "dV"), grads, grads_ref):
            err = (a[0].double() - r).abs().max().item()
            assert err < 3e-2 * max(1.0, r.abs().max().item()), f"{name}: {err}"
