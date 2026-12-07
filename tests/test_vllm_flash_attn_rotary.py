import pytest
import torch

from vllm_flash_attn.layers.rotary import apply_rotary_emb_torch
from vllm_flash_attn.ops.triton.rotary import apply_rotary

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _make_inputs(dtype, cos_dtype, rotary_dim, headdim=64, seqlen=256, nheads=4):
    torch.manual_seed(0)
    x = torch.randn(2, seqlen, nheads, headdim, device="cuda", dtype=dtype)
    # Large positions, where low-precision angles would lose accuracy.
    pos = torch.arange(seqlen, device="cuda", dtype=torch.float32) + 4096
    exponent = torch.arange(0, rotary_dim, 2, device="cuda", dtype=torch.float32)
    freqs = torch.outer(pos, 1.0 / (10000 ** (exponent / rotary_dim)))
    return x, freqs.cos().to(cos_dtype), freqs.sin().to(cos_dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("rotary_dim", [64, 32])
def test_fp32_cos_sin_with_low_precision_input(dtype, interleaved, inplace, rotary_dim):
    """FP16/BF16 input with FP32 cos/sin matches running the input in FP32."""
    x, cos, sin = _make_inputs(dtype, torch.float32, rotary_dim)
    expected = apply_rotary(x.float(), cos, sin, interleaved=interleaved).to(dtype)
    out = apply_rotary(x.clone(), cos, sin, interleaved=interleaved, inplace=inplace)
    assert out.dtype == dtype
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("interleaved", [False, True])
def test_same_dtype_matches_reference(dtype, interleaved):
    """The existing same-dtype path still matches the PyTorch reference."""
    x, cos, sin = _make_inputs(dtype, dtype, rotary_dim=64)
    expected = apply_rotary_emb_torch(
        x.float(), cos.float(), sin.float(), interleaved=interleaved
    ).to(dtype)
    out = apply_rotary(x, cos, sin, interleaved=interleaved)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    ("x_dtype", "cos_dtype"),
    [
        (torch.float64, torch.float32),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
)
def test_other_dtype_combinations_are_rejected(x_dtype, cos_dtype):
    x, cos, sin = _make_inputs(x_dtype, cos_dtype, rotary_dim=64)
    with pytest.raises(AssertionError, match="cos/sin must have the same dtype"):
        apply_rotary(x, cos, sin)
