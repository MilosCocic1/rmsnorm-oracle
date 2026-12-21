from collections.abc import Callable

import pytest
import torch

from rmsnorm_oracle.reference import rms_norm_reference
from rmsnorm_oracle.torch_impl import rms_norm_fused, rms_norm_original

pytestmark = pytest.mark.cpu

Impl = Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]
IMPLS: dict[str, Impl] = {"original": rms_norm_original, "fused": rms_norm_fused}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SEEDS = [0, 1, 2, 3, 4]
HIDDEN = 576
EPS = 1e-5
# Placeholder until the derived error budget (step 5). About three times the worst case of a
# 576-term FP32 sum, (n - 1) * 2**-24 = 3.4e-5; the output error is that of the scale factor
# plus a few roundings, so a relative bound per element is meaningful.
LOOSE_RTOL_FP32 = 1e-4


def inputs(dtype: torch.dtype, seed: int, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 5, HIDDEN, generator=g) * scale
    # All-ones weights would hide a missing or misplaced multiplication.
    w = 0.5 + torch.rand(HIDDEN, generator=g)
    return x.to(dtype), w.to(dtype)


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_output_keeps_shape_and_dtype(impl: Impl, dtype: torch.dtype) -> None:
    x, w = inputs(dtype, seed=0)
    y = impl(x, w, EPS)
    assert y.shape == x.shape
    assert y.dtype == dtype


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_eps_is_used(impl: Impl, dtype: torch.dtype, seed: int) -> None:
    # Mean square about 1e-6, ten times below eps: eps sets the scale, so dropping it
    # changes the output by a factor of about sqrt(11), far above BF16 rounding.
    x, w = inputs(dtype, seed, scale=1e-3)
    with_eps = impl(x, w, EPS).double()
    without_eps = impl(x, w, 0.0).double()
    assert not torch.allclose(with_eps, without_eps, rtol=0.5, atol=0.0)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_weight_is_used(impl: Impl, dtype: torch.dtype, seed: int) -> None:
    x, w = inputs(dtype, seed)
    # Doubling is exact except for subnormal outputs, where round(2v) and 2 * round(v) can
    # differ by one step of the fixed subnormal grid, tiny * eps (2**-24 in FP16).
    subnormal_step = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    torch.testing.assert_close(
        impl(x, 2 * w, EPS), 2 * impl(x, w, EPS), rtol=0.0, atol=subnormal_step
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_repeated_calls_are_bit_identical(impl: Impl, dtype: torch.dtype, seed: int) -> None:
    x, w = inputs(dtype, seed)
    assert torch.equal(impl(x, w, EPS), impl(x, w, EPS))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_fp32_matches_reference_loosely(impl: Impl, seed: int) -> None:
    x, w = inputs(torch.float32, seed)
    expected = rms_norm_reference(x, w, EPS)
    torch.testing.assert_close(impl(x, w, EPS).double(), expected, rtol=LOOSE_RTOL_FP32, atol=0.0)


@pytest.mark.parametrize(
    "weight",
    [torch.ones(HIDDEN, dtype=torch.float16), torch.ones(1), torch.ones(HIDDEN + 1)],
    ids=["dtype", "length-1", "length+1"],
)
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_wrong_weight_raises(impl: Impl, weight: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        impl(torch.ones(2, HIDDEN), weight, EPS)
