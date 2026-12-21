from collections.abc import Callable

import pytest
import torch

from rmsnorm_oracle.error_budget import error_bound
from rmsnorm_oracle.inputs import HIDDEN, INPUTS, LARGE_CHANNEL, weight
from rmsnorm_oracle.reference import rms_norm_reference
from rmsnorm_oracle.torch_impl import rms_norm_fused, rms_norm_original

pytestmark = pytest.mark.cpu

Impl = Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]
IMPLS: dict[str, Impl] = {"original": rms_norm_original, "fused": rms_norm_fused}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SEEDS = [0, 1, 2, 3, 4]
# SmolLM2-135M rms_norm_eps.
EPS = 1e-5


def max_relative_error(y: torch.Tensor, r: torch.Tensor, dtype: torch.dtype) -> float:
    """Return max |y - r| / max(|r|, tiny); inf if any output is not finite."""
    y64 = y.double()
    if not torch.isfinite(y64).all():
        return float("inf")
    denominator = r.abs().clamp_min(torch.finfo(dtype).tiny)
    return ((y64 - r).abs() / denominator).max().item()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", INPUTS)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_error_within_bound(impl: Impl, dtype: torch.dtype, name: str, seed: int) -> None:
    x, w = INPUTS[name](dtype, seed, HIDDEN), weight(dtype, seed)
    error = max_relative_error(impl(x, w, EPS), rms_norm_reference(x, w, EPS), dtype)
    assert error <= error_bound(dtype, HIDDEN, w.abs().max().item())


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", [n for n in INPUTS if n != "zeros"])
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_oracle_rejects_output_off_by_four_bounds(
    impl: Impl, dtype: torch.dtype, name: str, seed: int
) -> None:
    # Zeros are excluded: scaling an exact zero output leaves it exact.
    x, w = INPUTS[name](dtype, seed, HIDDEN), weight(dtype, seed)
    bound = error_bound(dtype, HIDDEN, w.abs().max().item())
    # Kept in FP64 so rounding back to dtype cannot undo the injected error.
    bad = impl(x, w, EPS).double() * (1 + 4 * bound)
    assert max_relative_error(bad, rms_norm_reference(x, w, EPS), dtype) > bound


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
def test_inputs_have_their_stated_property(dtype: torch.dtype) -> None:
    small = INPUTS["small_signal"](dtype, 0, HIDDEN).double()
    assert small.square().mean(-1).max() < EPS
    large = INPUTS["large"](dtype, 0, HIDDEN).double()
    assert (large[:, LARGE_CHANNEL].square() > torch.finfo(torch.float16).max).all()
    row_norm = INPUTS["max_fp16"](dtype, 0, HIDDEN).double().norm(dim=-1)
    assert (row_norm < torch.finfo(torch.float16).max).all()
    assert (row_norm > 0.98 * torch.finfo(torch.float16).max).all()
    assert not INPUTS["non_contiguous"](dtype, 0, HIDDEN).is_contiguous()
    assert torch.equal(INPUTS["normal"](dtype, 3, HIDDEN), INPUTS["normal"](dtype, 3, HIDDEN))
