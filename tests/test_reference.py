import math

import pytest
import torch

from rmsnorm_oracle.reference import rms_norm_reference

pytestmark = pytest.mark.cpu

SEEDS = [0, 1, 2, 3, 4]
HIDDEN = 576
U64 = 2.0**-53
# Hand-sized expressions: a few FP64 roundings in the reference and in the expected value.
RTOL_SHORT = 16 * U64
# A sum of HIDDEN squares can round differently when values or order change: (n - 1) * u.
RTOL_SUM = HIDDEN * U64


def randn(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def weight(seed: int) -> torch.Tensor:
    # All-ones weights would hide a missing or misplaced multiplication.
    g = torch.Generator().manual_seed(1000 + seed)
    return 0.5 + torch.rand(HIDDEN, generator=g, dtype=torch.float64)


def test_hand_computed_case() -> None:
    y = rms_norm_reference(torch.tensor([[3.0, 4.0]]), torch.tensor([1.0, 2.0]), 0.0)
    rms = math.sqrt((3.0**2 + 4.0**2) / 2)
    expected = torch.tensor([[3.0 / rms, 2.0 * 4.0 / rms]], dtype=torch.float64)
    torch.testing.assert_close(y, expected, rtol=RTOL_SHORT, atol=0.0)
    rounded = torch.tensor([[0.8485, 2.2627]], dtype=torch.float64)
    torch.testing.assert_close(y, rounded, rtol=0.0, atol=5e-5)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", [(HIDDEN,), (2, 5, HIDDEN)])
def test_output_is_fp64_with_input_shape(shape: tuple[int, ...], seed: int) -> None:
    x = randn(*shape, seed=seed).to(torch.float32)
    y = rms_norm_reference(x, weight(seed), 1e-5)
    assert y.dtype == torch.float64
    assert y.shape == x.shape


@pytest.mark.parametrize("seed", SEEDS)
def test_non_contiguous_input(seed: int) -> None:
    x = randn(HIDDEN, 10, seed=seed).to(torch.float32).T
    assert not x.is_contiguous()
    y = rms_norm_reference(x, weight(seed), 1e-5)
    assert y.dtype == torch.float64
    assert y.shape == (10, HIDDEN)
    expected = rms_norm_reference(x.contiguous(), weight(seed), 1e-5)
    torch.testing.assert_close(y, expected, rtol=RTOL_SUM, atol=0.0)


@pytest.mark.parametrize("eps", [0.0, 1e-5])
def test_fp16_large_value_does_not_overflow(eps: float) -> None:
    x = torch.full((2, 5, 8), 19453.0, dtype=torch.float16)
    # FP16 spacing is 16 in [16384, 32768), so 19453 is stored as 19456.
    v = float(x[0, 0, 0])
    y = rms_norm_reference(x, torch.ones(8), eps)
    assert torch.isfinite(y).all()
    expected = torch.full_like(y, v / math.sqrt(v * v + eps))
    torch.testing.assert_close(y, expected, rtol=RTOL_SHORT, atol=0.0)
    torch.testing.assert_close(y, torch.ones_like(y), rtol=1e-12, atol=0.0)


def test_zero_row_with_eps_gives_zero() -> None:
    y = rms_norm_reference(torch.zeros(3, HIDDEN), weight(0), 1e-5)
    assert torch.equal(y, torch.zeros(3, HIDDEN, dtype=torch.float64))


@pytest.mark.parametrize("seed", SEEDS)
def test_zero_row_without_eps_gives_nan_only_in_that_row(seed: int) -> None:
    x = randn(3, HIDDEN, seed=seed)
    x[1] = 0.0
    y = rms_norm_reference(x, weight(seed), 0.0)
    assert torch.isnan(y[1]).all()
    assert torch.isfinite(y[[0, 2]]).all()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("c", [2.0**-10, 0.1, 3.0, 2.0**10])
def test_scale_invariance_without_eps(c: float, seed: int) -> None:
    x, w = randn(4, HIDDEN, seed=seed), weight(seed)
    torch.testing.assert_close(
        rms_norm_reference(c * x, w, 0.0), rms_norm_reference(x, w, 0.0), rtol=RTOL_SUM, atol=0.0
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_weight_is_applied_per_channel(seed: int) -> None:
    x, w = randn(2, 5, HIDDEN, seed=seed), weight(seed)
    unscaled = rms_norm_reference(x, torch.ones(HIDDEN, dtype=torch.float64), 1e-5)
    # Same math in a different order may round differently, so compare with a tolerance.
    torch.testing.assert_close(
        rms_norm_reference(x, w, 1e-5), unscaled * w, rtol=RTOL_SHORT, atol=0.0
    )


@pytest.mark.parametrize("length", [1, HIDDEN - 1, HIDDEN + 1])
def test_mismatched_weight_length_raises(length: int) -> None:
    # Length 1 would otherwise broadcast silently over all channels.
    with pytest.raises(ValueError, match="weight shape"):
        rms_norm_reference(torch.ones(2, HIDDEN), torch.ones(length), 1e-5)
