import math
from collections.abc import Callable

import pytest
import torch

from rmsnorm_oracle.error_budget import error_bound
from rmsnorm_oracle.inputs import HIDDEN, TOKENS, normal, weight
from rmsnorm_oracle.metrics import (
    error_metrics,
    error_without_gain,
    gain,
    max_relative_error,
    per_token_gain,
    total_relative_error,
)
from rmsnorm_oracle.mutants import divide_by_n_minus_1
from rmsnorm_oracle.reference import rms_norm_reference
from rmsnorm_oracle.torch_impl import rms_norm_fused, rms_norm_original

pytestmark = pytest.mark.cpu

Impl = Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
IMPLS: dict[str, Impl] = {"original": rms_norm_original, "fused": rms_norm_fused}
EPS = 1e-5
U64 = 2.0**-53
GOLDEN_TOKENS = 256  # the week 5 golden window
# Chosen probability that a correct implementation exceeds the gain tolerance; not a fit.
FALSE_ALARM = 1e-9


def gain_tolerance(dtype: torch.dtype, hidden: int, expected: torch.Tensor) -> float:
    """Derived bound on |gain - 1| for a correct implementation."""
    # Model per element: actual_i = expected_i * (1 + s + d_i1 + d_i2).
    # s: FP32 mean square and rsqrt, shared by a whole row, so it does not average out; bounded
    #    deterministically by gamma_k, k = ceil((hidden + 3) / 2) + 2, as in error_bound. For
    #    FP16/BF16 the FP32 product x * r adds one more u32.
    # d_i1, d_i2: the roundings after the scale (original: cast, then * weight; fused has one),
    #    each |d| <= u of the output dtype, independent with zero mean under round to nearest.
    # gain - 1 = sum_i c_i (s + d_i1 + d_i2), with c_i = e_i**2 / sum(e**2), so sum(c_i) = 1.
    # Hoeffding over the 2N terms c_i * d_ij, each in [-c_i u, c_i u]:
    #    P(|sum| >= t) <= 2 exp(-t**2 / (4 u**2 sum(c_i**2))), so for probability p
    #    t = 2 u sqrt(ln(2 / p) / N_eff), N_eff = sum(e**2)**2 / sum(e**4)
    #    (N_eff = N / 3 for normal data). The random part shrinks as 1 / sqrt(N_eff); the
    #    per-element bound does not, which is why the gain sees a small systematic scale error.
    # Subnormal FP16 outputs have larger relative rounding, but their weight c_i is below
    # tiny**2 / sum(e**2) and does not matter.
    u32 = torch.finfo(torch.float32).eps / 2
    u = torch.finfo(dtype).eps / 2
    k = math.ceil((hidden + 3) / 2) + 2
    systematic = k * u32 / (1 - k * u32) + (0.0 if dtype == torch.float32 else u32)
    e2 = expected.double().square()
    n_eff = (e2.sum() ** 2 / e2.square().sum()).item()
    return systematic + 2 * u * math.sqrt(math.log(2 / FALSE_ALARM) / n_eff)


def golden_input(dtype: torch.dtype) -> torch.Tensor:
    # 256 tokens: with only 8 the BF16 tolerance (9.4e-4) would exceed the 8.7e-4 error below.
    return torch.cat([normal(dtype, seed) for seed in range(GOLDEN_TOKENS // TOKENS)])


def fp64_randn(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("g", [0.5, 2.0])
def test_power_of_two_gain_is_recovered_exactly(g: float) -> None:
    e = fp64_randn(TOKENS, HIDDEN, seed=0)
    assert gain(g * e, e) == g
    assert error_without_gain(g * e, e) == 0.0


def test_known_gain_is_recovered_in_fp64() -> None:
    e, g = fp64_randn(TOKENS, HIDDEN, seed=1), 1.37
    total, measured, residual = error_metrics(g * e, e)
    # One rounding per product and two sums of N positive terms: a few N * u64.
    rtol = 4 * e.numel() * U64
    assert measured == pytest.approx(g, rel=rtol, abs=0.0)
    assert total == pytest.approx(g - 1, rel=rtol, abs=0.0)
    assert residual <= rtol


def test_after_removing_the_gain_only_the_injected_noise_remains() -> None:
    e, r = fp64_randn(TOKENS, HIDDEN, seed=2), fp64_randn(TOKENS, HIDDEN, seed=3)
    noise = r - (r * e).sum() / (e * e).sum() * e  # orthogonal to e, so it cannot move the gain
    noise = noise * (1e-3 * e.norm() / noise.norm())
    total, measured, residual = error_metrics(1.25 * (e + noise), e)
    assert measured == pytest.approx(1.25, rel=1e-12, abs=0.0)
    assert residual == pytest.approx(1e-3, rel=1e-9, abs=0.0)
    assert total == pytest.approx(math.hypot(0.25, 1.25e-3), rel=1e-9, abs=0.0)


def test_per_token_gain_recovers_one_gain_per_row() -> None:
    e = fp64_randn(2, 5, HIDDEN, seed=4)
    gains = 2.0 ** torch.randint(-3, 4, (2, 5), generator=torch.Generator().manual_seed(5))
    gains = gains.double()
    assert torch.equal(per_token_gain(gains[..., None] * e, e), gains)
    e[0, 0] = 0.0
    assert per_token_gain(e, e)[0, 0].isnan()


def test_invalid_arguments_raise() -> None:
    e = fp64_randn(TOKENS, HIDDEN, seed=6)
    with pytest.raises(ValueError):
        gain(e[:, :-1], e)
    with pytest.raises(ValueError):
        total_relative_error(e, torch.zeros_like(e))


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS.keys())
def test_real_implementations_have_gain_near_one(impl: Impl, dtype: torch.dtype) -> None:
    x, w = golden_input(dtype), weight(dtype, 0)
    expected = rms_norm_reference(x, w, EPS)
    assert abs(gain(impl(x, w, EPS), expected) - 1) <= gain_tolerance(dtype, HIDDEN, expected)


def test_gain_catches_divide_by_n_minus_1_in_bf16() -> None:
    dtype = torch.bfloat16
    x, w = golden_input(dtype), weight(dtype, 0)
    expected = rms_norm_reference(x, w, EPS)
    actual = divide_by_n_minus_1(x, w, EPS)
    # The per-element bound misses it: 8.7e-4 plus two BF16 roundings stays below 9.8e-3 ...
    assert max_relative_error(actual, expected, dtype) <= error_bound(
        dtype, HIDDEN, w.abs().max().item()
    )
    # ... but the gain averages the roundings away and the systematic scale error remains.
    assert abs(gain(actual, expected) - 1) > gain_tolerance(dtype, HIDDEN, expected)
