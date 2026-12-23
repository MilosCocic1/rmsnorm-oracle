import math

import pytest
import torch

from rmsnorm_oracle.reduce_model import predicted_token_gain, tile_sums_of_squares

pytestmark = pytest.mark.cpu

HIDDEN = 576


def bf16_randn(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)


def test_without_truncation_it_is_the_fp32_sum() -> None:
    # Small integers: every partial sum is exact in FP32, so any summation order agrees.
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-8, 9, (32, HIDDEN), generator=g).to(torch.float32)
    assert torch.equal(tile_sums_of_squares(x), x.square().sum(-1))
    # Random values: 18 FP32 roundings of the running sum, each below 2**-24 relative.
    x = bf16_randn(32, 1)
    exact = x.double().square().sum(-1)
    modelled = tile_sums_of_squares(x).double()
    assert torch.allclose(modelled, exact, rtol=18 * 2.0**-24, atol=0.0)


def test_truncation_never_increases_the_sum() -> None:
    x = bf16_randn(256, 2)
    truncated = tile_sums_of_squares(x, truncate=True)
    assert (truncated <= tile_sums_of_squares(x)).all()
    assert (predicted_token_gain(x, truncate=True) >= 1).all()


def test_two_tiles_by_hand() -> None:
    x = torch.zeros(1, 64)
    x[0, 0], x[0, 1] = 1.0, 2.0**-5  # tile 1: 1 + 2**-10, truncated to 1
    x[0, 32], x[0, 33], x[0, 34] = 1.0, 2.0**-4, 2.0**-4  # tile 2: 1 + 2**-7
    # 1 + (1 + 2**-7) = 2 + 2**-7; BF16 spacing at 2 is 2**-6, so truncation gives 2.
    assert tile_sums_of_squares(x, truncate=True).item() == 2.0
    exact = 2.0 + 2.0**-7 + 2.0**-10
    assert tile_sums_of_squares(x).item() == exact
    assert predicted_token_gain(x).item() == pytest.approx(math.sqrt(exact / 2.0), rel=1e-15)
