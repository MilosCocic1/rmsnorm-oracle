"""Every mutant must exceed the error bound on at least one named input and dtype.

Which inputs catch which mutant. Each cell gives FP32, FP16 and BF16 in that order:
``C`` = caught (error above ``error_bound`` for at least one of five seeds), ``-`` = never
caught, ``~`` = close to the bound, so the outcome depends on the seed; not asserted.
Every ``C`` and ``-`` is asserted by ``test_catch_table``.

| mutant              | normal | small_signal | large | max_fp16 | zeros | non_contiguous |
|---------------------|--------|--------------|-------|----------|-------|----------------|
| missing_eps         | - - -  | C C C        | - - - | - - -    | - - - | - - -          |
| eps_outside_sqrt    | - - -  | C C C        | - - - | - - -    | - - - | - - -          |
| missing_weight      | C C C  | C C C        | C C C | C C C    | - - - | C C C          |
| mean_subtracted     | C C C  | C C C        | C C C | C C C    | - - - | C C C          |
| fp16_accumulation   | - ~ ~  | - C ~        | - C ~ | - C -    | - - - | - ~ ~          |
| divide_by_n_minus_1 | C C -  | C - -        | C C - | C C -    | - - - | C C -          |

missing_eps is caught only through small_signal: with a mean square near 1 the missing eps
changes the scale by about eps / 2 = 5e-6, below even the FP32 bound (1.8e-5). No mutant
changes an all-zero row, so zeros catches none of them.
"""

import functools

import pytest
import torch

from rmsnorm_oracle.error_budget import error_bound
from rmsnorm_oracle.inputs import HIDDEN, INPUTS, weight
from rmsnorm_oracle.mutants import MUTANTS
from rmsnorm_oracle.reference import rms_norm_reference

pytestmark = pytest.mark.cpu

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SEEDS = [0, 1, 2, 3, 4]
EPS = 1e-5

# Same content as the docstring table; one character per dtype in DTYPES order.
TABLE = {
    "missing_eps": ["---", "CCC", "---", "---", "---", "---"],
    "eps_outside_sqrt": ["---", "CCC", "---", "---", "---", "---"],
    "missing_weight": ["CCC", "CCC", "CCC", "CCC", "---", "CCC"],
    "mean_subtracted": ["CCC", "CCC", "CCC", "CCC", "---", "CCC"],
    "fp16_accumulation": ["-~~", "-C~", "-C~", "-C-", "---", "-~~"],
    "divide_by_n_minus_1": ["CC-", "C--", "CC-", "CC-", "---", "CC-"],
}
CELLS = [
    (mutant, name, dtype, code)
    for mutant, row in TABLE.items()
    for name, codes in zip(INPUTS, row, strict=True)
    for dtype, code in zip(DTYPES, codes, strict=True)
    if code != "~"
]


def max_relative_error(y: torch.Tensor, r: torch.Tensor, dtype: torch.dtype) -> float:
    y64 = y.double()
    if not torch.isfinite(y64).all():
        return float("inf")
    return ((y64 - r).abs() / r.abs().clamp_min(torch.finfo(dtype).tiny)).max().item()


@functools.cache
def worst_ratio(mutant: str, name: str, dtype_name: str) -> float:
    """Largest error / bound over the seeds; above 1 means the oracle catches the mutant."""
    dtype, worst = DTYPES[dtype_name], 0.0
    for seed in SEEDS:
        x, w = INPUTS[name](dtype, seed, HIDDEN), weight(dtype, seed)
        error = max_relative_error(MUTANTS[mutant](x, w, EPS), rms_norm_reference(x, w, EPS), dtype)
        worst = max(worst, error / error_bound(dtype, HIDDEN, w.abs().max().item()))
    return worst


def test_table_covers_every_mutant() -> None:
    assert TABLE.keys() == MUTANTS.keys()


@pytest.mark.parametrize("mutant", MUTANTS)
def test_every_mutant_is_caught(mutant: str) -> None:
    assert any(worst_ratio(mutant, n, d) > 1 for n in INPUTS for d in DTYPES)


def test_missing_eps_is_caught_only_by_small_signal() -> None:
    catching = {n for n in INPUTS for d in DTYPES if worst_ratio("missing_eps", n, d) > 1}
    assert catching == {"small_signal"}


@pytest.mark.parametrize(("mutant", "name", "dtype", "code"), CELLS)
def test_catch_table(mutant: str, name: str, dtype: str, code: str) -> None:
    ratio = worst_ratio(mutant, name, dtype)
    caught = ratio > 1
    assert caught == (code == "C"), f"worst error / bound = {ratio:.3g}, table says {code!r}"
