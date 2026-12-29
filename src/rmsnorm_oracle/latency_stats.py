"""Statistics and preregistered decision rules for the T4 latency run.

Pure functions only, so they are tested on the CPU. The rules follow
``docs/preregistration.md``: H2 thresholds on the FP32 ITL reduction, the two-sided H3 band,
and the invalid-run conditions.
"""

import math
from collections.abc import Sequence

H2_SUCCESS = 0.15
H2_FAILURE = 0.10
H3_BAND = 0.05
CONTROL_LIMIT = 0.03
# Ratios such as 1 - 90.0 / 100.0 land a few ulps off the threshold (0.09999999999999998), so a
# value within float rounding of a threshold counts as equal to it.
REL_TOL = 1e-9
ABS_TOL = 1e-12
EXPECTED_DEVICE = "Tesla T4"
EXPECTED_TORCH = "2.14.1+cu130"


def at_least(value: float, threshold: float) -> bool:
    """Return ``value >= threshold``, counting a value within float rounding as equal."""
    return value >= threshold or math.isclose(value, threshold, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def at_most(value: float, threshold: float) -> bool:
    """Return ``value <= threshold``, counting a value within float rounding as equal."""
    return value <= threshold or math.isclose(value, threshold, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0 to 100) with linear interpolation between ranks.

    Raises
    ------
    ValueError
        If ``values`` is empty or ``q`` is outside [0, 100].
    """
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError(f"percentile {q} outside [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summary(values: Sequence[float]) -> dict[str, float]:
    """Return the count and the p10, p50 and p90 of ``values``."""
    return {
        "n": float(len(values)),
        "p10": percentile(values, 10),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
    }


def rotation(variants: Sequence[str], round_index: int) -> list[str]:
    """Return the order of ``variants`` in a round; it shifts by one each round."""
    k = round_index % len(variants)
    return [*variants[k:], *variants[:k]]


def reduction(p50_original: float, p50_variant: float) -> float:
    """Return ``1 - p50_variant / p50_original``; positive when the variant is shorter."""
    return 1 - p50_variant / p50_original


def per_round_ratios(
    original: Sequence[Sequence[float]], variant: Sequence[Sequence[float]]
) -> list[float]:
    """Return ``p50(original) / p50(variant)`` for each round's pair of requests."""
    if len(original) != len(variant):
        raise ValueError("both variants need the same number of rounds")
    return [percentile(o, 50) / percentile(v, 50) for o, v in zip(original, variant, strict=True)]


def decide_h2(fp32_reduction: float) -> str:
    """Return ``success`` (>= 15%), ``unresolved`` (10% to 15%) or ``failure`` (< 10%)."""
    if at_least(fp32_reduction, H2_SUCCESS):
        return "success"
    if at_least(fp32_reduction, H2_FAILURE):
        return "unresolved"
    return "failure"


def decide_h3(change: float) -> dict[str, str]:
    """Return the two-sided H3 decision and the direction of the change.

    ``change = 1 - p50(fused) / p50(original)``; ``|change| <= 5%`` is supported.
    """
    direction = "fused shorter" if change > 0 else "fused longer" if change < 0 else "equal"
    decision = "supported" if at_most(abs(change), H3_BAND) else "rejected"
    return {"decision": decision, "direction": direction}


def control_deviation(p50_original: float, p50_control: float) -> float:
    """Return ``|1 - p50_control / p50_original|``."""
    return abs(1 - p50_control / p50_original)


def invalid_reasons(
    control_deviations: dict[str, float],
    h4_failures: Sequence[str],
    failed_gpu_tests: Sequence[str],
    device: str,
    torch_version: str,
    reference_ok: bool,
) -> list[str]:
    """Return the preregistered reasons that make the run invalid; empty if it is valid.

    Parameters
    ----------
    control_deviations : dict of str to float
        ``control_deviation`` per measurement, for example ``{"H2 fp32": 0.01}``.
    h4_failures : sequence of str
        Failed H4 checks of ``original`` or ``fused``, for example ``["fused fp16 worst_layer"]``.
    failed_gpu_tests : sequence of str
        Node ids of ``pytest -m gpu`` tests that did not pass.
    device : str
        CUDA device name.
    torch_version : str
        ``torch.__version__``.
    reference_ok : bool
        Whether the reference files matched the committed SHA-256 values.

    Returns
    -------
    list of str
        One line per violated condition.
    """
    reasons = [
        f"control differs from original by {d:.2%} in {name} (limit 3%)"
        for name, d in control_deviations.items()
        if not at_most(d, CONTROL_LIMIT)
    ]
    reasons += [f"H4 failed: {f}" for f in h4_failures]
    reasons += [f"gpu test did not pass: {t}" for t in failed_gpu_tests]
    if device != EXPECTED_DEVICE:
        reasons.append(f"device is {device!r}, not {EXPECTED_DEVICE!r}")
    if torch_version != EXPECTED_TORCH:
        reasons.append(f"torch is {torch_version}, not {EXPECTED_TORCH}")
    if not reference_ok:
        reasons.append("reference files do not match results/t4/model_reference.json")
    return reasons


def missing_tests(expected: Sequence[str], reported: Sequence[str]) -> list[str]:
    """Return the expected test ids that are absent from the report, in the expected order.

    A report can be complete in what it contains and still miss tests, for example when pytest
    ran a subset or an old report was kept; an empty ``expected`` is itself a reason.
    """
    if not expected:
        return ["no gpu tests were collected"]
    present = set(reported)
    return [f"gpu test not run: {t}" for t in expected if t not in present]
