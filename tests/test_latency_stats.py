import itertools

import pytest

from rmsnorm_oracle import latency_stats as ls

pytestmark = pytest.mark.cpu

VARIANTS = ["original", "fused", "control"]


def test_percentile_interpolates_between_ranks() -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    assert ls.percentile(values, 0) == 1.0
    assert ls.percentile(values, 100) == 4.0
    assert ls.percentile(values, 50) == 2.5
    assert ls.percentile(values, 10) == pytest.approx(1.3)
    assert ls.percentile([7.0], 90) == 7.0


@pytest.mark.parametrize(("values", "q"), [([], 50), ([1.0], -1), ([1.0], 101)])
def test_percentile_rejects_bad_arguments(values: list[float], q: float) -> None:
    with pytest.raises(ValueError):
        ls.percentile(values, q)


def test_summary() -> None:
    s = ls.summary([float(v) for v in range(1, 12)])
    assert s == {"n": 11.0, "p10": 2.0, "p50": 6.0, "p90": 10.0}


def test_rotation_puts_every_variant_first_equally_often() -> None:
    orders = [ls.rotation(VARIANTS, r) for r in range(30)]
    assert orders[:3] == [
        ["original", "fused", "control"],
        ["fused", "control", "original"],
        ["control", "original", "fused"],
    ]
    assert all(sorted(o) == sorted(VARIANTS) for o in orders)
    firsts = [o[0] for o in orders]
    assert all(firsts.count(v) == 10 for v in VARIANTS)
    assert all(a != b for a, b in itertools.pairwise(firsts))


def test_reduction_and_per_round_ratios() -> None:
    assert ls.reduction(40.0, 30.0) == pytest.approx(0.25)
    assert ls.reduction(40.0, 44.0) == pytest.approx(-0.1)
    ratios = ls.per_round_ratios([[2.0, 4.0, 6.0], [10.0]], [[1.0, 2.0, 3.0], [5.0]])
    assert ratios == [2.0, 2.0]
    with pytest.raises(ValueError):
        ls.per_round_ratios([[1.0]], [])


@pytest.mark.parametrize(
    ("value", "decision"),
    [
        (0.20, "success"),
        (0.15, "success"),
        (0.1499, "unresolved"),
        (0.10, "unresolved"),
        (0.0999, "failure"),
        (-0.05, "failure"),
    ],
)
def test_h2_thresholds(value: float, decision: str) -> None:
    assert ls.decide_h2(value) == decision


@pytest.mark.parametrize(
    ("change", "decision", "direction"),
    [
        (0.05, "supported", "fused shorter"),
        (-0.05, "supported", "fused longer"),
        (0.0, "supported", "equal"),
        (0.0501, "rejected", "fused shorter"),
        (-0.0501, "rejected", "fused longer"),
    ],
)
def test_h3_is_two_sided(change: float, decision: str, direction: str) -> None:
    assert ls.decide_h3(change) == {"decision": decision, "direction": direction}


def test_control_deviation_is_symmetric() -> None:
    assert ls.control_deviation(100.0, 103.0) == pytest.approx(0.03)
    assert ls.control_deviation(100.0, 97.0) == pytest.approx(0.03)


def valid_inputs() -> dict[str, object]:
    return {
        "control_deviations": {"H2 fp32": 0.01, "H3 fp16": 0.03},
        "h4_failures": [],
        "failed_gpu_tests": [],
        "device": "Tesla T4",
        "torch_version": "2.14.1+cu130",
        "reference_ok": True,
    }


def test_valid_run_has_no_reasons() -> None:
    assert ls.invalid_reasons(**valid_inputs()) == []


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"control_deviations": {"H2 fp32": 0.0301}}, "control differs"),
        ({"control_deviations": {"H3 fp32": float("nan")}}, "control differs"),
        ({"h4_failures": ["fused fp16 worst_layer"]}, "H4 failed"),
        ({"failed_gpu_tests": ["tests/test_model_quality.py::x"]}, "gpu test"),
        ({"device": "Tesla P100"}, "device"),
        ({"torch_version": "2.16.0+cu130"}, "torch"),
        ({"reference_ok": False}, "reference"),
    ],
)
def test_each_preregistered_condition_invalidates(change: dict[str, object], fragment: str) -> None:
    reasons = ls.invalid_reasons(**(valid_inputs() | change))
    assert len(reasons) == 1 and fragment in reasons[0]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("original", "fused", "expected"),
    [
        (100.0, 85.0, "success"),  # 1 - 0.85 = 0.15000000000000002
        (100.0, 90.0, "unresolved"),  # 1 - 0.9 = 0.09999999999999998
        (100.0, 90.01, "failure"),
    ],
)
def test_h2_decision_through_reduction(original: float, fused: float, expected: str) -> None:
    assert ls.decide_h2(ls.reduction(original, fused)) == expected


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("fused", "expected"),
    [(95.0, "supported"), (105.0, "supported"), (105.01, "rejected"), (94.99, "rejected")],
)
def test_h3_decision_through_reduction(fused: float, expected: str) -> None:
    assert ls.decide_h3(ls.reduction(100.0, fused))["decision"] == expected


@pytest.mark.cpu
def test_control_at_the_limit_through_deviation_is_valid() -> None:
    at_limit = ls.control_deviation(100.0, 103.0)  # 0.030000000000000027
    reasons = ls.invalid_reasons({"H2 fp32": at_limit}, [], [], "Tesla T4", "2.14.1+cu130", True)
    assert reasons == []
    above = ls.control_deviation(100.0, 103.01)
    assert ls.invalid_reasons({"H2 fp32": above}, [], [], "Tesla T4", "2.14.1+cu130", True)


@pytest.mark.cpu
def test_missing_tests() -> None:
    assert ls.missing_tests(["a", "b"], ["b", "a"]) == []
    missing = ls.missing_tests(["a", "b", "c"], ["a"])
    assert missing == ["gpu test not run: b", "gpu test not run: c"]
    assert ls.missing_tests([], ["a"]) == ["no gpu tests were collected"]
