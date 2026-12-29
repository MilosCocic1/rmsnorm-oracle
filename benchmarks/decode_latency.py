"""Measure H2 and H3 of docs/preregistration.md on a Tesla T4 and write results/t4/latency.*.

Run once, after ``pytest -m gpu --junitxml=results/t4/gpu_tests.xml`` in the same session:

    RMSNORM_ORACLE_REF_DIR=/path python benchmarks/decode_latency.py
"""

import argparse
import copy
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel, StaticCache
from transformers.cache_utils import StaticLayer

from rmsnorm_oracle import hf_patch, model_eval
from rmsnorm_oracle import latency_stats as ls

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "t4"
VARIANTS = ("original", "fused", "control")
IMPL: dict[str, hf_patch.Variant] = {
    "original": "original",
    "fused": "fused",
    "control": "original",
}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
ROUNDS = 30
NEW_TOKENS = 32
CLOCK_ROUNDS = 3
WARMUP_STEPS = 3
# Six compiled graphs share one code object; the default limit of 8 leaves little margin.
RECOMPILE_LIMIT = 16


def git(*args: str) -> str:
    """Return the output of a git command run in the repository."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


@contextmanager
def clock_samples(samples: list[tuple[float, float]]) -> Iterator[None]:
    """Sample the SM clock (MHz) and power (W) with nvidia-smi every 50 ms inside the block."""
    query = ["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits"]
    proc = subprocess.Popen([*query, "-lms", "50"], stdout=subprocess.PIPE, text=True)
    try:
        yield
    finally:
        proc.terminate()
        out, _ = proc.communicate()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            try:
                samples.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue


@torch.no_grad()
def run_request(model: torch.nn.Module, prompt: torch.Tensor) -> tuple[list[float], list[int]]:
    """Generate NEW_TOKENS greedily; return the host-side gaps between tokens (ms) and tokens.

    Each token is stamped after argmax and ``.item()``, so the gap includes the transfer.
    """
    out = model(input_ids=prompt[None].cuda(), use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    tokens, stamps = [int(token.item())], [time.perf_counter()]
    for _ in range(NEW_TOKENS - 1):
        out = model(input_ids=token, cache=out.cache, use_cache=True)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(int(token.item()))
        stamps.append(time.perf_counter())
    return [1e3 * (b - a) for a, b in itertools.pairwise(stamps)], tokens


def clock_rounds(run: Callable[[str], object]) -> dict[str, dict[str, float]]:
    """Run untimed rounds and return the median SM clock and power per variant."""
    samples: dict[str, list[tuple[float, float]]] = {v: [] for v in VARIANTS}
    for r in range(CLOCK_ROUNDS):
        for v in ls.rotation(VARIANTS, r):
            with clock_samples(samples[v]):
                run(v)
    return {
        v: {
            "sm_clock_mhz_p50": ls.percentile([c for c, _ in s], 50),
            "power_w_p50": ls.percentile([p for _, p in s], 50),
            "samples": float(len(s)),
        }
        for v, s in samples.items()
        if s
    }


def summarise(rounds: dict[str, list[list[float]]]) -> dict[str, Any]:
    """Return p50 / p90, the reduction, per-round ratios and the control deviation."""
    flat = {v: [x for r in rounds[v] for x in r] for v in VARIANTS}
    stats = {v: ls.summary(flat[v]) for v in VARIANTS}
    p50 = {v: stats[v]["p50"] for v in VARIANTS}
    fused_ratios = ls.per_round_ratios(rounds["original"], rounds["fused"])
    control_ratios = ls.per_round_ratios(rounds["original"], rounds["control"])
    return {
        "summary_ms": stats,
        "reduction_fused": ls.reduction(p50["original"], p50["fused"]),
        "ratio_original_over_fused": ls.summary(fused_ratios),
        "ratio_original_over_control": ls.summary(control_ratios),
        "control_deviation": ls.control_deviation(p50["original"], p50["control"]),
    }


def measure_eager(model: torch.nn.Module, prompt: torch.Tensor) -> dict[str, Any]:
    """Measure H2: eager ITL in alternating rounds; round 0 is the discarded warm-up."""
    gaps: dict[str, list[list[float]]] = {v: [] for v in VARIANTS}
    tokens: dict[str, list[list[int]]] = {v: [] for v in VARIANTS}
    for r in range(ROUNDS):
        for v in ls.rotation(VARIANTS, r):
            with hf_patch.rms_norm_variant(IMPL[v]):
                g, t = run_request(model, prompt)
            gaps[v].append(g)
            tokens[v].append(t)

    def untimed(v: str) -> object:
        with hf_patch.rms_norm_variant(IMPL[v]):
            return run_request(model, prompt)

    same = [len({tuple(tokens[v][r]) for v in VARIANTS}) == 1 for r in range(ROUNDS)]
    return {
        **summarise({v: gaps[v][1:] for v in VARIANTS}),
        "identical_tokens_per_request": same,
        "clock_and_power": clock_rounds(untimed),
        "raw_gaps_ms": gaps,
    }


def counting_backend(graphs: list[int]) -> Callable[..., Any]:
    """Return an inductor backend that records the rms_norm calls in every captured graph."""
    from torch._inductor.compile_fx import compile_fx

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
        graphs.append(sum("rms_norm" in str(node.target) for node in gm.graph.nodes))
        return compile_fx(gm, example_inputs)

    return backend


def step_ms(compiled: Callable[..., Any], token: torch.Tensor, cache: StaticCache) -> float:
    """Time one compiled decode step, then roll the static cache back by one token."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    compiled(input_ids=token, cache=cache, use_cache=True)
    torch.cuda.synchronize()
    elapsed = 1e3 * (time.perf_counter() - start)
    for layer in cache.layers:
        cast(StaticLayer, layer).crop(-1)
    return elapsed


@torch.no_grad()
def measure_compiled(base: PreTrainedModel, prompt: torch.Tensor) -> dict[str, Any]:
    """Measure H3: compiled decode step with a static cache, one compilation per variant.

    Each variant gets its own model copy, compiled inside its own patch, so every variant keeps
    its own graph. Every step runs at position 256 because the cache is rolled back after it.
    """
    setup: dict[str, tuple[Callable[..., Any], StaticCache, torch.Tensor]] = {}
    compile_s: dict[str, float] = {}
    rms_norm_nodes: dict[str, list[int]] = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        model = copy.deepcopy(base)
        cache = StaticCache(config=model.config, max_cache_len=model_eval.PROMPT_TOKENS + 1)
        with hf_patch.rms_norm_variant(IMPL[v]):
            out = model(input_ids=prompt[None].cuda(), cache=cache, use_cache=True)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            compiled = torch.compile(model, backend=counting_backend(rms_norm_nodes[v]))
            start = time.perf_counter()
            step_ms(compiled, token, cache)
            compile_s[v] = time.perf_counter() - start
            for _ in range(WARMUP_STEPS):
                step_ms(compiled, token, cache)
        setup[v] = (compiled, cache, token)
    check_graphs(rms_norm_nodes)
    steps: dict[str, list[list[float]]] = {v: [] for v in VARIANTS}
    for r in range(ROUNDS):
        for v in ls.rotation(VARIANTS, r):
            with hf_patch.rms_norm_variant(IMPL[v]):
                compiled, cache, token = setup[v]
                steps[v].append([step_ms(compiled, token, cache) for _ in range(NEW_TOKENS)])
    check_graphs(rms_norm_nodes)

    def untimed(v: str) -> object:
        with hf_patch.rms_norm_variant(IMPL[v]):
            compiled, cache, token = setup[v]
            return [step_ms(compiled, token, cache) for _ in range(NEW_TOKENS)]

    return {
        **summarise({v: steps[v][1:] for v in VARIANTS}),
        "compile_seconds": compile_s,
        "rms_norm_nodes_per_graph": rms_norm_nodes,
        "clock_and_power": clock_rounds(untimed),
        "raw_steps_ms": steps,
    }


def check_graphs(rms_norm_nodes: dict[str, list[int]]) -> None:
    """Stop before any result is written unless each variant has exactly its own graph.

    One graph per variant means no graph break and no recompilation; the fused graph must call
    ``rms_norm`` and the others must not. Otherwise H3 would not measure the variants it names.
    """
    expected = {v: IMPL[v] == "fused" for v in VARIANTS}
    for v, graphs in rms_norm_nodes.items():
        if len(graphs) != 1 or (graphs[0] > 0) != expected[v]:
            sys.exit(f"compiled graphs for {v} are {graphs}; H3 would not measure {v}")


def collected_gpu_tests() -> list[str]:
    """Return the ids of all gpu tests that pytest collects in this checkout."""
    command = [sys.executable, "-m", "pytest", "-m", "gpu", "--collect-only", "-q"]
    out = subprocess.run(
        [*command, "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if "::" in line]


def failed_gpu_tests(report: Path, expected: list[str]) -> list[str]:
    """Return the gpu tests that did not pass or did not run, from the JUnit XML report."""
    if not report.is_file():
        return [f"no pytest report at {report}"]
    cases = list(ElementTree.parse(report).getroot().iter("testcase"))
    ids = [f"{c.get('classname', '').replace('.', '/')}.py::{c.get('name')}" for c in cases]
    failed = [
        test_id
        for test_id, c in zip(ids, cases, strict=True)
        if any(child.tag in ("failure", "error", "skipped") for child in c)
    ]
    return failed + ls.missing_tests(expected, ids)


def load_model(dtype: torch.dtype) -> PreTrainedModel:
    """Load the preregistered model on the GPU in ``dtype``."""
    model = AutoModelForCausalLM.from_pretrained(
        model_eval.MODEL_ID, revision=model_eval.MODEL_REVISION, dtype=dtype
    )
    return cast(PreTrainedModel, model.cuda().eval())


def environment() -> dict[str, Any]:
    """Return the commit, device, driver and software versions of this session."""
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "device": torch.cuda.get_device_name(0),
        "driver": driver,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": version("transformers"),
        },
    }


def main() -> None:
    """Run the preregistered measurement once and write results/t4/latency.json and .txt."""
    parser = argparse.ArgumentParser(description="Measure H2 and H3 on a Tesla T4.")
    parser.add_argument("--gpu-tests", type=Path, default=OUT / "gpu_tests.xml")
    args = parser.parse_args()
    targets = [OUT / "latency.json", OUT / "latency.txt"]
    if any(p.exists() for p in targets):
        sys.exit("results/t4/latency.* exist; the preregistered run is done only once")
    record = json.loads((OUT / "model_reference.json").read_text(encoding="utf-8"))
    if "RMSNORM_ORACLE_REF_DIR" not in os.environ:
        sys.exit("set RMSNORM_ORACLE_REF_DIR to the folder with the reference files")
    ref_dir = Path(os.environ["RMSNORM_ORACLE_REF_DIR"])
    torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
    ref: model_eval.Reference | None
    try:
        ref = model_eval.load_reference(ref_dir, record["files"])
        prompt = ref.prompt
    except ValueError:
        ref = None
        prompt = torch.load(ref_dir / "inputs.pt", weights_only=True)["prompt"]

    result: dict[str, Any] = environment()
    result["protocol"] = {
        "rounds": ROUNDS,
        "discarded_rounds": 1,
        "new_tokens": NEW_TOKENS,
        "clock_rounds": CLOCK_ROUNDS,
        "warmup_steps": WARMUP_STEPS,
        "compile_mode": "default",
    }
    result["tolerances"] = {str(k): v for k, v in model_eval.TOLERANCES.items()}
    result |= {"quality": {}, "eager": {}, "compiled": {}}
    h4_failures: list[str] = []
    for name, dtype in DTYPES.items():
        model = load_model(dtype)
        if ref is not None:  # quality before speed
            for v in ("original", "fused"):
                with hf_patch.rms_norm_variant(IMPL[v]):
                    metrics = model_eval.quality_metrics(model, ref)
                failed = model_eval.failed_checks(metrics, dtype)
                h4_failures += [f"{v} {name} {f}" for f in failed]
                result["quality"][f"{v} {name}"] = {"metrics": metrics, "failed": failed}
        result["eager"][name] = measure_eager(model, prompt)
        result["compiled"][name] = measure_compiled(model, prompt)
        del model
        torch.cuda.empty_cache()

    deviations = {f"H2 {n}": result["eager"][n]["control_deviation"] for n in DTYPES}
    deviations |= {f"H3 {n}": result["compiled"][n]["control_deviation"] for n in DTYPES}
    reasons = ls.invalid_reasons(
        deviations,
        h4_failures,
        failed_gpu_tests(args.gpu_tests, collected_gpu_tests()),
        result["device"],
        torch.__version__,
        ref is not None,
    )
    result["invalid_reasons"] = reasons
    result["valid"] = not reasons
    if reasons:
        result["decisions"] = "not decided: invalid run"
    else:
        h3 = {n: ls.decide_h3(result["compiled"][n]["reduction_fused"]) for n in DTYPES}
        result["decisions"] = {
            "H2_fp32": ls.decide_h2(result["eager"]["fp32"]["reduction_fused"]),
            "H3": h3,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    targets[1].write_text(report_text(result), encoding="utf-8")
    print(targets[1].read_text(encoding="utf-8"))


def report_text(result: dict[str, Any]) -> str:
    """Return a short human-readable summary of the run."""
    versions = result["versions"]
    lines = [
        f"Tesla T4 run at commit {result['commit']}: {result['device']}, "
        f"torch {versions['torch']}, transformers {versions['transformers']}",
        f"valid: {result['valid']}",
        *[f"  invalid: {r}" for r in result["invalid_reasons"]],
        "",
    ]
    for key, label in (("eager", "H2 ITL, eager"), ("compiled", "H3 step, compiled")):
        for name in DTYPES:
            m = result[key][name]
            s, ratio = m["summary_ms"], m["ratio_original_over_fused"]
            lines.append(f"{label}, {name}: p50 / p90 ms")
            lines += [f"  {v:9s} {s[v]['p50']:8.2f} / {s[v]['p90']:8.2f}" for v in VARIANTS]
            lines.append(
                f"  reduction {m['reduction_fused']:+.1%}; per-round original/fused "
                f"{ratio['p50']:.3f} [p10 {ratio['p10']:.3f}, p90 {ratio['p90']:.3f}]; "
                f"control deviation {m['control_deviation']:.1%}"
            )
    for case, q in result["quality"].items():
        lines.append(f"H4 {case}: failed {q['failed'] or 'none'}")
    lines.append(f"decisions: {json.dumps(result['decisions'])}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
