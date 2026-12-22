"""CUDA kernels launched per RMSNorm call, counted from the profiler trace (Colab T4).

Expected counts come from week 7 of the study repo (``week_7/t4_rezultati/o2_put.txt`` at
commit 023f3db38a71e81210e3a8bef4809c9ee4485d0e), measured with torch 2.14.1+cu130. They are
tied to that version: after an upgrade they must be measured again, not edited to pass.
Counting follows week 7: three warm-up calls, one profiled call, and only trace events with
category ``kernel`` (memory copies are not kernels).
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from rmsnorm_oracle.torch_impl import rms_norm_fused, rms_norm_original

pytestmark = pytest.mark.gpu

Impl = Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]
IMPLS: dict[str, Impl] = {"original": rms_norm_original, "fused": rms_norm_fused}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
SHAPES = {"decode": (1, 1, 576), "prefill": (4, 256, 576)}
HIDDEN = 576
EPS = 1e-5
# original: pow, mean, add, rsqrt, mul, mul; FP16 adds the cast to FP32 and the cast back.
EXPECTED = {
    ("original", "fp32"): 6,
    ("original", "fp16"): 8,
    ("fused", "fp32"): 1,
    ("fused", "fp16"): 1,
}


def kernel_names(fn: Callable[[], object], trace: Path) -> list[str]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    return [e["name"] for e in events if e.get("cat") == "kernel"]


def weight(dtype: torch.dtype) -> torch.Tensor:
    w = 0.5 + torch.rand(HIDDEN, generator=torch.Generator().manual_seed(1))
    return w.to("cuda", dtype)


def randn(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    return x.to("cuda", dtype)


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("impl", IMPLS)
def test_kernels_per_call(impl: str, dtype: str, shape: tuple[int, ...], tmp_path: Path) -> None:
    x, w = randn(*shape, dtype=DTYPES[dtype]), weight(DTYPES[dtype])
    names = kernel_names(lambda: IMPLS[impl](x, w, EPS), tmp_path / "trace.json")
    assert len(names) == EXPECTED[impl, dtype], f"torch {torch.__version__}: {names}"


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_non_contiguous_input_adds_a_copy(dtype: str, tmp_path: Path) -> None:
    # Week 7: the fused kernel needs a contiguous row, so a transposed input is copied first.
    x = randn(1, HIDDEN, 8, dtype=DTYPES[dtype]).transpose(1, 2)
    assert not x.is_contiguous()
    w = weight(DTYPES[dtype])
    names = kernel_names(lambda: rms_norm_fused(x, w, EPS), tmp_path / "trace.json")
    assert len(names) == 2, f"torch {torch.__version__}: {names}"
