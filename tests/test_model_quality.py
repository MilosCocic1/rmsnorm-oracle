"""H4 on a Tesla T4: model quality against the committed CPU FP32 reference.

Needs a CUDA device and ``RMSNORM_ORACLE_REF_DIR`` pointing at the reference files whose SHA-256
values are committed in ``results/t4/model_reference.json``. A missing folder or a hash
mismatch fails the tests; it never skips them.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModelForCausalLM

from rmsnorm_oracle import hf_patch, model_eval
from rmsnorm_oracle.mutants import MUTANTS

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "results" / "t4" / "model_reference.json"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
VARIANTS = ["original", "fused"]
# missing_eps is not asserted in FP16: at the FP16 tolerances the model check is expected to
# miss it. The per-element tests catch it with the small_signal input (tests/test_mutants.py).
MUTANT_CASES = [("missing_weight", "fp32"), ("missing_weight", "fp16"), ("missing_eps", "fp32")]


@pytest.fixture(scope="module")
def record() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(RECORD.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def reference(record: dict[str, Any]) -> model_eval.Reference:
    folder = os.environ.get("RMSNORM_ORACLE_REF_DIR")
    if not folder:
        pytest.fail("RMSNORM_ORACLE_REF_DIR is not set; H4 needs the reference files")
    try:
        return model_eval.load_reference(Path(folder), record["files"])
    except ValueError as error:
        pytest.fail(str(error))


@pytest.fixture(scope="module")
def load_model() -> Callable[[str], nn.Module]:
    cache: dict[str, nn.Module] = {}

    def load(dtype: str) -> nn.Module:
        if dtype not in cache:
            model = AutoModelForCausalLM.from_pretrained(
                model_eval.MODEL_ID, revision=model_eval.MODEL_REVISION, dtype=DTYPES[dtype]
            )
            cache[dtype] = model.to("cuda").eval()
        return cache[dtype]

    return load


def test_weights_match_the_record(record: dict[str, Any]) -> None:
    path = hf_hub_download(
        model_eval.MODEL_ID, "model.safetensors", revision=model_eval.MODEL_REVISION
    )
    assert model_eval.sha256(Path(path)) == record["weights_sha256"]


def test_reference_files_match_the_committed_hashes(reference: model_eval.Reference) -> None:
    assert reference.prompt.shape == (model_eval.PROMPT_TOKENS,)
    assert reference.windows.shape == (model_eval.WINDOWS, model_eval.WINDOW_TOKENS)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_h4_holds(
    variant: hf_patch.Variant,
    dtype: str,
    reference: model_eval.Reference,
    load_model: Callable[[str], nn.Module],
) -> None:
    with hf_patch.rms_norm_variant(variant):
        metrics = model_eval.quality_metrics(load_model(dtype), reference)
    failed = model_eval.failed_checks(metrics, DTYPES[dtype])
    assert failed == [], f"{variant} {dtype} failed {failed}: {metrics}"


@pytest.mark.parametrize(("mutant", "dtype"), MUTANT_CASES)
def test_mutant_fails_h4(
    mutant: str,
    dtype: str,
    reference: model_eval.Reference,
    load_model: Callable[[str], nn.Module],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(hf_patch._IMPLS, "original", MUTANTS[mutant])
    with hf_patch.rms_norm_variant("original"):
        metrics = model_eval.quality_metrics(load_model(dtype), reference)
    assert model_eval.failed_checks(metrics, DTYPES[dtype]), f"{mutant} {dtype}: {metrics}"
