"""Compute the CPU FP32 model reference defined in docs/preregistration.md.

Writes the reference files to the folder in RMSNORM_ORACLE_REF_DIR, which must lie outside
this repository, and their SHA-256 values to results/t4/model_reference.json.

    RMSNORM_ORACLE_REF_DIR=/path/outside/repo python scripts/make_model_reference.py
"""

import argparse
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from rmsnorm_oracle import model_eval as me

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "t4" / "model_reference.json"


def reference_dir() -> Path:
    """Return the reference folder from the environment; refuse a folder inside the repo."""
    value = os.environ.get("RMSNORM_ORACLE_REF_DIR")
    if not value:
        sys.exit("set RMSNORM_ORACLE_REF_DIR to a folder outside the repository")
    directory = Path(value).resolve()
    if directory == ROOT or ROOT in directory.parents:
        sys.exit(f"{directory} is inside the repository; reference files are not committed")
    return directory


def token_stream() -> torch.Tensor:
    """Return the tokenised WikiText-2 test split as one stream, as preregistered."""
    import datasets  # only this script needs it

    tokenizer = AutoTokenizer.from_pretrained(me.MODEL_ID, revision=me.MODEL_REVISION)
    data = datasets.load_dataset(
        me.DATASET_ID, me.DATASET_CONFIG, split="test", revision=me.DATASET_REVISION
    )
    text = "\n\n".join(data["text"])
    ids: torch.Tensor = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    return ids[0]


def main() -> None:
    """Compute and write the reference."""
    parser = argparse.ArgumentParser(description="Compute the CPU FP32 model reference.")
    parser.add_argument("--overwrite", action="store_true", help="replace existing files")
    args = parser.parse_args()
    directory = reference_dir()
    existing = [directory / n for n in me.REFERENCE_FILES if (directory / n).exists()]
    if JSON_PATH.exists():
        existing.append(JSON_PATH)
    if existing and not args.overwrite:
        sys.exit(f"refusing to overwrite {[str(p) for p in existing]}; pass --overwrite")

    stream = token_stream()
    starts = me.window_starts(len(stream))
    prompt = stream[: me.PROMPT_TOKENS].clone()
    windows = torch.stack([stream[s : s + me.WINDOW_TOKENS] for s in starts])
    print(f"stream {len(stream)} tokens, windows start at {starts[0]} ... {starts[-1]}")

    weights = Path(hf_hub_download(me.MODEL_ID, "model.safetensors", revision=me.MODEL_REVISION))
    model = AutoModelForCausalLM.from_pretrained(
        me.MODEL_ID, revision=me.MODEL_REVISION, dtype=torch.float32
    ).eval()
    layers, logits = me.layer_outputs_and_logits(model, prompt)
    decode = me.decode_logits(model, prompt)
    ref = me.Reference(
        prompt=prompt,
        windows=windows,
        layers=layers,
        logits=logits,
        prefill_losses=me.window_losses(model, windows),
        decode_losses=me.token_losses(decode, prompt),
    )
    digests = me.save_reference(ref, directory)

    record = {
        "files": digests,
        "model": {"id": me.MODEL_ID, "revision": me.MODEL_REVISION},
        "tokenizer_revision": me.MODEL_REVISION,
        "weights_sha256": me.sha256(weights),
        "dataset": {
            "id": me.DATASET_ID,
            "config": me.DATASET_CONFIG,
            "revision": me.DATASET_REVISION,
            "split": "test",
        },
        "stream_tokens": len(stream),
        "window_starts": starts,
        "perplexity_prefill": me.perplexity(ref.prefill_losses),
        "perplexity_decode": me.perplexity(ref.decode_losses),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "datasets": version("datasets"),
        },
        "device": "cpu",
        "dtype": "float32",
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["files"], indent=2))
    print(f"wrote {directory} and {JSON_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
