"""Model-level quality checks shared by the reference script and the GPU test.

The definitions follow ``docs/preregistration.md``: the prompt, the perplexity windows, the
per-layer outputs, prefill and decode logits, and the H4 tolerances. Keeping them in one place
means the reference and the measurement cannot drift apart. Requires the ``hf`` group.
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from rmsnorm_oracle.metrics import total_relative_error

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROMPT_TOKENS = 256
WINDOWS = 40
WINDOW_TOKENS = 512
# Preregistered H4 tolerances: (per-layer output and logits, perplexity).
TOLERANCES = {torch.float32: (2e-5, 1e-5), torch.float16: (3e-2, 5e-3)}
REFERENCE_FILES = ("inputs.pt", "layers.pt", "losses.pt")


@dataclass
class Reference:
    """CPU FP32 reference outputs on the fixed inputs."""

    prompt: torch.Tensor
    windows: torch.Tensor
    layers: list[torch.Tensor]
    logits: torch.Tensor
    prefill_losses: torch.Tensor
    decode_losses: torch.Tensor


def window_starts(n_tokens: int, windows: int = WINDOWS, length: int = WINDOW_TOKENS) -> list[int]:
    """Return the start of each non-overlapping window, spread evenly over the stream.

    Window ``i`` starts at ``floor(i * W / windows) * length`` with ``W = n_tokens // length``.

    Raises
    ------
    ValueError
        If the stream holds fewer than ``windows`` windows.
    """
    available = n_tokens // length
    if windows > available:
        raise ValueError(f"{windows} windows requested, {available} available")
    return [(i * available // windows) * length for i in range(windows)]


@torch.no_grad()
def layer_outputs_and_logits(
    model: nn.Module, ids: torch.Tensor
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run one forward pass on ``ids`` of shape ``(S,)``; return decoder layer outputs and logits.

    Layer outputs are captured with forward hooks on every ``LlamaDecoderLayer``, each of shape
    ``(S, hidden)``; logits have shape ``(S, vocab)``. All tensors are returned on the CPU.
    """
    captured: list[torch.Tensor] = []

    def hook(module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
        captured.append(output[0].detach().cpu())

    layers = [m for m in model.modules() if isinstance(m, LlamaDecoderLayer)]
    handles = [layer.register_forward_hook(hook) for layer in layers]
    try:
        out = model(input_ids=ids[None].to(_device(model)), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    logits: torch.Tensor = out.logits[0].cpu()
    return captured, logits


@torch.no_grad()
def decode_logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Feed ``ids`` of shape ``(S,)`` one token at a time through the KV cache.

    Returns the logits after each token, shape ``(S, vocab)``, on the CPU.
    """
    ids = ids[None].to(_device(model))
    out = model(input_ids=ids[:, :1], use_cache=True)
    steps: list[torch.Tensor] = [out.logits[0, -1].cpu()]
    for t in range(1, ids.shape[1]):
        out = model(input_ids=ids[:, t : t + 1], cache=out.cache, use_cache=True)
        steps.append(out.logits[0, -1].cpu())
    return torch.stack(steps)


def token_losses(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Return the FP64 negative log-likelihood of ``ids[1:]`` given ``logits[:-1]``.

    ``logits`` has shape ``(S, vocab)`` and ``ids`` shape ``(S,)``; the result has ``S - 1``.
    """
    log_probs = torch.log_softmax(logits[:-1].double(), dim=-1)
    return -log_probs.gather(-1, ids[1:, None].to(log_probs.device))[:, 0]


@torch.no_grad()
def window_losses(model: nn.Module, windows: torch.Tensor) -> torch.Tensor:
    """Return per-token losses for each window of shape ``(W, L)``, as ``(W, L - 1)`` FP64."""
    rows = []
    for window in windows:
        out = model(input_ids=window[None].to(_device(model)), use_cache=False)
        rows.append(token_losses(out.logits[0].cpu(), window))
    return torch.stack(rows)


def perplexity(losses: torch.Tensor) -> float:
    """Return ``exp(mean(losses))``, computed in FP64."""
    return math.exp(losses.double().mean().item())


def quality_metrics(model: nn.Module, ref: Reference) -> dict[str, float]:
    """Return the H4 metrics of ``model`` against ``ref``; ``finite`` is 1.0 or 0.0."""
    layers, logits = layer_outputs_and_logits(model, ref.prompt)
    decode = decode_logits(model, ref.prompt)
    finite = all(t.isfinite().all().item() for t in [*layers, logits, decode])
    worst_layer = max(total_relative_error(a, e) for a, e in zip(layers, ref.layers, strict=True))
    ppl_prefill = perplexity(window_losses(model, ref.windows))
    ppl_decode = perplexity(token_losses(decode, ref.prompt))
    return {
        "worst_layer": worst_layer,
        "logits_prefill": total_relative_error(logits, ref.logits),
        "logits_decode": total_relative_error(decode, ref.logits),
        "perplexity_prefill": ppl_prefill / perplexity(ref.prefill_losses) - 1,
        "perplexity_decode": ppl_decode / perplexity(ref.decode_losses) - 1,
        "finite": 1.0 if finite else 0.0,
    }


def failed_checks(metrics: dict[str, float], dtype: torch.dtype) -> list[str]:
    """Return the names of the H4 checks that are not strictly below their tolerance.

    A NaN metric counts as failed.
    """
    tensor_tol, ppl_tol = TOLERANCES[dtype]
    limits = {
        "worst_layer": tensor_tol,
        "logits_prefill": tensor_tol,
        "logits_decode": tensor_tol,
        "perplexity_prefill": ppl_tol,
        "perplexity_decode": ppl_tol,
    }
    failed = [name for name, tol in limits.items() if not abs(metrics[name]) < tol]
    return failed + ([] if metrics["finite"] == 1.0 else ["finite"])


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_reference(ref: Reference, directory: Path) -> dict[str, str]:
    """Write the reference files to ``directory``; return their SHA-256 by file name."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": ref.prompt, "windows": ref.windows}, directory / "inputs.pt")
    torch.save({"layers": ref.layers, "logits": ref.logits}, directory / "layers.pt")
    losses = {"prefill": ref.prefill_losses, "decode": ref.decode_losses}
    torch.save(losses, directory / "losses.pt")
    return {name: sha256(directory / name) for name in REFERENCE_FILES}


def load_reference(directory: Path, expected_sha256: dict[str, str]) -> Reference:
    """Verify every reference file against ``expected_sha256``, then load it.

    Raises
    ------
    ValueError
        If a file is missing or its SHA-256 differs; nothing is loaded in that case.
    """
    for name in REFERENCE_FILES:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"missing reference file: {path}")
        if sha256(path) != expected_sha256[name]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    inputs = torch.load(directory / "inputs.pt", weights_only=True)
    layers = torch.load(directory / "layers.pt", weights_only=True)
    losses = torch.load(directory / "losses.pt", weights_only=True)
    return Reference(
        prompt=inputs["prompt"],
        windows=inputs["windows"],
        layers=layers["layers"],
        logits=layers["logits"],
        prefill_losses=losses["prefill"],
        decode_losses=losses["decode"],
    )


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device
