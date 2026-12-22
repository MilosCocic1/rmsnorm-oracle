import itertools
import math
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from rmsnorm_oracle import hf_patch, model_eval
from rmsnorm_oracle.mutants import missing_weight

pytestmark = pytest.mark.cpu

VOCAB = 97
U64 = 2.0**-53


@pytest.fixture(scope="module")
def model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=3e-5,
    )
    m = LlamaForCausalLM(config).eval()
    g = torch.Generator().manual_seed(1)
    for module in m.modules():
        if isinstance(module, LlamaRMSNorm):
            module.weight.data = 0.5 + torch.rand(module.weight.shape, generator=g)
    return m


@pytest.fixture(scope="module")
def reference(model: LlamaForCausalLM) -> model_eval.Reference:
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, VOCAB, (16,), generator=g)
    windows = torch.randint(0, VOCAB, (2, 16), generator=g)
    layers, logits = model_eval.layer_outputs_and_logits(model, prompt)
    decode = model_eval.decode_logits(model, prompt)
    return model_eval.Reference(
        prompt=prompt,
        windows=windows,
        layers=layers,
        logits=logits,
        prefill_losses=model_eval.window_losses(model, windows),
        decode_losses=model_eval.token_losses(decode, prompt),
    )


def test_window_starts_are_even_and_non_overlapping() -> None:
    n = 3 * 40 * 512 + 100
    starts = model_eval.window_starts(n)
    assert len(starts) == 40 and starts[0] == 0
    assert all(b - a >= 512 for a, b in itertools.pairwise(starts))
    assert starts[-1] + 512 <= n
    with pytest.raises(ValueError):
        model_eval.window_starts(39 * 512)


def test_token_losses_match_cross_entropy() -> None:
    g = torch.Generator().manual_seed(3)
    logits, ids = torch.randn(20, VOCAB, generator=g), torch.randint(0, VOCAB, (20,), generator=g)
    expected = torch.nn.functional.cross_entropy(logits[:-1].double(), ids[1:], reduction="none")
    # Both evaluate log-sum-exp over VOCAB terms in FP64: a few VOCAB * u64 at most.
    rtol = 4 * VOCAB * U64
    torch.testing.assert_close(model_eval.token_losses(logits, ids), expected, rtol=rtol, atol=0.0)


def test_uniform_logits_give_perplexity_vocab() -> None:
    losses = model_eval.token_losses(torch.zeros(20, VOCAB), torch.zeros(20, dtype=torch.long))
    assert model_eval.perplexity(losses) == pytest.approx(VOCAB, rel=1e-12)


def test_layer_outputs_have_one_tensor_per_decoder_layer(
    model: LlamaForCausalLM, reference: model_eval.Reference
) -> None:
    assert len(reference.layers) == model.config.num_hidden_layers
    assert all(t.shape == (16, 64) for t in reference.layers)
    assert reference.logits.shape == (16, VOCAB)


def test_correct_model_passes_and_missing_weight_fails(
    model: LlamaForCausalLM, reference: model_eval.Reference, monkeypatch: pytest.MonkeyPatch
) -> None:
    with hf_patch.rms_norm_variant("original"):
        metrics = model_eval.quality_metrics(model, reference)
    assert model_eval.failed_checks(metrics, torch.float32) == []
    assert metrics["worst_layer"] == 0.0 and metrics["perplexity_prefill"] == 0.0
    monkeypatch.setitem(hf_patch._IMPLS, "original", missing_weight)
    with hf_patch.rms_norm_variant("original"):
        metrics = model_eval.quality_metrics(model, reference)
    assert "worst_layer" in model_eval.failed_checks(metrics, torch.float32)


def test_nan_metric_fails() -> None:
    metrics = dict.fromkeys(
        ["worst_layer", "logits_prefill", "logits_decode", "perplexity_prefill"], 0.0
    )
    metrics |= {"perplexity_decode": math.nan, "finite": 0.0}
    assert model_eval.failed_checks(metrics, torch.float16) == ["perplexity_decode", "finite"]


def test_reference_round_trip_and_hash_check(
    reference: model_eval.Reference, tmp_path: Path
) -> None:
    digests = model_eval.save_reference(reference, tmp_path)
    loaded = model_eval.load_reference(tmp_path, digests)
    assert torch.equal(loaded.logits, reference.logits)
    assert all(torch.equal(a, b) for a, b in zip(loaded.layers, reference.layers, strict=True))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        model_eval.load_reference(tmp_path, digests | {"layers.pt": "0" * 64})
    (tmp_path / "losses.pt").unlink()
    with pytest.raises(ValueError, match="missing"):
        model_eval.load_reference(tmp_path, digests)
