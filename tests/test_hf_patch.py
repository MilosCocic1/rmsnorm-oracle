import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from rmsnorm_oracle import hf_patch

pytestmark = pytest.mark.cpu

# Differs from the Llama default (1e-6) and from F.rms_norm's default (FP32 machine epsilon).
EPS = 3e-5
VARIANTS = ["original", "fused"]


@pytest.fixture(scope="module")
def model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=EPS,
    )
    m = LlamaForCausalLM(config).eval()
    g = torch.Generator().manual_seed(1)
    for module in m.modules():
        if isinstance(module, LlamaRMSNorm):
            # All-ones weights would hide a missing or misplaced multiplication.
            module.weight.data = 0.5 + torch.rand(module.weight.shape, generator=g)
    return m


@pytest.fixture(scope="module")
def ids() -> torch.Tensor:
    return torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(2))


def norms(model: LlamaForCausalLM) -> list[LlamaRMSNorm]:
    return [m for m in model.modules() if isinstance(m, LlamaRMSNorm)]


@torch.no_grad()
def logits(model: LlamaForCausalLM, ids: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = model(input_ids=ids, use_cache=False).logits
    return out


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_norm_uses_the_chosen_function_with_its_own_eps_and_weight(
    model: LlamaForCausalLM,
    ids: torch.Tensor,
    variant: hf_patch.Variant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, float]] = []
    impl = hf_patch._IMPLS[variant]

    def recording(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        calls.append((id(w), eps))
        return impl(x, w, eps)

    monkeypatch.setitem(hf_patch._IMPLS, variant, recording)
    with hf_patch.rms_norm_variant(variant):
        logits(model, ids)
    modules = norms(model)
    assert len(modules) == 2 * model.config.num_hidden_layers + 1
    assert len(calls) == len(modules)
    assert {w for w, _ in calls} == {id(m.weight) for m in modules}
    assert all(eps == EPS for _, eps in calls)


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_is_restored_after_the_block(variant: hf_patch.Variant) -> None:
    before = LlamaRMSNorm.__dict__["forward"]
    with hf_patch.rms_norm_variant(variant):
        assert LlamaRMSNorm.__dict__["forward"] is not before
    assert LlamaRMSNorm.__dict__["forward"] is before


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_is_restored_after_an_exception(variant: hf_patch.Variant) -> None:
    before = LlamaRMSNorm.__dict__["forward"]
    with pytest.raises(RuntimeError, match="inside the block"), hf_patch.rms_norm_variant(variant):
        raise RuntimeError("inside the block")
    assert LlamaRMSNorm.__dict__["forward"] is before


def test_original_gives_bit_identical_logits_in_fp32(
    model: LlamaForCausalLM, ids: torch.Tensor
) -> None:
    unpatched = logits(model, ids)
    with hf_patch.rms_norm_variant("original"):
        patched = logits(model, ids)
    assert patched.dtype == torch.float32
    assert torch.equal(patched, unpatched)


def test_unknown_variant_raises_and_leaves_forward_unchanged() -> None:
    before = LlamaRMSNorm.__dict__["forward"]
    with pytest.raises(KeyError), hf_patch.rms_norm_variant("faster"):  # type: ignore[arg-type]
        pass
    assert LlamaRMSNorm.__dict__["forward"] is before
