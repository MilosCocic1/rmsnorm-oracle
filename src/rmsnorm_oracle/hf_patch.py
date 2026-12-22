"""Switch every ``LlamaRMSNorm`` in transformers between the original and the fused computation.

Requires the optional ``hf`` dependency group (transformers). The patch replaces
``LlamaRMSNorm.forward`` on the class, so it applies to every norm of every model, including
models created before the block. The ``use_kernel_forward_from_hub`` decorator on the class
only records a layer name; the forward is replaced by a hub kernel only if ``kernelize`` is
called, which this project never does.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from rmsnorm_oracle.torch_impl import rms_norm_fused, rms_norm_original

Variant = Literal["original", "fused"]
_IMPLS: dict[str, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = {
    "original": rms_norm_original,
    "fused": rms_norm_fused,
}


@contextmanager
def rms_norm_variant(variant: Variant) -> Iterator[None]:
    """Route every ``LlamaRMSNorm`` through one implementation inside the block.

    Each norm passes its own ``weight`` and ``variance_epsilon``, so no default eps is ever
    used. The original ``forward`` is restored on exit, also when the block raises.

    Parameters
    ----------
    variant : {"original", "fused"}
        ``"original"`` uses ``rms_norm_original``, ``"fused"`` uses ``rms_norm_fused``.

    Yields
    ------
    None

    Raises
    ------
    KeyError
        If ``variant`` is not ``"original"`` or ``"fused"``.
    """
    impl = _IMPLS[variant]

    def forward(self: LlamaRMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
        return impl(hidden_states, self.weight, self.variance_epsilon)

    saved = LlamaRMSNorm.__dict__["forward"]
    # setattr instead of assignment: mypy rejects assigning to a method.
    setattr(LlamaRMSNorm, "forward", forward)  # noqa: B010
    try:
        yield
    finally:
        setattr(LlamaRMSNorm, "forward", saved)  # noqa: B010
