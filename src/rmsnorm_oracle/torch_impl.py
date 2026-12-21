"""Two PyTorch implementations of RMSNorm: the decomposed original and the fused kernel."""

# rms_norm_original is adapted from LlamaRMSNorm.forward in Hugging Face transformers
# v5.27.1 (Apache-2.0). See THIRD_PARTY_NOTICES.md.

import torch


def _check_weight(x: torch.Tensor, weight: torch.Tensor) -> None:
    if weight.shape != (x.shape[-1],):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} does not match hidden size {x.shape[-1]}"
        )
    if weight.dtype != x.dtype:
        # A different weight dtype promotes the original's output and makes F.rms_norm
        # leave its fused kernel, so the two implementations would no longer be comparable.
        raise ValueError(f"weight dtype {weight.dtype} differs from input dtype {x.dtype}")


def rms_norm_original(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm with the operation order of ``LlamaRMSNorm.forward``.

    Upcast to FP32, mean of squares over the last axis, add ``eps`` inside ``rsqrt``, cast back
    to the input dtype, then multiply by the weight. Adapted from transformers v5.27.1,
    ``modeling_llama.py`` lines 53-67:
    https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/llama/modeling_llama.py#L53-L67

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``; FP32, FP16 or BF16.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.

    Raises
    ------
    ValueError
        If ``weight`` does not have shape ``(hidden,)`` or the dtype of ``x``.
    """
    _check_weight(x, weight)
    input_dtype = x.dtype
    hidden = x.to(torch.float32)
    variance = hidden.pow(2).mean(-1, keepdim=True)
    hidden = hidden * torch.rsqrt(variance + eps)
    return weight * hidden.to(input_dtype)


def rms_norm_fused(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm with ``torch.nn.functional.rms_norm``.

    ``eps`` is always passed: with ``eps=None`` PyTorch uses the FP32 machine epsilon for FP32,
    FP16 and BF16 inputs, not the model's eps:
    https://docs.pytorch.org/docs/2.14/generated/torch.nn.RMSNorm.html

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``; FP32, FP16 or BF16.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.

    Raises
    ------
    ValueError
        If ``weight`` does not have shape ``(hidden,)`` or the dtype of ``x``.
    """
    _check_weight(x, weight)
    return torch.nn.functional.rms_norm(x, [x.shape[-1]], weight, eps)
