"""FP64 reference implementation of RMSNorm."""

import torch


def rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm over the last axis in FP64.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``, any floating dtype.
    weight : torch.Tensor
        Scale of shape ``(hidden,)``.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        FP64 tensor with the shape of ``x``.
    """
    # Convert before squaring: 19453**2 overflows FP16 (max 65504).
    if weight.shape != x.shape[-1:]:
        raise ValueError(f"weight shape {tuple(weight.shape)} != ({x.shape[-1]},)")
    x64 = x.to(torch.float64)
    w64 = weight.to(torch.float64)
    # keepdim leaves (..., 1) so the division broadcasts per token.
    mean_square = x64.square().mean(dim=-1, keepdim=True)
    rms = torch.sqrt(mean_square + eps)
    return x64 / rms * w64
