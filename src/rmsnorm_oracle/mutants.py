"""Deliberately wrong RMSNorm implementations; a check that passes one of them is not a check.

Each mutant has the signature of the real implementations, ``(x, weight, eps) -> Tensor``,
and models one bug. The first five come from week 7 of the study repo (``mutanti.py``).
"""

from collections.abc import Callable

import torch


def missing_eps(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Ignore ``eps``; ``F.rms_norm`` then falls back to the FP32 machine epsilon (~1.2e-7).

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Ignored on purpose.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    return torch.nn.functional.rms_norm(x, [x.shape[-1]], weight)


def eps_outside_sqrt(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Add ``eps`` after the square root instead of under it, computing in FP32.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the root mean square.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    f = x.to(torch.float32)
    rms = f.pow(2).mean(-1, keepdim=True).sqrt()
    return (weight * f / (rms + eps)).to(x.dtype)


def missing_weight(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalise correctly but never multiply by the weight.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Ignored on purpose.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    return torch.nn.functional.rms_norm(x, [x.shape[-1]], None, eps)


def mean_subtracted(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute LayerNorm (subtract the mean) instead of RMSNorm.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the variance, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    return torch.nn.functional.layer_norm(x, [x.shape[-1]], weight, None, eps)


def fp16_accumulation(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute every step in the input dtype instead of upcasting to FP32.

    In FP16 a square above 65504 becomes inf, the scale becomes 0 and the whole token is
    zero but finite. In FP32 this is a correct implementation.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def divide_by_n_minus_1(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide the sum of squares by ``hidden - 1``; otherwise the original operation order.

    The scale is off by a factor of about ``1 - 1 / (2 * hidden)``, 8.7e-4 for 576 channels.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``.
    weight : torch.Tensor
        Scale of shape ``(hidden,)`` with the dtype of ``x``.
    eps : float
        Added to the mean square, inside the square root.

    Returns
    -------
    torch.Tensor
        Tensor with the shape and dtype of ``x``.
    """
    hidden = x.to(torch.float32)
    variance = hidden.pow(2).sum(-1, keepdim=True) / (x.shape[-1] - 1)
    hidden = hidden * torch.rsqrt(variance + eps)
    return weight * hidden.to(x.dtype)


MUTANTS: dict[str, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = {
    "missing_eps": missing_eps,
    "eps_outside_sqrt": eps_outside_sqrt,
    "missing_weight": missing_weight,
    "mean_subtracted": mean_subtracted,
    "fp16_accumulation": fp16_accumulation,
    "divide_by_n_minus_1": divide_by_n_minus_1,
}
