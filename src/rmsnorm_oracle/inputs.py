"""Deterministic named inputs for checking RMSNorm implementations against the reference."""

import math
from collections.abc import Callable

import torch

HIDDEN = 576
TOKENS = 8
FP16_MAX = 65504.0
# Week 5: the largest activation of SmolLM2-135M (layer 12, token 0, channel 507).
LARGE_VALUE = 19453.0
LARGE_CHANNEL = 507


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def normal(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return standard normal values.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``.
    """
    return torch.randn(TOKENS, hidden, generator=_generator(seed)).to(dtype)


def small_signal(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return normal values scaled by 1e-3, so the mean square (about 1e-6) is below eps = 1e-5.

    With this input eps sets the output scale, so a missing or misplaced eps becomes visible.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``.
    """
    return (1e-3 * torch.randn(TOKENS, hidden, generator=_generator(seed))).to(dtype)


def large(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return normal values with 19453 in one channel of every token.

    The square of 19453 exceeds the FP16 maximum, so accumulating squares in FP16 overflows.
    FP16 and BF16 store the value as 19456.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``.
    """
    x = torch.randn(TOKENS, hidden, generator=_generator(seed))
    x[:, LARGE_CHANNEL % hidden] = LARGE_VALUE
    return x.to(dtype)


def max_fp16(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return values just below ``65504 / sqrt(hidden)`` in magnitude, with random signs.

    The L2 norm of each row is then just below the FP16 maximum: a row norm kept in FP16 is at
    the edge of overflow, and every square is far above it.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``.
    """
    g = _generator(seed)
    edge = FP16_MAX / math.sqrt(hidden)
    magnitude = edge * (1.0 - 0.01 * torch.rand(TOKENS, hidden, generator=g))
    sign = torch.randint(0, 2, (TOKENS, hidden), generator=g) * 2 - 1
    return (magnitude * sign).to(dtype)


def zeros(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return zeros; with eps > 0 the exact output is zero.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype.
    seed : int
        Unused; kept so every input has the same signature.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``.
    """
    return torch.zeros(TOKENS, hidden, dtype=dtype)


def non_contiguous(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return standard normal values as a transposed, non-contiguous view.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator.
    hidden : int, optional
        Length of the normalised axis.

    Returns
    -------
    torch.Tensor
        Shape ``(TOKENS, hidden)``, strides ``(1, TOKENS)``.
    """
    return torch.randn(hidden, TOKENS, generator=_generator(seed)).to(dtype).T


def weight(dtype: torch.dtype, seed: int, hidden: int = HIDDEN) -> torch.Tensor:
    """Return a weight uniform in [0.5, 1.5).

    All-ones weights would hide a missing or misplaced multiplication.

    Parameters
    ----------
    dtype : torch.dtype
        Output dtype; values are drawn in FP32 and rounded once.
    seed : int
        Seed of the generator; offset so it differs from the input seed.
    hidden : int, optional
        Length of the weight.

    Returns
    -------
    torch.Tensor
        Shape ``(hidden,)``.
    """
    return (0.5 + torch.rand(hidden, generator=_generator(1000 + seed))).to(dtype)


INPUTS: dict[str, Callable[[torch.dtype, int, int], torch.Tensor]] = {
    "normal": normal,
    "small_signal": small_signal,
    "large": large,
    "max_fp16": max_fp16,
    "zeros": zeros,
    "non_contiguous": non_contiguous,
}
