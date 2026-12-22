"""Norm-wise error metrics and the least-squares gain, as defined in the ttsim phase 0 notebook.

``error_metrics`` returns the same three numbers as ``error_metrics`` in
``notebooks/phase0_ttsim.ipynb``: total relative error, gain, and relative error after removing
the gain. ``per_token_gain`` adds one gain per row. Everything is computed in FP64.
"""

import torch


def _fp64_pair(actual: torch.Tensor, expected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if actual.shape != expected.shape:
        raise ValueError(f"shapes differ: {tuple(actual.shape)} and {tuple(expected.shape)}")
    a, e = actual.double(), expected.double()
    if not (e * e).sum() > 0:
        raise ValueError("expected is all zeros; relative errors and the gain are undefined")
    return a, e


def gain(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the least-squares scalar ``g`` in ``actual = g * expected``.

    Parameters
    ----------
    actual : torch.Tensor
        Measured output, any shape and floating dtype.
    expected : torch.Tensor
        Reference with the shape of ``actual``; not all zeros.

    Returns
    -------
    float
        ``sum(actual * expected) / sum(expected**2)``.

    Raises
    ------
    ValueError
        If the shapes differ or ``expected`` is all zeros.
    """
    a, e = _fp64_pair(actual, expected)
    return float(((a * e).sum() / (e * e).sum()).item())


def total_relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the norm-wise relative error ``||actual - expected|| / ||expected||``.

    Parameters
    ----------
    actual : torch.Tensor
        Measured output, any shape and floating dtype.
    expected : torch.Tensor
        Reference with the shape of ``actual``; not all zeros.

    Returns
    -------
    float
        Relative error over all elements.

    Raises
    ------
    ValueError
        If the shapes differ or ``expected`` is all zeros.
    """
    a, e = _fp64_pair(actual, expected)
    return float(((a - e).norm() / e.norm()).item())


def error_without_gain(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return ``||actual / g - expected|| / ||expected||``, with ``g`` from :func:`gain`.

    Parameters
    ----------
    actual : torch.Tensor
        Measured output, any shape and floating dtype.
    expected : torch.Tensor
        Reference with the shape of ``actual``; not all zeros.

    Returns
    -------
    float
        Relative error left after a single scale factor is removed.

    Raises
    ------
    ValueError
        If the shapes differ or ``expected`` is all zeros.
    """
    a, e = _fp64_pair(actual, expected)
    g = (a * e).sum() / (e * e).sum()
    return float(((a / g - e).norm() / e.norm()).item())


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float]:
    """Return total relative error, gain, and relative error after removing the gain.

    Parameters
    ----------
    actual : torch.Tensor
        Measured output, any shape and floating dtype.
    expected : torch.Tensor
        Reference with the shape of ``actual``; not all zeros.

    Returns
    -------
    tuple of float
        ``(total_relative_error, gain, error_without_gain)``.

    Raises
    ------
    ValueError
        If the shapes differ or ``expected`` is all zeros.
    """
    return (
        total_relative_error(actual, expected),
        gain(actual, expected),
        error_without_gain(actual, expected),
    )


def per_token_gain(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Return one least-squares gain per row (over the last axis).

    Parameters
    ----------
    actual : torch.Tensor
        Measured output of shape ``(..., hidden)``.
    expected : torch.Tensor
        Reference with the shape of ``actual``.

    Returns
    -------
    torch.Tensor
        FP64 tensor of shape ``(...)``; NaN for a row whose reference is all zeros.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if actual.shape != expected.shape:
        raise ValueError(f"shapes differ: {tuple(actual.shape)} and {tuple(expected.shape)}")
    a, e = actual.double(), expected.double()
    return (a * e).sum(-1) / (e * e).sum(-1)


def max_relative_error(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> float:
    """Return ``max |actual - expected| / max(|expected|, tiny)``, the per-element metric.

    This is the quantity bounded by ``error_bound``; ``tiny`` is the smallest normal number of
    ``dtype``. Returns inf if any element of ``actual`` is not finite.

    Parameters
    ----------
    actual : torch.Tensor
        Measured output, any shape and floating dtype.
    expected : torch.Tensor
        Reference with the shape of ``actual``.
    dtype : torch.dtype
        Dtype whose smallest normal number sets the floor of the denominator.

    Returns
    -------
    float
        Largest relative error over all elements.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if actual.shape != expected.shape:
        raise ValueError(f"shapes differ: {tuple(actual.shape)} and {tuple(expected.shape)}")
    a, e = actual.double(), expected.double()
    if not torch.isfinite(a).all():
        return float("inf")
    return float(((a - e).abs() / e.abs().clamp_min(torch.finfo(dtype).tiny)).max().item())
