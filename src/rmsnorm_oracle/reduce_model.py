"""CPU model of a tile-by-tile row reduction, used to test hypothesis H1 of ttsim phase 3.

H1 (``docs/ttsim_phase3_source_notes.md``, section 5): in the FP32-dest reduce path of
``ttnn.rms_norm`` the running row sum loses its low 16 bits after every tile, i.e. it is truncated
to BF16. ``tile_sums_of_squares`` models the accumulation with or without that truncation;
``predicted_token_gain`` turns the modelled sum into the per-token gain it would cause.
"""

import torch

TILE_WIDTH = 32


def truncate_to_bf16(t: torch.Tensor) -> torch.Tensor:
    """Return an FP32 tensor with the low 16 bits of every value set to zero.

    Parameters
    ----------
    t : torch.Tensor
        FP32 tensor.

    Returns
    -------
    torch.Tensor
        FP32 tensor whose values are exactly representable in BF16, rounded toward zero.

    Raises
    ------
    ValueError
        If ``t`` is not FP32.
    """
    if t.dtype != torch.float32:
        raise ValueError(f"expected float32, got {t.dtype}")
    return (t.view(torch.int32) & -65536).view(torch.float32)


def tile_sums_of_squares(
    x: torch.Tensor, truncate: bool = False, tile_width: int = TILE_WIDTH
) -> torch.Tensor:
    """Return per-row sums of squares accumulated tile by tile in FP32.

    Each tile of ``tile_width`` columns is summed exactly (FP64) and rounded once to FP32; the
    running sum is then updated in FP32. With ``truncate`` the running sum is truncated to BF16
    after every tile, including the last.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)``; ``hidden`` must be a multiple of ``tile_width``.
    truncate : bool, optional
        Truncate the running sum to BF16 after each tile (the H1 mechanism).
    tile_width : int, optional
        Number of columns per tile.

    Returns
    -------
    torch.Tensor
        FP32 tensor of shape ``(...)``.

    Raises
    ------
    ValueError
        If ``hidden`` is not a positive multiple of ``tile_width``.
    """
    hidden = x.shape[-1]
    if tile_width <= 0 or hidden == 0 or hidden % tile_width:
        raise ValueError(f"hidden size {hidden} is not a positive multiple of {tile_width}")
    squares = x.to(torch.float64).square()
    shape = (*squares.shape[:-1], hidden // tile_width, tile_width)
    tiles = squares.reshape(shape).sum(-1).to(torch.float32)
    running = torch.zeros(x.shape[:-1], dtype=torch.float32)
    for k in range(tiles.shape[-1]):
        running = running + tiles[..., k]
        if truncate:
            running = truncate_to_bf16(running)
    return running


def predicted_token_gain(
    x: torch.Tensor, eps: float = 0.0, truncate: bool = True, tile_width: int = TILE_WIDTH
) -> torch.Tensor:
    """Return the per-token gain ``sqrt((exact/N + eps) / (modelled/N + eps))``.

    A sum of squares that is too small makes ``1/rms`` too large, so the output of RMSNorm is
    scaled by this factor. Output rounding is not included.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape ``(..., hidden)`` as the kernel receives it (already rounded to its dtype).
    eps : float, optional
        Added to the mean square, as in RMSNorm.
    truncate : bool, optional
        Passed to :func:`tile_sums_of_squares`.
    tile_width : int, optional
        Passed to :func:`tile_sums_of_squares`.

    Returns
    -------
    torch.Tensor
        FP64 tensor of shape ``(...)``.
    """
    hidden = x.shape[-1]
    exact = x.to(torch.float64).square().sum(-1)
    modelled = tile_sums_of_squares(x, truncate, tile_width).to(torch.float64)
    return torch.sqrt((exact / hidden + eps) / (modelled / hidden + eps))
