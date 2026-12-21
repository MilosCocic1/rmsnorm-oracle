"""Error budget for RMSNorm outputs, derived from the unit roundoff of each step."""

import math

import torch


def error_bound(dtype: torch.dtype, hidden: int, weight_max: float) -> float:
    """Return the largest allowed relative error per output element.

    The bound applies to both PyTorch implementations (original and fused), compared with the
    FP64 reference evaluated on the same rounded inputs and weight. For an output element
    ``y`` and reference ``r`` the checked quantity is ``|y - r| / max(|r|, tiny)``, where
    ``tiny`` is the smallest normal number of ``dtype``.

    The steps follow ``rms_norm_original``, which rounds most often. The sum of squares is
    bounded for any summation order, so the bound does not depend on how a kernel orders it.
    The fused implementation has two FP32 roundings after the scale (``x * r`` and ``* w``)
    where the FP16/BF16 formula counts one, but it rounds to ``dtype`` only once; the second
    ``u_d`` in ``a >= 2`` covers the extra FP32 rounding with a wide margin.

    Parameters
    ----------
    dtype : torch.dtype
        Dtype of the input, weight and output: ``torch.float32``, ``torch.float16`` or
        ``torch.bfloat16``.
    hidden : int
        Length of the normalised axis, the number of squares in the sum.
    weight_max : float
        Largest absolute weight value after rounding to ``dtype``. Subnormal outputs carry an
        absolute error that the weight multiplies, so the bound grows with it.

    Returns
    -------
    float
        Relative error bound.
    """
    u32 = torch.finfo(torch.float32).eps / 2
    u_d = torch.finfo(dtype).eps / 2
    # sum of hidden squares, / hidden and + eps, halved by the square root; +2 for sqrt and 1/x
    k = math.ceil((hidden + 3) / 2) + 2
    g = k * u32 / (1 - k * u32)
    # two roundings after the scale; in the subnormal range the first grows with |w|
    a = max(1.0, weight_max) + 1
    if dtype == torch.float32:
        return (1 + g) * (1 + a * u32) - 1
    return (1 + g) * (1 + u32) * (1 + a * u_d) - 1
