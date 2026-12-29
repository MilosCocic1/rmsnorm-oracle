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


def gain_tolerance(
    dtype: torch.dtype, hidden: int, expected: torch.Tensor, false_alarm: float = 1e-9
) -> float:
    """Return the largest allowed ``|gain - 1|`` for a correct implementation.

    Unlike :func:`error_bound`, which is a deterministic worst-case bound that holds for any
    input and any summation order, this bound is probabilistic. It holds only under the model
    that the roundings after the scale are independent and have zero mean, and then a correct
    implementation exceeds it with probability at most ``false_alarm`` (Hoeffding).

    The assumption is not guaranteed: all elements of a row share the same scale ``r``, so
    their errors are not fully independent. That is why the part that does not average out,
    the FP32 mean square and ``rsqrt`` bounded by ``gamma_k``, is kept as a separate
    deterministic term. A failure therefore means that either the implementation is wrong or
    the model does not hold; repeat with another seed before concluding.

    Derivation. Model per element: ``actual_i = expected_i * (1 + s + d_i1 + d_i2)``.

    - ``s``: FP32 mean square and rsqrt, shared by a whole row, so it does not average out;
      bounded deterministically by ``gamma_k``, ``k = ceil((hidden + 3) / 2) + 2``, as in
      :func:`error_bound`. For FP16/BF16 the FP32 product ``x * r`` adds one more ``u32``.
    - ``d_i1, d_i2``: the roundings after the scale (original: cast, then ``* weight``; fused
      has one), each ``|d| <= u`` of the output dtype, independent with zero mean under round
      to nearest.
    - ``gain - 1 = sum_i c_i (s + d_i1 + d_i2)``, with ``c_i = e_i**2 / sum(e**2)``, so
      ``sum(c_i) = 1``.
    - Hoeffding over the ``2N`` terms ``c_i * d_ij``, each in ``[-c_i u, c_i u]``:
      ``P(|sum| >= t) <= 2 exp(-t**2 / (4 u**2 sum(c_i**2)))``, so for probability ``p``,
      ``t = 2 u sqrt(ln(2 / p) / N_eff)`` with ``N_eff = sum(e**2)**2 / sum(e**4)``
      (``N_eff = N / 3`` for normal data). The random part shrinks as ``1 / sqrt(N_eff)``; the
      per-element bound does not, which is why the gain sees a small systematic scale error.
    - Subnormal FP16 outputs have larger relative rounding, but their weight ``c_i`` is below
      ``tiny**2 / sum(e**2)`` and does not matter.

    Parameters
    ----------
    dtype : torch.dtype
        Dtype of the input, weight and output: ``torch.float32``, ``torch.float16`` or
        ``torch.bfloat16``.
    hidden : int
        Length of the normalised axis, the number of squares in the sum.
    expected : torch.Tensor
        FP64 reference output over which the gain is fitted; sets ``N_eff``.
    false_alarm : float, optional
        Chosen probability that a correct implementation exceeds the tolerance; not a fit.

    Returns
    -------
    float
        Tolerance on ``|gain - 1|``.
    """
    u32 = torch.finfo(torch.float32).eps / 2
    u = torch.finfo(dtype).eps / 2
    k = math.ceil((hidden + 3) / 2) + 2
    systematic = k * u32 / (1 - k * u32) + (0.0 if dtype == torch.float32 else u32)
    e2 = expected.double().square()
    e4_sum = e2.square().sum().item()
    if e4_sum == 0:
        raise ValueError("expected is all zeros: the gain is undefined")
    n_eff = e2.sum().item() ** 2 / e4_sum
    return systematic + 2 * u * math.sqrt(math.log(2 / false_alarm) / n_eff)
