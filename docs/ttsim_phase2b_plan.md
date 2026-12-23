# ttsim phase 2b plan: locating the gain bias with a composed RMSNorm

Written and committed before any phase 2b run. Accuracy only; ttsim is not cycle-accurate, so no
timing is measured. Nothing here changes after the run; a deviation is reported as a deviation.

## Starting point

From `results/ttsim/phase2.txt`: the fused `ttnn.rms_norm` has a per-token kernel gain above 1
in every token, about +0.4% to +0.7% with a 16-bit dest and +1.3% to +1.4% with an FP32 dest
(seeds 0-4); on the large input there is no bias beyond the BF16 format. Math fidelity is not the
cause. A per-token gain above 1 means the per-token factor `1/rms` is too large: either the mean
of squares came out too small, or `rsqrt` came out too large, or a multiply after it is biased.

## Composed chain

Every step is a separate TT-NN op on the device, BF16 in and out, TILE layout, interleaved in
DRAM. `x` has shape `(1, 1, 32, 576)` and `weight` shape `(1, 1, 1, 576)`.

| step | op | output shape |
|---|---|---|
| sq | `sq = ttnn.multiply(x, x)` | `(1, 1, 32, 576)` |
| sum | `s = ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=cfg)` | `(1, 1, 32, 1)` |
| scale | `ms = ttnn.multiply(s, 1 / 576)` | `(1, 1, 32, 1)` |
| eps | `v = ttnn.add(ms, 1e-5)` | `(1, 1, 32, 1)` |
| rsqrt | `r = ttnn.rsqrt(v)` | `(1, 1, 32, 1)` |
| norm | `y = ttnn.multiply(x, r)` (broadcast over the hidden axis) | `(1, 1, 32, 576)` |
| weight | `out = ttnn.multiply(y, weight)` (broadcast over tokens) | `(1, 1, 32, 576)` |

Alternative chain: `ms = ttnn.mean(sq, dim=-1, keepdim=True, compute_kernel_config=cfg)` in place
of sum and scale; the other steps are the same.

API in ttnn 0.72.0, checked in the source at tag `v0.72.0`
(`https://github.com/tenstorrent/tt-metal/blob/v0.72.0/`):

- `ttnn.sum`, `ttnn.mean`: `(input_tensor, dim=None, keepdim=False, *, memory_config,
  compute_kernel_config, scalar=1.0, correction, sub_core_grids)`;
  `ttnn/cpp/ttnn/operations/reduction/generic/generic_reductions_nanobind.hpp` L106-L134. They
  accept `compute_kernel_config`. Without one, the reduction uses HiFi3 with
  `fp32_dest_acc_en=True` on Wormhole, with the source comment "Due to hardware bug (#38306),
  HiFi4 + fp32_dest_acc_en can sometime produce incorrect results on Wormhole";
  `ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp` L100-L109.
- `ttnn.multiply`: `(input_tensor_a, input_tensor_b, *, fast_and_approximate_mode=False, dtype,
  memory_config, output_tensor, ...)`, `input_tensor_b` a tensor or a number; no
  `compute_kernel_config`; `ttnn/cpp/ttnn/operations/eltwise/binary/binary_nanobind.cpp`
  L1191-L1274 (binder) and L1836 (`multiply`).
- `ttnn.add`: `(input_tensor_a, input_tensor_b, *, dtype, memory_config, output_tensor, ...)`,
  tensor or number; no `compute_kernel_config`; same file, L264-L349 (binder) and L1680 (`add`).
  Broadcasting of size-1 dimensions is documented in `BINARY_BROADCAST_DOC`, same file, L42.
- `ttnn.rsqrt`: `(input_tensor, *, fast_and_approximate_mode=False, memory_config,
  output_tensor, sub_core_grids)`; no `compute_kernel_config`;
  `ttnn/cpp/ttnn/operations/eltwise/unary/unary_nanobind.cpp` L362-L372 (binder) and L1812.

Only the reductions take a compute kernel configuration. Each chain therefore runs twice, with
`cfg = ttnn.init_device_compute_kernel_config(arch, math_fidelity=HiFi4, math_approx_mode=False,
fp32_dest_acc_en=..., packer_l1_acc=False)`: once with a 16-bit dest and once with an FP32 dest.
All other ops run with their defaults, `fast_and_approximate_mode=False`.

The fused `ttnn.rms_norm` with the same two configurations runs in the same session on the same
inputs, so the composed chain is compared with the fused kernel measured alongside it.

## Inputs, reference and setup

Same as phase 2 (`docs/ttsim_phase2_plan.md`): the phase 0 environment and checksums, seeds 0-4
by the phase 0 recipe, and the large input; `epsilon = 1e-5`. The kernel reference is
`rmsnorm_oracle.reference.rms_norm_reference` in FP64 on the BF16-rounded inputs; metrics come
from `src/rmsnorm_oracle/metrics.py`. Every intermediate device tensor is read back to the host
(`ttnn.to_torch`) and converted to FP64.

## Errors per step

Per token `t`. Values that are one number per token (`s`, `ms`, `v`, `r`) use the relative error
`value / reference - 1`. For `sq` the token error is `sum_i sq_i / sum_i reference_i - 1`, because
that is what reaches the sum. For `y` and `out` it is the per-token least-squares gain minus 1
(`per_token_gain(actual, reference) - 1`), because that is what reaches the output gain.

- **Local error** `b_k(t)`: the op output against FP64 of the same op applied to that op's actual
  device input, read back from the device. It isolates the op.
- **Cumulative error**: the op output against the FP64 chain computed from the BF16-rounded
  inputs.

Reported for each step: the signed median over the 32 tokens (the bias), the minimum and the
maximum, for both errors.

## Contribution of each step to the gain

Let `g - 1` be the composed kernel gain minus 1 (`error_metrics(out, reference)[1] - 1`). To first
order the per-token output gain is `1 + sum_k k_k b_k(t)`, with:

- `out = x * r * w` and `r = v^(-1/2)`. A relative error `d` in `v` gives a relative error
  `(1 + d)^(-1/2) - 1 = -d/2 + O(d^2)` in `r`, and the same relative error in `out`.
- `v = ms + eps`. A relative error `d` in `ms` gives `d * ms / v` in `v`; the add's own rounding is
  a relative error of `v` directly.
- `ms = s / 576` and `s = sum_i sq_i`: a relative error in `sq` (as defined above), in `s` or in the
  scale is the same relative error in `ms`.

Hence the coefficients:

| step | `k_k` |
|---|---|
| sq, sum, scale (or mean) | `-(1/2) * ms / v` |
| eps (add) | `-1/2` |
| rsqrt | `+1` |
| norm (`x * r`), weight (`y * w`) | `+1` |

`ms / v` is evaluated per token from the FP64 chain; for the random seeds it is within about
`1e-5` of 1.

The least-squares gain over all tokens is a weighted mean of the per-token gains, with weights
`c_t = ||reference_t||^2 / sum_t ||reference_t||^2`. The contribution of step `k` is therefore
`C_k = sum_t c_t k_k(t) b_k(t)`, so that the contributions add up to `g - 1` to first order. The
median of `b_k(t)` is reported as the bias of the step but is not used in the sum, because medians
do not add.

## Questions and decision rules

Fused reference values: the kernel gain of the fused `ttnn.rms_norm` measured in the same run,
with the same dest.

- **Q1 (does the composed chain reproduce the fused bias?)** For each dest and each chain (sum and
  scale; mean): reproduced if the composed `g - 1` has the same sign as the fused `g - 1` and at
  least half its size, on all 5 seeds. Otherwise not reproduced; Q2 is still reported for that
  chain and dest but says nothing about the fused kernel.
- **Q2 (where does the bias arise?)** For each dest and chain: the bias is located in step `k` if
  `C_k` explains at least 2/3 of `g - 1` (same sign, `C_k / (g - 1) >= 2/3`) on all 5 seeds, and
  no other step has `|C_j| > |g - 1| / 3` on any seed. Otherwise unresolved. Q2 is not decidable
  for a chain and dest (reported as such, with the reason) if `|g - 1| < 2e-3` on any seed, which
  is about ten times the BF16 per-token gain spread (there is no bias to locate), or if the
  first-order check below fails on any seed.
- **Q3 (input dependence)** On the large input, does the composed chain also show a kernel gain
  equal to the BF16 format alone? Reported, not decided.

## Invalid run

The run is invalid if:

- the seed 0 "BF16 format only" line differs from `results/ttsim/phase2.txt` as printed;
- any device output is not finite;
An invalid run is reported in full, marked invalid with the reasons, and no question is decided.

## First-order check

For each chain and dest, on every seed, the contributions must add up to the measured gain:
`|sum_k C_k - (g - 1)| <= max(|g - 1| / 4, 5e-4)`. The absolute floor `5e-4` (about twice the BF16
per-token gain spread) keeps the check meaningful when `g - 1` is close to zero. A failure does
not invalidate the run; it makes Q2 not decidable for that chain and dest, with the seeds and
values reported.

## Limitations

- The composed chain is not the fused kernel. A step located in the composed chain is a
  candidate for the fused kernel, not a proof.
- The composed chain rounds every intermediate to BF16 in DRAM; the fused kernel keeps
  intermediates on chip. A bias that comes from that rounding cannot be present in the fused
  kernel in the same form.
- ttsim may not model hardware behaviour; the experiment is accuracy only.
- Five random seeds and one structured input, one tensor shape, BF16 only.

## Outputs

`notebooks/ttsim_phase2b.ipynb`, committed without outputs, prints `RESULT` lines only and writes
`results/ttsim/phase2b.txt`, which is committed whatever the result.
