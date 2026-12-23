# ttsim phase 2 plan: gain error of ttnn.rms_norm with an FP32 dest

Written and committed before any phase 2 run. Accuracy only; ttsim is not cycle-accurate, so no
timing is measured. Nothing here changes after the run; a deviation is reported as a deviation.

## Observation to explain

`results/ttsim/phase0.txt` (one seed, one gain over all 32 tokens): with HiFi4,
`ttnn.rms_norm` has a gain of 1.01374 with an FP32 dest and 1.00541 with a 16-bit dest. The FP32
dest lowers the error after removing the gain (3.63e-03 against 5.10e-03) but raises the total
error (1.42e-02 against 7.45e-03).

## Hypothesis

**H5.** With an FP32 dest, HiFi4 has a larger gain error `|gain - 1|` than HiFi3.

Source of the hypothesis, the `compute_kernel_config` entry of the `ttnn.rms_norm` page in the
latest tt-metal documentation
(<https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.rms_norm.html>, read on
2026-12-23):

> math_fidelity: HiFi4 is the most accurate, LoFi the least, except on Wormhole with
> fp32_dest_acc_en=True, where a hardware bug can make HiFi4 less accurate than HiFi3.

This is a hypothesis, not a fact. The statement is in the latest documentation, not in the
documentation of ttnn 0.72.0, which is the version used here; it names no mechanism, and it does
not say whether ttsim models the behaviour. In ttnn 0.72.0 the default configuration of
`ttnn.rms_norm` is HiFi4, `math_approx_mode=true`, `fp32_dest_acc_en=false`
(`rmsnorm_default_compute_config` in
<https://github.com/tenstorrent/tt-metal/blob/v0.72.0/ttnn/cpp/ttnn/operations/normalization/rmsnorm/rmsnorm.cpp#L16-L20>),
so the phase 0 default run used a 16-bit dest.

## Setup

- The phase 0 environment, unchanged: ttnn 0.72.0, torch 2.16.0+cpu, Python 3.12, ttsim v1.9.1
  (Wormhole), sfpi 7.52.0, the same download URLs and SHA-256 checksums as
  `notebooks/ttsim_phase0.ipynb`. Colab CPU runtime.
- This repository is installed in that environment without dependencies, and the commit is
  recorded with the results.
- BF16 input, weight and output, TILE layout, interleaved in DRAM, `epsilon = 1e-5`, hidden
  size 576, 32 tokens (one row of 32 x 32 tiles).

## Configurations

`ttnn.init_device_compute_kernel_config(arch, math_fidelity=..., math_approx_mode=False,
fp32_dest_acc_en=..., packer_l1_acc=False)`, as in phase 0:

| name | math fidelity | dest |
|---|---|---|
| HiFi3 16-bit | HiFi3 | `fp32_dest_acc_en=False` |
| HiFi3 FP32 | HiFi3 | `fp32_dest_acc_en=True` |
| HiFi4 16-bit | HiFi4 | `fp32_dest_acc_en=False` |
| HiFi4 FP32 | HiFi4 | `fp32_dest_acc_en=True` |

## Inputs

- **seed 0 to seed 4:** `torch.manual_seed(seed)`, then `x = torch.randn(1, 1, 32, 576)` and
  `weight = 0.5 + torch.rand(576)`, the phase 0 recipe. Seed 0 is exactly the phase 0 input.
- **large:** 32 tokens from `rmsnorm_oracle.inputs.large(torch.float32, s)` for `s = 0, 1, 2, 3`
  (8 tokens each, value 19453 in channel 507 of every token), with
  `rmsnorm_oracle.inputs.weight(torch.float32, 0)`.

## Metrics

The reference is `rmsnorm_oracle.reference.rms_norm_reference` in FP64 on the FP32 inputs before
BF16 rounding, as in phase 0. With `src/rmsnorm_oracle/metrics.py`:

- total error, gain and error without gain: `error_metrics(actual, expected)` against the
  reference above, as in phase 0;
- kernel gain: the gain against a second FP64 reference computed from the BF16-rounded input and
  weight, which is what the kernel receives. It leaves out the input rounding, which otherwise
  enters the gain: on the large input, rounding 19453 to 19456 alone gives a gain of about 0.997;
- kernel gain per token: `per_token_gain` against the second reference, 32 values, reported in
  full and as min / median / max;
- for each input, the CPU line "BF16 format only" (inputs and output rounded to BF16, computed
  in FP64) as the floor set by the format.

## Decision rule

For every input `i`, let `e4(i) = |kernel gain(HiFi4 FP32) - 1|` and
`e3(i) = |kernel gain(HiFi3 FP32) - 1|`.

The decision uses the five random seeds only:

- **Confirmed** if `e4(i) > e3(i)` for all 5 seeds.
- **Refuted** if `e4(i) <= e3(i)` for at least 3 of the 5 seeds.
- **Unresolved** otherwise.

The large input is reported but not decided: its output is dominated by one channel per token,
so the gain mostly measures the BF16 rounding of that one output value (about 0.2% on the CPU,
with no kernel involved), which is of the same order as the effect under test.

Reported without a decision: whether HiFi3 FP32 has `|kernel gain - 1|` no larger than both 16-bit
configurations for the same input, and how much the gain varies between tokens.

## Invalid run

The run is invalid if seed 0 with HiFi4 16-bit or HiFi4 FP32 does not reproduce the phase 0
values as printed (total, gain, error without gain), or if any output is not finite. An invalid
run is still reported in full, marked invalid with the reason, and H5 is not decided.

## Limitations of this experiment

- It changes the configuration of the fused kernel and observes only its output. It can show
  that the gain error goes with a configuration, not where inside the kernel it arises.
- A refuted H5 on ttsim does not refute the documented hardware behaviour: the simulator may not
  model it. A confirmed H5 shows the effect in ttsim only.
- Five random seeds and one structured input, one tensor shape, BF16 only.

## Outputs

`notebooks/ttsim_phase2.ipynb`, committed without outputs, prints `RESULT` lines only and writes
`results/ttsim/phase2.txt`, which is committed whatever the result.
