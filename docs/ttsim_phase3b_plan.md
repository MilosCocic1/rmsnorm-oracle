# ttsim phase 3b plan: decisive test of H1 with legacy_reduction

Committed before the run. The run is `notebooks/ttsim_phase3b.ipynb`, the evidence is
`results/ttsim/phase3b.txt`. Source citations refer to tenstorrent/tt-metal at tag `v0.72.0`,
with the prefixes of `docs/ttsim_phase3_source_notes.md`.

## Question

With an FP32 dest, the fused `ttnn.rms_norm` has a kernel gain - 1 of +1.33 to +1.40% on seeds 0-4
(`results/ttsim/phase2.txt`). H1 (`docs/ttsim_phase3_source_notes.md`, section 5): the cause is
the `enforce_fp32_accumulation` reduce path, which truncates the running row sum of squares to
BF16 after each of the 18 tiles. This plan tests H1 with a switch the library already exposes;
no kernel of our own is used.

## The switch

- `ttnn.rms_norm(..., program_config=...)` accepts a program config (`RMS/rmsnorm_nanobind.cpp:118`,
  used at `RMS/rmsnorm.cpp:70-73`).
- `ttnn.LayerNormDefaultProgramConfig(legacy_reduction=..., legacy_rsqrt=..., use_welford=...)` is
  keyword-only and takes Python bools only (`LN/layernorm_nanobind.cpp:38-47`, `.noconvert()`).
- The factory reads `legacy_reduction` (`LN/device/layernorm_op_multi_core.cpp:93-105`) and uses
  it in one place: `float32_reduction = fp32_dest_acc_en && !legacy_reduction` (line 500).
  `float32_reduction` becomes compile-time arg 5 of the compute kernel (`FLOAT32_REDUCTION`,
  `LN/device/kernels/compute/layernorm.cpp:46`) and sets the unpack mode of the large-tensor
  CB c_26 (lines 514-520), which our case does not use.
- So, with an FP32 dest, `legacy_reduction=True` changes one thing: `reduce_init` / `reduce_tile` /
  `reduce_uninit` run without `enforce_fp32_accumulation` (`KU/numeric.h:72, 81, 103`). This removes
  the mechanism H1 names and keeps the rest of the fused kernel. With a 16-bit dest the flag has
  no effect, because `float32_reduction` is already false.

## Configurations

Fused `ttnn.rms_norm`, BF16, TILE, interleaved DRAM, one row of 32 x 576, BF16 weight, eps 1e-5,
`math_fidelity=HiFi4`, `math_approx_mode=False`, `packer_l1_acc=False`, and
`program_config=ttnn.LayerNormDefaultProgramConfig(legacy_reduction=L, legacy_rsqrt=False, use_welford=False)`:

| Name | fp32_dest_acc_en | legacy_reduction |
|---|---|---|
| 16-bit default | False | False |
| 16-bit legacy | False | True |
| FP32 default | True | False |
| FP32 legacy | True | True |

"default" is what phase 2 ran (the program config equals `LayerNormDefaultProgramConfig{}`,
`LN/device/layernorm_common.cpp:11-15`).

## Inputs

As in phase 2, drawn by the same code: seeds 0-4 (`torch.manual_seed(seed)`, `torch.randn(1, 1, 32, 576)`,
weight `0.5 + torch.rand(576)`), and `large` (`large(torch.float32, s)` for s in 0-3, weight
`weight(torch.float32, 0)` from `src/rmsnorm_oracle/inputs.py`). Same environment, versions and
checksums as `notebooks/ttsim_phase2.ipynb` (setup cells unchanged).

## Metrics

From `src/rmsnorm_oracle/metrics.py`, against `src/rmsnorm_oracle/reference.py`, as in phase 2:

- phase 0 style: total error, gain, error without gain, against the FP64 reference from the FP32
  inputs;
- kernel gain and the 32 per-token kernel gains, against the FP64 reference from the BF16-rounded
  inputs and weight (what the kernel receives). The decision uses `|kernel gain - 1|`.

## Prediction (committed before the run)

`results/ttsim/h1_model.txt`, written by `scripts/predict_h1.py` with
`src/rmsnorm_oracle/reduce_model.py`. It is exploratory, since the model was chosen after looking at
phase 2. For FP32 default it predicts kernel gain - 1 of +1.30 to +1.40% (seeds 0-4) and per-token
gains between 1.0082 and 1.0208. For large it predicts 0.99805 after BF16 output rounding.
For FP32 legacy H1 expects the reduction to be close to the composed FP32 chain of phase 2b.
The source notes estimate about +0.17% if the running sum then passes through TF32
(`docs/ttsim_phase3_source_notes.md`, H1 test 1). That estimate is an expectation, not part of the
rule.

## Decision rule for H1 (seeds 0-4; large is reported, not decided)

Let `e(s) = |kernel gain - 1|` of **FP32 legacy** on seed s.

- **supported** if `e(s) <= 0.003` on all 5 seeds;
- **refuted** if `e(s) > 0.010` on 3 or more seeds;
- **unresolved** otherwise.

## Reported without a decision

1. Pearson correlation, per seed, between the 32 per-token kernel gains of FP32 default and the
   32 model token gains in `results/ttsim/h1_model.txt`.
2. FP32 legacy kernel gain - 1 per seed, next to the composed FP32 chains of phase 2b (sum + scale
   and mean, `results/ttsim/phase2b.txt`).
3. FP32 legacy and 16-bit legacy on the large input.

## Invalid run

The decision is replaced by "not decided: invalid run" if any of these holds:

1. seed 0 FP32 default or seed 0 16-bit default does not reproduce `results/ttsim/phase2.txt` as
   printed (HiFi4 lines: total, gain, without gain, kernel gain), i.e. FP32
   `1.42e-02 | 1.01374 | 3.63e-03 | 1.01387` and 16-bit `7.45e-03 | 1.00541 | 5.10e-03 | 1.00554`;
2. on any input, the outputs of 16-bit legacy and 16-bit default are not bit-identical (the flag
   must not matter when `fp32_dest_acc_en` is False, line 500);
3. any output is not finite.

## Limitations

- A supported H1 shows that the mechanism acts in ttsim v1.9.1. Whether silicon behaves the same
  is not tested.
- The switch removes the whole `enforce_fp32_accumulation` path. It does not separate H1 (low 16
  bits lost) from H2 (part of the sum overwritten), which use the same path. Only the per-token
  correlation with the model (reported item 1) bears on that, and it is not decided.
- One fidelity (HiFi4); phase 2 found HiFi3 and HiFi4 within 0.015 percentage points.
- The model in `h1_model.txt` has no fitted parameter, but its form was chosen after looking at
  phase 2.
