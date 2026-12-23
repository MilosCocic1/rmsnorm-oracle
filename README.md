# rmsnorm-oracle

A correctness oracle for RMSNorm, used to test whether replacing the decomposed Llama RMSNorm
(upcast, mean of squares, `rsqrt`, cast back, weight) with the fused
`torch.nn.functional.rms_norm` is safe and whether it is faster. The change is measured on an
NVIDIA Tesla T4 with SmolLM2-135M, and the TT-NN RMSNorm operator is checked for accuracy on
the Tenstorrent Wormhole ttsim simulator. Hypotheses, protocol and decision rules were committed
before the T4 run.

## Results

All T4 numbers come from one session (torch 2.14.1+cu130, transformers 5.27.1) at commit
9fb6452. The run is valid by the preregistered rules (`results/t4/latency.json`, `"valid"`).

| | Result | Source |
|---|---|---|
| H1 CUDA kernels per call | original 6 (FP32) / 8 (FP16); fused 1; fused with a non-contiguous input 2 | `tests/test_gpu_kernel_count.py`, `results/t4/kernel_count_tests.txt` |
| H2 eager ITL p50, batch 1, FP32 | 35.04 -> 29.41 ms, 16.1% shorter; decision **success** (threshold 15%) | `results/t4/latency.txt` |
| H2 eager ITL p50, batch 1, FP16 | 39.22 -> 31.50 ms, 19.7% shorter; no threshold | `results/t4/latency.txt` |
| H3 compiled decode step p50 | FP32: fused 0.7% longer; FP16: fused 0.1% shorter; decision **supported** in both (band +-5%) | `results/t4/latency.txt` |
| H4 model quality | all four cases (original, fused x FP32, FP16) pass; worst layer FP32 1.57e-06 / 1.72e-06 (tolerance 2e-05), FP16 2.61e-03 / 3.80e-03 (tolerance 3e-02) | `results/t4/latency.json`, `"quality"` |
| Validity | 19/19 gpu tests pass; control deviation 0.4-0.7% (limit 3%); identical greedy tokens across variants in 30/30 eager rounds per dtype | `results/t4/gpu_tests.xml`, `results/t4/latency.json` |

ttsim, Wormhole, BF16, accuracy only (no timing), from `results/ttsim/phase0.txt`:

| Operation | Total relative error | Gain | Error after removing the gain |
|---|---|---|---|
| BF16 format only (CPU) | 2.86e-03 | 0.99989 | 2.86e-03 |
| `add` | 1.67e-03 | 1.00000 | 1.67e-03 |
| `rms_norm`, default config | 7.64e-03 | 1.00573 | 5.02e-03 |
| `rms_norm`, HiFi4, 16-bit dest | 7.45e-03 | 1.00541 | 5.10e-03 |
| `rms_norm`, HiFi4, FP32 dest | 1.42e-02 | 1.01374 | 3.63e-03 |

FP32 dest accumulation lowers the error that remains after removing the gain, but raises the
gain error, so the total error is larger. Phases 2 and 2b below exclude math fidelity as the
cause and locate the 16-bit dest bias in the reduction of a composed chain; the larger FP32 dest
bias of the fused kernel is not located.

### ttsim phase 2

Plan committed before the run: `docs/ttsim_phase2_plan.md`; result: `results/ttsim/phase2.txt`
(valid; seed 0 reproduces the phase 0 values). The kernel gain is measured against an FP64
reference on the BF16-rounded inputs, so input rounding is not part of it.

H5 ("with an FP32 dest, HiFi4 has a larger gain error than HiFi3") is **confirmed** by the
plan's rule, in 5 of 5 seeds. The difference is 0.010 to 0.015 percentage points against a gain
error of about 1.4%, so math fidelity is not the cause: HiFi3 with an FP32 dest has nearly the
same gain error. The rule had no threshold on the size of the difference; that is a weakness of
the plan.

| Configuration | kernel gain - 1, seeds 0-4 |
|---|---|
| 16-bit dest, HiFi3 and HiFi4 (identical metrics and per-token gains) | +0.37% to +0.68% |
| HiFi3, FP32 dest | +1.33% to +1.39% |
| HiFi4, FP32 dest | +1.34% to +1.40% |

With an FP32 dest every per-token gain is above 1.008 (32 tokens x 5 seeds, both fidelities).
Observed outside the plan: on the large-activation input all four configurations give the
kernel gain of the BF16 format alone (0.99805), so the bias depends on the input. This is a
hypothesis, not an explanation. All numbers in this section: `results/ttsim/phase2.txt`.

### ttsim phase 2b

RMSNorm composed of separate TT-NN ops (multiply, sum and scale or mean, add, rsqrt, multiply),
with each op's local error measured against FP64 of the same op on its actual device input, and
each step's first-order contribution to the gain; the fused kernel runs alongside on the same
inputs. Plan committed before the run: `docs/ttsim_phase2b_plan.md`; result:
`results/ttsim/phase2b.txt` (valid; the step contributions add up to the measured gain within
5e-5 in all 20 seed, chain and dest cases).

| Chain, dest | composed kernel gain - 1, seeds 0-4 | fused kernel gain - 1 | Q1 reproduced | Q2 located |
|---|---|---|---|---|
| mean, 16-bit | +0.40% to +0.49% | +0.37% to +0.68% | yes | in mean |
| mean, FP32 | +0.05% to +0.13% | +1.34% to +1.40% | no | not decidable |
| sum and scale, 16-bit | -0.05% to -0.21% | +0.37% to +0.68% | no | not decidable |
| sum and scale, FP32 | +0.06% to +0.13% | +1.34% to +1.40% | no | not decidable |

Q2 is not decidable where `|g - 1| < 2e-3` on some seed, as the plan defines. All numbers in this
section: `results/ttsim/phase2b.txt`.

1. **16-bit dest.** In the composed chain the bias comes from `ttnn.mean`, whose output is 0.8%
   to 1.1% too small (median local error), and it reproduces the fused bias in sign and size.
   This makes the reduction a strong candidate for the fused kernel, not a proof, since the
   composed chain is not the fused kernel.
2. **FP32 dest.** The fused bias of about +1.4% is not reproduced. In the composed chain the FP32
   dest makes the reduction more accurate (median local error of mean -0.19% to -0.28%), while in
   the fused kernel it makes the gain error larger. The large fused bias therefore arises in
   something specific to the fused kernel; with phase 2, math fidelity is also excluded. It is
   not explained.
3. **Hypothesis, not a measurement.** The scale step (multiply by 1/576) has a median local error
   of -0.18% to -0.32%, and the mean with an FP32 dest -0.19% to -0.28%. Truncating 1/576 to BF16
   gives -0.244%, rounding it to nearest gives +0.195%, so the data are consistent with the scalar
   1/N being truncated to BF16. The medians include the per-token rounding of the output.
4. **Large input (Q3).** Every chain and the fused kernel give a kernel gain - 1 of -0.195%, the
   same as the BF16 format alone on that input (kernel gain 0.99805); there is no bias beyond the
   format.

## Interpretation

In eager decode the SM clock stayed at 690 MHz (FP32) and 585 MHz (FP16) for all three
variants (`results/t4/latency.json`, `"clock_and_power"`), which is consistent with a decode
step that waits on the host rather than on the GPU; fewer kernel launches per norm (H1) would
then explain the shorter inter-token latency. With `torch.compile` the fused kernel brings no
change outside the +-5% band. The compiled graphs differ as intended (61 `rms_norm` nodes in
the fused variant, none in the original, `"rms_norm_nodes_per_graph"`); that inductor fuses the
decomposed norm into one kernel is an assumption consistent with H3, not a measurement, since
kernels were not counted in compiled mode.

## Method

- **Reference.** An FP64 RMSNorm (`src/rmsnorm_oracle/reference.py`), independent of
  `F.rms_norm`.
- **Per-element bound.** A worst-case relative error bound derived from the unit roundoff of
  each step, valid for any summation order and covering subnormal outputs
  (`src/rmsnorm_oracle/error_budget.py`, `error_bound`).
- **Gain tolerance.** A probabilistic bound on the least-squares gain, which catches small
  systematic scale errors that the per-element bound cannot see
  (`src/rmsnorm_oracle/error_budget.py`, `gain_tolerance`).
- **Mutants.** Six deliberately wrong implementations that the oracle must reject
  (`src/rmsnorm_oracle/mutants.py`, `tests/test_mutants.py`).
- **Model-level checks.** Per-layer outputs, logits and perplexity through prefill and decode
  against a reference computed on a CPU in FP32 with pinned model, tokenizer and dataset
  revisions; the reference files are verified by SHA-256 before use
  (`src/rmsnorm_oracle/model_eval.py`, `results/t4/model_reference.json`).
- **Preregistration.** Hypotheses H1-H4, the protocol, the decision rules and the invalid-run
  conditions were committed before the run (`docs/preregistration.md`, commit 213e905,
  recorded in commit 9fb6452). The protocol allows a single run, reported whatever the result.

## Limitations

1. H2 passes its threshold by 1.1 percentage points. The per-round original/fused ratio has a
   p10 of 0.926 (`results/t4/latency.txt`), so the effect is close to 15%, not a precise 16.1%.
2. In eager decode the p90 ITL is 34-43% above the p50 (`results/t4/latency.txt`), which
   points to host jitter on a shared Colab machine.
3. In the untimed clock rounds of the compiled FP32 run the SM clock differed between
   variants: original 1575 MHz / 55 W, fused 1350 MHz / 48 W, control 1500 MHz
   (`results/t4/latency.json`); in FP16 it was 870 / 855 / 840 MHz. The data cannot tell
   whether the compiled step was GPU-bound, so equal times do not prove equal cost.
4. Compile times are not comparable between variants: later compilations reuse cached
   inductor work (`results/t4/latency.json`, `"compile_seconds"`).
5. One GPU type, one model (SmolLM2-135M), batch 1, one session. Absolute times differ between
   Colab sessions; only ratios within the session are meaningful.
6. ttsim gives accuracy only, no timing (ttnn 0.72.0, ttsim v1.9.1). Phase 0 used one seed and
   one gain over all 32 tokens; phase 2 used five seeds, per-token gains and one structured
   input, one tensor shape and BF16 only. The experiments change the kernel configuration and
   observe only its output, so they cannot show where inside the fused kernel the gain arises,
   and ttsim may not model hardware behaviour. The composed chain of phase 2b rounds every
   intermediate to BF16 in DRAM, while the fused kernel does not.

## Reproduction

1. **CPU tests** (Python 3.12):

   ```bash
   pip install -r envs/ci.txt
   pip install --no-deps -e .
   pytest -m cpu
   ```

2. **Model reference** on a CPU, written to a folder outside the repository:

   ```bash
   pip install datasets==5.2.0
   RMSNORM_ORACLE_REF_DIR=/path/outside/repo python scripts/make_model_reference.py
   ```

   It writes `results/t4/model_reference.json` and refuses to overwrite without `--overwrite`.

3. **Tesla T4**, in one session:

   ```bash
   RMSNORM_ORACLE_REF_DIR=/path pytest -m gpu --junitxml=results/t4/gpu_tests.xml
   RMSNORM_ORACLE_REF_DIR=/path python benchmarks/decode_latency.py
   ```

   The benchmark refuses to overwrite existing results.

4. **ttsim**: `notebooks/ttsim_phase0.ipynb` (phase 0), `notebooks/ttsim_phase2.ipynb` (phase 2),
   `notebooks/ttsim_phase2b.ipynb` (phase 2b).

## Repository layout

```
src/rmsnorm_oracle/   reference, implementations, error budget, mutants, metrics, model checks
tests/                cpu, gpu and ttsim tests (pytest markers)
benchmarks/           decode_latency.py: the preregistered T4 measurement
scripts/              make_model_reference.py: the CPU model reference
docs/                 preregistration.md
results/t4/           T4 test logs, latency results, reference hashes
results/ttsim/        ttsim accuracy results
notebooks/            ttsim notebook
envs/                 pinned CI environment
```

## License

MIT (`LICENSE`). Code adapted from third parties is listed in `THIRD_PARTY_NOTICES.md`; the
Apache License 2.0 text is in `LICENSES/Apache-2.0.txt`.
