# ttsim phase 3c plan: H6, cross-tile accumulation in reduce_tile, tested with our own kernels

Committed before the run. The run is `notebooks/ttsim_phase3c.ipynb`, the evidence is
`results/ttsim/phase3c.txt`. Kernels: `kernels/ttsim/reduce/`. Source citations refer to
tenstorrent/tt-metal at tag `v0.72.0`. The path itself (`ttnn.generic_op` with inline kernel
source) was shown to work on ttsim in `results/ttsim/phase3c_spike.txt`.

## Hypothesis H6

The FP32-dest gain bias of the fused `ttnn.rms_norm`, about +1.2 to +1.4%
(`results/ttsim/phase3b.txt`: +1.34 to +1.40% default, +1.23 to +1.32% with
`legacy_reduction=True`), comes from the accumulation of the running row sum across the 18 tiles
in `reduce_tile` REDUCE_ROW. It occurs with and without `enforce_fp32_accumulation`. The sum
within one tile is accurate. A matmul reduction (as in `ttnn.sum` / `ttnn.mean`) does not have
it. H1 to H5 are used in earlier phases.

## What our program computes

Only the per-row sum of squares of x: 32 x 576 BF16 (Wt = 18 tiles), one core, FP32 dest,
HiFi4, `math_approx_mode=False`. The result goes to a Float32 circular buffer and a Float32 DRAM
tensor, so the host reads the device sum without BF16 rounding.

Common steps, mirroring the fused kernel (`layernorm.cpp` = `LN/device/kernels/compute/layernorm.cpp`):

- reader: reads the 18 tiles of x into a BF16 CB and prepares the scaler tile with the same
  helper as the fused reader, `dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<cb,
  SUM, REDUCE_ROW, SUM_AND_MAX_REDUCE_FACTOR, compute_uses_reduce_tile=true>()`
  (`reader_unary_interleaved_ln.cpp:42`, `133-138`; declared in
  `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:94-101`). For SUM the value is 1.0
  (`reduce_helpers_dataflow.inl:325-335`), written to row 0 of each face as `bits >> 16`
  (`reduce_helpers_dataflow.inl:28-45`, `69`, `266-279`). V3 uses the matmul layout of the same
  helper, `prepare_reduce_scaler<cb, SUM, REDUCE_ROW>(1.0f)` (`reduce_helpers_dataflow.hpp:65-67`),
  which writes 1.0 to column 0 (`reduce_helpers_dataflow.inl:49`, `170`, `243-265`), as the
  `ttnn.sum` reader does (`RED/device/kernels/dataflow/reader_unary_reduce_universal_start_id.cpp:21`).
  The header is included from the wheel as is; no code is copied.
- squares: `binary_op_init_common(cb_x, cb_x, cb_sq)`, `mul_tiles_init(cb_x, cb_x)`,
  `mul_tiles(cb_x, cb_x, t, t, 0)` packed to a Float32 CB `cb_sq`, as `layernorm.cpp:106`,
  `199-211` do with an FP32 dest (`cb_xmm2` is Float32, `layernorm_op_multi_core.cpp:152`).
  We square one tile per dest acquire; the fused kernel uses blocks of 4 (line 148).

## Variants

| Name | Device computation after the squares | Mirrors |
|---|---|---|
| V0 | none: the 18 square tiles are written out (setup check, not a variant) | - |
| V1 | `reconfig_data_format(cb_x, cb_sq, cb_x, cb_scaler)`, `reduce_init<SUM, REDUCE_ROW, false>`, `reduce_tile` of the 18 tiles into dest tile 0, `reduce_uninit<false>()`, pack | fused, `legacy_reduction=True` (`layernorm.cpp:217-222`, `KU/numeric.h:164-180`) |
| V2 | as V1 with `enforce_fp32_accumulation=true` | fused default |
| V3 | `mm_init(cb_sq, cb_scaler, cb_out)`, `matmul_tiles(cb_sq, cb_scaler, t, 0, 0)` for the 18 tiles into dest tile 0 | matmul reduction of `ttnn.sum` |
| V4 | as V1, but each tile is reduced into a fresh dest tile and packed: 18 partial sums, added on the host in FP64 | per-tile reduction only |

V0 and V4 write 18 Float32 tiles; V1 to V3 write one Float32 tile whose column 0 holds the row
sums.

## Inputs

As in phase 2: seeds 0-4 (`torch.manual_seed(seed)`, `torch.randn(1, 1, 32, 576)`) and `large`
(`large(torch.float32, s)` for s in 0-3, `src/rmsnorm_oracle/inputs.py`), rounded to BF16 by
`ttnn.from_torch`. The weight is not used.

## Metric

Per token t: implied gain - 1 = `sqrt(exact_t / device_t) - 1`. `exact_t` is the FP64 sum of the
squares of the BF16 inputs, `device_t` the device sum (V4: the FP64 sum of its 18 partial sums). A
device sum that is too small gives a gain above 1, the same sign as the fused bias.

Per seed and variant: mean, median, min and max over the 32 tokens. **The decision uses the
mean.** The fused kernel gain in phase 3b is a least-squares fit over all tokens with nearly equal
weights per token, so the mean is the comparable number.

Fused references from `results/ttsim/phase3b.txt`: kernel gain - 1 of "FP32 legacy" and "FP32
default" per seed, and their 32 per-token kernel gains.

## Decision rule (seeds 0-4; large is reported, not decided)

Applied in this order; the first that holds is the result:

1. **"located in cross-tile accumulation"** if, on all 5 seeds, V1 is within 0.3 percentage
   points of the fused legacy FP32 gain - 1, and V3 and V4 both have |implied gain - 1| <= 0.3%;
2. **"located in the per-tile reduction"** if V4 has |implied gain - 1| > 1.0% on 3 or more
   seeds;
3. **"not in the reduction"** if V1 has |implied gain - 1| <= 0.3% on 3 or more seeds (our
   `reduce_tile` does not reproduce the fused bias);
4. otherwise **unresolved**.

## Reported without a decision

1. V2 minus V1 per seed (the effect of the enforce flag in isolation), next to fused default
   minus fused legacy from phase3b.txt.
2. Pearson correlation per seed of the 32 per-token implied gains: V1 with fused legacy, V2 with
   fused default.
3. All variants on the large input.

## Invalid or incomplete run

"not decided: invalid run" if V0 is not bit-exact with the CPU squares (BF16 x BF16 is exact in
FP32) on any input, the device BF16 input is not bit-equal to the torch rounding on any input, or
any device output is not finite. "not decided: incomplete run" if a variant gives no result for
some input (each variant runs in its own process with a timeout).

## Limitations

- Our kernel is not the fused kernel. It has no rsqrt and no multiplies, squares one tile per dest
  acquire instead of four, and V3 reduces FP32 squares from L1, whereas `ttnn.sum` in phase 2b read
  BF16 squares from DRAM. V3 uses the public `mm_init` / `matmul_tiles` at HiFi4; the `ttnn.sum`
  helper calls the same LLK matmul at HiFi4 directly (`KL/reduce_helpers_compute.inl:21-40`).
- A located step is shown in ttsim v1.9.1 only; silicon is not tested.
- The mean over tokens approximates, but is not, the least-squares kernel gain of phase 3b.
