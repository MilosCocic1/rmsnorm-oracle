# ttsim phase 3a: source notes on the FP32-dest gain bias of ttnn.rms_norm

Source reading only. No run and no code belong to this step. Every claim about the code cites
tenstorrent/tt-metal at tag `v0.72.0` as `path:lines`. If the source does not show something,
the text says "not found in the source". All numbers about measurements come from
`results/ttsim/phase2.txt` and `results/ttsim/phase2b.txt`.

Path prefixes used below:

| Prefix | Directory at v0.72.0 |
|---|---|
| `LN/` | `ttnn/cpp/ttnn/operations/normalization/layernorm/` |
| `RMS/` | `ttnn/cpp/ttnn/operations/normalization/rmsnorm/` |
| `KU/` | `ttnn/cpp/ttnn/operations/normalization/kernel_util/compute/` |
| `KL/` | `ttnn/cpp/ttnn/kernel_lib/` |
| `RED/` | `ttnn/cpp/ttnn/operations/reduction/generic/` |
| `API/` | `tt_metal/hw/inc/api/compute/` |
| `LLK/` | `tt_metal/tt-llk/tt_llk_wormhole_b0/` |

Our case: BF16 input, TILE layout, interleaved DRAM, one row of 32 x 576 (Wt = 18 tiles),
BF16 weight, no bias, no residual, no sharding, `math_approx_mode=False`, HiFi3 or HiFi4,
`fp32_dest_acc_en` False or True (`notebooks/ttsim_phase2.ipynb`, compute kernel config cell).

## 1. Program path

1. `ttnn.rms_norm` -> `ttnn::rms_norm` (`RMS/rmsnorm.cpp:22-77`). Without a compute kernel
   config the default is HiFi4, approx mode on, FP32 dest off (`RMS/rmsnorm.cpp:16-20`); we always
   pass a config. Without a program config it uses `create_layernorm_program_config(...)`
   (`RMS/rmsnorm.cpp:70-73`) and calls `ttnn::prim::layer_norm(..., LayerNormType::RMSNORM)`
   (`RMS/rmsnorm.cpp:63-76`).
2. An input that is not sharded gets `LayerNormDefaultProgramConfig{}` (`LN/device/layernorm_common.cpp:11-15`),
   so `legacy_reduction = false`, `legacy_rsqrt = false`, `use_welford = false`
   (`LN/device/layernorm_types.hpp:19-23`). Python exposes all three fields as
   `ttnn.LayerNormDefaultProgramConfig(legacy_reduction=..., legacy_rsqrt=...)`
   (`LN/layernorm_nanobind.cpp:38-47`), and `ttnn.rms_norm` accepts `program_config`
   (`RMS/rmsnorm_nanobind.cpp:118`).
3. Program factory: `LayerNormMultiCoreProgramFactory` for any tensor that is not sharded
   (`LN/device/layernorm_device_operation.cpp:17-23`), implemented in
   `LN/device/layernorm_op_multi_core.cpp`.
4. Kernels selected by that factory (assuming `large_tensor_needed` is false, see note):
   - reader: `LN/device/kernels/dataflow/reader_unary_interleaved_ln.cpp` (`layernorm_op_multi_core.cpp:483-496`)
   - compute: `LN/device/kernels/compute/layernorm.cpp` (`layernorm_op_multi_core.cpp:541-549`)
   - writer: `LN/device/kernels/dataflow/writer_unary_interleaved_start_id_blocked.cpp`
     (`layernorm_op_multi_core.cpp:635-637`)
   - define `RMSNORM=1` for reader and compute (`layernorm_op_multi_core.cpp:403-406`).

   Note: `large_tensor_needed` is set only if the circular buffers do not fit in L1
   (`layernorm_op_multi_core.cpp:269-298`, `CB_can_fit_in_L1` at line 34). With Wt = 18 and
   tiles of at most 4 KiB, the buffers listed at lines 221-239 take a few hundred KiB, so the
   single-pass kernels are assumed. We did not run anything to check this.

## 2. Fused compute kernel, step by step

Formats chosen by the factory:

- intermediate CBs: `cb_data_format = fp32_dest_acc_en ? Float32 : Float16_b`
  (`layernorm_op_multi_core.cpp:152`). This applies to c_19, c_20, c_21 and the fusion CB
  (`layernorm_op_multi_core.cpp:728-757`);
- scaler CB c_2: Float16_b (`layernorm_op_multi_core.cpp:165`, `718-722`);
- eps CB c_3: Float16_b (`layernorm_op_multi_core.cpp:724-726`);
- tiles per block in dest: 4 with an FP32 dest, 8 with a 16-bit dest (`layernorm_op_multi_core.cpp:148`);
- `float32_reduction = fp32_dest_acc_en && !legacy_reduction` is passed as compile-time arg 5
  (`layernorm_op_multi_core.cpp:500-512`); the kernel reads it as `FLOAT32_REDUCTION`
  (`LN/device/kernels/compute/layernorm.cpp:46`).
- unpack-to-dest FP32 is set only for c_26, the large-tensor accumulator
  (`layernorm_op_multi_core.cpp:514-520`); that CB is not used in our case.

Steps in `LN/device/kernels/compute/layernorm.cpp` for RMSNORM without pre-add:

1. **Input.** `cb_xmm` is the input CB itself (BF16 x) (`layernorm.cpp:59-63`).
2. **x^2.** `mul_tiles(cb_xmm, cb_xmm)` on the FPU, packed to `cb_xmm2`
   (`layernorm.cpp:199-215`). BF16 x BF16 is exact in an FP32 dest. With a 16-bit dest the square
   is packed to a Float16_b CB; the packer rounding mode is not found in the source.
3. **Scaler.** The reader fills c_2 with
   `calculate_and_prepare_reduce_scaler<cb_scaler, SUM, REDUCE_ROW, ..., compute_uses_reduce_tile=true>`
   (`reader_unary_interleaved_ln.cpp:133-138`). For SUM the value is `1.0f`
   (`KL/reduce_helpers_dataflow.inl:326-335`), so it is exact in BF16. The scaler is not 1/N.
4. **Sum over the hidden axis.**
   `numeric::row_wise_mean<SUM, REDUCE_ROW, FLOAT32_REDUCTION, ...>(cb_xmm2, cb_scaler, cb_ex2, W, Wt, ...)`
   (`layernorm.cpp:221-222`). The function calls `reduce_init` / `reduce_tile` for all 18 tiles
   into the same dest tile `dst0`, then `reduce_uninit`, all with template argument
   `FLOAT32_REDUCTION` (`KU/numeric.h:51-104`, calls at lines 72, 81-82, 103). So it uses
   `reduce_tile` (FPU pool), not matmul.
   - `reduce_init<..., enforce_fp32_accumulation=true>` also sets up unpack and math with the flag, then
     `tensix_sync(); reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 1 << 11)` (`API/reduce.h:64-79`).
     The meaning of bit 11 is not found in the source.
   - Unpacker init with the flag sets `ALU_ACC_CTRL_Zero_Flag_disabled_src = 1` "for MOVB2D
     hi16/lo16 to work" and enables haloize (transpose) mode for REDUCE_ROW
     (`LLK/llk_lib/llk_unpack_AB_reduce.h:108-121`).
   - Math init with the flag sets the SrcA ALU format to Float32. The comment there says:
     "MOVB2D/D2B depends on SrcA ALU Format - Hi/Lo16 does not work with Tf32 (only on WH)" and
     "FP32 data from L1 that is unpacked to Src registers is reduced to Tf32"
     (`LLK/llk_lib/llk_math_reduce.h:294-318`; restored in uninit, lines 321-331;
     same comment in `API/reduce.h:103-105`).
   - Per tile, REDUCE_ROW pools each face row (`reduce_pool_op`), then calls
     `reduce_row_perform_transpose` once per face row (`llk_math_reduce.h:148-180`).
   - **Transpose with the flag** (`llk_math_reduce.h:29-59`): the running result moves from dest to
     SrcB in two 16-bit halves. First the high 16 bits (`MOVD2B DEST_NORM`, `TRNSPSRCB`, four
     `MOVB2D` of 4 rows), then the low 16 bits (`MOVD2B DEST_32B_LOW`, `TRNSPSRCB`, four `MOVB2D`).
     A row is moved from D to B again "for cases of reducing across multiple tiles". There is no
     `ELWADD`.
   - **Transpose without the flag** (16-bit dest, or `legacy_reduction=True`)
     (`llk_math_reduce.h:60-104`): one `MOVD2B`, `TRNSPSRCB`, `MOVD2B`, then `ZEROSRC` and two
     `ELWADD` back into dest.
5. **Scale by 1/N.** The epilogue `scale_dest(dst0, bit_cast<uint32_t>(1.0f / N))` (`KU/numeric.h:220-223`)
   is an SFPU `mul_unary_tile` with the full FP32 constant (`KU/numeric.h:42-45`). The result is
   packed to `cb_ex2` (`KU/numeric.h:176-180`). 1/576 is not rounded to BF16 here.
6. **+ eps.** `add_tiles(cb_ex2, cb_eps)` on the FPU (`layernorm.cpp:224-229`). The reader writes eps
   as the upper 16 bits of its FP32 pattern (`ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp:12-23`,
   `scalar >> 16` at line 13; the value is passed at `layernorm_op_multi_core.cpp:592` and read at
   `reader_unary_interleaved_ln.cpp:150-151`). So eps is truncated to BF16. With an FP32 dest,
   `cb_ex2` is Float32 and goes through SrcA, which per the comment in step 4 means TF32. How
   TF32 is formed (truncation or rounding) is not found in the source.
7. **rsqrt.** `rsqrt_tile<LEGACY_RSQRT=false>` on the SFPU (`layernorm.cpp:231-238`,
   `API/eltwise_unary/rsqrt.h:36-39`) -> `_calculate_sqrt_internal_<APPROX, ..., RECIPROCAL=true>`
   (`LLK/common/inc/sfpu/ckernel_sfpu_rsqrt.h:16-27`). With approx mode off it is the
   "SQRT_23-bits" algorithm: a magic-constant start and two refinement steps
   (`LLK/common/inc/sfpu/ckernel_sfpu_sqrt.h:62-102`, constants at lines 154-159). With a
   16-bit dest the result is converted to BF16 with round-to-nearest-even
   (`ckernel_sfpu_sqrt.h:122-125`); with an FP32 dest it stays FP32. We assume `APPROX` follows
   `math_approx_mode`; we did not trace that mapping in this step.
8. **x * r.** `mul_tiles_bcast_cols(cb_xmm, cb_ex2pe)` on the FPU, packed to the fusion CB
   (`layernorm.cpp:241-271`). With an FP32 dest, `cb_ex2pe` is Float32 and is read through a
   source register (TF32 per step 4).
9. **\* weight.** `mul_tiles_bcast_rows(cb_fusion, cb_gamma)`, packed to the BF16 output CB
   (`layernorm.cpp:279-311`).

## 3. ttnn.mean over the last axis (composed chain, phase 2b)

- `ttnn.mean(x, dim=-1)` -> `ReduceOpMath::AVG` with scaler `scalar / reduced_volume`,
  i.e. 1/576 (`RED/generic_reductions.cpp:254-263`). `ReduceOpDim::W` uses
  `ReduceMultiCoreWProgramFactory` (`RED/device/reduce_op_multi_core_w_program_factory.cpp:17-266`).
- Scaler CB: Float16_b for a BF16 input (`reduce_op_multi_core_w_program_factory.cpp:39-40`). The
  reader calls `prepare_reduce_scaler<cb, REDUCE_OP, REDUCE_DIM>(scaler_f)`
  (`RED/device/kernels/dataflow/reader_unary_reduce_universal_start_id.cpp:16-21`). The default
  is `compute_uses_reduce_tile = false` (`KL/reduce_helpers_dataflow.hpp:65`). AVG/SUM with
  REDUCE_ROW counts as "uses matmul" (`KL/reduce_helpers_common.hpp:16-19`), so the scaler goes
  into column 0 as `bits >> 16` (`KL/reduce_helpers_dataflow.inl:243-265`, truncation at line
  60). **1/576 is truncated to BF16**: -0.244%.
- Compute: `compute_kernel_lib::reduce<REDUCE_OP, REDUCE_DIM, ...>`
  (`RED/device/kernels/compute/reduce.cpp:19-42`). For REDUCE_ROW with SUM/AVG this is
  `reduce_matmul_tiles` (`KL/reduce_helpers_compute.inl:364-370`), always at HiFi4
  (`KL/reduce_helpers_compute.inl:21-40`), accumulating the 18 tiles in one dest tile. The flag
  `enforce_fp32_accumulation` is not used on this path. Where `reduce_tile` is used in this helper
  it keeps the default template argument `false` (`KL/reduce_helpers_compute.inl:232`, `279`;
  default at `API/reduce.h:64`, `147`).
- Defaults when no config is given: HiFi3 and FP32 dest on Wormhole, with the comment "Due to
  hardware bug (#38306), HiFi4 + fp32_dest_acc_en can sometime produce incorrect results"
  (`RED/device/reduce_op.cpp:100-109`, `RED/generic_reductions.cpp:510-519`). The rms_norm path has
  no such default (`RMS/rmsnorm.cpp:16-20`).
- The tensor-scalar `ttnn.multiply(s, 1/576)` of the sum + scale chain: not read in this step.

This explains the phase 2b scale observation from the source for `ttnn.mean`: its median local
error with an FP32 dest, -0.19 to -0.28% (`results/ttsim/phase2b.txt`), is close to the BF16
truncation of 1/576.

## 4. Comparison

| Step | fused ttnn.rms_norm | ttnn.mean (dim=-1) | Differs with fp32_dest_acc_en? | file:lines |
|---|---|---|---|---|
| x^2 | FPU `mul_tiles`, packed to Float32 (FP32 dest) or Float16_b | separate op (`ttnn.multiply`), packed to the BF16 tensor in DRAM | fused: CB format changes | `layernorm.cpp:199-215`; `layernorm_op_multi_core.cpp:152` |
| reduction unit | `reduce_tile` (FPU pool, REDUCE_ROW, 18 tiles into dst0) | `reduce_matmul_tiles` (matmul, HiFi4, 18 tiles into dst) | fused: yes, see next row | `KU/numeric.h:51-104`; `KL/reduce_helpers_compute.inl:21-40, 364-370` |
| FP32 accumulation path | `enforce_fp32_accumulation = fp32_dest && !legacy_reduction`: hi16/lo16 transpose, SrcA set to Float32, debug register bit 11 | not used | **fused only** | `layernorm_op_multi_core.cpp:500`; `API/reduce.h:64-79`; `llk_math_reduce.h:29-59, 294-331`; `llk_unpack_AB_reduce.h:114-118` |
| scaler in the reduction | 1.0 (exact) | 1/576 truncated to BF16 (-0.244%) | no | `reduce_helpers_dataflow.inl:326-335`; `:60, 243-265` |
| 1/N | SFPU multiply by FP32 1/576 | inside the scaler (row above) | no | `KU/numeric.h:42-45, 220-223` |
| eps | BF16 (truncated) tile, FPU add | separate op | no | `generate_bcast_scalar.hpp:12-23`; `layernorm.cpp:224-229` |
| rsqrt | SFPU, 23-bit algorithm; BF16 RNE if 16-bit dest | separate op | rounding only | `ckernel_sfpu_sqrt.h:62-102, 122-125` |
| x * r, * weight | FPU broadcast multiplies, FP32 or BF16 intermediates | separate ops, BF16 in DRAM | CB format | `layernorm.cpp:241-311` |

## 5. Hypotheses for the +1.4% FP32-dest bias

Facts to explain (`results/ttsim/phase2.txt`, `results/ttsim/phase2b.txt`):
(a) with an FP32 dest the fused kernel gain - 1 is +1.33 to +1.40% (seeds 0-4), with a 16-bit
dest +0.37 to +0.68%; every one of the 160 FP32 per-token gains is above 1.008; the composed
chain with an FP32 dest gives only +0.05 to +0.13%.
(b) on the large input (one channel 19456, the rest about 1e-3) every configuration gives
kernel gain 0.99805, the same as the BF16 format line.

What (b) implies: on the large input the sum of squares is 19456^2 = 361 * 2^20. That value is
exact in FP32, and the other 575 squares add about 1e-12 of it. Any error that scales all tokens
by a fixed factor (1/N, eps, rsqrt, the two multiplies) would also show on this input if it were
much larger than the BF16 output spacing there (0.39-0.78%). A data-dependent error in the
accumulation of the squares fits better. The per-token gains vary from token to token
(phase2.txt: FP32 from 1.0082 to 1.0214), which also points to data dependence.

Ruled out by the source or by size: the scaler (1.0, exact); 1/N (FP32 SFPU constant); eps
(truncated to BF16, relative error at most 2^-8 on 1e-5 against a mean square of about 1,
so below 1e-7 in gain); rsqrt (23-bit algorithm with approx mode off); math fidelity
(phase 2: difference 0.010 to 0.015 percentage points).

### H1 (rank 1): low 16 bits of the running row sum are lost in the FP32 reduce path

Mechanism: in the `enforce_fp32_accumulation` transpose (`llk_math_reduce.h:29-59`), the running
sum of each row moves through SrcB as a high and a low 16-bit half. If the low half is lost or
zeroed, the running sum is cut to its upper 16 bits after every tile, i.e. **truncated to BF16**,
18 times per row. Whether ttsim models `DEST_32B_LOW`, the Zero_Flag setting or debug bit 11
exactly as silicon does is not found in the tt-metal source. So H1 is about ttsim and would say
nothing about silicon. (a): the path runs only when `fp32_dest_acc_en && !legacy_reduction`
(`layernorm_op_multi_core.cpp:500`). `ttnn.mean` never uses it (section 3), which explains why the
composed chain does not reproduce the bias.

Expected sign and size: truncation always lowers the sum, so the gain is above 1. For a value
with significand m in [1, 2), truncation to 8 significant bits loses on average 2^-8 / m. With
a log-uniform m the mean is 0.72 * 2^-8 = 0.28%. After tile k the running sum is about k/18 of
the total, so the total loss is 0.28% * (1 + 2 + ... + 18) / 18 = 0.28% * 9.5 = 2.7%, and the gain
is (1 - 0.027)^(-1/2) - 1 = +1.37%. Per-token spread: each loss has a standard deviation of about
0.72 * 2^-7 / sqrt(12) = 0.16% of the running sum, so the total is 0.16% * sqrt(sum (k/18)^2) =
0.16% * 2.55 = 0.41% of the sum, i.e. a gain standard deviation of about 0.21%. Observed: seed
kernel gain +1.33 to +1.40%. The per-token standard deviation, computed from the 32 per-token
lines per seed in phase2.txt (HiFi3 FP32), is 0.22 to 0.29%.

(b): the only large term is 361 * 2^20. Its upper 16 bits keep 360 * 2^20, a loss of 0.28% of
the sum, so the predicted gain is +0.14% on that input. Whether +0.14% changes the BF16 rounding of
the dominant output (about 24 * weight[507]) depends on the weight value, which we did not
compute in this step. If it would change the rounding, phase2.txt already refutes H1.

Refutation tests:
1. Fused `ttnn.rms_norm`, FP32 dest, `program_config=ttnn.LayerNormDefaultProgramConfig(legacy_reduction=True)`.
   This removes only the flag (`layernorm_op_multi_core.cpp:500`, `514-520`). H1 predicts
   |kernel gain - 1| near the composed FP32 level (truncation to TF32 instead of BF16 would give
   about 0.72 * 2^-11 * 9.5 = 0.33% of the sum, a gain of +0.17%). If the gain stays above 1.0%
   on 3 or more seeds, H1 is refuted.
2. On CPU: rebuild the phase 2 inputs, apply BF16 truncation to the running sum after each tile,
   and compare the predicted per-token gains with the 160 per-token gains in phase2.txt. If the
   prediction does not follow the per-token pattern, H1 is refuted (the threshold goes in the plan).
3. Large input: compute whether +0.14% changes the BF16 output of channel 507.

### H2 (rank 2): part of the partial sum is overwritten in the same path

Mechanism: the hi16/lo16 path overwrites dest rows with `MOVB2D` and has no `ELWADD`
(`llk_math_reduce.h:29-59` vs `60-104`). If one 16-column face of the 576 columns is overwritten
instead of added, that part of the sum is lost. The source does not show which part; this is a
pattern, not a traced code path. (a): same path as H1, FP32 only. (b): if channel 507 is not in
the lost part, the large-input sum is exact and nothing changes.

Expected sign and size: losing 16 of 576 squares removes 1/36 = 2.8% of the sum, so the gain is
(1 - 1/36)^(-1/2) - 1 = +1.42%. Per-token spread: 16 squares of standard normal values have a
standard deviation of sqrt(32) = 5.7 against a total of 576, i.e. 0.98% of the sum, a gain
standard deviation of 0.49%. That is about twice the observed 0.22 to 0.29%, which is why H2
ranks below H1.

Refutation test: test 1 of H1 does not tell H1 from H2. On CPU, for each of the 36 face-columns,
predict per-token gains with that face-column removed and compare with phase2.txt. If no subset
follows the per-token pattern better than H1, H2 is refuted.

### H3 (rank 3): Float32 operands reduced to TF32 in the source registers

Mechanism: with an FP32 dest, x^2 (`cb_xmm2`), the mean square (`cb_ex2`) and 1/rms (`cb_ex2pe`)
sit in Float32 CBs and are read through SrcA/SrcB, where "FP32 data ... is reduced to Tf32"
(`API/reduce.h:103-105`). (a): with a 16-bit dest these CBs are BF16, so the step does not exist.
(b): 19456^2 needs 9 significant bits and fits in TF32.

Expected sign and size: if TF32 is formed by truncation, each operand loses on average
0.72 * 2^-11 = 0.035%. On x^2 that lowers the sum by 0.035% (gain +0.018%). On 1/rms it lowers
the output by 0.035%. That is at most a few hundredths of a percent, about 40 times too small
for +1.4%. H3 is listed only to be complete.

Refutation test: arithmetic as above; also, if test 1 of H1 removes the bias, H3 does not cause
it.

### Open points

- The 16-bit-dest bias (+0.37 to +0.68%) has no source explanation here. Both the fused kernel and
  `ttnn.mean` accumulate in a 16-bit dest, and the composed mean also shows a negative local error
  (median -0.82 to -1.13%, phase2b.txt). How the FPU rounds into a 16-bit dest is not found in the
  source.
- Test 1 of H1 needs no kernel of our own: Python already exposes `legacy_reduction`. That bears
  on how much of step 3b is needed; this is for the owner of the plan to decide.
