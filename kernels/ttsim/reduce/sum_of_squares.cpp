// SPDX-License-Identifier: MIT
// Compute kernel for ttsim phase 3c (docs/ttsim_phase3c_plan.md): squares of x, then one of the
// reduction variants V0-V4 of the plan. The squares and the V1/V2 reduction follow the call order
// of the fused rms_norm kernel at tt-metal v0.72.0 (layernorm.cpp:106, 199-222;
// kernel_util/compute/numeric.h:164-180). Written for this repository from the ttnn 0.72.0
// headers; no tt-metal code is copied.
//
// Compile-time args: 0 cb_x (BF16), 1 cb_scaler, 2 cb_sq (Float32), 3 cb_out (Float32), 4 Wt,
// 5 variant (0-4). For V0 the host passes cb_sq == cb_out, so the squares are the output.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"

namespace {

// Commit dest tile 0, pack it to cb, and release dest.
void pack_dest0(uint32_t cb) {
    tile_regs_commit();
    cb_reserve_back(cb, 1);
    tile_regs_wait();
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(4);
    constexpr uint32_t variant = get_compile_time_arg_val(5);
    constexpr bool enforce_fp32 = variant == 2;

    // x^2, one tile per dest acquire, packed to the Float32 CB.
    binary_op_init_common(cb_x, cb_x, cb_sq);
    mul_tiles_init(cb_x, cb_x);
    cb_wait_front(cb_x, Wt);
    for (uint32_t t = 0; t < Wt; ++t) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, t, t, 0);
        pack_dest0(cb_sq);
    }
    if constexpr (variant == 0) {
        cb_pop_front(cb_x, Wt);
        return;
    }

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_sq, Wt);
    if constexpr (variant == 3) {
        // Matmul against a scaler column of 1.0, accumulated over the Wt tiles in dest tile 0.
        mm_init(cb_sq, cb_scaler, cb_out);
        tile_regs_acquire();
        for (uint32_t t = 0; t < Wt; ++t) {
            matmul_tiles(cb_sq, cb_scaler, t, 0, 0);
        }
        pack_dest0(cb_out);
    } else {
        reconfig_data_format(cb_x, cb_sq, cb_x, cb_scaler);
        pack_reconfig_data_format(cb_out);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, enforce_fp32>(cb_sq, cb_scaler, cb_out);
        if constexpr (variant == 4) {
            // Each tile into a fresh dest tile: only the reduction within one tile.
            for (uint32_t t = 0; t < Wt; ++t) {
                tile_regs_acquire();
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, false>(cb_sq, cb_scaler, t, 0, 0);
                pack_dest0(cb_out);
            }
            reduce_uninit<false>();
        } else {
            // V1 / V2: all Wt tiles accumulated into dest tile 0, uninit before the pack as in
            // numeric.h.
            tile_regs_acquire();
            for (uint32_t t = 0; t < Wt; ++t) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, enforce_fp32>(cb_sq, cb_scaler, t, 0, 0);
            }
            reduce_uninit<enforce_fp32>();
            pack_dest0(cb_out);
        }
    }
    cb_pop_front(cb_sq, Wt);
    cb_pop_front(cb_x, Wt);
}
