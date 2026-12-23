// SPDX-License-Identifier: MIT
// Reader for ttsim phase 3c (docs/ttsim_phase3c_plan.md): prepares the reduce scaler tile and
// copies the Wt tiles of one tile row of x from DRAM into a circular buffer.
// Written for this repository from the ttnn 0.72.0 headers; no tt-metal code is copied. The
// scaler helper header is included from the wheel unchanged, as the fused rms_norm reader does
// (reader_unary_interleaved_ln.cpp:42, 133-138 at tt-metal v0.72.0).
//
// Runtime arg 0: DRAM address of x.
// Compile-time args: 0 cb_x, 1 cb_scaler, 2 Wt, 3 matmul scaler layout (1) or reduce_tile
// layout (0), 4...: TensorAccessorArgs of x.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t Wt = get_compile_time_arg_val(2);
    constexpr bool matmul_scaler = get_compile_time_arg_val(3) == 1;
    constexpr auto src_args = TensorAccessorArgs<4>();

    if constexpr (matmul_scaler) {
        // 1.0 in column 0 of the tile, as the ttnn.sum reader prepares it.
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
    } else {
        // 1.0 in row 0 of each face, exactly as the fused rms_norm reader prepares it.
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_scaler,
            ckernel::PoolType::SUM,
            ckernel::ReduceDim::REDUCE_ROW,
            dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR,
            /*compute_uses_reduce_tile=*/true>();
    }

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);
    for (uint32_t t = 0; t < Wt; ++t) {
        cb_reserve_back(cb_x, 1);
        noc_async_read(src.get_noc_addr(t), get_write_ptr(cb_x), tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_x, 1);
    }
}
