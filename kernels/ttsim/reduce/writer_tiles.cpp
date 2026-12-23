// SPDX-License-Identifier: MIT
// Writer for ttsim phase 3c (docs/ttsim_phase3c_plan.md): copies n tiles from a circular buffer
// to consecutive pages of a DRAM tensor.
// Written for this repository from the ttnn 0.72.0 headers; no tt-metal code is copied.
//
// Runtime arg 0: DRAM address of the output tensor.
// Compile-time args: 0 cb_out, 1 number of tiles, 2...: TensorAccessorArgs of the output.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t num_tiles = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), dst.get_noc_addr(t), tile_bytes);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
