// SPDX-License-Identifier: MIT
// Writer for the ttsim phase 3c spike: copies one tile from a circular buffer to DRAM.
// Written for this repository from the ttnn 0.72.0 kernel API headers; no tt-metal code is copied.
//
// Runtime arg 0: DRAM address of the destination tensor.
// Compile-time arg 0: circular buffer index; args 1...: TensorAccessorArgs of the destination.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();

    const uint32_t tile_bytes = get_tile_size(cb_id);
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);

    cb_wait_front(cb_id, 1);
    noc_async_write(get_read_ptr(cb_id), dst.get_noc_addr(0), tile_bytes);
    noc_async_write_barrier();
    cb_pop_front(cb_id, 1);
}
