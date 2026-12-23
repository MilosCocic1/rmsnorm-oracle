// SPDX-License-Identifier: MIT
// Reader for the ttsim phase 3c spike: copies one tile from DRAM into a circular buffer.
// Written for this repository from the ttnn 0.72.0 kernel API headers; no tt-metal code is copied.
//
// Runtime arg 0: DRAM address of the source tensor.
// Compile-time arg 0: circular buffer index; args 1...: TensorAccessorArgs of the source tensor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();

    const uint32_t tile_bytes = get_tile_size(cb_id);
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);

    cb_reserve_back(cb_id, 1);
    noc_async_read(src.get_noc_addr(0), get_write_ptr(cb_id), tile_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_id, 1);
}
