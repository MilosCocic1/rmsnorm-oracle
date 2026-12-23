// SPDX-License-Identifier: MIT
// Compute kernel for the ttsim phase 3c spike: moves one tile from an input circular buffer
// through dest register 0 into an output circular buffer (unpack, copy, pack).
// Written for this repository from the ttnn 0.72.0 kernel API headers; no tt-metal code is copied.
//
// Compile-time arg 0: input circular buffer index; arg 1: output circular buffer index.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_init(cb_in);

    cb_wait_front(cb_in, 1);
    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    tile_regs_commit();

    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_in, 1);
}
