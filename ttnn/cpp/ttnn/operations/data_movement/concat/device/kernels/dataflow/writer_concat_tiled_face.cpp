// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes the tiles assembled by reader_concat_tiled_face.cpp to the interleaved output.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t out_wt = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_bands = get_arg_val<uint32_t>(1);
    const uint32_t band_start = get_arg_val<uint32_t>(2);
    const auto s = TensorAccessor(dst_args, dst_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    DataflowBuffer dfb_out(cb_out);
    Noc noc;
    for (uint32_t b = 0; b < num_bands; ++b) {
        const uint32_t first = (band_start + b) * out_wt;
        dfb_out.wait_front(out_wt);
        uint32_t l1 = dfb_out.get_read_ptr();
        for (uint32_t t = 0; t < out_wt; ++t) {
            noc.async_write(CoreLocalMem<uint8_t>(l1), s, tile_bytes, {}, {.page_id = first + t});
            l1 += tile_bytes;
        }
        noc.async_writes_flushed();
        dfb_out.pop_front(out_wt);
    }
    noc.async_write_barrier();
}
