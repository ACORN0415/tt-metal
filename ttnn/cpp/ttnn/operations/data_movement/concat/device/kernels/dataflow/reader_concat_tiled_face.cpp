// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Face-aligned width concat of TILE tensors.
//
// A 32x32 tile is stored as four 16x16 faces (0: top-left, 1: top-right, 2: bottom-left, 3: bottom-right). When
// every input's logical width is a multiple of 16, each 16-column half of an output tile is exactly one half of one
// input tile, so the output tile can be assembled by NoC-reading whole faces (top and bottom) straight into place:
// no untilize/retilize and no per-row CPU copies.  Halves past the logical width are zero-filled.
//
// Runtime args: num_bands, band_start, <input addresses...>, in_wt[num_tensors], half_map[2 * out_wt]
//   half_map entry: 0xFFFFFFFF = zero half, else (tensor << 16) | (tile_in_band << 1) | src_half.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t num_tensors = get_compile_time_arg_val(1);
    constexpr uint32_t out_wt = get_compile_time_arg_val(2);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(3);
    constexpr auto tensor_accessor_args = make_tensor_accessor_args_tuple<num_tensors, 4>();

    const uint32_t num_bands = get_arg_val<uint32_t>(0);
    const uint32_t band_start = get_arg_val<uint32_t>(1);
    constexpr uint32_t addr_base_idx = 2;
    auto tensor_accessors_tuple = make_tensor_accessor_tuple(tensor_accessor_args, addr_base_idx);
    auto accessors = make_abstract_tensor_accessor_wrappers(tensor_accessors_tuple);

    tt_l1_ptr uint32_t* arg_ptr = (tt_l1_ptr uint32_t*)get_arg_addr(addr_base_idx + num_tensors);
    uint32_t wt[num_tensors];
    for (uint32_t i = 0; i < num_tensors; ++i) {
        wt[i] = arg_ptr[i];
    }
    const tt_l1_ptr uint32_t* half_map = arg_ptr + num_tensors;

    DataflowBuffer dfb_out(cb_out);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    Noc noc;
    // The CB holds exactly two bands (2 * out_wt tiles) and each band reserves out_wt tiles, so band b always lands
    // in the same half of the CB as band b-2.  Zero halves sit at fixed positions and nothing else writes them,
    // so they only need filling during the first two bands.
    for (uint32_t b = 0; b < num_bands; ++b) {
        const uint32_t band = band_start + b;
        dfb_out.reserve_back(out_wt);
        const uint32_t l1_band = dfb_out.get_write_ptr();
        for (uint32_t ot = 0; ot < out_wt; ++ot) {
            const uint32_t l1_tile = l1_band + ot * tile_bytes;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t e = half_map[2 * ot + h];
                for (uint32_t fr = 0; fr < 2; ++fr) {  // fr 0: top faces, 1: bottom faces
                    const uint32_t dst = l1_tile + (fr * 2 + h) * face_bytes;
                    if (e == 0xFFFFFFFFu) {
                        if (b < 2) {
                            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                            for (uint32_t k = 0; k < face_bytes / 4; ++k) {
                                z[k] = 0;
                            }
                        }
                        continue;
                    }
                    const uint32_t i = e >> 16;
                    const uint32_t tile = (e >> 1) & 0x7FFF;
                    const uint32_t src_half = e & 1;
                    noc.async_read(
                        accessors[i],
                        CoreLocalMem<uint8_t>(dst),
                        face_bytes,
                        {.page_id = band * wt[i] + tile, .offset_bytes = (fr * 2 + src_half) * face_bytes},
                        {});
                }
            }
        }
        noc.async_read_barrier();
        dfb_out.push_back(out_wt);
    }
}
