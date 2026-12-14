// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exercises udivsi3_const_divisor / umodsi3_const_divisor on the device RISC-V.
// For each divisor in kDivisors, divides every input in L1 and writes
//   out[2*i]   = sum of quotients (mod 2^32)  -> checked against the host
//   out[2*i+1] = number of inputs where quotient or remainder disagrees with the hardware divide
#include <cstdint>
#include <utility>
#include "internal/mod_div_lib.h"
#include "experimental/kernel_args.h"

#include "const_divisor_list.h"

template <uint32_t d>
inline void run_one(volatile tt_l1_ptr uint32_t* in, uint32_t n_in, volatile tt_l1_ptr uint32_t* out, uint32_t idx) {
    uint32_t qsum = 0, bad = 0;
    for (uint32_t j = 0; j < n_in; j++) {
        uint32_t n = in[j];
        uint32_t q = udivsi3_const_divisor<d>(n);
        uint32_t r = umodsi3_const_divisor<d>(n);
        qsum += q;
        bad += (q != n / d) | (r != n % d);
    }
    out[2 * idx] = qsum;
    out[2 * idx + 1] = bad;
}

template <size_t... I>
inline void run_all(
    volatile tt_l1_ptr uint32_t* in, uint32_t n_in, volatile tt_l1_ptr uint32_t* out, std::index_sequence<I...>) {
    (run_one<kDivisors[I]>(in, n_in, out, I), ...);
}

void kernel_main() {
    constexpr uint32_t in_addr = get_arg(args::in_addr);
    constexpr uint32_t out_addr = get_arg(args::out_addr);
    uint32_t n_in = get_arg(args::n_in);
    auto in = (volatile tt_l1_ptr uint32_t*)in_addr;
    auto out = (volatile tt_l1_ptr uint32_t*)out_addr;
    run_all(in, n_in, out, std::make_index_sequence<sizeof(kDivisors) / sizeof(kDivisors[0])>{});
}
