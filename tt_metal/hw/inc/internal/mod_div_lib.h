// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

inline __attribute__((always_inline)) unsigned int mulsi3(unsigned int a, unsigned int b) { return a * b; }

// Division of a 32-bit value by a compile-time constant d, exact for every n in [0, 2^32).
//
// Granlund & Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994), round-up method:
// for the smallest p with m = ceil(2^(32+p) / d) < 2^32 and m*d - 2^(32+p) <= 2^p, n / d == (n * m) >> (32 + p).
// If no such p exists (m needs 33 bits), the add-indicator form keeps every step in 32 bits.
// This replaces a table of hand-written constants, 12 of which (d = 7, 28, 56, 63, 70, 84, 108, 110, 117, 124,
// 126, 140) returned wrong quotients for large n (from n = 1431655791 for d = 56), and lifts the restriction to
// that table's divisors.
template <uint32_t d>
struct const_divisor_magic {
    static_assert(d != 0, "division by zero");
    static constexpr bool is_pow2 = (d & (d - 1)) == 0;
    static constexpr uint32_t ceil_log2 = [] {
        uint32_t l = 0;
        while ((1ull << l) < d) {
            l++;
        }
        return l;
    }();
    // Even divisors: shift out the trailing zeros first; the odd part then only sees (32 - tz)-bit inputs,
    // which often admits the cheaper short form (e.g. d = 28, 56, 84, 108, 124, 140).
    static constexpr uint32_t tz = [] {
        uint32_t t = 0;
        while (((d >> t) & 1u) == 0) {
            t++;
        }
        return t;
    }();
    static constexpr uint32_t odd = d >> tz;
    static constexpr uint32_t in_bits = 32 - tz;
    // ceil(2^k / odd) for k <= 64 without 128-bit arithmetic.
    static constexpr uint64_t ceil_pow2_div(uint32_t k) {
        uint64_t hi = k > 32 ? (1ull << (k - 32)) : 0;
        if (k <= 32) {
            return ((1ull << k) + odd - 1) / odd;
        }
        uint64_t q = hi / odd, r = hi % odd;
        return (q << 32) + (((r << 32) + odd - 1) / odd);
    }
    // Short form: q = mulhi(n >> tz, m) >> (in_bits + p - 32), with m < 2^32.  Exact for all n < 2^in_bits iff
    // e = m*odd - 2^(in_bits+p) <= 2^p (Granlund & Montgomery round-up condition).
    static constexpr bool short_form_ok(uint32_t p) {
        uint32_t k = in_bits + p;
        uint64_t m = ceil_pow2_div(k);
        if (m >= (1ull << 32)) {
            return false;
        }
        uint64_t md = m * odd;  // < 2^64
        uint64_t pow = k == 64 ? 0 : (1ull << k);
        uint64_t e = md - pow;  // wraps correctly when k == 64
        return e <= (1ull << p);
    }
    static constexpr int32_t short_shift = [] {
        for (uint32_t p = 32 - in_bits; p <= 32; p++) {
            if (short_form_ok(p)) {
                return (int32_t)(in_bits + p - 32);
            }
        }
        return (int32_t)-1;
    }();
    static constexpr uint32_t short_mult = short_shift >= 0 ? (uint32_t)ceil_pow2_div(32 + (uint32_t)short_shift) : 0;
    // Long form (odd part needs a 33-bit multiplier, full 32-bit range): low 32 bits of ceil(2^(32+l)/d).
    static constexpr uint64_t long_mult_full = [] {
        uint64_t q = (1ull << ceil_log2) / d, r = (1ull << ceil_log2) % d;
        return (q << 32) + (((r << 32) + d - 1) / d);
    }();
    static constexpr uint32_t long_mult = (uint32_t)long_mult_full;
};

template <uint32_t d>
inline __attribute__((always_inline)) uint32_t udivsi3_const_divisor(uint32_t n) {
    using M = const_divisor_magic<d>;
    if constexpr (M::is_pow2) {
        return n >> M::ceil_log2;
    } else if constexpr (M::short_shift >= 0) {
        return (uint32_t)(((uint64_t)(n >> M::tz) * M::short_mult) >> 32) >> M::short_shift;
    } else {
        uint32_t t = (uint32_t)(((uint64_t)n * M::long_mult) >> 32);
        return (t + ((n - t) >> 1)) >> (M::ceil_log2 - 1);
    }
}

template <uint32_t d>
inline __attribute__((always_inline)) uint32_t umodsi3_const_divisor(uint32_t a) {
    return a - udivsi3_const_divisor<d>(a) * d;
}
