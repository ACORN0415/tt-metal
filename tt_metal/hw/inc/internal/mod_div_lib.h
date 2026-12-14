// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

inline __attribute__((always_inline)) unsigned int mulsi3(unsigned int a, unsigned int b) { return a * b; }

inline __attribute__((always_inline)) uint32_t fast_udiv_7(uint32_t n) {
    return (((uint64_t)n * 0x92492493) >> 32) >> 2;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_12(uint32_t n) {
    return (((uint64_t)n * 0xAAAAAAAB) >> 32) >> 3;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_20(uint32_t n) {
    return (((uint64_t)n * 0xCCCCCCCD) >> 32) >> 4;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_28(uint32_t n) {
    return (((uint64_t)n * 0x92492493) >> 32) >> 4;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_48(uint32_t n) {
    return (((uint64_t)n * 0xAAAAAAAB) >> 32) >> 5;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_56(uint32_t n) {
    return (((uint64_t)n * 0x24924925) >> 32) >> 3;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_63(uint32_t n) {
    return (((uint64_t)n * 0x82082083) >> 32) >> 5;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_70(uint32_t n) {
    return (((uint64_t)n * 0xEA0EA0EB) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_72(uint32_t n) {
    return (((uint64_t)n * 0x38E38E39) >> 32) >> 4;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_80(uint32_t n) {
    return (((uint64_t)n * 0xCCCCCCCD) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_84(uint32_t n) {
    return (((uint64_t)n * 0xC30C30C4) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_94(uint32_t n) {
    return (((uint64_t)n * 0xAE4C415D) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_96(uint32_t n) {
    return (((uint64_t)n * 0xAAAAAAAB) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_108(uint32_t n) {
    return (((uint64_t)n * 0x4BDA12F7) >> 32) >> 5;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_110(uint32_t n) {
    return (((uint64_t)n * 0x094F2095) >> 32) >> 2;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_117(uint32_t n) {
    return (((uint64_t)n * 0x8C08C08D) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_120(uint32_t n) {
    return (((uint64_t)n * 0x88888889) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_124(uint32_t n) {
    return (((uint64_t)n * 0x84210843) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_126(uint32_t n) {
    return (((uint64_t)n * 0x82082083) >> 32) >> 6;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_130(uint32_t n) {
    return (((uint64_t)n * 0xFC0FC0FD) >> 32) >> 7;
}

inline __attribute__((always_inline)) uint32_t fast_udiv_140(uint32_t n) {
    return (((uint64_t)n * 0xEA0EA0EB) >> 32) >> 7;
}

// Compile-time magic numbers for division by an arbitrary constant d (Granlund & Montgomery, round-up method).
template <uint32_t d>
struct generic_div_magic {
    static_assert(d != 0, "division by zero");
    static constexpr uint32_t shift = [] {
        uint32_t l = 0;
        while ((1ull << l) < d) {
            l++;
        }
        return l;
    }();
    // ceil(2^(32+shift)/d) is < 2^33; computed without 128-bit math as 2^32*q + ceil(r*2^32/d), q,r = 2^shift divmod d.
    static constexpr uint64_t mult_full = [] {
        uint64_t q = (1ull << shift) / d, r = (1ull << shift) % d;
        return (q << 32) + (((r << 32) + d - 1) / d);
    }();
    static constexpr bool fits_32 = mult_full < (1ull << 32);
    static constexpr uint32_t mult = (uint32_t)mult_full;  // low 32 bits; the 2^32 term is handled by the add-indicator form
};

template <uint32_t d>
inline __attribute__((always_inline)) uint32_t udivsi3_const_divisor(uint32_t n) {
    // Uses embedding style magic number
    // * fixed point 1/12 then shifting.
    // https://web.archive.org/web/20190703172151/http://www.hackersdelight.org/magic.htm
    if constexpr (d == 7) {
        return fast_udiv_7(n);
    } else if constexpr (d == 12) {
        // fast divide for 12 divisor
        return fast_udiv_12(n);
    } else if constexpr (d == 20) {
        // fast divide for 20 divisor
        return fast_udiv_20(n);
    } else if constexpr (d == 28) {
        return fast_udiv_28(n);
    } else if constexpr (d == 48) {
        return fast_udiv_48(n);
    } else if constexpr (d == 56) {
        // fast divide for 56 divisor. Handles Banked L1 address generation for N300
        return fast_udiv_56(n);
    } else if constexpr (d == 63) {
        return fast_udiv_63(n);
    } else if constexpr (d == 70) {
        return fast_udiv_70(n);
    } else if constexpr (d == 72) {
        return fast_udiv_72(n);
    } else if constexpr (d == 80) {
        return fast_udiv_80(n);
    } else if constexpr (d == 84) {
        return fast_udiv_84(n);
    } else if constexpr (d == 94) {
        // fast divide for 94 divisor. Handles Banked L1 address generation for E75
        return fast_udiv_94(n);
    } else if constexpr (d == 96) {
        return fast_udiv_96(n);
    } else if constexpr (d == 108) {
        return fast_udiv_108(n);
    } else if constexpr (d == 110) {
        return fast_udiv_110(n);
    } else if constexpr (d == 117) {
        return fast_udiv_117(n);
    } else if constexpr (d == 120) {
        return fast_udiv_120(n);
    } else if constexpr (d == 124) {
        return fast_udiv_124(n);
    } else if constexpr (d == 126) {
        return fast_udiv_126(n);
    } else if constexpr (d == 130) {
        return fast_udiv_130(n);
    } else if constexpr (d == 140) {
        return fast_udiv_140(n);
    } else if constexpr ((d & (d - 1)) == 0) {
        return n >> generic_div_magic<d>::shift;
    } else if constexpr (generic_div_magic<d>::fits_32) {
        // Any other constant divisor: multiply by ceil(2^(32+l)/d), exact for all 32-bit n.
        return (uint32_t)(((uint64_t)n * generic_div_magic<d>::mult) >> 32) >> generic_div_magic<d>::shift;
    } else {
        // 33-bit multiplier: add-indicator form keeps every step in 32 bits.
        uint32_t t = (uint32_t)(((uint64_t)n * generic_div_magic<d>::mult) >> 32);
        return (t + ((n - t) >> 1)) >> (generic_div_magic<d>::shift - 1);
    }
}
template <uint32_t d>
inline __attribute__((always_inline)) uint32_t umodsi3_const_divisor(uint32_t a) {
    return a - udivsi3_const_divisor<d>(a) * d;
}
