// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
// Shared by the device kernel and the host test: every bank count the old fixed table handled, a set of
// counts it rejected (grids such as 5x6, 3x7), and odd divisors that need the 33-bit multiplier form.
constexpr uint32_t kDivisors[] = {1,  2,  3,  5,  6,  7,  9,  10, 11, 12, 13, 14, 15, 20, 21,  25,  28,  30,  35,
                                  42, 48, 49, 56, 60, 63, 64, 70, 72, 80, 84, 94, 96, 99, 108, 110, 117, 118, 120,
                                  124, 126, 127, 130, 140, 641, 1000, 65537, 0x7fffffff, 0xfffffffb};
