// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "utils/helpers.h"
#include "utils/validate.h"

#ifndef COMPILE_FOR_TRISC
#error "COMPILE_FOR_TRISC must be defined for Quasar compute (TRISC) builds"
#endif

namespace hal
{

/** @brief Number of compute TRISC threads per Quasar Tensix NEO core. */
inline constexpr std::uint32_t TriscThreadCount = 4u;

/**
 * @brief Selects a Quasar compute TRISC thread within a NEO core.
 *
 * Current resolves to the calling TRISC's NEO-local thread index (COMPILE_FOR_TRISC % 4)
 * at compile time.
 */
enum class Thread : std::uint8_t
{
    T0      = 0,
    T1      = 1,
    T2      = 2,
    T3      = 3,
    Current = 4
};

namespace trisc
{

static_assert(COMPILE_FOR_TRISC >= 0 && COMPILE_FOR_TRISC < 16, "COMPILE_FOR_TRISC must be a Quasar compute processor id in [0, 15]");

/** @brief NEO-local thread index [0, 3] of the TRISC being compiled. */
inline constexpr std::uint32_t CurrentIndex = static_cast<std::uint32_t>(COMPILE_FOR_TRISC) % TriscThreadCount;

/** @brief Concrete Thread enumerator (T0..T3) of the TRISC being compiled. */
inline constexpr Thread Current = static_cast<Thread>(CurrentIndex);

/** @brief Return whether @p thread is a valid Thread selector (T0..T3 or Current). */
inline constexpr bool is_valid(const Thread thread)
{
    return hal::to_underlying(thread) <= hal::to_underlying(Thread::Current);
}

/** @brief Resolve a Thread selector (T0..T3 or Current) to its NEO-local index in [0, 3]. */
inline constexpr std::uint32_t index(const Thread thread)
{
    hal::detail::require(is_valid(thread), "Quasar Thread must be T0..T3 or Current");
    return thread == Thread::Current ? CurrentIndex : hal::to_underlying(thread);
}

} // namespace trisc

} // namespace hal
