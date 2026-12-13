// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

namespace hal::sync
{

/**
 * @brief Select one of the six Quasar Tensix mutexes.
 *
 * The M0-M5 names are physical indices.
 */
enum class Mutex : std::uint8_t
{
    M0 = 0,
    M1 = 1,
    M2 = 2,
    M3 = 3,
    M4 = 4,
    M5 = 5
};

namespace detail
{
constexpr bool is_valid(const Mutex mutex)
{
    return hal::to_underlying(mutex) <= hal::to_underlying(Mutex::M5);
}
} // namespace detail

namespace mutex
{

/** @brief Encode ATGETM without issuing it. */
template <Mutex M>
inline constexpr hal::Operation acquire_operation()
{
    static_assert(detail::is_valid(M), "Quasar mutex index must be in [0, 5]");
    return hal::detail::make_operation(TT_OP_ATGETM(hal::to_underlying(M)));
}

/**
 * @brief Acquire a compile-time-selected mutex with one immediate ATGETM.
 *
 * @note Re-entrant per thread (non-counted: one ATRELM releases it). Any preceding STALLWAIT must
 *       include STALL_SYNC, or ATGETM can slip past the wait and stall while holding the mutex.
 */
template <Mutex M>
inline __attribute__((always_inline)) void acquire()
{
    hal::detail::run_immediate<acquire_operation<M>()>();
}

/** @brief Encode ATRELM without issuing it. */
template <Mutex M>
inline constexpr hal::Operation release_operation()
{
    static_assert(detail::is_valid(M), "Quasar mutex index must be in [0, 5]");
    return hal::detail::make_operation(TT_OP_ATRELM(hal::to_underlying(M)));
}

/**
 * @brief Release a compile-time-selected mutex with one immediate ATRELM.
 *
 * @note Has no effect if the issuing thread does not currently hold the mutex.
 */
template <Mutex M>
inline __attribute__((always_inline)) void release()
{
    hal::detail::run_immediate<release_operation<M>()>();
}

} // namespace mutex

} // namespace hal::sync
