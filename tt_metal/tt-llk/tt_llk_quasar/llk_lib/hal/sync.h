// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "t6_debug_map.h"
#include "tensix.h"
#include "trisc.h"
#include "utils/helpers.h"
#include "utils/memory_ordering.h"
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

/**
 * @brief Select one of the 32 Quasar local Tensix semaphores.
 *
 * Organized as four banks of eight (S0..S7, S8..S15, S16..S23, S24..S31). Multi-semaphore Tensix
 * operations require every selected semaphore to belong to the same bank of eight.
 */
enum class Semaphore : std::uint8_t
{
    S0  = 0,
    S1  = 1,
    S2  = 2,
    S3  = 3,
    S4  = 4,
    S5  = 5,
    S6  = 6,
    S7  = 7,
    S8  = 8,
    S9  = 9,
    S10 = 10,
    S11 = 11,
    S12 = 12,
    S13 = 13,
    S14 = 14,
    S15 = 15,
    S16 = 16,
    S17 = 17,
    S18 = 18,
    S19 = 19,
    S20 = 20,
    S21 = 21,
    S22 = 22,
    S23 = 23,
    S24 = 24,
    S25 = 25,
    S26 = 26,
    S27 = 27,
    S28 = 28,
    S29 = 29,
    S30 = 30,
    S31 = 31
};

/**
 * @brief Select which RISC MMIO <-> Tensix resource classes TTSync tracks for the calling TRISC.
 *
 * @note GPR-only tracking is omitted because a stalled GPR access can strand untracked shadow CFG writes.
 */
enum class Track : std::uint8_t
{
    All  = 0x00u,
    Cfg  = T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm,
    None = T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGLOBALCFG_bm | T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm
};

/**
 * @brief Quasar TTSync instruction classes for RESOURCEDECL (0..14).
 *
 * MOP- and REPLAY-expanded ops inherit the parent Mop / Replay declaration; Default covers
 * unclassified instructions including barrier ops (STALLWAIT, SEMWAIT, WAIT_TILES, WAIT_FREE).
 */
enum class InstructionClass : std::uint8_t
{
    Default  = 0,
    Atomics  = 1,
    Cfg      = 2,
    Gpr      = 3,
    LdStInd  = 4,
    LoadReg  = 5,
    Mop      = 6,
    Pack     = 7,
    RdCfg    = 8,
    Replay   = 9,
    RvWrCfg  = 10,
    Shadow   = 11,
    StoreReg = 12,
    Unpack   = 13,
    WrCfg    = 14
};

/** @brief 4-bit TTSync resource bitmask declared by RESOURCEDECL. */
enum class Resource : std::uint8_t
{
    None     = 0,
    CfgRead  = 1u << 0,
    CfgWrite = 1u << 1,
    GprRead  = 1u << 2,
    GprWrite = 1u << 3,
    Cfg      = CfgRead | CfgWrite,
    Gpr      = GprRead | GprWrite,
    All      = 0xfu
};

inline constexpr Resource operator|(const Resource lhs, const Resource rhs)
{
    return static_cast<Resource>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr Resource operator&(const Resource lhs, const Resource rhs)
{
    return static_cast<Resource>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

/**
 * @brief Bitmask of Tensix execution units reported by CSR tensix_busy_status (0xBC1).
 *
 * Local flags (Replay..Fpu) report this TRISC's queued and executing work; Global* flags report
 * the union across all four TRISCs in the NEO core (assuming default RawBusyStatus == 0).
 */
enum class BusyUnit : std::uint32_t
{
    None         = 0u,
    Replay       = 1u << 0,
    Mop          = 1u << 1,
    Scalar       = 1u << 2,
    Xmov         = 1u << 3,
    Unpack       = 1u << 4,
    Pack         = 1u << 5,
    Cfg          = 1u << 6,
    Sync         = 1u << 7,
    Tdma         = 1u << 8,
    Sfpu         = 1u << 9,
    Fpu          = 1u << 10,
    GlobalReplay = 1u << 11,
    GlobalMop    = 1u << 12,
    GlobalScalar = 1u << 13,
    GlobalXmov   = 1u << 14,
    GlobalUnpack = 1u << 15,
    GlobalPack   = 1u << 16,
    GlobalCfg    = 1u << 17,
    GlobalSync   = 1u << 18,
    GlobalTdma   = 1u << 19,
    GlobalSfpu   = 1u << 20,
    GlobalFpu    = 1u << 21,
    AllLocal     = 0x0007ffu,
    AllGlobal    = 0x3ff800u,
    All          = 0x3fffffu
};

inline constexpr BusyUnit operator|(const BusyUnit lhs, const BusyUnit rhs)
{
    return static_cast<BusyUnit>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr BusyUnit operator&(const BusyUnit lhs, const BusyUnit rhs)
{
    return static_cast<BusyUnit>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

namespace detail
{

inline constexpr std::uint32_t CoprocessorDoneCheck = 1u;
inline constexpr std::uint32_t MopExpanderDoneCheck = 2u;
inline constexpr std::uint8_t MaxLingerCycles       = 4u;
inline constexpr std::uint32_t SemaphoreCount       = 32u;
inline constexpr std::uint32_t SemaphoreMaxValue    = 15u;

constexpr bool is_valid(const Mutex mutex)
{
    return hal::to_underlying(mutex) <= hal::to_underlying(Mutex::M5);
}

constexpr bool is_valid(const Semaphore semaphore)
{
    return hal::to_underlying(semaphore) < SemaphoreCount;
}

constexpr bool is_valid(const Track tracks)
{
    return tracks == Track::All || tracks == Track::Cfg || tracks == Track::None;
}

constexpr bool is_valid(const InstructionClass instruction_class)
{
    return hal::to_underlying(instruction_class) <= hal::to_underlying(InstructionClass::WrCfg);
}

constexpr bool is_valid(const Resource resources)
{
    return hal::to_underlying(resources) <= hal::to_underlying(Resource::All);
}

constexpr bool is_valid(const BusyUnit units)
{
    const std::uint32_t raw = hal::to_underlying(units);
    return raw != 0u && raw <= hal::to_underlying(BusyUnit::All);
}

constexpr std::uint32_t semaphore_bank(const Semaphore semaphore)
{
    return hal::to_underlying(semaphore) >> 3u;
}

constexpr std::uint32_t semaphore_bit(const Semaphore semaphore)
{
    return 1u << (hal::to_underlying(semaphore) & 7u);
}

struct SemaphoreSelection
{
    std::uint32_t bank;
    std::uint32_t mask;
};

template <Semaphore First, Semaphore... Others>
constexpr SemaphoreSelection semaphore_selection()
{
    static_assert(is_valid(First) && (is_valid(Others) && ...), "Quasar semaphore index must be in [0, 31]");
    static_assert(((semaphore_bank(Others) == semaphore_bank(First)) && ...), "Multi-semaphore operations must select semaphores in the same bank of 8");
    return SemaphoreSelection {semaphore_bank(First), semaphore_bit(First) | (0u | ... | semaphore_bit(Others))};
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

/**
 * @brief Local Tensix semaphore operations across Quasar's 32 banked semaphores (S0..S31).
 *
 * @note Initialize each semaphore with @ref init before posting, getting, or waiting on it; accessing
 *       an uninitialized semaphore raises a hardware semaphore error.
 * @note Tensix SEMPOST/SEMGET execute at issue: ordering them after earlier Tensix engine work requires
 *       a preceding STALLWAIT that blocks the Sync unit.
 */
namespace semaphore
{

/**
 * @brief Encode SEMINIT for same-bank compile-time-selected semaphores without issuing it.
 *
 * @param initial Initial 4-bit count; must satisfy 0 <= initial <= maximum <= 15.
 * @param maximum Maximum 4-bit count; must satisfy 0 <= initial <= maximum <= 15.
 */
template <Semaphore First, Semaphore... Others>
inline constexpr __attribute__((always_inline)) hal::Operation init_operation(const std::uint32_t initial, const std::uint32_t maximum)
{
    constexpr auto sel = detail::semaphore_selection<First, Others...>();
    hal::detail::require(initial <= detail::SemaphoreMaxValue, "SEMINIT initial value must fit in four bits");
    hal::detail::require(maximum <= detail::SemaphoreMaxValue, "SEMINIT maximum value must fit in four bits");
    hal::detail::require(initial <= maximum, "SEMINIT initial value must not exceed the maximum");
    return hal::detail::make_operation(TT_OP_SEMINIT(maximum, initial, sel.bank, sel.mask));
}

/**
 * @brief Initialize same-bank compile-time-selected semaphores through Tensix.
 *
 * @param initial Initial 4-bit count; must satisfy 0 <= initial <= maximum <= 15.
 * @param maximum Maximum 4-bit count; must satisfy 0 <= initial <= maximum <= 15.
 * @note MMIO has no equivalent to SEMINIT.
 */
template <Semaphore First, Semaphore... Others>
inline __attribute__((always_inline)) void init(const std::uint32_t initial, const std::uint32_t maximum)
{
    hal::run(init_operation<First, Others...>(initial, maximum));
}

/** @brief Encode SEMPOST for same-bank compile-time-selected semaphores without issuing it. */
template <Semaphore First, Semaphore... Others>
inline constexpr hal::Operation post_operation()
{
    constexpr auto sel = detail::semaphore_selection<First, Others...>();
    return hal::detail::make_operation(TT_OP_SEMPOST(sel.bank, sel.mask));
}

/**
 * @brief Increment same-bank compile-time-selected semaphores atomically through Tensix.
 *
 * @note If any selected semaphore is already at its SEMINIT maximum, the Sync unit stalls this
 *       Tensix thread's subsequent instructions (not the RISC) until a get makes room.
 */
template <Semaphore First, Semaphore... Others>
inline __attribute__((always_inline)) void post()
{
    hal::detail::run_immediate<post_operation<First, Others...>()>();
}

/** @brief Encode SEMGET for same-bank compile-time-selected semaphores without issuing it. */
template <Semaphore First, Semaphore... Others>
inline constexpr hal::Operation get_operation()
{
    constexpr auto sel = detail::semaphore_selection<First, Others...>();
    return hal::detail::make_operation(TT_OP_SEMGET(sel.bank, sel.mask));
}

/**
 * @brief Decrement same-bank compile-time-selected semaphores atomically through Tensix.
 *
 * @note If any selected semaphore is zero, the Sync unit stalls this Tensix thread's subsequent
 *       instructions (not the RISC) until a post arrives.
 */
template <Semaphore First, Semaphore... Others>
inline __attribute__((always_inline)) void get()
{
    hal::detail::run_immediate<get_operation<First, Others...>()>();
}

/**
 * @brief RISC PC-buffer MMIO semaphore operations (all 32 semaphores addressed directly).
 *
 * @note Posting at the SEMINIT maximum or getting at zero holds the write pending and blocks this
 *       TRISC's next PC-buffer MMIO access until a peer clears the condition.
 */
namespace mmio
{

/** @brief Increment one semaphore atomically through the RISC PC-buffer MMIO window. */
template <Semaphore S>
inline __attribute__((always_inline)) void post()
{
    static_assert(detail::is_valid(S), "Quasar semaphore index must be in [0, 31]");
    ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + hal::to_underlying(S)] = 0u; // LSB clear selects SEMPOST.
}

/** @brief Decrement one semaphore atomically through the RISC PC-buffer MMIO window. */
template <Semaphore S>
inline __attribute__((always_inline)) void get()
{
    static_assert(detail::is_valid(S), "Quasar semaphore index must be in [0, 31]");
    ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + hal::to_underlying(S)] = 1u; // LSB set selects SEMGET.
}

/**
 * @brief Read one semaphore's 4-bit value [0, 15] through the RISC PC-buffer MMIO window.
 *
 * Waits for the read to complete before returning, so back-to-back calls are safe.
 *
 * @note Not ordered after this thread's own queued Tensix SEMPOST/SEMGET instructions; settle with
 *       @ref wait::unit_idle<BusyUnit::Sync>() first (wait::thread_idle() is not sufficient).
 */
template <Semaphore S>
[[nodiscard]] inline __attribute__((always_inline)) std::uint8_t read()
{
    static_assert(detail::is_valid(S), "Quasar semaphore index must be in [0, 31]");
    return static_cast<std::uint8_t>(hal::detail::load_blocking(&ckernel::pc_buf_base[ckernel::PC_BUF_SEMAPHORE_BASE + hal::to_underlying(S)]));
}

} // namespace mmio

} // namespace semaphore

namespace fence
{

/**
 * @brief RISC-V hardware memory fence ordering prior loads/stores before subsequent ones.
 *
 * @note Also invalidates the TRISC L1 read cache. Does not wait for Tensix execution units
 *       (use hal::sync::wait for unit drains).
 */
inline __attribute__((always_inline)) void memory()
{
    asm volatile("fence" ::: "memory");
}

} // namespace fence

namespace wait
{

/**
 * @brief Block the issuing TRISC until its Tensix thread has no instruction in flight (PC buffer).
 *
 * @note Call mop_expander_idle() first if ops are queued behind a long MOP with MOP_CFG/SWITCH_BANK.
 *       Does not commit pending shadow words (hal::cfg::commit_pending_shadow()), drain an RDCFG GPR
 *       write (unit_idle<BusyUnit::Cfg>()), or cover CFGSHIFTMASK's second cycle (hal::cfg::Completion::Wait).
 */
inline __attribute__((always_inline)) void thread_idle()
{
    hal::detail::store_blocking(&ckernel::pc_buf_base[detail::CoprocessorDoneCheck], 0u);
}

/**
 * @brief Block the issuing TRISC until its MOP expander finishes expanding earlier MOPs.
 *
 * Call before reprogramming MOP configuration while a MOP may still be expanding.
 */
inline __attribute__((always_inline)) void mop_expander_idle()
{
    hal::detail::store_blocking(&ckernel::pc_buf_base[detail::MopExpanderDoneCheck], 0u);
}

/**
 * @brief Read CSR tensix_busy_status (0xBC1) after fence::memory().
 *
 * @note Calling fence::memory() also invalidates the TRISC L1 read cache.
 */
[[nodiscard]] inline __attribute__((always_inline)) BusyUnit read_busy_status()
{
    fence::memory();
    std::uint32_t raw;
    asm volatile("csrr %[ret], %[csr]" : [ret] "=r"(raw) : [csr] "i"(static_cast<std::uint16_t>(ckernel::CSR::tensix_busy_status)));
    return static_cast<BusyUnit>(raw);
}

/** @brief Poll CSR tensix_busy_status (0xBC1) until every selected unit is idle. */
template <BusyUnit Units>
inline __attribute__((always_inline)) void unit_idle()
{
    static_assert(detail::is_valid(Units), "BusyUnit mask must be non-zero and fit in bits [21:0]");
    while ((read_busy_status() & Units) != BusyUnit::None)
    {
    }
}

} // namespace wait

namespace ttsync
{

/**
 * @brief Configure TTSync MMIO tracking for the calling TRISC.
 *
 * @note Not ordered by TTSync against in-flight work; drain first (hal::cfg::commit_pending_shadow()
 *       then wait::thread_idle()) when changing tracking mid-kernel.
 */
template <Track Tracks>
inline __attribute__((always_inline)) void set_tracking()
{
    static_assert(detail::is_valid(Tracks), "TTSync Track must be All, Cfg, or None");
    hal::detail::store_blocking(&RISCV_DEBUG_REGS->TENSIX_TRISC_SYNC[hal::trisc::CurrentIndex], hal::to_underlying(Tracks));
}

/**
 * @brief Declare persistent per-thread TTSync resources for one instruction class (RESOURCEDECL).
 *
 * @tparam LingerCycles Number of stall-delay cycles after an MMIO access, in [0, 4].
 * @note MOP/REPLAY expansions inherit their parent class. Consumed at the TRISC->TTSync boundary
 *       (no effect inside MOP or replay buffers), so not exposed as a hal::Operation.
 */
template <InstructionClass Class, Resource Resources, std::uint8_t LingerCycles = 1u>
inline __attribute__((always_inline)) void declare()
{
    static_assert(detail::is_valid(Class), "RESOURCEDECL instruction class must be in [0, 14]");
    static_assert(detail::is_valid(Resources), "RESOURCEDECL resource mask must fit in 4 bits");
    static_assert(LingerCycles <= detail::MaxLingerCycles, "RESOURCEDECL linger cycles must be in [0, 4]");
    constexpr std::uint32_t linger_mask = (1u << LingerCycles) - 1u;
    hal::detail::run_immediate<TT_OP_RESOURCEDECL(linger_mask, hal::to_underlying(Resources), hal::to_underlying(Class))>();
}

} // namespace ttsync

/**
 * @brief Exchange 32-bit values between the four compute TRISCs (hal::Thread::T0..T3) in a NEO core.
 *
 * Reads block until a value arrives; writes backpressure while the peer mailbox is full.
 * Peers must be concrete threads T0..T3 other than the calling TRISC (self-loopback and Thread::Current
 * are rejected at compile time).
 */
namespace mailbox
{

namespace detail
{
template <hal::Thread Peer>
constexpr std::uint8_t peer_index()
{
    static_assert(hal::to_underlying(Peer) < hal::TriscThreadCount, "mailbox peer must be a concrete TRISC (T0..T3)");
    static_assert(Peer != hal::trisc::Current, "mailbox self-loopback is not valid for inter-thread sync");
    return hal::to_underlying(Peer);
}
} // namespace detail

/** @brief Send a value to peer TRISC To, backpressuring while the peer mailbox is full. */
template <hal::Thread To>
inline __attribute__((always_inline)) void write(const std::uint32_t value)
{
    ckernel::mailbox_base[detail::peer_index<To>()][0] = value;
}

/** @brief Take the next value sent by peer TRISC From, blocking until one arrives. */
template <hal::Thread From>
[[nodiscard]] inline __attribute__((always_inline)) std::uint32_t read()
{
    return hal::detail::load_blocking(&ckernel::mailbox_base[detail::peer_index<From>()][0]);
}

/** @brief Return whether peer TRISC From has sent an unread value, without waiting. */
template <hal::Thread From>
[[nodiscard]] inline __attribute__((always_inline)) bool has_data()
{
    return ckernel::mailbox_base[detail::peer_index<From>()][1] > 0;
}

} // namespace mailbox

} // namespace hal::sync
