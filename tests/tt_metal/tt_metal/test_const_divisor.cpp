// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <cstdint>
#include <random>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tests/tt_metal/tt_metal/test_kernels/misc/const_divisor_list.h"

using namespace tt;
using namespace tt::tt_metal;

// Runs udivsi3_const_divisor / umodsi3_const_divisor (used for interleaved bank id math) on BRISC for a set of
// divisors and inputs, including values near 2^32 where the previous hand-written constants were wrong.
TEST_F(UnitMeshFixture, ConstDivisorExactOnDevice) {
    const uint32_t base = this->device().allocator()->get_base_allocator_addr(HalMemType::L1);
    constexpr uint32_t kNumDivisors = sizeof(kDivisors) / sizeof(kDivisors[0]);

    std::vector<uint32_t> inputs = {0u, 1u, 2u, 3u, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu,
                                    1431655791u /* first wrong n for the old d=56 constant */, 2253097601u,
                                    3435973841u, 4164816809u};
    for (uint32_t d : kDivisors) {
        for (uint32_t k : {1u, 2u, 1000u, 0xffffffffu / d}) {
            uint64_t m = (uint64_t)d * k;
            for (int64_t delta = -1; delta <= 1; delta++) {
                int64_t v = (int64_t)m + delta;
                if (v >= 0 && v <= 0xffffffffll) {
                    inputs.push_back((uint32_t)v);
                }
            }
        }
    }
    std::mt19937 rng(1234);
    while (inputs.size() < 1024) {
        inputs.push_back(rng());
    }
    const uint32_t in_addr = base;
    const uint32_t out_addr = base + inputs.size() * sizeof(uint32_t);

    auto device_range = distributed::MeshCoordinateRange(this->device().shape());
    const NodeCoord core{0, 0};
    slow_dispatch::WriteToL1(this->device(), core, in_addr, inputs);

    const KernelSpecName K{"const_divisor"};
    KernelSpec kspec{
        .unique_id = K,
        .source = "tests/tt_metal/tt_metal/test_kernels/misc/const_divisor.cpp",
        .compile_time_args = {{"in_addr", in_addr}, {"out_addr", out_addr}},
        .runtime_arg_schema = {.runtime_arg_names = {"n_in"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };
    ProgramSpec spec{
        .name = "const_divisor",
        .kernels = {kspec},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {K}, .target_nodes = core}},
    };
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(this->device(), spec));
    Program& program = workload.get_programs().at(device_range);
    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = K,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(core, {{"n_in", (uint32_t)inputs.size()}}),
    }};
    program.set_program_run_args(params);
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);

    std::vector<uint32_t> out;
    slow_dispatch::ReadFromL1(this->device(), core, out_addr, 2 * kNumDivisors * sizeof(uint32_t), out);
    ASSERT_EQ(out.size(), 2 * kNumDivisors);
    for (uint32_t i = 0; i < kNumDivisors; i++) {
        uint32_t d = kDivisors[i];
        uint32_t expected_qsum = 0;
        for (uint32_t n : inputs) {
            expected_qsum += n / d;
        }
        EXPECT_EQ(out[2 * i], expected_qsum) << "quotient checksum mismatch for d=" << d;
        EXPECT_EQ(out[2 * i + 1], 0u) << "device quotient/remainder disagrees with hardware divide for d=" << d;
    }
}
