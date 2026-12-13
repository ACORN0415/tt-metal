// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump

// Compare each HAL function with its adjacent reference_ function. Disable
// identical-code folding so both bodies are emitted independently.

//--- codegen.cpp
#include "hal/sync.h"

namespace sync = hal::sync;

// Each mutex is acquired and then released, as around a critical section.

extern "C" __attribute__((noinline, used)) void acquire_release_each_mutex()
{
    sync::mutex::acquire<sync::Mutex::M0>();
    sync::mutex::release<sync::Mutex::M0>();
    sync::mutex::acquire<sync::Mutex::M1>();
    sync::mutex::release<sync::Mutex::M1>();
    sync::mutex::acquire<sync::Mutex::M2>();
    sync::mutex::release<sync::Mutex::M2>();
    sync::mutex::acquire<sync::Mutex::M3>();
    sync::mutex::release<sync::Mutex::M3>();
    sync::mutex::acquire<sync::Mutex::M4>();
    sync::mutex::release<sync::Mutex::M4>();
    sync::mutex::acquire<sync::Mutex::M5>();
    sync::mutex::release<sync::Mutex::M5>();
}

extern "C" __attribute__((noinline, used)) void reference_acquire_release_each_mutex()
{
    TTI_ATGETM(0 /*mutex_index*/);
    TTI_ATRELM(0 /*mutex_index*/);
    TTI_ATGETM(1 /*mutex_index*/);
    TTI_ATRELM(1 /*mutex_index*/);
    TTI_ATGETM(2 /*mutex_index*/);
    TTI_ATRELM(2 /*mutex_index*/);
    TTI_ATGETM(3 /*mutex_index*/);
    TTI_ATRELM(3 /*mutex_index*/);
    TTI_ATGETM(4 /*mutex_index*/);
    TTI_ATRELM(4 /*mutex_index*/);
    TTI_ATGETM(5 /*mutex_index*/);
    TTI_ATRELM(5 /*mutex_index*/);
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    hal::run(sync::mutex::acquire_operation<sync::Mutex::M3>());
    hal::run(sync::mutex::release_operation<sync::Mutex::M3>());
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_ATGETM(3 /*mutex_index*/);
    TTI_ATRELM(3 /*mutex_index*/);
}
