/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/runtime_tensor_output_reference_control.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <latch>
#include <memory>
#include <string>
#include <thread>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace holoscan::detail::runtime_internal {

struct OutputPoolReferenceControlTestAccess {
  template <typename Pool, typename Observe>
  static Pool* acquire(OutputPoolReferenceControl<Pool>& control, Observe observe) noexcept {
    return control.acquire_impl(observe);
  }

  template <typename Pool>
  static auto& count(OutputPoolReferenceControl<Pool>& control) noexcept {
    return control.in_flight_;
  }
};

namespace {

struct Pool {
  int payload{};
};
using Control = OutputPoolReferenceControl<Pool>;
using Access = OutputPoolReferenceControlTestAccess;
using namespace std::chrono_literals;

void require(bool condition) {
  if (!condition) {
    std::abort();
  }
}

#if defined(__linux__)
bool wait_until_parked(pid_t tid, const std::atomic<std::uint32_t>* count) {
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < deadline) {
    std::ifstream state("/proc/self/task/" + std::to_string(tid) + "/syscall");
    long syscall_number = -1;
    std::uintptr_t address = 0;
    unsigned int operation = 0;
    if (state >> syscall_number >> std::hex >> address >> operation &&
        syscall_number == SYS_futex && address == reinterpret_cast<std::uintptr_t>(count) &&
        (operation & FUTEX_CMD_MASK) == FUTEX_WAIT) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return false;
}

#endif

// The child exits after its assertions; this portable watchdog bounds a broken protocol.
void arm_child_deadline() {
  std::thread([] {
    std::this_thread::sleep_for(5s);
    std::abort();
  }).detach();
}

// Each race runs in a child with a hard deadline: a lost notification fails instead of hanging
// the test runner. The kernel wait observation proves detach is parked on the actual count.
// REQ: TENSOR-STORAGE-018
TEST(OutputPoolReferenceControlTest, LastReleaseWakesParkedDetachAndPublishesPayload) {
#if defined(__linux__)
  // Key setup: park detach on the exact production count while one acquired claim remains.
  ASSERT_EXIT(
      {
        arm_child_deadline();
        Pool pool;
        auto control = std::make_shared<Control>(&pool);
        require(control->acquire() == &pool);
        std::atomic<pid_t> tid{};
        std::atomic<bool> done{};
        std::thread teardown([&] {
          tid.store(static_cast<pid_t>(::syscall(SYS_gettid)));
          control->detach();
          require(pool.payload == 42);
          done.store(true);
        });
        while (tid.load() == 0) {
          std::this_thread::yield();
        }
        require(wait_until_parked(tid.load(), &Access::count(*control)));
        require(!done.load());
        require(control->acquire() == nullptr);
        // Key assertion: final release wakes that waiter and publishes the preceding payload.
        pool.payload = 42;
        control->release();
        teardown.join();
        require(done.load());
        require(Access::count(*control).load() == 0);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
#else
  GTEST_SKIP() << "The parked-waiter probe requires Linux futex/procfs observation";
#endif
}

// REQ: TENSOR-STORAGE-018
TEST(OutputPoolReferenceControlTest, LastReleaseBeforeDetachNeedsNoWake) {
  // Key setup: release the only claim before detach closes admission.
  ASSERT_EXIT(
      {
        arm_child_deadline();
        Pool pool;
        Control control(&pool);
        require(control.acquire() == &pool);
        control.release();
        // Key assertion: detach completes without a subsequent release or wake.
        control.detach();
        require(control.acquire() == nullptr);
        require(Access::count(control).load() == 0);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

// REQ: TENSOR-STORAGE-018
TEST(OutputPoolReferenceControlTest, AdmissionDelayedAcrossDetachRollsBackWithoutPoolAccess) {
  // Key setup: pause admission after its open check, then detach and destroy the pool.
  ASSERT_EXIT(
      {
        arm_child_deadline();
        auto pool = std::make_unique<Pool>();
        auto control = std::make_shared<Control>(pool.get());
        std::latch checked_open(1);
        std::latch resume(1);
        std::thread callback([control, &checked_open, &resume] {
          require(Access::acquire(*control, [&] {
                    checked_open.count_down();
                    resume.wait();
                  }) == nullptr);
          require(Access::count(*control).load() == 0);
        });
        checked_open.wait();
        control->detach();
        pool.reset();
        control.reset();  // The delayed callback alone retains the control, as in production.
        // Key assertion: the callback-retained control rejects access and rolls its claim back.
        resume.count_down();
        callback.join();
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

}  // namespace
}  // namespace holoscan::detail::runtime_internal
