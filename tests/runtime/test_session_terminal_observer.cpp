/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "runtime/session_terminal_observer.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;

struct CompletionGate {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered{};
  bool released{};

  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
};

class FiniteObservedSource final : public Operator<> {
 public:
  explicit FiniteObservedSource(std::shared_ptr<CompletionGate> gate) : gate_(std::move(gate)) {}
  void setup(OperatorSpec&) override {}
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    std::unique_lock lock(gate_->mutex);
    gate_->entered = true;
    gate_->changed.notify_all();
    gate_->changed.wait(lock, [&] { return gate_->released; });
    context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<CompletionGate> gate_;
};

class TerminalObserver final : public detail::RunSessionTerminalObserver {
 public:
  void terminal_ready() noexcept override {
    const std::lock_guard lock(mutex);
    ++calls;
    changed.notify_all();
  }
  bool wait() {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] { return calls != 0; });
  }
  std::mutex mutex;
  std::condition_variable changed;
  unsigned calls{};
};

ExecutionPlan observed_plan(const std::shared_ptr<CompletionGate>& gate) {
  Graph graph{"terminal-observer"};
  graph.op<FiniteObservedSource>("source", gate);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  return compile(graph);
}

// REQ: PY-API-041
TEST(SessionTerminalObserver, RegistrationBeforeCompletionDeliversExactlyOnce) {
  auto gate = std::make_shared<CompletionGate>();
  const auto plan = observed_plan(gate);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  auto observer = std::make_shared<TerminalObserver>();
  const auto subscribed = detail::observe_session_terminal(session, observer);
  // Always release the compute checkpoint before an assertion can unwind the strict session owner.
  gate->release();
  ASSERT_TRUE(subscribed);
  EXPECT_TRUE(observer->wait());
  session.wait();
  EXPECT_EQ(observer->calls, 1U);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
}

// REQ: PY-API-041
TEST(SessionTerminalObserver, LateRegistrationAndDuplicateAdmissionAreDeterministic) {
  auto gate = std::make_shared<CompletionGate>();
  gate->release();
  const auto plan = observed_plan(gate);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  session.wait();
  auto observer = std::make_shared<TerminalObserver>();
  ASSERT_TRUE(detail::observe_session_terminal(session, observer));
  EXPECT_EQ(observer->calls, 1U);
  EXPECT_FALSE(detail::observe_session_terminal(session, observer));
  EXPECT_EQ(observer->calls, 1U);
}

}  // namespace
}  // namespace holoscan
