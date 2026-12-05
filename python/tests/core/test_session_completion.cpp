/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include <poll.h>
#include <unistd.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../../../src/runtime/runtime_callback_context.hpp"
#include "../../holoscan/core/session_completion.hpp"
#include "../../holoscan/core/session_registry.hpp"

namespace holoscan::python::detail {

// Defined only in this non-installed test. This injects a stored completion record after the
// coordinator settles; it does not simulate or claim coverage of a physical thread-join failure.
class SessionCompletionTestAccess final {
 public:
  static void set_settled_failure(SessionCompletion& completion, std::exception_ptr failure) {
    SessionCompletion::drain_existing();
    ASSERT_TRUE(completion.completed());
    completion.failure_ = std::move(failure);
  }
};

}  // namespace holoscan::python::detail

namespace holoscan::python::test {
namespace {

using namespace std::chrono_literals;

struct CompletionCheckpoint {
  std::mutex mutex;
  std::condition_variable changed;
  bool released{};

  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
};

class CompletionSource final : public Operator<> {
 public:
  explicit CompletionSource(std::shared_ptr<CompletionCheckpoint> checkpoint)
      : checkpoint_(std::move(checkpoint)) {}

  void setup(OperatorSpec&) override {}

  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  expected<void, Error> compute(ExecutionContext& context) override {
    std::unique_lock lock(checkpoint_->mutex);
    checkpoint_->changed.wait(lock, [this] { return checkpoint_->released; });
    context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<CompletionCheckpoint> checkpoint_;
};

struct RetentionWitness {
  std::thread::id released_by;
  std::atomic_bool released{};
};

struct CheckpointRelease {
  std::shared_ptr<CompletionCheckpoint> checkpoint;
  ~CheckpointRelease() { checkpoint->release(); }
};

// REQ: PY-API-041
TEST(SessionCompletion, JoinedOwnershipReturnsToTheInterpreterDrain) {
  using detail::RunSessionReaper;
  using detail::SessionCompletion;

  auto checkpoint = std::make_shared<CompletionCheckpoint>();
  Graph graph{"async-retained-owner"};
  graph.op<CompletionSource>("source", checkpoint);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();

  auto witness = std::make_shared<RetentionWitness>();
  auto node = std::shared_ptr<RunSessionReaper::Node>{
      new RunSessionReaper::Node{run_async(plan), plan}, [witness](RunSessionReaper::Node* owned) {
        delete owned;
        witness->released_by = std::this_thread::get_id();
        witness->released.store(true, std::memory_order_release);
      }};
  const CheckpointRelease release_on_failure{checkpoint};
  auto completion = SessionCompletion::create(node);
  const std::weak_ptr<SessionCompletion> retained = completion;
  // Retain only the kernel event description. It cannot keep the native ownership node alive.
  const int observed_descriptor = ::dup(completion->fileno());
  if (observed_descriptor < 0) {
    checkpoint->release();
    FAIL() << "could not duplicate the completion observation descriptor";
  }
  completion.reset();
  node.reset();
  checkpoint->release();
  pollfd observed{.fd = observed_descriptor, .events = POLLIN, .revents = 0};
  const int ready = ::poll(&observed, 1, 5'000);
  static_cast<void>(::close(observed_descriptor));
  ASSERT_EQ(ready, 1);
  SessionCompletion::drain_existing();

  // Joining has finished, but the control worker must not release the final hosted owner.
  EXPECT_FALSE(witness->released.load(std::memory_order_acquire));
  for (const auto context : {holoscan::detail::RuntimeCallbackContext::kCompute,
                             holoscan::detail::RuntimeCallbackContext::kLifecycle,
                             holoscan::detail::RuntimeCallbackContext::kDispatcher}) {
    const holoscan::detail::RuntimeCallbackContextScope scope{context};
    SessionCompletion::destroy_retired();
    EXPECT_FALSE(witness->released.load(std::memory_order_acquire));
    EXPECT_FALSE(retained.expired());
  }
  completion = retained.lock();
  ASSERT_NE(completion, nullptr);
  completion->result();  // The interpreter-owned completion entry drains retired native owners.
  completion.reset();
  ASSERT_TRUE(witness->released.load(std::memory_order_acquire));
  EXPECT_EQ(witness->released_by, std::this_thread::get_id());
}

// REQ: PY-API-025
// REQ: PY-API-041
TEST(SessionCompletion, JoinedCallbackRootIsReleasedWhileTheSessionRemainsOwned) {
  using detail::RunSessionReaper;
  using detail::SessionCompletion;

  auto checkpoint = std::make_shared<CompletionCheckpoint>();
  Graph graph{"async-callback-root"};
  graph.op<CompletionSource>("source", checkpoint);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto node = std::make_shared<RunSessionReaper::Node>(run_async(plan), plan);
  const CheckpointRelease release_on_failure{checkpoint};
  auto language_owner = std::make_shared<int>(42);
  const std::weak_ptr<int> language_observer = language_owner;
  node->language_state = std::move(language_owner);
  auto completion = SessionCompletion::create(node);
  EXPECT_FALSE(language_observer.expired());
  checkpoint->release();
  pollfd observed{.fd = completion->fileno(), .events = POLLIN, .revents = 0};
  ASSERT_EQ(::poll(&observed, 1, 5'000), 1);
  SessionCompletion::drain_existing();
  EXPECT_FALSE(language_observer.expired());
  completion->result();
  EXPECT_TRUE(language_observer.expired());
  EXPECT_TRUE(node->joined.load(std::memory_order_acquire));
}

// REQ: PY-API-041
// REQ: PY-API-044
TEST(SessionCompletion, StoredFailureRemainsObservableAfterSuccessfulJoin) {
  using detail::RunSessionReaper;
  using detail::SessionCompletion;

  auto checkpoint = std::make_shared<CompletionCheckpoint>();
  Graph graph{"injected-completion-failure"};
  graph.op<CompletionSource>("source", checkpoint);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto node = std::make_shared<RunSessionReaper::Node>(run_async(plan), plan);
  const CheckpointRelease release_on_failure{checkpoint};
  auto completion = SessionCompletion::create(node);
  checkpoint->release();
  pollfd observed{.fd = completion->fileno(), .events = POLLIN, .revents = 0};
  ASSERT_EQ(::poll(&observed, 1, 5'000), 1);
  detail::SessionCompletionTestAccess::set_settled_failure(
      *completion, std::make_exception_ptr(std::runtime_error{"injected completion record"}));
  EXPECT_TRUE(node->joined.load(std::memory_order_acquire));
  for (int attempt = 0; attempt < 2; ++attempt) {
    try {
      completion->result();
      FAIL() << "the stored error was hidden by successful join";
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ(error.what(), "injected completion record");
    }
  }
}

// REQ: PY-API-045
// REQ: PY-API-041
TEST(SessionCompletion, LastCompletionOwnerCanRetireInRuntimeCallbacks) {
  using detail::RunSessionReaper;
  using detail::SessionCompletion;

  auto checkpoint = std::make_shared<CompletionCheckpoint>();
  Graph graph{"completion-last-owner"};
  graph.op<CompletionSource>("source", checkpoint);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto node = detail::own_python_run(run_async(plan), plan);
  const CheckpointRelease release_on_failure{checkpoint};
  auto completion = SessionCompletion::create(node);
  node.reset();
  checkpoint->release();
  pollfd observed{.fd = completion->fileno(), .events = POLLIN, .revents = 0};
  ASSERT_EQ(::poll(&observed, 1, 5'000), 1);
  SessionCompletion::drain_existing();
  completion->result();

  // A private completion handle can outlive its Python session. Dropping it inside another
  // run's callback must defer the native destructor, even though this run has already joined.
  {
    const holoscan::detail::RuntimeCallbackContextScope scope{
        holoscan::detail::RuntimeCallbackContext::kCompute};
    completion.reset();
  }
  EXPECT_TRUE(RunSessionReaper::wait_for_existing_for(5s));
  RunSessionReaper::destroy_retired();
}

}  // namespace
}  // namespace holoscan::python::test
