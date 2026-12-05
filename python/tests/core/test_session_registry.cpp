/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>

#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../../../src/runtime/runtime_test_access.hpp"
#include "../../../src/runtime/runtime_test_controls.hpp"
#include "../../../tests/common/allocation_counter.hpp"
#include "../../holoscan/core/session_registry.hpp"
#include "../../holoscan/core/session_registry_test_access.hpp"

namespace holoscan::detail {
class RuntimeLifecycleProgressTestAccess final {
 public:
  static std::unique_lock<std::mutex> lock(RuntimeLifecycleProgress& progress) {
    return std::unique_lock{progress.mutex_};
  }
};
}  // namespace holoscan::detail

namespace holoscan::python::test {
namespace {

// REQ: PY-API-051
// REQ: PY-API-046
TEST(ProcessRunRegistry, AdmissionSizeOverflowDoesNotChangePendingStarts) {
  using detail::ProcessRunRegistry;
  using detail::ProcessRunRegistryTestAccess;
  auto registry = ProcessRunRegistryTestAccess::make();
  const auto maximum = std::numeric_limits<std::size_t>::max();
  ProcessRunRegistryTestAccess::set_pending_starts_for_overflow_test(*registry, maximum);
  bool rejected{};
  try {
    const ProcessRunRegistry::Admission impossible{*registry};
  } catch (const RuntimeError& error) {
    rejected = true;
    EXPECT_EQ(error.code(), ErrorCode::kResourceExhausted);
  }
  EXPECT_TRUE(rejected);
  EXPECT_EQ(ProcessRunRegistryTestAccess::pending_starts(*registry), maximum);
  ProcessRunRegistryTestAccess::set_pending_starts_for_overflow_test(*registry, 0U);
  registry->close_admission();
  EXPECT_TRUE(registry->stop_and_join().empty());
}

// REQ: PY-API-051
// REQ: PY-API-046
TEST(ProcessRunRegistry, EachAdmissionReserveFailurePrecedesNativeCreationAndSettles) {
  using detail::ProcessRunRegistry;
  using detail::ProcessRunRegistryTestAccess;

  for (const std::size_t successful_reserves : {0U, 1U}) {
    auto registry = ProcessRunRegistryTestAccess::make();
    bool native_creation_admitted{};
    bool failed{};
    try {
      const holoscan::test::ScopedAllocationFailure failure{successful_reserves};
      const ProcessRunRegistry::Admission admitted{*registry};
      native_creation_admitted = true;
    } catch (const std::bad_alloc&) {
      failed = true;
    }
    EXPECT_TRUE(failed) << "reserve index " << successful_reserves;
    EXPECT_FALSE(native_creation_admitted);
    EXPECT_EQ(ProcessRunRegistryTestAccess::pending_starts(*registry), 0U);
    {
      const ProcessRunRegistry::Admission recovered{*registry};
      EXPECT_EQ(ProcessRunRegistryTestAccess::pending_starts(*registry), 1U);
    }
    EXPECT_EQ(ProcessRunRegistryTestAccess::pending_starts(*registry), 0U);
    registry->close_admission();
    EXPECT_TRUE(registry->stop_and_join().empty());
  }
}

// REQ: PY-API-051
// REQ: PY-API-046
TEST(ProcessRunRegistry, OutstandingAdmissionsReserveRegistrationAndSnapshotStorage) {
  using detail::ProcessRunRegistry;
  using detail::ProcessRunRegistryTestAccess;
  constexpr std::size_t count = 4U;
  auto registry = ProcessRunRegistryTestAccess::make();
  std::array<std::optional<ProcessRunRegistry::Admission>, count> admissions;
  for (auto& admission : admissions) {
    admission.emplace(*registry);
  }
  EXPECT_EQ(ProcessRunRegistryTestAccess::pending_starts(*registry), count);
  EXPECT_GE(ProcessRunRegistryTestAccess::registration_capacity(*registry), count);

  std::array<std::shared_ptr<ProcessRunRegistry::Node>, count> nodes;
  for (std::size_t index = 0U; index < count; ++index) {
    Graph graph{"held-admission-" + std::to_string(index)};
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    nodes[index] = detail::own_python_run(run_async(plan), plan);
  }
  std::size_t registration_allocations{};
  {
    const holoscan::test::ScopedAllocationCounter allocations;
    for (std::size_t index = 0U; index < count; ++index) {
      admissions[index]->retain(nodes[index]);
      admissions[index].reset();
    }
    registration_allocations = allocations.count();
  }
  EXPECT_EQ(registration_allocations, 0U);
  registry->close_admission();
  std::vector<std::shared_ptr<ProcessRunRegistry::Node>> pinned;
  std::size_t snapshot_allocations{};
  {
    // Measure only the exact settle/promotion/move block, not native shutdown operations.
    const holoscan::test::ScopedAllocationCounter allocations;
    pinned = ProcessRunRegistryTestAccess::settle_and_pin(*registry);
    snapshot_allocations = allocations.count();
  }
  EXPECT_EQ(snapshot_allocations, 0U);
  ASSERT_EQ(pinned.size(), count);
  for (std::size_t index = 0U; index < count; ++index) {
    EXPECT_EQ(pinned[index], nodes[index]);
    nodes[index]->request_stop();
  }
  for (const auto& node : nodes) {
    node->join();
  }
}

struct PeerStops {
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t running{};
  std::size_t entered{};
  bool timed_out{};
};

class CoordinatedStop final : public Operator<> {
 public:
  explicit CoordinatedStop(std::shared_ptr<PeerStops> peers) : peers_(std::move(peers)) {}
  void setup(OperatorSpec&) override {}
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (!computed_) {
      const std::lock_guard lock(peers_->mutex);
      computed_ = true;
      ++peers_->running;
      peers_->changed.notify_all();
    }
    return {};
  }
  void stop() override {
    std::unique_lock lock(peers_->mutex);
    ++peers_->entered;
    peers_->changed.notify_all();
    if (!peers_->changed.wait_for(
            lock, std::chrono::seconds{5}, [this] { return peers_->entered == 2U; })) {
      peers_->timed_out = true;
    }
  }

 private:
  std::shared_ptr<PeerStops> peers_;
  bool computed_{};
};

// REQ: PY-API-051
// REQ: PY-API-046
TEST(ProcessRunRegistry, EntirePinnedSnapshotReceivesStopBeforeAnyJoin) {
  auto registry = detail::ProcessRunRegistryTestAccess::make();
  auto peers = std::make_shared<PeerStops>();
  std::array<std::shared_ptr<detail::ProcessRunRegistry::Node>, 2> nodes;
  for (std::size_t index = 0U; index < nodes.size(); ++index) {
    detail::ProcessRunRegistry::Admission admitted{*registry};
    Graph graph{"peer-stop-" + std::to_string(index)};
    graph.op<CoordinatedStop>("peer", peers);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    nodes[index] = detail::own_python_run(run_async(plan), plan);
    admitted.retain(nodes[index]);
  }
  bool both_running{};
  {
    std::unique_lock lock(peers->mutex);
    both_running = peers->changed.wait_for(
        lock, std::chrono::seconds{5}, [&] { return peers->running == 2U; });
  }
  registry->close_admission();
  const auto pinned = registry->stop_and_join();
  EXPECT_EQ(pinned.size(), 2U);
  EXPECT_TRUE(both_running);
  EXPECT_EQ(peers->entered, 2U);
  EXPECT_FALSE(peers->timed_out);
  for (const auto& node : pinned) {
    EXPECT_TRUE(node->joined.load(std::memory_order_acquire));
  }
}

// REQ: PY-API-051
// REQ: PY-API-046
TEST(ProcessRunRegistry, ClosureSettlesAStartAdmittedBeforeLateRegistration) {
  using detail::ProcessRunRegistry;
  using detail::ProcessRunRegistryTestAccess;
  using namespace std::chrono_literals;

  auto registry = ProcessRunRegistryTestAccess::make();
  std::optional<ProcessRunRegistry::Admission> admitted;
  admitted.emplace(*registry);
  registry->close_admission();
  EXPECT_THROW(ProcessRunRegistry::Admission{*registry}, RuntimeError);

  std::promise<void> at_settlement;
  auto settlement_entered = at_settlement.get_future();
  bool observer_started{};
  ProcessRunRegistryTestAccess::before_settlement(*registry, [&] {
    observer_started = ProcessRunRegistryTestAccess::observer_started(*registry);
    at_settlement.set_value();
  });
  std::vector<std::shared_ptr<ProcessRunRegistry::Node>> joined;
  std::exception_ptr failure;
  std::jthread closer{[&] {
    try {
      joined = registry->stop_and_join();
    } catch (...) {
      failure = std::current_exception();
    }
  }};

  // The checkpoint executes with the registry lock held immediately before settling starts.
  // Late registration cannot acquire that lock until shutdown enters its condition wait.
  const auto entered = settlement_entered.wait_for(5s);
  Graph graph{"admitted-before-interpreter-exit"};
  const auto plan = compile(graph);
  auto node = detail::own_python_run(run_async(plan), plan);
  admitted->retain(node);
  admitted.reset();
  closer.join();

  EXPECT_TRUE(observer_started);
  EXPECT_EQ(entered, std::future_status::ready);
  EXPECT_EQ(failure, nullptr);
  ASSERT_EQ(joined.size(), 1U);
  EXPECT_EQ(joined.front(), node);
  EXPECT_TRUE(node->joined.load(std::memory_order_acquire));
  EXPECT_NE(node->session.termination(), RunTermination::kRunning);
  EXPECT_THROW(ProcessRunRegistry::Admission{*registry}, RuntimeError);
}

struct ProgressStopGate {
  std::mutex mutex;
  std::condition_variable changed;
  bool computed{};
  bool released{};
  bool timed_out{};
  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
};
class ProgressStop final : public Operator<> {
 public:
  explicit ProgressStop(std::shared_ptr<ProgressStopGate> gate) : gate_(std::move(gate)) {}
  void setup(OperatorSpec&) override {}
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const std::lock_guard lock(gate_->mutex);
    gate_->computed = true;
    gate_->changed.notify_all();
    return {};
  }
  void stop() override {
    std::unique_lock lock(gate_->mutex);
    gate_->timed_out = !gate_->changed.wait_for(
        lock, std::chrono::seconds{10}, [this] { return gate_->released; });
  }

 private:
  std::shared_ptr<ProgressStopGate> gate_;
};

// REQ: PY-API-046
TEST(ProcessRunRegistry, ObserverReportsIndependentActualStopsAndOnlyRemainingRun) {
  using Access = detail::ProcessRunRegistryTestAccess;
  using Snapshot = holoscan::detail::RuntimeLifecycleProgressSnapshot;
  auto registry = Access::make();
  std::array<std::shared_ptr<ProgressStopGate>, 2> gates;
  std::array<std::shared_ptr<detail::ProcessRunRegistry::Node>, 2> nodes;
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    gates[index] = std::make_shared<ProgressStopGate>();
    detail::ProcessRunRegistry::Admission admitted{*registry};
    Graph graph{"reported-stop-" + std::to_string(index)};
    graph.op<ProgressStop>("gate", gates[index]);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    nodes[index] = detail::own_python_run(run_async(plan), plan);
    admitted.retain(nodes[index]);
    std::unique_lock lock(gates[index]->mutex);
    EXPECT_TRUE(gates[index]->changed.wait_for(
        lock, std::chrono::seconds{5}, [&] { return gates[index]->computed; }));
  }
  std::mutex mutex;
  std::condition_variable changed;
  std::array<std::optional<Snapshot>, 2> reports;
  bool remaining{};
  bool later_cycle_armed{};
  std::size_t joined_run_reports{};
  Access::on_report(*registry, [&](std::size_t, const auto* node, auto snapshot) {
    const std::lock_guard lock(mutex);
    // Node1 ends every reporting cycle. Its first acknowledgment after node0 joins arms one
    // whole later cycle; count every node0 report in that cycle, including idle snapshots.
    if (later_cycle_armed && !remaining && node == nodes[0].get())
      ++joined_run_reports;
    if (node == nodes[1].get() && nodes[0]->joined.load(std::memory_order_acquire)) {
      if (later_cycle_armed)
        remaining = true;
      later_cycle_armed = true;
    }
    for (std::size_t index = 0; index < nodes.size(); ++index) {
      if (node == nodes[index].get() && snapshot &&
          snapshot->kind == holoscan::detail::RuntimeLifecycleProgressKind::kUserCallback &&
          snapshot->stage == LifecycleStage::kStop) {
        reports[index] = snapshot;
      }
    }
    changed.notify_all();
  });
  registry->close_admission();
  auto joined = std::async(std::launch::async, [&] { return registry->stop_and_join(); });
  bool both{};
  {
    std::unique_lock lock(mutex);
    both =
        changed.wait_for(lock, std::chrono::seconds{5}, [&] { return reports[0] && reports[1]; });
  }
  gates[0]->release();
  bool only_remaining{};
  {
    std::unique_lock lock(mutex);
    only_remaining = changed.wait_for(lock, std::chrono::seconds{5}, [&] { return remaining; });
  }
  gates[1]->release();
  const auto pinned = joined.get();
  EXPECT_TRUE(both);
  EXPECT_TRUE(only_remaining);
  EXPECT_EQ(joined_run_reports, 0U);
  ASSERT_EQ(pinned.size(), 2U);
  if (!reports[0].has_value()) {
    FAIL() << "Missing first Stop progress report";
  }
  if (!reports[1].has_value()) {
    FAIL() << "Missing second Stop progress report";
  }
  EXPECT_NE(reports[0]->run_generation, reports[1]->run_generation);
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    const auto& report = reports[index];
    if (!report.has_value()) {
      FAIL() << "Missing Stop progress report for node " << index;
    }
    EXPECT_EQ(report->phase, LifecycleTransitionPhase::kShutdownTeardown);
    EXPECT_FALSE(report->resource_index);
    EXPECT_FALSE(gates[index]->timed_out);
    EXPECT_TRUE(nodes[index]->joined.load(std::memory_order_acquire));
    const auto idle = nodes[index]->progress->snapshot();
    if (!idle.has_value()) {
      FAIL() << "Missing idle progress after join";
    }
    EXPECT_EQ(idle->kind, holoscan::detail::RuntimeLifecycleProgressKind::kIdle);
    EXPECT_FALSE(idle->stage);
  }
}

// REQ: PY-API-046
TEST(ProcessRunRegistry, OptionalObserverCreationAndReportingFailuresStillFullyJoin) {
  using Access = detail::ProcessRunRegistryTestAccess;
  for (const bool creation_failure : {true, false}) {
    auto registry = Access::make();
    auto gate = std::make_shared<ProgressStopGate>();
    std::shared_ptr<detail::ProcessRunRegistry::Node> node;
    {
      detail::ProcessRunRegistry::Admission admitted{*registry};
      Graph graph{"secondary-observer-failure"};
      graph.op<ProgressStop>("gate", gate);
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      const auto plan = compile(graph);
      ASSERT_TRUE(plan.ok()) << plan.json();
      node = detail::own_python_run(run_async(plan), plan);
      admitted.retain(node);
    }
    {
      std::unique_lock lock(gate->mutex);
      EXPECT_TRUE(
          gate->changed.wait_for(lock, std::chrono::seconds{5}, [&] { return gate->computed; }));
    }
    std::promise<void> attempted;
    auto attempt = attempted.get_future();
    if (creation_failure) {
      Access::before_observer(*registry, [&] {
        attempted.set_value();
        // The next allocation is the real observer State allocation, not an injected throw.
        holoscan::test::fail_allocation_on_current_thread(0U);
      });
    } else {
      Access::on_report(*registry, [&](std::size_t, const auto*, auto) {
        attempted.set_value();
        throw std::runtime_error{"fixture reporting failure"};
      });
    }
    registry->close_admission();
    auto joined = std::async(std::launch::async, [&] { return registry->stop_and_join(); });
    const auto observed = attempt.wait_for(std::chrono::seconds{5});
    gate->release();
    const auto pinned = joined.get();
    EXPECT_EQ(observed, std::future_status::ready);
    ASSERT_EQ(pinned.size(), 1U);
    EXPECT_TRUE(node->joined.load(std::memory_order_acquire));
    EXPECT_FALSE(gate->timed_out);
  }
}

// REQ: PY-API-046
TEST(ProcessRunRegistry, ProgressAllocationFailureIsOptionalAndForkNeverLocksInheritedRecord) {
  std::shared_ptr<holoscan::detail::RuntimeLifecycleProgress> absent;
  {
    const holoscan::test::ScopedAllocationFailure failure{0U};
    absent = holoscan::detail::make_lifecycle_progress(1U);
  }
  EXPECT_EQ(absent, nullptr);
  Graph graph{"metadata-fork"};
  const auto plan = compile(graph);
  auto session = run_async(plan);
  session.wait();
  const auto progress = holoscan::detail::session_lifecycle_progress(session);
  ASSERT_NE(progress, nullptr);
  std::array<int, 2> descriptors;
  ASSERT_EQ(::pipe(descriptors.data()), 0);
  const auto lock = holoscan::detail::RuntimeLifecycleProgressTestAccess::lock(*progress);
  const pid_t child = ::fork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    ::close(descriptors[0]);
    const char result =
        !progress->snapshot() && !holoscan::detail::session_lifecycle_progress(session) ? 'G' : 'B';
    const auto written = ::write(descriptors[1], &result, 1);
    ::_exit(result == 'G' && written == 1 ? 0 : 1);
  }
  ::close(descriptors[1]);
  pollfd descriptor{descriptors[0], POLLIN, 0};
  const int ready = ::poll(&descriptor, 1, 5000);
  char result{};
  if (ready == 1) {
    const auto received = ::read(descriptors[0], &result, 1);
    if (received != 1)
      result = 'B';
  } else {
    static_cast<void>(::kill(child, SIGKILL));
  }
  int status{};
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  ::close(descriptors[0]);
  EXPECT_EQ(ready, 1);
  EXPECT_EQ(result, 'G');
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

class RegistryIdle final : public Operator<> {
 public:
  void setup(OperatorSpec&) override {}
  Contract contract() const override {
    return Contract{}.trigger(OnClock{.period = std::chrono::milliseconds{1}});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// REQ: PY-API-051
TEST(ProcessRunRegistry, ForkWhileCurrentRegistryMutexHeldCreatesUsableChild) {
  using detail::ProcessRunRegistry;
  auto& registry = ProcessRunRegistry::current();
  Graph graph{"registry-parent"};
  graph.op<RegistryIdle>("idle");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto parent = detail::own_python_run(run_async(plan), plan);
  {
    ProcessRunRegistry::Admission admitted{registry};
    admitted.retain(parent);
  }
  std::array<int, 2> descriptors;
  ASSERT_EQ(::pipe(descriptors.data()), 0);
  // Hold the actual singleton's mutex, not the independent lifecycle-progress mutex. The child
  // must replace inherited process state before admission; it must never unlock this old lock.
  auto lock = detail::ProcessRunRegistryTestAccess::lock(registry);
  const pid_t child = ::fork();
  if (child == 0) {
    ::close(descriptors[0]);
    char result = 'B';
    try {
      auto& fresh = ProcessRunRegistry::current();
      Graph child_graph{"registry-child"};
      const auto child_plan = compile(child_graph);
      auto node = detail::own_python_run(run_async(child_plan), child_plan);
      {
        ProcessRunRegistry::Admission admitted{fresh};
        admitted.retain(node);
      }
      fresh.close_admission();
      const auto retained = fresh.stop_and_join();
      if (&fresh != &registry && retained.size() == 1U && retained.front() == node &&
          node->joined.load(std::memory_order_acquire))
        result = 'G';
    } catch (...) {
      result = 'B';
    }
    const auto written = ::write(descriptors[1], &result, 1);
    ::_exit(result == 'G' && written == 1 ? 0 : 1);
  }
  lock.unlock();
  ::close(descriptors[1]);
  if (child < 0) {
    ::close(descriptors[0]);
    parent->request_stop();
    parent->join();
    FAIL() << "fork failed";
  }
  pollfd descriptor{descriptors[0], POLLIN, 0};
  const int ready = ::poll(&descriptor, 1, 5000);
  char result{};
  if (ready == 1) {
    if (::read(descriptors[0], &result, 1) != 1)
      result = 'B';
  } else {
    static_cast<void>(::kill(child, SIGKILL));
  }
  int status{};
  const auto waited = ::waitpid(child, &status, 0);
  ::close(descriptors[0]);
  EXPECT_EQ(parent->session.termination(), RunTermination::kRunning);
  parent->request_stop();
  parent->join();
  EXPECT_EQ(&ProcessRunRegistry::current(), &registry);
  EXPECT_NO_THROW(registry.require_open());
  EXPECT_EQ(waited, child);
  EXPECT_EQ(ready, 1);
  EXPECT_EQ(result, 'G');
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// REQ: PY-API-046
TEST(ProcessRunRegistry, TerminalUnjoinedReportStopsBeforeSnapshotOwnershipMoves) {
  using Access = detail::ProcessRunRegistryTestAccess;
  using namespace std::chrono_literals;
  for (const bool absent : {false, true}) {
    auto registry = Access::make();
    auto control = std::make_shared<holoscan::detail::RuntimeWaitTestControl>();
    Graph graph{"terminal-held-join"};
    const auto plan =
        holoscan::detail::RuntimeTestPlanAccess::enable_wait_interleaving(compile(graph), control);
    auto node = detail::own_python_run(run_async(plan), plan);
    EXPECT_TRUE(node->session.wait_for(5s));
    EXPECT_NE(node->session.termination(), RunTermination::kRunning);
    if (absent)
      node->progress.reset();
    {
      detail::ProcessRunRegistry::Admission admitted{*registry};
      admitted.retain(node);
    }
    const std::weak_ptr<detail::ProcessRunRegistry::Node> weak = node;
    auto front = std::move(node);
    std::mutex mutex;
    std::condition_variable changed;
    bool report_entered{};
    bool release_report{};
    bool report_timed_out{};
    std::optional<holoscan::detail::RuntimeLifecycleProgressSnapshot> observed;
    Access::on_report(*registry, [&](std::size_t, const auto* retained, auto progress) {
      if (!retained)
        return;
      std::unique_lock lock(mutex);
      observed = progress;
      report_entered = true;
      changed.notify_all();
      report_timed_out = !changed.wait_for(lock, 10s, [&] { return release_report; });
    });
    std::promise<void> at_observer_stop;
    auto stopping = at_observer_stop.get_future();
    Access::before_observer_stop(*registry, [&] { at_observer_stop.set_value(); });
    // Keep the only front until the registry publishes its strong snapshot. The settlement
    // checkpoint runs before pinning, so retain explicitly through the join-owner acknowledgment.
    registry->close_admission();
    auto joined = std::async(std::launch::async, [&] { return registry->stop_and_join(); });
    const bool join_held = control->wait_for_join_owner();
    front.reset();
    bool reported{};
    {
      std::unique_lock lock(mutex);
      reported = changed.wait_for(lock, 5s, [&] { return report_entered; });
    }
    control->release_join_owner();
    const auto stop_entered = stopping.wait_for(5s);
    const auto before_report_release = joined.wait_for(0s);
    const bool still_pinned = !weak.expired();
    {
      const std::lock_guard lock(mutex);
      release_report = true;
      changed.notify_all();
    }
    auto pinned = joined.get();
    EXPECT_TRUE(join_held);
    EXPECT_TRUE(reported);
    EXPECT_EQ(stop_entered, std::future_status::ready);
    EXPECT_EQ(before_report_release, std::future_status::timeout);
    EXPECT_TRUE(still_pinned);
    EXPECT_FALSE(report_timed_out);
    if (absent) {
      EXPECT_FALSE(observed);
    } else {
      ASSERT_TRUE(observed);
      EXPECT_EQ(observed->kind, holoscan::detail::RuntimeLifecycleProgressKind::kIdle);
      EXPECT_FALSE(observed->stage);
    }
    ASSERT_EQ(pinned.size(), 1U);
    EXPECT_TRUE(pinned.front()->joined.load(std::memory_order_acquire));
    pinned.clear();
    EXPECT_TRUE(weak.expired());
  }
}

// REQ: PY-API-046
TEST(ProcessRunRegistry, ReportsAllOutstandingAdmissionsBeforeSettlement) {
  using Access = detail::ProcessRunRegistryTestAccess;
  auto registry = Access::make();
  std::array<std::optional<detail::ProcessRunRegistry::Admission>, 3> admissions;
  for (auto& admission : admissions)
    admission.emplace(*registry);
  std::promise<std::size_t> count;
  auto observed = count.get_future();
  bool recorded{};
  Access::on_report(*registry, [&](std::size_t starts, const auto* node, auto) {
    if (!node && !recorded) {
      recorded = true;
      count.set_value(starts);
    }
  });
  registry->close_admission();
  auto joined = std::async(std::launch::async, [&] { return registry->stop_and_join(); });
  const auto status = observed.wait_for(std::chrono::seconds{5});
  for (auto& admission : admissions)
    admission.reset();
  EXPECT_TRUE(joined.get().empty());
  ASSERT_EQ(status, std::future_status::ready);
  EXPECT_EQ(observed.get(), admissions.size());
}

}  // namespace
}  // namespace holoscan::python::test
