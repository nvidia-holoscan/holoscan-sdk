/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <holoscan/core/managed_shutdown_signals.hpp>

#include <cerrno>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <system_error>
#include <type_traits>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include <holoscan/core/run_bindings.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/callback_readiness.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>

#include "core/run_bindings_internal.hpp"
#include "essential/fd_readiness_internal.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {

class ExternalReadable final : public Operator<> {
 public:
  explicit ExternalReadable(essential::FDReadinessOptions options = {}) : binding_(options) {}
  static inline std::atomic<unsigned> configured{};
  static inline std::thread::id compute_thread{};
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ExternalReadable::configure);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    compute_thread = std::this_thread::get_id();
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    configured.fetch_add(1, std::memory_order_relaxed);
    return LifecycleStatus::kOk;
  }
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class OperatorReadable final : public Operator<> {
 public:
  static inline int descriptor = -1;
  static inline bool omit_binding{};
  static inline bool duplicate_binding{};
  static inline bool invalid_then_valid{};
  static inline bool foreign_thread{};
  static inline LifecycleStatus foreign_result{};
  static inline unsigned starts{};
  static inline unsigned computes{};
  static inline BindingOrigin configured_origin{};
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalOrOperatorDefault);
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &OperatorReadable::configure)
        .stage(LifecycleStage::kArm, &OperatorReadable::arm)
        .stage(LifecycleStage::kStart, &OperatorReadable::start_capture);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& ctx) override {
    ++computes;
    ctx.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& ctx) noexcept {
    auto origin = ctx.binding_origin(ready_);
    const auto referenced = ctx.binding_origin(ReadableSourceRef{ready_});
    if (!origin || !referenced || *origin != *referenced) {
      return LifecycleStatus::kFatalFailure;
    }
    configured_origin = *origin;
    return LifecycleStatus::kOk;
  }
  LifecycleStatus arm(LifecycleContext& ctx) noexcept {
    if (configured_origin == BindingOrigin::kExternal || omit_binding) {
      return LifecycleStatus::kOk;
    }
    if (foreign_thread) {
      std::thread stranger{
          [&] { foreign_result = binding_.bind(ctx, essential::borrow_fd(descriptor)); }};
      stranger.join();
    }
    if (invalid_then_valid) {
      static_cast<void>(binding_.bind(ctx, essential::borrow_fd(-1)));
    }
    const auto result = binding_.bind(ctx, essential::borrow_fd(descriptor));
    if (duplicate_binding) {
      static_cast<void>(binding_.bind(ctx, essential::borrow_fd(descriptor)));
    }
    // Deliberately ignore failed binds to verify the transaction remains poisoned.
    return invalid_then_valid || duplicate_binding ? LifecycleStatus::kOk : result;
  }
  LifecycleStatus start_capture(LifecycleContext&) noexcept {
    ++starts;
    return LifecycleStatus::kOk;
  }
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class RestartingReadable final : public Operator<> {
 public:
  static inline int first_fd = -1;
  static inline int second_fd = -1;
  static inline unsigned arms{};
  static inline unsigned starts{};
  static inline unsigned calls{};
  static inline LifecycleStage restart_stage{LifecycleStage::kArm};
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kOperator);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &RestartingReadable::arm)
        .stage(LifecycleStage::kStart, &RestartingReadable::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& ctx) override {
    char value{};
    if (read(active_fd_, &value, 1) != 1) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (++calls == 1) {
      auto restart = ctx.request_restart(LifecycleRestartOptions{.from_stage = restart_stage});
      if (!restart) {
        return make_unexpected(std::move(restart.error()));
      }
    } else {
      ctx.request_completion();
    }
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& ctx) noexcept {
    active_fd_ = arms++ == 0 ? first_fd : second_fd;
    return binding_.bind(ctx, essential::borrow_fd(active_fd_));
  }
  LifecycleStatus begin(LifecycleContext&) noexcept {
    ++starts;
    return LifecycleStatus::kOk;
  }
  int active_fd_ = -1;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class ExtraDeclarationsReadable final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.readable_source(unused_, "unused");
    unused_binding_.declare(spec, unused_, BindingSupply::kExternalRequired);
    spec.readable_source(ready_, "ready");
    ready_binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& ctx) override {
    ctx.request_completion();
    return {};
  }

 private:
  ReadableSource unused_;
  ReadableSource ready_;
  essential::FDReadinessBinding unused_binding_;
  essential::FDReadinessBinding ready_binding_;
};

class Pipe {
 public:
  explicit Pipe(bool nonblocking = true) {
    if (pipe2(fds_.data(), O_CLOEXEC | (nonblocking ? O_NONBLOCK : 0)) != 0) {
      throw std::system_error(errno, std::generic_category());
    }
  }
  ~Pipe() {
    close(fds_[0]);
    close(fds_[1]);
  }
  Pipe(const Pipe&) = delete;
  Pipe& operator=(const Pipe&) = delete;
  int read_fd() const { return fds_[0]; }
  int write_fd() const { return fds_[1]; }
  void close_read() { close(std::exchange(fds_[0], -1)); }
  void close_write() { close(std::exchange(fds_[1], -1)); }

 private:
  std::array<int, 2> fds_{};
};

struct CreatedDefaultFd {
  CreatedDefaultFd() { ++constructions; }
  static inline unsigned constructions{};
  Pipe pipe;
};

class OriginBeforeConstruction final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalOrOperatorDefault);
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &OriginBeforeConstruction::configure)
        .stage(LifecycleStage::kArm, &OriginBeforeConstruction::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    const auto origin = context.binding_origin(ready_);
    if (!origin)
      return LifecycleStatus::kFatalFailure;
    external_ = *origin == BindingOrigin::kExternal;
    if (external_)
      return LifecycleStatus::kOk;
    // This allocation opens the default pipe, so the origin branch must precede it.
    try {
      default_ = std::make_unique<CreatedDefaultFd>();
    } catch (...) {
      return LifecycleStatus::kFatalFailure;
    }
    return write(default_->pipe.write_fd(), "d", 1U) == 1 ? LifecycleStatus::kOk
                                                          : LifecycleStatus::kFatalFailure;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return external_ ? LifecycleStatus::kOk
                     : binding_.bind(context, essential::borrow_fd(default_->pipe.read_fd()));
  }
  bool external_{};
  std::unique_ptr<CreatedDefaultFd> default_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-089
TEST(RunBindings, ExternalOriginSkipsDefaultResourceConstructionBeforeArm) {
  CreatedDefaultFd::constructions = 0U;
  Graph graph{"origin-before-default"};
  const auto op = graph.op<OriginBeforeConstruction>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const Pipe external;
  ASSERT_EQ(write(external.write_fd(), "e", 1U), 1);
  for (const bool overridden : {true, false}) {
    RunBindings bindings;
    if (overridden)
      ASSERT_TRUE(essential::bind_fd(bindings,
                                     select_source<ReadableSource>(op, "ready"),
                                     essential::borrow_fd(external.read_fd())));
    auto session = overridden ? run_async(plan, std::move(bindings)) : run_async(plan);
    const bool finished = session.wait_for(std::chrono::seconds{5});
    if (!finished)
      session.request_stop();
    session.wait();
    ASSERT_TRUE(finished);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    // Key assertion: external override allocates no default object/pipe; the control creates one.
    EXPECT_EQ(CreatedDefaultFd::constructions, overridden ? 0U : 1U);
  }
}

// REQ: OPERATOR-089
// REQ: COMPILE-002
TEST(RunBindings, OnlyTheAdvancedFdPolicyChangesGraphAndPlanIdentity) {
  const auto make_plan = [](essential::FDReadinessOptions options) {
    Graph graph{"fd-policy-identity"};
    graph.op<ExternalReadable>("reader", options);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    return compile(graph);
  };
  const auto omitted = make_plan({});
  const auto strict =
      make_plan({.consumption = essential::FDConsumptionPolicy::kNonblockingDescriptor});
  const auto advanced =
      make_plan({.consumption = essential::FDConsumptionPolicy::kNonblockingOperations});
  ASSERT_TRUE(omitted.ok());
  ASSERT_TRUE(strict.ok());
  ASSERT_TRUE(advanced.ok());
  EXPECT_EQ(omitted.graph_hash(), strict.graph_hash());
  EXPECT_EQ(omitted.json(), strict.json());
  EXPECT_NE(strict.graph_hash(), advanced.graph_hash());
  EXPECT_NE(strict.digest(), advanced.digest());
}

struct StartGateProbe {
  std::mutex mutex;
  std::condition_variable changed;
  unsigned starts{};
  bool held{};
  bool release{};
  std::atomic_bool enabled{};
  std::atomic_bool computed_early{};
  std::atomic<unsigned> computes{};
  std::array<char, 2> values{};
};

class StartGatedReadable final : public Operator<> {
 public:
  StartGatedReadable(std::shared_ptr<StartGateProbe> probe, int fd, unsigned index)
      : probe_(std::move(probe)), fd_(fd), index_(index) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
    spec.lifecycle().stage(LifecycleStage::kStart, &StartGatedReadable::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (!probe_->enabled.load())
      probe_->computed_early = true;
    if (read(fd_, &probe_->values[index_], 1) != 1)
      return make_unexpected(Error{ErrorCode::kFailure});
    if (++probe_->computes == 2U)
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus begin(LifecycleContext&) noexcept {
    std::unique_lock lock{probe_->mutex};
    if (++probe_->starts == 2U) {
      probe_->held = true;
      probe_->changed.notify_all();
      if (!probe_->changed.wait_for(lock, std::chrono::seconds{5}, [&] { return probe_->release; }))
        return LifecycleStatus::kFatalFailure;
      probe_->enabled = true;
    }
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<StartGateProbe> probe_;
  int fd_;
  unsigned index_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-077
// REQ: OPERATOR-089
// REQ: RUNTIME-106
TEST(RunBindings, PreloadedDescriptorsWaitForEveryStartBeforeComputeInBothModes) {
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const auto probe = std::make_shared<StartGateProbe>();
    const Pipe first;
    const Pipe second;
    Graph graph{"fd-global-start-barrier"};
    const auto one = graph.op<StartGatedReadable>("first", probe, first.read_fd(), 0U);
    const auto two = graph.op<StartGatedReadable>("second", probe, second.read_fd(), 1U);
    graph.partition("first-worker").add(one);
    graph.partition("second-worker").add(two);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.deployment.bind_thread_placement("first-worker", ThreadPlacement{.wake_mode = mode});
    options.deployment.bind_thread_placement("second-worker", ThreadPlacement{.wake_mode = mode});
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(one, "ready"),
                                   essential::borrow_fd(first.read_fd())));
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(two, "ready"),
                                   essential::borrow_fd(second.read_fd())));
    ASSERT_EQ(write(first.write_fd(), "a", 1), 1);
    ASSERT_EQ(write(second.write_fd(), "b", 1), 1);
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    auto session = run_async(detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters),
                             std::move(bindings));
    bool held{};
    {
      std::unique_lock lock{probe->mutex};
      held = probe->changed.wait_for(lock, std::chrono::seconds{5}, [&] { return probe->held; });
      EXPECT_EQ(probe->computes.load(), 0U);
      EXPECT_FALSE(probe->enabled.load());
      probe->release = true;
      probe->changed.notify_all();
    }
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(held);
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_FALSE(probe->computed_early.load());
    EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kExternalWaitOwners)],
              mode == WakeMode::kSleepingWaitset ? 2U : 0U);
    EXPECT_EQ(probe->starts, 2U);
    EXPECT_EQ(probe->computes.load(), 2U);
    EXPECT_EQ(probe->values, (std::array{'a', 'b'}));
  }
}

enum class FdRollbackCase { kArmFailure, kStartFailure, kReusedIntegerStartFailure };
struct FdRollbackProbe {
  FdRollbackCase mode{};
  int original{-1};
  int replacement{-1};
  int reused{-1};
  std::array<unsigned, 3> arms{};
  std::array<unsigned, 3> starts{};
  std::array<unsigned, 3> destroyed{};
  std::array<char, 2> values{};
  unsigned computes{};
  bool candidate_released_before_restored_compute{};
  ~FdRollbackProbe() {
    if (reused >= 0)
      close(reused);
  }
};
struct FdAttachmentLifetime {
  std::shared_ptr<FdRollbackProbe> probe;
  unsigned phase{};
  ~FdAttachmentLifetime() { ++probe->destroyed[phase]; }
};

class RollbackReadable final : public Operator<> {
 public:
  explicit RollbackReadable(std::shared_ptr<FdRollbackProbe> probe) : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kOperator);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &RollbackReadable::arm)
        .stage(LifecycleStage::kStart, &RollbackReadable::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (probe_->computes >= probe_->values.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    if (read(active_fd_, &probe_->values[probe_->computes], 1) != 1)
      return make_unexpected(Error{ErrorCode::kFailure});
    if (++probe_->computes == 1U) {
      const auto result =
          context.request_restart(LifecycleRestartOptions{.from_stage = LifecycleStage::kArm});
      if (!result)
        return make_unexpected(result.error());
    } else {
      probe_->candidate_released_before_restored_compute = probe_->destroyed[1] == 1U;
      context.request_completion();
    }
    return {};
  }

 private:
  static unsigned phase(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward)
      return 1U;
    if (context.transition_phase() == LifecycleTransitionPhase::kRestoreOld)
      return 2U;
    return 0U;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    const unsigned index = phase(context);
    ++probe_->arms[index];
    active_fd_ = index == 1U ? probe_->replacement : probe_->original;
    if (probe_->mode == FdRollbackCase::kReusedIntegerStartFailure && index != 2U) {
      if (index == 1U && dup2(probe_->replacement, probe_->reused) != probe_->reused)
        return LifecycleStatus::kFatalFailure;
      active_fd_ = probe_->reused;
    }
    auto lifetime = std::make_shared<FdAttachmentLifetime>();
    lifetime->probe = probe_;
    lifetime->phase = index;
    if (!essential::detail::FdReadinessAccess::bind(
            binding_, context, active_fd_, std::move(lifetime)))
      return LifecycleStatus::kFatalFailure;
    if (index == 1U && probe_->mode == FdRollbackCase::kArmFailure)
      static_cast<void>(binding_.bind(context, essential::borrow_fd(-1)));
    // Ignore the rejected second attachment: the Arm transaction must remain poisoned.
    return LifecycleStatus::kOk;
  }
  LifecycleStatus begin(LifecycleContext& context) noexcept {
    const unsigned index = phase(context);
    ++probe_->starts[index];
    return index == 1U ? LifecycleStatus::kFatalFailure : LifecycleStatus::kOk;
  }
  std::shared_ptr<FdRollbackProbe> probe_;
  int active_fd_{-1};
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-089
TEST(RunBindings, FailedArmAndStartRestoreOldCaptureAndDisposeCandidateWithReusedFd) {
  for (const auto mode : {FdRollbackCase::kArmFailure,
                          FdRollbackCase::kStartFailure,
                          FdRollbackCase::kReusedIntegerStartFailure}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const Pipe first;
    const Pipe second;
    ASSERT_EQ(write(first.write_fd(), "ab", 2), 2);
    ASSERT_EQ(write(second.write_fd(), "z", 1), 1);
    const auto probe = std::make_shared<FdRollbackProbe>();
    probe->mode = mode;
    probe->original = first.read_fd();
    probe->replacement = second.read_fd();
    probe->reused = dup(first.read_fd());
    ASSERT_GE(probe->reused, 0);
    Graph graph{"fd-rollback"};
    const auto reader = graph.op<RollbackReadable>("reader", probe);
    graph.lifecycle().allow_self_restart(reader);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 4U,
                                                                 .max_pending_transactions = 4U,
                                                                 .max_receipts = 8U,
                                                                 .max_fenced_operators = 8U,
                                                                 .max_candidate_generations = 8U,
                                                                 .max_events = 64U,
                                                                 .max_audit_records = 16U,
                                                                 .max_quiesce_records = 16U,
                                                                 .max_rollback_records = 32U};
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(probe->computes, 2U);
    EXPECT_EQ(probe->values, (std::array{'a', 'b'}));
    EXPECT_EQ(probe->arms, (std::array{1U, 1U, 1U}));
    EXPECT_EQ(probe->starts, (std::array{1U, mode == FdRollbackCase::kArmFailure ? 0U : 1U, 1U}));
    EXPECT_EQ(probe->destroyed, (std::array{1U, 1U, 1U}));
    EXPECT_TRUE(probe->candidate_released_before_restored_compute);
    char remaining{};
    ASSERT_EQ(read(second.read_fd(), &remaining, 1), 1);
    EXPECT_EQ(remaining, 'z');
    ASSERT_EQ(session.diagnostics().size(), 1U);
    EXPECT_EQ(session.diagnostics()[0].severity, DiagnosticSeverity::kWarning);
  }
}

// Source-private instrumentation wraps the real FD observer. No public synchronization counters.
class ObservedAttachment final : public detail::RunReadinessAttachment {
 public:
  explicit ObservedAttachment(std::shared_ptr<detail::RunReadinessAttachment> inner,
                              bool hold_before_wait = false, unsigned spurious_observations = 0U)
      : inner_(std::move(inner)),
        hold_before_wait_(hold_before_wait),
        spurious_observations_(spurious_observations) {}
  expected<bool, Error> observe() const noexcept override {
    const auto caller = std::this_thread::get_id();
    if (observations++ == 0U) {
      observer = caller;
    }
    same_owner = same_owner && observer == caller;
    if (observations <= spurious_observations_) {
      return true;
    }
    return inner_->observe();
  }
  int wait_descriptor() const noexcept override {
    if (hold_before_wait_) {
      std::unique_lock lock(mutex_);
      before_wait_ = true;
      cv_.notify_all();
      cv_.wait(lock, [this] { return released_; });
    }
    return inner_->wait_descriptor();
  }
  bool await_wait_inventory() {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds{5}, [this] { return before_wait_; });
  }
  void release() {
    const std::lock_guard lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }
  mutable std::thread::id observer{};
  mutable unsigned observations{};
  mutable bool same_owner{true};

 private:
  std::shared_ptr<detail::RunReadinessAttachment> inner_;
  bool hold_before_wait_;
  unsigned spurious_observations_;
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable bool before_wait_{};
  bool released_{};
};

std::shared_ptr<ObservedAttachment> instrument(RunBindings& bindings, bool hold = false,
                                               unsigned spurious_observations = 0U) {
  auto state = detail::RunBindingsAccess::consume(bindings);
  if (!state || (*state)->sources.size() != 1U) {
    return {};
  }
  const auto& entry = (*state)->sources.front();
  auto probe = std::make_shared<ObservedAttachment>(entry.attachment, hold, spurious_observations);
  bindings = RunBindings{};
  if (!detail::RunBindingsAccess::stage(
          bindings, entry.selection, probe, ReadinessBindingFamily::kFD)) {
    return {};
  }
  return probe;
}

static_assert(!std::is_copy_constructible_v<RunBindings>);
static_assert(std::is_nothrow_move_constructible_v<RunBindings>);
static_assert(!std::is_convertible_v<essential::BorrowedFD, int>);

// Observe completed application reads, including busy placement that never asks for a wait FD.
class FdOutcomeCheckpoint final {
 public:
  void publish(unsigned computes, unsigned empty_reads) {
    const std::lock_guard lock{mutex_};
    computes_ = computes;
    empty_reads_ = empty_reads;
    changed_.notify_all();
  }
  bool wait_empty(unsigned count) {
    std::unique_lock lock{mutex_};
    return changed_.wait_for(lock, std::chrono::seconds{5}, [&] { return empty_reads_ >= count; });
  }
  bool wait_computes(unsigned count) {
    std::unique_lock lock{mutex_};
    return changed_.wait_for(lock, std::chrono::seconds{5}, [&] { return computes_ >= count; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  unsigned computes_{};
  unsigned empty_reads_{};
};

class FdOutcomeReader final : public Operator<> {
 public:
  static inline essential::FDHangupPolicy hangup{essential::FDHangupPolicy::kReadable};
  static inline int descriptor = -1;
  static inline bool consume = true;
  static inline unsigned completion_count = 1U;
  static inline std::shared_ptr<FdOutcomeCheckpoint> checkpoint;
  static inline unsigned computes{};
  static inline unsigned empty_reads{};
  static inline unsigned eof_reads{};
  static inline char value{};

  static void reset() {
    descriptor = -1;
    consume = true;
    completion_count = 1U;
    checkpoint.reset();
    computes = empty_reads = eof_reads = 0U;
    value = 0;
    hangup = essential::FDHangupPolicy::kReadable;
  }
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++computes;
    if (consume) {
      const auto count = read(descriptor, &value, 1);
      if (count < 0) {
        if (errno != EAGAIN)
          return make_unexpected(Error{ErrorCode::kFailure});
        ++empty_reads;
        if (checkpoint)
          checkpoint->publish(computes, empty_reads);
        return {};
      }
      if (count == 0)
        ++eof_reads;
    }
    if (checkpoint)
      checkpoint->publish(computes, empty_reads);
    if (completion_count != 0U && computes == completion_count)
      context.request_completion();
    return {};
  }

 private:
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{{.hangup = hangup}};
};

// REQ: OPERATOR-089
TEST(RunBindings, GenericEofAndFatalHangupRemainDistinctInBothWaitModes) {
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    for (const auto policy :
         {essential::FDHangupPolicy::kReadable, essential::FDHangupPolicy::kFail}) {
      FdOutcomeReader::reset();
      FdOutcomeReader::hangup = policy;
      Graph graph{"fd-hangup"};
      const auto reader = graph.op<FdOutcomeReader>("reader");
      graph.partition("worker").add(reader);
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      CompileOptions options;
      options.deployment.bind_thread_placement("worker", ThreadPlacement{.wake_mode = mode});
      const auto plan = compile(graph, options);
      ASSERT_TRUE(plan.ok()) << plan.json();
      Pipe pipe;
      FdOutcomeReader::descriptor = pipe.read_fd();
      RunBindings bindings;
      ASSERT_TRUE(essential::bind_fd(bindings,
                                     select_source<ReadableSource>(reader, "ready"),
                                     essential::borrow_fd(pipe.read_fd())));
      pipe.close_write();
      auto session = run_async(plan, std::move(bindings));
      const bool terminal = session.wait_for(std::chrono::seconds{5});
      if (!terminal)
        session.request_stop();
      session.wait();
      EXPECT_TRUE(terminal);
      const bool fatal = policy == essential::FDHangupPolicy::kFail;
      EXPECT_EQ(session.termination(),
                fatal ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
      EXPECT_EQ(FdOutcomeReader::computes, fatal ? 0U : 1U);
      EXPECT_EQ(FdOutcomeReader::eof_reads, fatal ? 0U : 1U);
      EXPECT_EQ(FdOutcomeReader::empty_reads, 0U);
      if (fatal) {
        const auto report = format_diagnostics(session.diagnostics(), plan.graph());
        EXPECT_NE(report.find("FD POLLHUP"), std::string::npos) << report;
        EXPECT_NE(report.find("reader"), std::string::npos) << report;
      }
    }
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, NativePollErrorFailsWithoutADataWitness) {
  FdOutcomeReader::reset();
  Graph graph{"fd-poll-error"};
  const auto reader = graph.op<FdOutcomeReader>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  Pipe pipe;
  RunBindings bindings;
  // A pipe writer with no readers reports POLLERR regardless of requested POLLIN interest.
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.write_fd())));
  pipe.close_read();
  auto session = run_async(plan, std::move(bindings));
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(FdOutcomeReader::computes, 0U);
  const auto report = format_diagnostics(session.diagnostics(), plan.graph());
  EXPECT_NE(report.find("FD POLLERR"), std::string::npos) << report;
  EXPECT_NE(report.find("reader"), std::string::npos) << report;
}

// REQ: OPERATOR-089
TEST(RunBindings, SpuriousObservationReturnsCreditParksAndAcceptsLaterData) {
  FdOutcomeReader::reset();
  FdOutcomeReader::completion_count = 2U;
  Graph graph{"fd-spurious"};
  const auto reader = graph.op<FdOutcomeReader>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  FdOutcomeReader::descriptor = pipe.read_fd();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.read_fd())));
  auto probe = instrument(bindings, true, 1U);
  ASSERT_NE(probe, nullptr);
  auto session = run_async(plan, std::move(bindings));
  const bool idle = probe->await_wait_inventory();
  const char value = 'r';
  const auto written = write(pipe.write_fd(), &value, 1);
  probe->release();
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(idle);
  EXPECT_EQ(written, 1);
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(FdOutcomeReader::computes, 2U);
  EXPECT_EQ(FdOutcomeReader::empty_reads, 1U);
  EXPECT_EQ(FdOutcomeReader::value, value);
}

// REQ: OPERATOR-089
TEST(RunBindings, RepeatedSpuriousObservationsPreserveCreditUntilLaterDataInBothWaitModes) {
  constexpr unsigned kEmptyReads = 3U;
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    FdOutcomeReader::reset();
    FdOutcomeReader::completion_count = kEmptyReads + 1U;
    auto checkpoint = std::make_shared<FdOutcomeCheckpoint>();
    FdOutcomeReader::checkpoint = checkpoint;
    Graph graph{"fd-repeated-spurious"};
    const auto reader = graph.op<FdOutcomeReader>("reader");
    graph.partition("worker").add(reader);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.deployment.bind_thread_placement("worker", ThreadPlacement{.wake_mode = mode});
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const Pipe pipe;
    FdOutcomeReader::descriptor = pipe.read_fd();
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(reader, "ready"),
                                   essential::borrow_fd(pipe.read_fd())));
    auto probe = instrument(bindings, false, kEmptyReads);
    ASSERT_NE(probe, nullptr);
    auto session = run_async(plan, std::move(bindings));
    const bool empty_finished = checkpoint->wait_empty(kEmptyReads);
    const char sent = 'r';
    const auto written = write(pipe.write_fd(), &sent, 1);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(empty_finished);
    EXPECT_EQ(written, 1);
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(FdOutcomeReader::empty_reads, kEmptyReads);
    EXPECT_EQ(FdOutcomeReader::computes, kEmptyReads + 1U);
    EXPECT_EQ(FdOutcomeReader::value, sent);
    EXPECT_TRUE(probe->same_owner);
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, PersistentUnreadLevelRetiresEachActivationWithoutObserverConsumption) {
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    FdOutcomeReader::reset();
    FdOutcomeReader::consume = false;
    FdOutcomeReader::completion_count = 3U;
    Graph graph{"fd-persistent-level"};
    const auto reader = graph.op<FdOutcomeReader>("reader");
    graph.partition("worker").add(reader);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.deployment.bind_thread_placement("worker", ThreadPlacement{.wake_mode = mode});
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const Pipe pipe;
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(reader, "ready"),
                                   essential::borrow_fd(pipe.read_fd())));
    const char sent = 'p';
    ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
    auto session = run_async(plan, std::move(bindings));
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(FdOutcomeReader::computes, 3U);
    char received{};
    ASSERT_EQ(read(pipe.read_fd(), &received, 1), 1);
    EXPECT_EQ(received, sent);
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, SustainedUnreadLevelStopsExternallyAndPreservesTheByteInBothWaitModes) {
  constexpr unsigned kCheckpointComputes = 8U;
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    FdOutcomeReader::reset();
    FdOutcomeReader::consume = false;
    FdOutcomeReader::completion_count = 0U;  // Only the external controller may complete this run.
    auto checkpoint = std::make_shared<FdOutcomeCheckpoint>();
    FdOutcomeReader::checkpoint = checkpoint;
    Graph graph{"fd-unread-external-stop"};
    const auto reader = graph.op<FdOutcomeReader>("reader");
    graph.partition("worker").add(reader);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.deployment.bind_thread_placement("worker", ThreadPlacement{.wake_mode = mode});
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const Pipe pipe;
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(reader, "ready"),
                                   essential::borrow_fd(pipe.read_fd())));
    const char sent = 'p';
    ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
    auto session = run_async(plan, std::move(bindings));
    const bool active = checkpoint->wait_computes(kCheckpointComputes);
    session.request_stop();
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    session.wait();
    EXPECT_TRUE(active);
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_GE(FdOutcomeReader::computes, kCheckpointComputes);
    char received{};
    ASSERT_EQ(read(pipe.read_fd(), &received, 1), 1);
    EXPECT_EQ(received, sent);
  }
}

// REQ: OPERATOR-094
TEST(RunBindings, CapturesAnIndependentCloseOnExecDescriptorImmediately) {
  Graph graph{"capture-fd"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  const Pipe pipe;
  const int original_flags = fcntl(pipe.read_fd(), F_GETFL);
  int duplicate = -1;
  {
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
    duplicate = essential::detail::FdReadinessTestAccess::descriptor(bindings, selector);
    ASSERT_GE(duplicate, 0);
    EXPECT_NE(duplicate, pipe.read_fd());
    EXPECT_NE(fcntl(duplicate, F_GETFD) & FD_CLOEXEC, 0);
    EXPECT_EQ(fcntl(pipe.read_fd(), F_GETFL), original_flags);
    const char sent = 'x';
    ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
    char received{};
    ASSERT_EQ(read(duplicate, &received, 1), 1);
    EXPECT_EQ(received, sent);
  }
  EXPECT_EQ(fcntl(duplicate, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(fcntl(pipe.read_fd(), F_GETFL), original_flags);
}

// REQ: OPERATOR-094
TEST(RunBindings, RejectsDuplicatesAndFailedCaptureWithoutReplacingPriorOwnership) {
  Graph graph{"attachment-rollback"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  const Pipe pipe;
  RunBindings bindings;
  EXPECT_FALSE(essential::bind_fd(bindings, selector, essential::borrow_fd(-1)));
  ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
  const int duplicate = essential::detail::FdReadinessTestAccess::descriptor(bindings, selector);
  const auto repeated = essential::bind_fd(bindings,
                                           select_source<ReadableSource>(reader, "ready"),
                                           essential::borrow_fd(pipe.read_fd()));
  ASSERT_FALSE(repeated);
  EXPECT_EQ(repeated.error().code, ErrorCode::kDuplicateName);
  EXPECT_EQ(essential::detail::FdReadinessTestAccess::descriptor(bindings, selector), duplicate);
  EXPECT_GE(fcntl(duplicate, F_GETFD), 0);
}

// REQ: OPERATOR-094
TEST(RunBindings, DescriptorExhaustionPreservesExistingCaptureAndAllowsRetry) {
  Graph graph{"fd-exhaustion"};
  const auto first = select_source<ReadableSource>(graph.op<ExternalReadable>("first"), "ready");
  const auto second = select_source<ReadableSource>(graph.op<ExternalReadable>("second"), "ready");
  const Pipe pipe;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings, first, essential::borrow_fd(pipe.read_fd())));
  const int retained = essential::detail::FdReadinessTestAccess::descriptor(bindings, first);

  struct LimitRestore {
    rlimit original{};
    bool active{false};
    int restore() {
      const int result = setrlimit(RLIMIT_NOFILE, &original);
      if (result == 0)
        active = false;
      return result;
    }
    ~LimitRestore() {
      if (active)
        EXPECT_EQ(restore(), 0);
    }
  } limit;
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit.original), 0);
  limit.active = true;
  // This CTest process lowers only its own soft limit. Restore it before assertions or retry.
  const rlimit exhausted{.rlim_cur = 0, .rlim_max = limit.original.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &exhausted), 0);
  const auto rejected = essential::bind_fd(bindings, second, essential::borrow_fd(pipe.read_fd()));
  ASSERT_EQ(limit.restore(), 0);

  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kResourceExhausted);
  EXPECT_NE(rejected.error().message.find("F_DUPFD_CLOEXEC"), std::string::npos);
  EXPECT_NE(rejected.error().message.find("errno=" + std::to_string(EINVAL)), std::string::npos);
  EXPECT_EQ(essential::detail::FdReadinessTestAccess::descriptor(bindings, first), retained);
  EXPECT_EQ(essential::detail::FdReadinessTestAccess::descriptor(bindings, second), -1);
  EXPECT_GE(fcntl(retained, F_GETFD), 0);
  EXPECT_GE(fcntl(pipe.read_fd(), F_GETFD), 0);
  EXPECT_TRUE(essential::bind_fd(bindings, second, essential::borrow_fd(pipe.read_fd())));
}

// REQ: OPERATOR-094
TEST(RunBindings, CallerDescriptorReuseCannotRetargetTheCapture) {
  Graph graph{"fd-reuse"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  const Pipe original;
  const Pipe replacement;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(original.read_fd())));
  const int duplicate = essential::detail::FdReadinessTestAccess::descriptor(bindings, selector);
  ASSERT_EQ(dup2(replacement.read_fd(), original.read_fd()), original.read_fd());
  const char sent = 'o';
  ASSERT_EQ(write(original.write_fd(), &sent, 1), 1);
  char received{};
  ASSERT_EQ(read(duplicate, &received, 1), 1);
  EXPECT_EQ(received, sent);
  EXPECT_EQ(read(original.read_fd(), &received, 1), -1);
  EXPECT_EQ(errno, EAGAIN);
}

// REQ: OPERATOR-094
TEST(RunBindings, BindingFamilyAndSupplyAreColdPlanFacts) {
  Graph graph{"cold-binding-facts"};
  graph.op<ExternalReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.readiness().size(), 1U);
  EXPECT_EQ(plan.readiness().front().binding.family, ReadinessBindingFamily::kFD);
  EXPECT_EQ(plan.readiness().front().binding.supply, BindingSupply::kExternalRequired);
  EXPECT_FALSE(plan.readiness().front().binding.fail_on_hangup);
  EXPECT_NE(plan.json().find("\"binding\":{\"family\":1,\"supply\":0,"), std::string::npos);
}

// REQ: OPERATOR-089
TEST(RunBindings, MissingExternalRequirementFailsBeforeConfigure) {
  Graph graph{"missing-external-binding"};
  graph.op<ExternalReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ExternalReadable::configured.store(0U);
  auto session = run_async(plan);
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(ExternalReadable::configured.load(), 0U);
}

// REQ: OPERATOR-089
TEST(RunBindings, AttachedRunExecutesAndFreshBindingsReuseThePlan) {
  Graph graph{"external-fd-run"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ExternalReadable::configured.store(0U);
  for (unsigned attempt = 1; attempt <= 2; ++attempt) {
    const Pipe pipe;
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
    const int duplicate = essential::detail::FdReadinessTestAccess::descriptor(bindings, selector);
    const char sent = 'x';
    ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
    auto session = run_async(plan, std::move(bindings));
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(ExternalReadable::configured.load(), attempt);
    const auto consumed =
        essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd()));
    ASSERT_FALSE(consumed);
    EXPECT_EQ(consumed.error().code, ErrorCode::kClosed);
    EXPECT_TRUE(consumed.error().message.starts_with("RUN_BINDINGS_CONSUMED"));
    EXPECT_NE(consumed.error().message.find("operator=reader source=ready"), std::string::npos);
    EXPECT_EQ(fcntl(duplicate, F_GETFD), -1) << "attachment must retire before full join returns";
    EXPECT_EQ(errno, EBADF);
    char received{};
    ASSERT_EQ(read(pipe.read_fd(), &received, 1), 1) << "SDK observation must not consume payload";
    EXPECT_EQ(received, sent);
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, NativeObservationAndComputeShareTheRuntimeOwner) {
  Graph graph{"fd-owner"};
  const auto reader = graph.op<ExternalReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.read_fd())));
  const auto probe = instrument(bindings);
  ASSERT_NE(probe, nullptr);
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  auto session = run_async(plan, std::move(bindings));
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_GT(probe->observations, 0U);
  EXPECT_TRUE(probe->same_owner);
  EXPECT_EQ(probe->observer, ExternalReadable::compute_thread);
  EXPECT_NE(probe->observer, std::this_thread::get_id());
}

// REQ: OPERATOR-089
TEST(RunBindings, StopBetweenIdleObservationAndKernelWaitCannotBeLost) {
  Graph graph{"fd-idle-stop"};
  const auto reader = graph.op<ExternalReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.read_fd())));
  const auto probe = instrument(bindings, true);
  ASSERT_NE(probe, nullptr);
  auto session = run_async(plan, std::move(bindings));
  const bool at_wait = probe->await_wait_inventory();
  session.request_stop();
  probe->release();
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  session.wait();
  EXPECT_TRUE(at_wait);
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_GT(probe->observations, 0U);
}

// REQ: OPERATOR-089
TEST(RunBindings, BlockingAndManagedRunOverloadsConsumeFreshSets) {
  Graph graph{"fd-run-overloads"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  for (const auto policy : {RunSignalPolicy::kCallerManaged, RunSignalPolicy::kManaged}) {
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
    EXPECT_EQ(run(plan, std::move(bindings), policy), 0);
    EXPECT_FALSE(detail::RunBindingsAccess::consume(bindings));
  }
  {
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
    EXPECT_EQ(run(plan, std::move(bindings)), 0);
    EXPECT_FALSE(detail::RunBindingsAccess::consume(bindings));
  }
  auto signals = ManagedShutdownSignals::create();
  ASSERT_TRUE(signals);
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.read_fd())));
  auto session = run_async(plan, std::move(bindings), *signals);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_FALSE(detail::RunBindingsAccess::consume(bindings));
}

// REQ: OPERATOR-089
TEST(RunBindings, OperatorArmCommitsAndExternalOverrideResolvesBeforeConfigure) {
  Graph graph{"operator-arm"};
  const auto reader = graph.op<OperatorReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  OperatorReadable::descriptor = pipe.read_fd();
  OperatorReadable::omit_binding = false;
  OperatorReadable::duplicate_binding = false;
  OperatorReadable::invalid_then_valid = false;
  OperatorReadable::starts = OperatorReadable::computes = 0;
  for (const bool external : {false, true}) {
    RunBindings bindings;
    if (external) {
      ASSERT_TRUE(essential::bind_fd(bindings,
                                     select_source<ReadableSource>(reader, "ready"),
                                     essential::borrow_fd(pipe.read_fd())));
      // An override must never try the invalid Operator default.
      OperatorReadable::descriptor = -1;
    }
    auto session = external ? run_async(plan, std::move(bindings)) : run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(OperatorReadable::configured_origin,
              external ? BindingOrigin::kExternal : BindingOrigin::kOperator);
  }
  EXPECT_EQ(OperatorReadable::starts, 2U);
  EXPECT_EQ(OperatorReadable::computes, 2U);
}

// REQ: OPERATOR-089
TEST(RunBindings, MissingDuplicateAndFailedArmTransactionsCannotReachStart) {
  Graph graph{"arm-rollback"};
  graph.op<OperatorReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  OperatorReadable::descriptor = pipe.read_fd();
  for (unsigned failure = 0; failure < 3; ++failure) {
    OperatorReadable::omit_binding = failure == 0;
    OperatorReadable::duplicate_binding = failure == 1;
    OperatorReadable::invalid_then_valid = failure == 2;
    OperatorReadable::starts = OperatorReadable::computes = 0;
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(OperatorReadable::starts, 0U);
    EXPECT_EQ(OperatorReadable::computes, 0U);
  }
  OperatorReadable::omit_binding = OperatorReadable::duplicate_binding =
      OperatorReadable::invalid_then_valid = false;
}

struct NativeFailureProbe {
  int fd{-1};
  unsigned user_report_order{};
  unsigned declaration_failure{};
  unsigned starts{};
  unsigned computes{};
};

class NativeFailureReadable final : public Operator<> {
 public:
  explicit NativeFailureReadable(std::shared_ptr<NativeFailureProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(unused_, "first-unused");
    unused_binding_.declare(spec, unused_, BindingSupply::kOperator);
    spec.readable_source(failed_, "actual-failure");
    failed_binding_.declare(spec, failed_, BindingSupply::kOperator);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &NativeFailureReadable::arm)
        .stage(LifecycleStage::kStart, &NativeFailureReadable::start_stage);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{failed_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++probe_->computes;
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    if (probe_->declaration_failure != 0U) {
      const void* declaration = probe_->declaration_failure == 1U ? nullptr : &failed_;
      static_cast<void>(detail::ReadinessLifecycleAccess::preflight(
          context, declaration, ReadinessBindingFamily::kRDMA));
    }
    // Both failures are deliberately ignored: the first native cause must survive owner poison
    // and a later call, while the first declared (inactive) slot must never steal attribution.
    if (probe_->user_report_order == 1U)
      context.report_error(ErrorCode::kProtocolError, "earlier explicit user cause");
    static_cast<void>(failed_binding_.bind(context, essential::borrow_fd(probe_->fd)));
    if (probe_->user_report_order == 2U)
      context.report_error(ErrorCode::kProtocolError, "later explicit user cause");
    static_cast<void>(failed_binding_.bind(context, essential::borrow_fd(-1)));
    return LifecycleStatus::kOk;
  }
  LifecycleStatus start_stage(LifecycleContext&) noexcept {
    ++probe_->starts;
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<NativeFailureProbe> probe_;
  ReadableSource unused_;
  ReadableSource failed_;
  essential::FDReadinessBinding unused_binding_;
  essential::FDReadinessBinding failed_binding_;
};

class NativeFailureDiagnosticSink final : public detail::RuntimeStructuralDiagnosticSink {
 public:
  void publish(std::span<const Diagnostic>) override {}
  void publish_runtime_details(std::span<const detail::RuntimeDiagnosticDetail> details) override {
    for (const auto& value : details) {
      if (value.operation == DiagnosticOperation::kLifecycle && value.stage == LifecycleStage::kArm)
        source = value.source;
      if (value.operation == DiagnosticOperation::kLifecycle &&
          value.stage == LifecycleStage::kRelease) {
        saw_release = true;
        release_source = value.source;
      }
    }
  }
  SourceId source{};
  SourceId release_source{};
  bool saw_release{};
};

// REQ: OPERATOR-089
TEST(RunBindings, IgnoredNativeAttachmentFailureRetainsExactSourceAndFirstCause) {
  for (const int fd : {-1, std::numeric_limits<int>::max()}) {
    SCOPED_TRACE(fd);
    auto probe = std::make_shared<NativeFailureProbe>();
    probe->fd = fd;
    Graph graph{"native-failure-location"};
    graph.op<NativeFailureReadable>("reader", probe);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto found = std::ranges::find(
        plan.readiness(), std::string{"actual-failure"}, &ReadinessPlanRecord::name);
    ASSERT_NE(found, plan.readiness().end());
    const auto source_id = found->source_id;
    const auto owner = found->owner;
    auto sink = std::make_shared<NativeFailureDiagnosticSink>();
    plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(probe->starts, 0U);
    EXPECT_EQ(probe->computes, 0U);
    EXPECT_EQ(sink->source, source_id);
    const auto diagnostics = session.diagnostics();
    ASSERT_EQ(diagnostics.size(), 1U);
    const auto& diagnostic = diagnostics.front();
    EXPECT_EQ(diagnostic.token, "RUNTIME_LIFECYCLE_CALLBACK_FAILED");
    EXPECT_EQ(diagnostic.source.vertex, owner);
    EXPECT_EQ(diagnostic.service, "actual-failure");
    ASSERT_TRUE(diagnostic.detail);
    EXPECT_EQ(diagnostic.detail->operator_path, "reader");
    EXPECT_EQ(diagnostic.detail->operation, DiagnosticOperation::kLifecycle);
    EXPECT_EQ(diagnostic.detail->stage, LifecycleStage::kArm);
    EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kInvalidArgument);
    if (fd < 0) {
      EXPECT_EQ(diagnostic.detail->error.message, "FD_DESCRIPTOR_INVALID");
    } else {
      EXPECT_NE(diagnostic.detail->error.message.find("FD_DUPLICATE_FAILED"), std::string::npos);
      EXPECT_NE(diagnostic.detail->error.message.find("F_DUPFD_CLOEXEC"), std::string::npos);
      EXPECT_NE(diagnostic.detail->error.message.find("errno=" + std::to_string(EBADF)),
                std::string::npos);
    }
    EXPECT_TRUE(diagnostic.detail->causes.empty());
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, NativeAttachmentAndExplicitUserReportsKeepChronologicalFirstCause) {
  for (const unsigned order : {1U, 2U}) {
    SCOPED_TRACE(order);
    auto probe = std::make_shared<NativeFailureProbe>();
    probe->user_report_order = order;
    Graph graph{"native-user-failure-order"};
    graph.op<NativeFailureReadable>("reader", probe);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(probe->starts, 0U);
    EXPECT_EQ(probe->computes, 0U);
    const auto diagnostics = session.diagnostics();
    ASSERT_EQ(diagnostics.size(), 1U);
    if (!diagnostics.front().detail.has_value()) {
      FAIL() << "Missing chronological failure detail";
    }
    const auto& detail = *diagnostics.front().detail;
    if (order == 1U) {
      EXPECT_EQ(detail.error.code, ErrorCode::kProtocolError);
      EXPECT_EQ(detail.error.message, "earlier explicit user cause");
      ASSERT_EQ(detail.causes.size(), 1U);
      EXPECT_EQ(detail.causes.front().code, ErrorCode::kInvalidArgument);
      EXPECT_EQ(detail.causes.front().message, "FD_DESCRIPTOR_INVALID");
    } else {
      EXPECT_EQ(detail.error.code, ErrorCode::kInvalidArgument);
      EXPECT_EQ(detail.error.message, "FD_DESCRIPTOR_INVALID");
      EXPECT_TRUE(detail.causes.empty());
    }
  }
}

// REQ: OPERATOR-089
TEST(RunBindings, UnknownDeclarationDoesNotInventSourceAndKnownFamilyMismatchKeepsSource) {
  for (const unsigned mode : {1U, 2U}) {
    SCOPED_TRACE(mode);
    auto probe = std::make_shared<NativeFailureProbe>();
    probe->declaration_failure = mode;
    Graph graph{"native-declaration-location"};
    graph.op<NativeFailureReadable>("reader", probe);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto sink = std::make_shared<NativeFailureDiagnosticSink>();
    plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(probe->starts, 0U);
    EXPECT_EQ(probe->computes, 0U);
    EXPECT_EQ(static_cast<bool>(sink->source), mode == 2U);
    const auto diagnostics = session.diagnostics();
    ASSERT_EQ(diagnostics.size(), 1U);
    EXPECT_EQ(diagnostics.front().service, mode == 1U ? "lifecycle" : "actual-failure");
    if (!diagnostics.front().detail.has_value()) {
      FAIL() << "Missing invalid-context failure detail";
    }
    const auto& detail = *diagnostics.front().detail;
    EXPECT_EQ(
        detail.error.code,
        mode == 1U ? ErrorCode::kLifecycleInvalidCallingContext : ErrorCode::kPermissionDenied);
    EXPECT_EQ(detail.error.message,
              mode == 1U ? "READINESS_BINDING_CONTEXT_INVALID"
                         : "READINESS_BINDING_FAMILY_OR_ORIGIN_INVALID");
    EXPECT_TRUE(detail.causes.empty());
  }
}

class NativeFailureRollbackPeer final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.lifecycle()
        .stage(LifecycleStage::kAllocate, &NativeFailureRollbackPeer::allocate)
        .stage(LifecycleStage::kRelease, &NativeFailureRollbackPeer::release);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnClock{std::chrono::milliseconds{1}});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  LifecycleStatus allocate(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  LifecycleStatus release(LifecycleContext& context) noexcept {
    context.report_error(ErrorCode::kProtocolError, "independent peer rollback failure");
    return LifecycleStatus::kFatalFailure;
  }
};

// REQ: OPERATOR-089
TEST(RunBindings, NativeSourceIsCopiedBeforeRollbackAndNeverLeaksIntoPeerFailure) {
  auto probe = std::make_shared<NativeFailureProbe>();
  Graph graph{"native-rollback-location"};
  graph.op<NativeFailureRollbackPeer>("peer");
  graph.op<NativeFailureReadable>("reader", probe);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto sink = std::make_shared<NativeFailureDiagnosticSink>();
  plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
  auto session = run_async(plan);
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_TRUE(sink->source);
  EXPECT_TRUE(sink->saw_release);
  EXPECT_FALSE(sink->release_source);
  const auto diagnostics = session.diagnostics();
  ASSERT_EQ(diagnostics.size(), 2U);
  if (!diagnostics[0].detail.has_value()) {
    FAIL() << "Missing primary failure detail";
  }
  if (!diagnostics[1].detail.has_value()) {
    FAIL() << "Missing peer failure detail";
  }
  EXPECT_EQ(diagnostics[0].service, "actual-failure");
  EXPECT_EQ(diagnostics[0].detail->error.message, "FD_DESCRIPTOR_INVALID");
  EXPECT_EQ(diagnostics[0].detail->operator_path, "reader");
  EXPECT_EQ(diagnostics[1].service, "lifecycle");
  EXPECT_EQ(diagnostics[1].detail->error.message, "independent peer rollback failure");
  EXPECT_EQ(diagnostics[1].detail->operator_path, "peer");
  EXPECT_EQ(diagnostics[1].detail->phase, LifecycleTransitionPhase::kForwardRollback);
}

// REQ: OPERATOR-089
TEST(RunBindings, RestartReplacesArmAttachmentAndStartOnlyRetainsTheExistingCapture) {
  Graph graph{"fd-restart"};
  const auto reader = graph.op<RestartingReadable>("reader");
  graph.lifecycle().allow_self_restart(reader);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 4U,
                                                               .max_pending_transactions = 4U,
                                                               .max_receipts = 8U,
                                                               .max_fenced_operators = 8U,
                                                               .max_candidate_generations = 8U,
                                                               .max_events = 64U,
                                                               .max_audit_records = 16U,
                                                               .max_quiesce_records = 16U,
                                                               .max_rollback_records = 32U};
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  for (const auto stage : {LifecycleStage::kArm, LifecycleStage::kStart}) {
    const Pipe first;
    const Pipe second;
    constexpr std::array sent{'a', 'b'};
    ASSERT_EQ(write(first.write_fd(), sent.data(), stage == LifecycleStage::kArm ? 1 : 2),
              stage == LifecycleStage::kArm ? 1 : 2);
    ASSERT_EQ(write(second.write_fd(), sent.data(), 1), 1);
    RestartingReadable::first_fd = first.read_fd();
    RestartingReadable::second_fd = second.read_fd();
    RestartingReadable::restart_stage = stage;
    RestartingReadable::arms = RestartingReadable::starts = RestartingReadable::calls = 0;
    auto session = run_async(plan);
    const bool terminal = session.wait_for(std::chrono::seconds{5});
    if (!terminal) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(RestartingReadable::calls, 2U);
    EXPECT_EQ(RestartingReadable::starts, 2U);
    EXPECT_EQ(RestartingReadable::arms, stage == LifecycleStage::kArm ? 2U : 1U);
  }
}

// REQ: OPERATOR-093
// REQ: OPERATOR-088
TEST(RunBindings, UsedDeclarationNeedNotBeFirstAndUnusedRequirementStaysInactive) {
  Graph graph{"fd-extra-declarations"};
  const auto reader = graph.op<ExtraDeclarationsReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.read_fd())));
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  auto session = run_async(plan, std::move(bindings));
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
}

// REQ: OPERATOR-089
TEST(RunBindings, ArmContextCannotGrantAttachmentAuthorityToAnotherThread) {
  Graph graph{"fd-foreign-arm"};
  graph.op<OperatorReadable>("reader");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const Pipe pipe;
  const char sent = 'x';
  ASSERT_EQ(write(pipe.write_fd(), &sent, 1), 1);
  OperatorReadable::descriptor = pipe.read_fd();
  OperatorReadable::foreign_thread = true;
  OperatorReadable::omit_binding = OperatorReadable::duplicate_binding =
      OperatorReadable::invalid_then_valid = false;
  auto session = run_async(plan);
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal) {
    session.request_stop();
  }
  session.wait();
  OperatorReadable::foreign_thread = false;
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(OperatorReadable::foreign_result, LifecycleStatus::kFatalFailure);
}

// REQ: OPERATOR-094
TEST(RunBindings, MoveAndConsumptionTransferOneOwnerAndSealTheStagingSet) {
  Graph graph{"one-run-attachment"};
  const auto reader = graph.op<ExternalReadable>("reader");
  const auto selector = select_source<ReadableSource>(reader, "ready");
  const Pipe pipe;
  RunBindings first;
  ASSERT_TRUE(essential::bind_fd(first, selector, essential::borrow_fd(pipe.read_fd())));
  const int duplicate = essential::detail::FdReadinessTestAccess::descriptor(first, selector);
  RunBindings second{std::move(first)};
  EXPECT_FALSE(essential::bind_fd(first, selector, essential::borrow_fd(pipe.read_fd())));
  {
    auto transferred = detail::RunBindingsAccess::consume(second);
    ASSERT_TRUE(transferred);
    EXPECT_FALSE(detail::RunBindingsAccess::consume(second));
    EXPECT_FALSE(essential::bind_fd(second, selector, essential::borrow_fd(pipe.read_fd())));
    EXPECT_GE(fcntl(duplicate, F_GETFD), 0);
  }
  EXPECT_EQ(fcntl(duplicate, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_GE(fcntl(pipe.read_fd(), F_GETFD), 0);
}

struct InactiveReadinessParams {
  bool use_clock{};
};
HOLOSCAN_PARAM_SCHEMA(InactiveReadinessParams,
                      holoscan::param_schema("holoscan.test.InactiveReadinessParams", 1),
                      holoscan::field<&InactiveReadinessParams::use_clock>("use_clock"));

struct InactiveReadinessProbe {
  int fd{-1};
  bool wrong_stage{};
  bool foreign_thread{};
  bool rename_unused{};
  bool wrong_family{};
  bool unused_first{true};
  unsigned callbacks{};
  unsigned computes{};
  unsigned installer_copies{};
  unsigned installs{};
  char payload{};
  LifecycleStatus foreign_result{LifecycleStatus::kOk};
  ErrorCode family_error{ErrorCode::kSuccess};
};

struct InactiveInstaller {
  InactiveReadinessProbe* probe;
  explicit InactiveInstaller(InactiveReadinessProbe& probe) : probe(&probe) {}
  InactiveInstaller(const InactiveInstaller& other) : probe(other.probe) {
    ++probe->installer_copies;
  }
  expected<essential::CallbackRegistration, Error> operator()(
      const essential::CallbackEmitter&) const {
    ++probe->installs;
    return make_unexpected(Error{ErrorCode::kFailure, "inactive installer was invoked"});
  }
};

class InactiveReadinessOperator final : public Operator<InactiveReadinessParams> {
 public:
  explicit InactiveReadinessOperator(std::shared_ptr<InactiveReadinessProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    const auto unused = [&] {
      spec.readable_source(unused_, probe_->rename_unused ? "changed" : "unused");
      unused_binding_.declare(spec, unused_, BindingSupply::kOperator);
    };
    if (probe_->unused_first)
      unused();
    spec.readable_source(ready_, "ready");
    ready_binding_.declare(spec, ready_, BindingSupply::kOperator);
    if (!probe_->unused_first)
      unused();
    spec.notification_source(notification_, "callback").capacity(1).sender_reference_capacity(1);
    callback_binding_.declare(spec, notification_);
    spec.lifecycle().stage(probe_->wrong_stage ? LifecycleStage::kConfigure : LifecycleStage::kArm,
                           &InactiveReadinessOperator::bind);
  }
  Contract contract() const override {
    if (params().use_clock)
      return Contract{}.trigger(OnClock{std::chrono::milliseconds{1}});
    return Contract{}.trigger(OnReadable{ready_});
  }
  expected<void, Error> compute(ExecutionContext& ctx) override {
    ++probe_->computes;
    if (!ctx.params<InactiveReadinessParams>().use_clock &&
        read(probe_->fd, &probe_->payload, 1) != 1)
      return make_unexpected(Error{ErrorCode::kFailure, "active fixture payload missing"});
    ctx.request_completion();
    return {};
  }

 private:
  LifecycleStatus bind(LifecycleContext& ctx) noexcept {
    ++probe_->callbacks;
    if (probe_->wrong_family) {
      const auto result =
          detail::ReadinessLifecycleAccess::preflight(ctx, &unused_, ReadinessBindingFamily::kRDMA);
      probe_->family_error = result ? ErrorCode::kSuccess : result.error().code;
      return LifecycleStatus::kOk;
    }
    InactiveInstaller installer{*probe_};
    if (probe_->foreign_thread) {
      std::thread stranger{
          [&] { probe_->foreign_result = callback_binding_.bind(ctx, installer); }};
      stranger.join();
    }
    // No inactive native FD is supplied. An inactive declaration must validate authority before
    // capture, and the callback must return before copying a potentially effectful installer.
    static_cast<void>(unused_binding_.bind(ctx, essential::borrow_fd(-1)));
    static_cast<void>(ready_binding_.bind(
        ctx,
        essential::borrow_fd(ctx.params<InactiveReadinessParams>().use_clock ? -1 : probe_->fd)));
    static_cast<void>(callback_binding_.bind(ctx, installer));
    // An ignored invalid in-lane attempt must still fail the lifecycle transaction.
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<InactiveReadinessProbe> probe_;
  ReadableSource unused_;
  ReadableSource ready_;
  NotificationSource notification_;
  essential::FDReadinessBinding unused_binding_;
  essential::FDReadinessBinding ready_binding_;
  essential::CallbackNotificationBinding callback_binding_;
};

void run_inactive_readiness(const std::shared_ptr<InactiveReadinessProbe>& probe,
                            InactiveReadinessParams params, bool succeeds) {
  Graph graph{"inactive-readiness"};
  graph.op<InactiveReadinessOperator>("reader", probe).set_params(params);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(),
            succeeds ? RunTermination::kRequestedCompleted : RunTermination::kFailed);
  EXPECT_EQ(probe->callbacks, 1U);
  EXPECT_EQ(probe->computes, succeeds ? 1U : 0U);
  EXPECT_EQ(probe->installer_copies, 0U);
  EXPECT_EQ(probe->installs, 0U);
  if (succeeds)
    for (const auto& diagnostic : session.diagnostics())
      EXPECT_NE(diagnostic.severity, DiagnosticSeverity::kError);
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, MixedArmBindingsPreserveActiveFDInBothDeclarationOrders) {
  for (const bool unused_first : {true, false}) {
    SCOPED_TRACE(unused_first);
    const Pipe pipe;
    const char value = 'v';
    ASSERT_EQ(write(pipe.write_fd(), &value, 1), 1);
    auto probe = std::make_shared<InactiveReadinessProbe>();
    probe->fd = pipe.read_fd();
    probe->unused_first = unused_first;
    run_inactive_readiness(probe, {}, true);
    EXPECT_EQ(probe->payload, value);
  }
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, ClockVariantSkipsInactiveFDAndInstallerCapture) {
  run_inactive_readiness(std::make_shared<InactiveReadinessProbe>(), {.use_clock = true}, true);
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, IgnoredWrongStageFailsBeforeInactiveInstallerCapture) {
  auto probe = std::make_shared<InactiveReadinessProbe>();
  probe->wrong_stage = true;
  run_inactive_readiness(probe, {.use_clock = true}, false);
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, ForeignThreadCannotCaptureInstallerOrPoisonValidOwner) {
  const Pipe pipe;
  const char value = 'v';
  ASSERT_EQ(write(pipe.write_fd(), &value, 1), 1);
  auto probe = std::make_shared<InactiveReadinessProbe>();
  probe->fd = pipe.read_fd();
  probe->foreign_thread = true;
  run_inactive_readiness(probe, {}, true);
  EXPECT_EQ(probe->foreign_result, LifecycleStatus::kFatalFailure);
  EXPECT_EQ(probe->payload, value);
}

// REQ: OPERATOR-088
TEST(InactiveReadiness, ChangedUnusedDeclarationRejectsBeforeLifecycleEntry) {
  auto probe = std::make_shared<InactiveReadinessProbe>();
  Graph graph{"inactive-replay"};
  graph.op<InactiveReadinessOperator>("reader", probe)
      .set_params(InactiveReadinessParams{.use_clock = true});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  probe->rename_unused = true;
  auto session = run_async(plan);
  const bool terminal = session.wait_for(std::chrono::seconds{5});
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->callbacks, 0U);
  EXPECT_EQ(probe->computes, 0U);
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, IgnoredInactiveFamilyMismatchPoisonsArmBeforeCapture) {
  auto probe = std::make_shared<InactiveReadinessProbe>();
  probe->wrong_family = true;
  run_inactive_readiness(probe, {.use_clock = true}, false);
  EXPECT_EQ(probe->family_error, ErrorCode::kPermissionDenied);
}

class InactiveInputProducer final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.output(output, "out"); }
  Contract contract() const override {
    return Contract{}.trigger(OnClock{std::chrono::milliseconds{1}});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (sent_)
      return {};
    sent_ = true;
    return output.emit(std::int32_t{123});
  }
  Output<std::int32_t> output;

 private:
  bool sent_{};
};

class InactiveInputConsumer final : public Operator<> {
 public:
  explicit InactiveInputConsumer(std::shared_ptr<InactiveReadinessProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in").queue_depth(2);
    spec.readable_source(unused_, "unused");
    fd_.declare(spec, unused_, BindingSupply::kOperator);
    spec.notification_source(callback_, "callback").capacity(1).sender_reference_capacity(1);
    callback_binding_.declare(spec, callback_);
    spec.lifecycle().stage(LifecycleStage::kArm, &InactiveInputConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    ++probe_->computes;
    if (sample->data != 123)
      return make_unexpected(Error{ErrorCode::kFailure, "inactive input selected payload changed"});
    context.request_completion();
    return {};
  }
  Input<std::int32_t> input;

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    ++probe_->callbacks;
    if (fd_.bind(context, essential::borrow_fd(-1)) != LifecycleStatus::kOk)
      return LifecycleStatus::kFatalFailure;
    const InactiveInstaller installer{*probe_};
    return callback_binding_.bind(context, installer);
  }
  std::shared_ptr<InactiveReadinessProbe> probe_;
  ReadableSource unused_;
  NotificationSource callback_;
  essential::FDReadinessBinding fd_;
  essential::CallbackNotificationBinding callback_binding_;
};

// REQ: OPERATOR-089
TEST(InactiveReadiness, InputTriggerPreservesSelectedPayloadWithoutInactiveCaptures) {
  auto probe = std::make_shared<InactiveReadinessProbe>();
  Graph graph{"inactive-input"};
  const auto producer = graph.op<InactiveInputProducer>("producer");
  const auto consumer = graph.op<InactiveInputConsumer>("consumer", probe);
  graph.add_flow(producer->output, consumer->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(probe->callbacks, 1U);
  EXPECT_EQ(probe->computes, 1U);
  EXPECT_EQ(probe->installer_copies, 0U);
  EXPECT_EQ(probe->installs, 0U);
}

class StaticBindingPolicyOperator final : public Operator<> {
 public:
  StaticBindingPolicyOperator(bool callback, bool inactive, bool arm, BindingSupply supply,
                              std::string name = "ready")
      : callback_(callback),
        inactive_(inactive),
        arm_(arm),
        supply_(supply),
        name_(std::move(name)) {}
  void setup(OperatorSpec& spec) override {
    if (callback_) {
      spec.notification_source(notified_, name_).capacity(1).sender_reference_capacity(1);
      callback_binding_.declare(spec, notified_);
    } else {
      spec.readable_source(readable_, name_);
      fd_binding_.declare(spec, readable_, supply_);
    }
    if (arm_)
      spec.lifecycle().stage(LifecycleStage::kArm, &StaticBindingPolicyOperator::arm);
  }
  Contract contract() const override {
    if (inactive_)
      return Contract{}.trigger(OnClock{std::chrono::milliseconds{1}});
    return callback_ ? Contract{}.trigger(OnNotified{notified_})
                     : Contract{}.trigger(OnReadable{readable_});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  LifecycleStatus arm(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  bool callback_;
  bool inactive_;
  bool arm_;
  BindingSupply supply_;
  std::string name_;
  ReadableSource readable_;
  NotificationSource notified_;
  essential::FDReadinessBinding fd_binding_;
  essential::CallbackNotificationBinding callback_binding_;
};

// REQ: OPERATOR-089
TEST(InactiveReadiness, ImpossibleActiveOperatorSupplyRejectsAtCompileWithLocation) {
  for (const bool callback : {false, true}) {
    Graph graph{"impossible-binding"};
    graph.op<StaticBindingPolicyOperator>(
        "source", callback, false, false, BindingSupply::kOperator);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    EXPECT_FALSE(plan.ok());
    const auto found = std::ranges::find_if(plan.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
             diagnostic.detail->operation == DiagnosticOperation::kSetup &&
             diagnostic.detail->operator_path == "source" &&
             diagnostic.detail->error.code == ErrorCode::kNotFound &&
             diagnostic.detail->error.message.find("BINDING_OPERATOR_PROVIDER_REQUIRED") !=
                 std::string::npos &&
             diagnostic.detail->error.message.find("source=ready") != std::string::npos;
    });
    EXPECT_NE(found, plan.diagnostics().end()) << plan.json();
  }
}

template <unsigned Depth>
class StaticProviderLongPathGraph final : public Graph {
 protected:
  void compose() override {
    if constexpr (Depth != 0U) {
      embed<StaticProviderLongPathGraph<Depth - 1U>>(std::string(255U, 'g'));
    } else {
      op<StaticBindingPolicyOperator>(std::string(255U, 'o'),
                                      false,
                                      false,
                                      false,
                                      BindingSupply::kOperator,
                                      std::string(255U, 's'));
      set_default_clock(add_clock<RealtimeClock>("clock"));
    }
  }
};

// REQ: OPERATOR-089
TEST(InactiveReadiness, StaticProviderFailureBoundsLongOwnerPathAndKeepsSourceCause) {
  Graph graph{"bounded-static-provider"};
  graph.embed<StaticProviderLongPathGraph<8U>>(std::string(255U, 'g'));
  std::string owner_path;
  for (unsigned depth = 0; depth != 9U; ++depth)
    owner_path += std::string(255U, 'g') + "/";
  owner_path += std::string(255U, 'o');
  const auto plan = compile(graph);
  EXPECT_FALSE(plan.ok());
  const auto found = std::ranges::find_if(plan.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED";
  });
  ASSERT_NE(found, plan.diagnostics().end());
  if (!found->detail.has_value()) {
    FAIL() << "Missing static provider failure detail";
  }
  EXPECT_EQ(found->json_pointer, "/readiness/0/binding");
  EXPECT_EQ(found->detail->operation, DiagnosticOperation::kSetup);
  EXPECT_EQ(found->detail->error.code, ErrorCode::kNotFound);
  EXPECT_TRUE(
      found->detail->error.message.starts_with("BINDING_OPERATOR_PROVIDER_REQUIRED source="));
  EXPECT_LE(found->detail->error.message.size(), 4096U);
  EXPECT_EQ(found->detail->operator_path, owner_path.substr(0U, 2048U));
  EXPECT_NE(found->detail->error.message.find(std::string(255U, 's')), std::string::npos);
  EXPECT_TRUE(found->detail->truncated);
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, StaticAdmissionPreservesInactiveAuthoredAndExternalSupplyPaths) {
  for (const bool callback : {false, true}) {
    for (const bool inactive : {false, true}) {
      Graph graph{"possible-binding"};
      graph.op<StaticBindingPolicyOperator>(
          "source", callback, inactive, !inactive, BindingSupply::kOperator);
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      const auto plan = compile(graph);
      EXPECT_TRUE(plan.ok()) << plan.json();
    }
  }
  for (const auto supply :
       {BindingSupply::kExternalRequired, BindingSupply::kExternalOrOperatorDefault}) {
    for (const bool inactive : {false, true}) {
      Graph graph{"external-binding"};
      graph.op<StaticBindingPolicyOperator>("source", false, inactive, false, supply);
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      const auto plan = compile(graph);
      EXPECT_EQ(plan.ok(), inactive || supply == BindingSupply::kExternalRequired) << plan.json();
    }
  }
}

// REQ: OPERATOR-089
TEST(InactiveReadiness, MissingActiveOverridableDefaultIdentifiesTheSecondOwnerAndRemedy) {
  Graph graph{"missing-default-context"};
  graph.op<StaticBindingPolicyOperator>(
      "first", false, false, true, BindingSupply::kExternalOrOperatorDefault);
  graph.op<StaticBindingPolicyOperator>(
      "second", false, false, false, BindingSupply::kExternalOrOperatorDefault);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  EXPECT_FALSE(plan.ok());
  const auto found = std::ranges::find_if(plan.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
           diagnostic.detail->operator_path == "second";
  });
  ASSERT_NE(found, plan.diagnostics().end()) << plan.json();
  EXPECT_EQ(found->detail->error.code, ErrorCode::kNotFound);
  for (const auto field : {"BINDING_OPERATOR_PROVIDER_REQUIRED",
                           "source=ready",
                           "ExternalOrOperatorDefault",
                           "required=",
                           "provided=",
                           "remedy="})
    EXPECT_NE(found->detail->error.message.find(field), std::string::npos) << field;
}

// REQ: OPERATOR-089
TEST(RunBindings, DefaultFdCaptureRejectsBlockingDescriptorBeforeStaging) {
  const Pipe pipe{false};
  Graph graph{"blocking-external-fd"};
  const auto op = graph.op<ExternalReadable>("reader");
  const auto source = select_source<ReadableSource>(op, "ready");
  const int flags = fcntl(pipe.read_fd(), F_GETFL);
  ASSERT_GE(flags, 0);
  ASSERT_EQ(flags & O_NONBLOCK, 0);
  RunBindings bindings;
  const auto staged = essential::bind_fd(bindings, source, essential::borrow_fd(pipe.read_fd()));
  EXPECT_FALSE(staged);
  if (!staged) {
    EXPECT_EQ(staged.error().code, ErrorCode::kInvalidArgument);
    EXPECT_NE(staged.error().message.find("FD_NONBLOCK_REQUIRED"), std::string::npos);
    EXPECT_NE(staged.error().message.find("operator=reader source=ready"), std::string::npos);
  }
  EXPECT_EQ(essential::detail::FdReadinessTestAccess::descriptor(bindings, source), -1);
  EXPECT_EQ(fcntl(pipe.read_fd(), F_GETFL), flags);
}

class IgnoredBlockingArm final : public Operator<> {
 public:
  explicit IgnoredBlockingArm(int descriptor) : descriptor_(descriptor) {}
  static inline unsigned starts{};
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kOperator);
    spec.lifecycle().stage(LifecycleStage::kArm, &IgnoredBlockingArm::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  void start() override { ++starts; }
  expected<void, Error> compute(ExecutionContext& context) override {
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    static_cast<void>(binding_.bind(context, essential::borrow_fd(descriptor_)));
    return LifecycleStatus::kOk;
  }
  int descriptor_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-089
TEST(RunBindings, IgnoredBlockingFdCapturePoisonsArmBeforeStart) {
  const Pipe pipe{false};
  IgnoredBlockingArm::starts = 0U;
  Graph graph{"blocking-arm-fd"};
  graph.op<IgnoredBlockingArm>("reader", pipe.read_fd());
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(write(pipe.write_fd(), "a", 1U), 1);
  const int flags = fcntl(pipe.read_fd(), F_GETFL);
  auto session = run_async(plan);
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(IgnoredBlockingArm::starts, 0U);
  EXPECT_EQ(fcntl(pipe.read_fd(), F_GETFL), flags);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == "reader" &&
           diagnostic.detail->error.message.find("FD_NONBLOCK_REQUIRED") != std::string::npos;
  }));
}

class NonblockingSocketReader final : public Operator<> {
 public:
  explicit NonblockingSocketReader(int descriptor) : descriptor_(descriptor) {}
  static inline unsigned computes{};
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    char value{};
    if (recv(descriptor_, &value, 1U, MSG_DONTWAIT) != 1 || value != 'a')
      return make_unexpected(Error{ErrorCode::kFailure});
    errno = 0;
    if (recv(descriptor_, &value, 1U, MSG_DONTWAIT) != -1 ||
        (errno != EAGAIN && errno != EWOULDBLOCK))
      return make_unexpected(Error{ErrorCode::kFailure});
    ++computes;
    context.request_completion();
    return {};
  }

 private:
  int descriptor_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{
      {.consumption = essential::FDConsumptionPolicy::kNonblockingOperations}};
};

// REQ: OPERATOR-089
TEST(RunBindings, ExplicitNonblockingOperationsConsumeBlockingSocketWithoutChangingFlags) {
  struct SocketPair {
    std::array<int, 2> fds{-1, -1};
    ~SocketPair() {
      for (const int fd : fds)
        if (fd >= 0)
          close(fd);
    }
  } sockets;
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets.fds.data()), 0);
  const int flags = fcntl(sockets.fds[0], F_GETFL);
  ASSERT_EQ(flags & O_NONBLOCK, 0);
  NonblockingSocketReader::computes = 0U;
  Graph graph{"nonblocking-operations"};
  const auto op = graph.op<NonblockingSocketReader>("reader", sockets.fds[0]);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(
      bindings, select_source<ReadableSource>(op, "ready"), essential::borrow_fd(sockets.fds[0])));
  ASSERT_EQ(send(sockets.fds[1], "a", 1U, MSG_DONTWAIT), 1);
  auto session = run_async(plan, std::move(bindings));
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(NonblockingSocketReader::computes, 1U);
  EXPECT_EQ(fcntl(sockets.fds[0], F_GETFL), flags);
}

// REQ: OPERATOR-089
TEST(RunBindings, RejectsUnknownFdConsumptionPolicyAtConstruction) {
  EXPECT_THROW(essential::FDReadinessBinding(
                   {.consumption = static_cast<essential::FDConsumptionPolicy>(255U)}),
               RuntimeError);
}

}  // namespace
}  // namespace holoscan
