/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../../examples/external_readiness/capture_resource.hpp"

namespace holoscan {
namespace {
using readiness_demo::capture::CaptureSession;
using readiness_demo::capture::Configuration;
constexpr Configuration kExpectedConfiguration{};
using readiness_demo::capture::Frame;
using namespace std::chrono_literals;

class CaptureOperator final : public Operator<> {
  // Fixture role: consume synthetic CaptureSession frames from the same typed owner whose FD
  // supplies readiness. Counters distinguish default creation, stream use, and lease release.
 public:
  static inline unsigned default_opens{}, configures{}, releases{}, leased_stops{},
      leased_releases{};
  static inline std::vector<Frame> frames;
  static inline std::vector<const CaptureSession*> computed_owners;
  static inline unsigned expected_streams{1}, completed_streams{};
  static inline bool restart_once{};
  static inline bool fail_after_start{};
  static void reset() {
    default_opens = configures = releases = leased_stops = leased_releases = 0;
    frames.clear();
    computed_owners.clear();
    expected_streams = 1;
    completed_streams = 0;
    restart_once = fail_after_start = false;
  }
  void setup(OperatorSpec& spec) override {
    spec.resource(capture_, "capture", BindingSupply::kExternalOrOperatorDefault);
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalOrOperatorDefault);
    spec.resource_source(capture_, ready_);
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &CaptureOperator::configure)
        .stage(LifecycleStage::kArm, &CaptureOperator::arm)
        .stage(LifecycleStage::kStart, &CaptureOperator::start_capture)
        .stage(LifecycleStage::kStop, &CaptureOperator::stop_capture)
        .stage(LifecycleStage::kRelease, &CaptureOperator::release);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& ctx) override {
    auto frame = owner_->dequeue();
    if (!frame)
      return make_unexpected(frame.error());
    if (frame->configuration != kExpectedConfiguration || frame->sequence > 2U)
      return make_unexpected(Error{ErrorCode::kIncompatible});
    for (unsigned pixel = 0; pixel < frame->pixels.size(); ++pixel)
      if (frame->pixels[pixel] != frame->sequence * 16U + pixel)
        return make_unexpected(Error{ErrorCode::kProtocolError});
    frames.push_back(*frame);
    computed_owners.push_back(owner_.get());
    if (restart_once && !restarted_) {
      restarted_ = true;
      auto restarted =
          ctx.request_restart(LifecycleRestartOptions{.from_stage = LifecycleStage::kStart});
      if (!restarted)
        return make_unexpected(restarted.error());
    } else if (frame->sequence == 2U) {
      if (++completed_streams % expected_streams == 0)
        ctx.request_completion();
    }
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& ctx) noexcept {
    ++configures;
    auto selected = ctx.resource(capture_);
    if (!selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = *selected;
    if (!owner_) {
      try {
        owner_ = std::make_shared<CaptureSession>();
      } catch (...) {
        return LifecycleStatus::kFatalFailure;
      }
      ++default_opens;
      auto lease = owner_->try_acquire_use();
      if (!lease)
        return LifecycleStatus::kFatalFailure;
      default_lease_.emplace(std::move(*lease));
    }
    // The module validates its own negotiated contract; Core does not know camera formats.
    if (owner_->configuration != kExpectedConfiguration)
      return LifecycleStatus::kFatalFailure;
    return LifecycleStatus::kOk;
  }
  LifecycleStatus arm(LifecycleContext& ctx) noexcept {
    auto origin = ctx.binding_origin(ReadableSourceRef{ready_});
    if (!origin)
      return LifecycleStatus::kFatalFailure;
    if (*origin == BindingOrigin::kExternal)
      return LifecycleStatus::kOk;
    return binding_.bind(ctx, essential::borrow_fd(owner_->fd()));
  }
  LifecycleStatus start_capture(LifecycleContext&) noexcept {
    auto started = owner_->start();
    if (!started || fail_after_start) {
      // A failed stage must undo its own partial effect before it reports failure.
      owner_->stop();
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_capture(LifecycleContext&) noexcept {
    if (!owner_->in_use() || owner_->try_acquire_use())
      return LifecycleStatus::kFatalFailure;
    ++leased_stops;
    owner_->stop();
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release(LifecycleContext&) noexcept {
    ++releases;
    if (owner_) {
      if (!owner_->in_use() || owner_->try_acquire_use())
        return LifecycleStatus::kFatalFailure;
      ++leased_releases;
    }
    default_lease_.reset();
    owner_.reset();
    return LifecycleStatus::kOk;
  }
  ResourceSlot<CaptureSession> capture_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{
      essential::FDReadinessOptions{.hangup = essential::FDHangupPolicy::kFail}};
  std::shared_ptr<CaptureSession> owner_;
  std::optional<ResourceLease> default_lease_;
  bool restarted_{};
};

struct CapturePlan {
  ExecutionPlan plan;
  ResourceSelector<CaptureSession> resource;
};
CapturePlan make_capture_plan(bool busy = false) {
  // Topology: one capture operator in one worker partition, with no downstream edges.
  // The fake capture preserves deterministic format/epoch evidence; it is not V4L2 hardware.
  Graph graph{"capture-acceptance"};
  auto op = graph.op<CaptureOperator>("capture");
  auto resource = select_resource<CaptureSession>(op, "capture");
  graph.partition("worker").add(op);
  graph.lifecycle().allow_self_restart(op);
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
  if (busy)
    options.deployment.bind_thread_placement("worker",
                                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  return {compile(graph, options), resource};
}

enum class CaptureRestartCase { kReplace, kFailArm, kFailStart };
struct CaptureRestartProbe {
  CaptureRestartCase mode{};
  std::shared_ptr<CaptureSession> original = std::make_shared<CaptureSession>();
  std::weak_ptr<CaptureSession> candidate;
  std::array<unsigned, 3> configures{}, arms{}, starts{};
  std::vector<const CaptureSession*> computed_owners;
  std::vector<Frame> frames;
  const CaptureSession* candidate_identity{};
  unsigned candidate_starts{}, candidate_stops{};
  bool candidate_gone_before_restore{};
  bool all_releases_idle{true};
};

class ReconfiguringCapture final : public Operator<> {
  // Fixture role: replace the typed owner during forward Configure, or recover the original
  // during RestoreOld; the probe records which owner actually supplied each computed frame.
 public:
  explicit ReconfiguringCapture(std::shared_ptr<CaptureRestartProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.resource(capture_, "capture", BindingSupply::kOperator);
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kOperator);
    spec.resource_source(capture_, ready_);
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &ReconfiguringCapture::configure)
        .stage(LifecycleStage::kArm, &ReconfiguringCapture::arm)
        .stage(LifecycleStage::kStart, &ReconfiguringCapture::start_capture)
        .stage(LifecycleStage::kStop, &ReconfiguringCapture::stop_capture)
        .stage(LifecycleStage::kRelease, &ReconfiguringCapture::release);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto frame = owner_->dequeue();
    if (!frame)
      return make_unexpected(frame.error());
    probe_->computed_owners.push_back(owner_.get());
    probe_->frames.push_back(*frame);
    if (probe_->frames.size() == 1U) {
      const auto result = context.request_restart(
          LifecycleRestartOptions{.from_stage = LifecycleStage::kConfigure});
      if (!result)
        return make_unexpected(result.error());
    } else {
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
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    const unsigned index = phase(context);
    ++probe_->configures[index];
    if (index == 1U) {
      try {
        owner_ = std::make_shared<CaptureSession>();
      } catch (...) {
        return LifecycleStatus::kFatalFailure;
      }
      probe_->candidate = owner_;
      probe_->candidate_identity = owner_.get();
    } else {
      if (index == 2U)
        probe_->candidate_gone_before_restore = probe_->candidate.expired();
      owner_ = probe_->original;
    }
    auto acquired = owner_->try_acquire_use();
    if (!acquired)
      return LifecycleStatus::kFatalFailure;
    lease_.emplace(std::move(*acquired));
    return LifecycleStatus::kOk;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    const unsigned index = phase(context);
    ++probe_->arms[index];
    const auto result = binding_.bind(context, essential::borrow_fd(owner_->fd()));
    if (result != LifecycleStatus::kOk)
      return result;
    if (index == 1U && probe_->mode == CaptureRestartCase::kFailArm)
      static_cast<void>(binding_.bind(context, essential::borrow_fd(-1)));
    return LifecycleStatus::kOk;
  }
  LifecycleStatus start_capture(LifecycleContext& context) noexcept {
    const unsigned index = phase(context);
    ++probe_->starts[index];
    if (!owner_->start())
      return LifecycleStatus::kFatalFailure;
    if (index == 1U && probe_->mode == CaptureRestartCase::kFailStart) {
      owner_->stop();  // The failed stage undoes its own partial stream start.
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_capture(LifecycleContext&) noexcept {
    owner_->stop();
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release(LifecycleContext&) noexcept {
    probe_->all_releases_idle = probe_->all_releases_idle && !owner_->streaming;
    if (owner_.get() == probe_->candidate_identity) {
      probe_->candidate_starts = owner_->starts;
      probe_->candidate_stops = owner_->stops;
    }
    lease_.reset();
    owner_.reset();
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<CaptureRestartProbe> probe_;
  std::shared_ptr<CaptureSession> owner_;
  std::optional<ResourceLease> lease_;
  ResourceSlot<CaptureSession> capture_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-077
// REQ: OPERATOR-089, OPERATOR-078
TEST(CaptureAcceptance, ConfigureReplacementCommitsOrRestoresTheCoherentTypedCapture) {
  // Key setup: restart from Configure after one frame; replace successfully or fail candidate
  // Arm/Start. Key assertion: the next frame uses the committed/restored owner, with candidate
  // cleanup before restore.
  for (const auto mode : {CaptureRestartCase::kReplace,
                          CaptureRestartCase::kFailArm,
                          CaptureRestartCase::kFailStart}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const auto probe = std::make_shared<CaptureRestartProbe>();
    probe->mode = mode;
    Graph graph{"capture-configure-replacement"};
    const auto op = graph.op<ReconfiguringCapture>("capture", probe);
    graph.lifecycle().allow_self_restart(op);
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
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    ASSERT_EQ(probe->frames.size(), 2U);
    ASSERT_EQ(probe->computed_owners.size(), 2U);
    EXPECT_EQ(probe->computed_owners[0], probe->original.get());
    const bool replaced = mode == CaptureRestartCase::kReplace;
    EXPECT_EQ(probe->computed_owners[1],
              replaced ? probe->candidate_identity : probe->original.get());
    EXPECT_EQ(probe->frames[0].sequence, 0U);
    EXPECT_EQ(probe->frames[1].sequence, 0U);
    EXPECT_EQ(probe->frames[1].stream_epoch, replaced ? 1U : 2U);
    EXPECT_EQ(probe->configures, (std::array{1U, 1U, replaced ? 0U : 1U}));
    EXPECT_EQ(probe->arms, probe->configures);
    EXPECT_EQ(probe->starts,
              (std::array{1U, mode == CaptureRestartCase::kFailArm ? 0U : 1U, replaced ? 0U : 1U}));
    EXPECT_TRUE(probe->candidate.expired());
    EXPECT_TRUE(probe->all_releases_idle);
    EXPECT_FALSE(probe->original->streaming);
    EXPECT_FALSE(probe->original->in_use());
    EXPECT_EQ(probe->original->starts, replaced ? 1U : 2U);
    EXPECT_EQ(probe->original->stops, probe->original->starts);
    EXPECT_EQ(probe->candidate_starts, mode == CaptureRestartCase::kFailArm ? 0U : 1U);
    EXPECT_EQ(probe->candidate_stops, probe->candidate_starts);
    if (replaced) {
      EXPECT_TRUE(session.diagnostics().empty());
    } else {
      EXPECT_TRUE(probe->candidate_gone_before_restore);
      ASSERT_EQ(session.diagnostics().size(), 1U);
      EXPECT_EQ(session.diagnostics()[0].severity, DiagnosticSeverity::kWarning);
    }
  }
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, ExternalIdleResourcePreservesFormatFramesAndReuseInBothModes) {
  // Key setup: reuse one external capture for two sessions under sleeping and busy placement.
  // Key assertion: all six frames use that owner with intact epochs/format; teardown leaves its FD
  // reusable.
  for (const bool busy : {false, true}) {
    CaptureOperator::reset();
    auto [plan, resource] = make_capture_plan(busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto owner = std::make_shared<CaptureSession>();
    for (unsigned iteration = 0; iteration < 2U; ++iteration) {
      RunBindings bindings;
      ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
      auto session = run_async(plan, std::move(bindings));
      ASSERT_TRUE(session.wait_for(5s));
      session.wait();
      ASSERT_EQ(session.termination(), RunTermination::kRequestedCompleted);
      EXPECT_FALSE(owner->streaming);
      EXPECT_FALSE(owner->in_use());
      EXPECT_EQ(owner->configuration, kExpectedConfiguration);
      EXPECT_GE(::fcntl(owner->fd(), F_GETFD), 0);
      EXPECT_EQ(owner->starts, iteration + 1U);
      EXPECT_EQ(owner->stops, owner->starts);
    }
    ASSERT_EQ(CaptureOperator::frames.size(), 6U);
    EXPECT_EQ(CaptureOperator::default_opens, 0U);
    for (unsigned i = 0; i < 6U; ++i) {
      const auto& frame = CaptureOperator::frames[i];
      EXPECT_EQ(frame.sequence, i % 3U);
      EXPECT_EQ(frame.stream_epoch, i / 3U + 1U);
      EXPECT_EQ(frame.capture_time_ns, 1000000ULL * frame.stream_epoch + frame.sequence * 1000ULL);
      EXPECT_EQ(CaptureOperator::computed_owners[i], owner.get());
    }
    owner->close();
  }
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, MissingOverrideCreatesOnlyRuntimeDefaultAndFreshOperators) {
  // Key setup: compile once without an override, then run two sessions from the same plan.
  // Key assertion: cold compile opens nothing; each runtime instance creates and releases one
  // default owner.
  CaptureOperator::reset();
  auto [plan, resource] = make_capture_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  for (unsigned iteration = 0; iteration < 2U; ++iteration) {
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    ASSERT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  }
  EXPECT_EQ(CaptureOperator::default_opens, 2U);
  EXPECT_EQ(CaptureOperator::configures, 2U);
  EXPECT_EQ(CaptureOperator::releases, 2U);
  EXPECT_EQ(CaptureOperator::frames.size(), 6U);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, IncompatibleConfiguredOverridesNeverOpenFallbackOrStartStreaming) {
  // Key setup: change one negotiated capture field at a time on the supplied owner.
  // Key assertion: configure rejects without fallback, stream start, frame delivery, or caller
  // reconfiguration.
  for (unsigned field = 0; field < 7U; ++field) {
    CaptureOperator::reset();
    auto [plan, resource] = make_capture_plan();
    ASSERT_TRUE(plan.ok());
    Configuration config;
    switch (field) {
      case 0:
        config.width = 4;
        break;
      case 1:
        config.height = 4;
        break;
      case 2:
        config.stride = 16;
        break;
      case 3:
        config.format = 2;
        break;
      case 4:
        config.fps_numerator = 60;
        break;
      case 5:
        config.fps_denominator = 2;
        break;
      default:
        config.buffers = 1;
        break;
    }
    auto owner = std::make_shared<CaptureSession>(config);
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
    auto session = run_async(plan, std::move(bindings));
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(CaptureOperator::default_opens, 0U);
    EXPECT_TRUE(CaptureOperator::frames.empty());
    EXPECT_EQ(owner->starts, 0U);
    EXPECT_FALSE(owner->streaming);
    EXPECT_FALSE(owner->in_use());
    EXPECT_EQ(owner->configuration, config);
  }
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, StartRestartRetainsExternalLeaseConfigurationAndStreamEpochs) {
  // Key setup: request Start-only restart after the first frame from an external capture.
  // Key assertion: one Configure spans two stream epochs; Stop/Release retain the lease until their
  // work ends.
  CaptureOperator::reset();
  CaptureOperator::restart_once = true;
  auto [plan, resource] = make_capture_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto owner = std::make_shared<CaptureSession>();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  ASSERT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(CaptureOperator::configures, 1U);
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  ASSERT_EQ(CaptureOperator::frames.size(), 4U);
  EXPECT_EQ(CaptureOperator::frames[0].stream_epoch, 1U);
  for (unsigned i = 1; i < 4U; ++i) {
    EXPECT_EQ(CaptureOperator::frames[i].stream_epoch, 2U);
    EXPECT_EQ(CaptureOperator::frames[i].sequence, i - 1U);
  }
  EXPECT_EQ(owner->starts, 2U);
  EXPECT_EQ(owner->stops, 2U);
  EXPECT_EQ(CaptureOperator::leased_stops, 2U);
  EXPECT_EQ(CaptureOperator::leased_releases, 1U);
  EXPECT_FALSE(owner->streaming);
  EXPECT_FALSE(owner->in_use());
  EXPECT_EQ(owner->configuration, kExpectedConfiguration);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, FailedStartUndoesOnlyAttemptOwnedStreamingAndPreservesCallerDevice) {
  // Key setup: fail Start after the operator has started the externally supplied stream.
  // Key assertion: that partial start is stopped once; cleanup releases use without closing the
  // caller FD.
  CaptureOperator::reset();
  CaptureOperator::fail_after_start = true;
  auto [plan, resource] = make_capture_plan();
  ASSERT_TRUE(plan.ok());
  auto owner = std::make_shared<CaptureSession>();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(owner->starts, 1U);
  EXPECT_EQ(owner->stops, 1U);
  EXPECT_FALSE(owner->streaming);
  EXPECT_FALSE(owner->in_use());
  EXPECT_TRUE(CaptureOperator::frames.empty());
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  EXPECT_GE(::fcntl(owner->fd(), F_GETFD), 0);
}

class EmbeddedCapture final : public Graph {
 public:
  const OperatorHandle<CaptureOperator>& capture() const {
    if (!capture_.has_value())
      throw RuntimeError{Error{ErrorCode::kNotReady}};
    return *capture_;
  }
  ClockKey timeline() const { return timeline_; }

 protected:
  void compose() override {
    capture_ = op<CaptureOperator>("capture");
    timeline_ = import_clock("timeline");
    set_default_clock(timeline_);
  }

 private:
  std::optional<OperatorHandle<CaptureOperator>> capture_;
  ClockKey timeline_;
};

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, EmbeddedSameNameResourcesResolveDistinctOwnersAfterGraphDestruction) {
  // Key setup: embed two same-named captures on one worker, bind separate owners, then destroy
  // authoring. Key assertion: each owner supplies its own three-frame sequence; no default or
  // selector alias is used.
  CaptureOperator::reset();
  CaptureOperator::expected_streams = 2;
  auto owners = std::array{std::make_shared<CaptureSession>(), std::make_shared<CaptureSession>()};
  auto prepared = [&] {
    Graph root{"embedded-capture"};
    auto clock = root.add_clock<RealtimeClock>("clock");
    root.set_default_clock(clock);
    auto first = root.embed<EmbeddedCapture>("first");
    auto second = root.embed<EmbeddedCapture>("second");
    root.bind_clock(first, first->timeline(), clock);
    root.bind_clock(second, second->timeline(), clock);
    root.partition("worker").add(first).add(second);
    RunBindings bindings;
    if (!essential::bind_resource_fd(
            bindings, select_resource<CaptureSession>(first->capture(), "capture"), owners[0]) ||
        !essential::bind_resource_fd(
            bindings, select_resource<CaptureSession>(second->capture(), "capture"), owners[1])) {
      throw RuntimeError{Error{ErrorCode::kFailure}};
    }
    return std::pair{compile(root), std::move(bindings)};
  }();
  ASSERT_TRUE(prepared.first.ok()) << prepared.first.json();
  auto session = run_async(prepared.first, std::move(prepared.second));
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  ASSERT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  ASSERT_EQ(CaptureOperator::frames.size(), 6U);
  for (const auto& owner : owners) {
    unsigned sequence = 0;
    for (unsigned index = 0; index < CaptureOperator::frames.size(); ++index) {
      if (CaptureOperator::computed_owners[index] == owner.get()) {
        EXPECT_EQ(CaptureOperator::frames[index].sequence, sequence++);
      }
    }
    EXPECT_EQ(sequence, 3U);
    EXPECT_EQ(owner->starts, 1U);
    EXPECT_EQ(owner->stops, 1U);
    EXPECT_FALSE(owner->in_use());
  }
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  EXPECT_EQ(CaptureOperator::leased_releases, 2U);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, ActiveExternalStreamIsRejectedWithoutStoppingOrReconfiguringIt) {
  // Key setup: supply a capture whose stream is already active on behalf of the caller.
  // Key assertion: admission fails before Configure and does not stop or reconfigure that external
  // stream.
  CaptureOperator::reset();
  auto [plan, resource] = make_capture_plan();
  ASSERT_TRUE(plan.ok());
  auto owner = std::make_shared<CaptureSession>();
  owner->streaming = true;  // Simulate a caller-owned stream before SDK admission.
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(CaptureOperator::configures, 0U);
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  EXPECT_TRUE(owner->streaming);
  EXPECT_EQ(owner->stops, 0U);
  EXPECT_FALSE(owner->in_use());
  EXPECT_EQ(owner->configuration, kExpectedConfiguration);
  owner->streaming = false;  // The caller, not SDK cleanup, retires its stream.
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(CaptureAcceptance, ClosedStagingRollsBackAndCloseAfterStagingRejectsBeforeConfigure) {
  // Key setup: reject a closed owner, stage a valid replacement in the same set, then close it.
  // Key assertion: run admission rejects before Configure/default creation and releases the
  // provisional lease.
  CaptureOperator::reset();
  auto [plan, resource] = make_capture_plan();
  ASSERT_TRUE(plan.ok());
  auto closed = std::make_shared<CaptureSession>();
  closed->close();
  RunBindings bindings;
  EXPECT_FALSE(essential::bind_resource_fd(bindings, resource, closed));
  auto owner = std::make_shared<CaptureSession>();
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  owner->close();
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(CaptureOperator::configures, 0U);
  EXPECT_EQ(CaptureOperator::default_opens, 0U);
  EXPECT_TRUE(CaptureOperator::frames.empty());
  EXPECT_EQ(owner->starts, 0U);
  EXPECT_FALSE(owner->in_use());
}
}  // namespace
}  // namespace holoscan
