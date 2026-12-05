/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <array>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include "../common/allocation_counter.hpp"
#include "core/operator_spec_compiler_access.hpp"
#include "core/run_bindings_internal.hpp"
#include "essential/fd_readiness_internal.hpp"

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace holoscan::resource_test {
struct GetterCheckpoint {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered{};
  bool released{};
  bool timed_out{};
  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
};
class FakeCapture : public NativeResource {
 public:
  explicit FakeCapture(bool nonblocking = true) {
    if (::pipe2(fds.data(), O_CLOEXEC | (nonblocking ? O_NONBLOCK : 0)) != 0) {
      throw RuntimeError{Error{ErrorCode::kFailure}};
    }
  }
  static inline int inspected_duplicate = -1;
  static inline std::atomic<unsigned> validations{};
  static inline std::atomic_bool detached_before_destruction{};
  ~FakeCapture() override {
    if (inspected_duplicate >= 0) {
      detached_before_destruction = (::fcntl(inspected_duplicate, F_GETFD) < 0 && errno == EBADF);
    }
    ::close(fds[0]);
    ::close(fds[1]);
  }
  expected<void, Error> validate_run_use() const noexcept override {
    ++validations;
    if (!configured || streaming) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    return {};
  }
  void replace_device() {
    auto lease = try_acquire_use();
    if (!lease)
      throw RuntimeError{lease.error()};
    ::close(fds[0]);
    ::close(fds[1]);
    if (::pipe2(fds.data(), O_NONBLOCK | O_CLOEXEC) != 0)
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  bool reenter_getter{};
  std::shared_ptr<GetterCheckpoint> getter_checkpoint;
  mutable ErrorCode getter_reentry{ErrorCode::kSuccess};
  bool configured{true};
  std::atomic_bool streaming{};
  std::array<int, 2> fds{};
};
class DerivedCapture final : public FakeCapture {};
class SameNameResource final : public NativeResource {};
class DifferentResource final : public NativeResource {};
}  // namespace holoscan::resource_test

namespace holoscan {
template <>
struct ResourceTraits<resource_test::FakeCapture> {
  static constexpr std::string_view name = "task056.fake_capture.v1";
  static int readable_fd(const resource_test::FakeCapture& capture) noexcept {
    if (capture.getter_checkpoint) {
      auto& checkpoint = *capture.getter_checkpoint;
      std::unique_lock lock(checkpoint.mutex);
      checkpoint.entered = true;
      checkpoint.changed.notify_all();
      checkpoint.timed_out = !checkpoint.changed.wait_for(
          lock, std::chrono::seconds{5}, [&] { return checkpoint.released; });
    }
    if (capture.reenter_getter) {
      auto lease = const_cast<resource_test::FakeCapture&>(capture).try_acquire_use();
      capture.getter_reentry = lease ? ErrorCode::kSuccess : lease.error().code;
    }
    return capture.fds[0];
  }
};
template <>
struct ResourceTraits<resource_test::SameNameResource> {
  static constexpr std::string_view name = ResourceTraits<resource_test::FakeCapture>::name;
  static int readable_fd(const resource_test::SameNameResource&) noexcept { return -1; }
};
template <>
struct ResourceTraits<resource_test::DifferentResource> {
  static constexpr std::string_view name = "task056.other_resource.v1";
};

namespace {
using resource_test::FakeCapture;
class Capturing final : public Operator<> {
 public:
  static inline std::atomic<unsigned> configure_calls{};
  static inline std::mutex checkpoint_mutex;
  static inline std::condition_variable checkpoint;
  static inline bool started{};
  static inline std::atomic<unsigned> frames{};
  static inline bool fail_configure{};
  static inline bool replace_declared_type{};
  static inline bool legacy_group{};
  void setup(OperatorSpec& spec) override {
    if (replace_declared_type) {
      spec.resource(same_name_, "capture", BindingSupply::kExternalRequired);
    } else {
      spec.resource(capture_, "capture", BindingSupply::kExternalRequired);
    }
    if (legacy_group) {
      spec.readable_source(ready_, "ready");
      binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
      spec.resource_source(capture_, ready_);
    } else if (replace_declared_type) {
      binding_.declare(spec, ready_, "ready", same_name_);
    } else {
      binding_.declare(spec, ready_, "ready", capture_);
    }
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &Capturing::configure)
        .stage(LifecycleStage::kStart, &Capturing::start_capture)
        .stage(LifecycleStage::kStop, &Capturing::stop_capture)
        .stage(LifecycleStage::kRelease, &Capturing::release_capture);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    char value{};
    if (!owner_->streaming || ::read(owner_->fds[0], &value, 1) != 1) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    ++frames;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    ++configure_calls;
    auto selected = context.resource(capture_);
    if (!selected || !*selected || fail_configure) {
      return LifecycleStatus::kFatalFailure;
    }
    owner_ = *selected;
    return LifecycleStatus::kOk;
  }
  LifecycleStatus start_capture(LifecycleContext&) noexcept {
    owner_->streaming = true;
    {
      const std::lock_guard lock(checkpoint_mutex);
      started = true;
    }
    checkpoint.notify_all();
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_capture(LifecycleContext&) noexcept {
    owner_->streaming = false;
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release_capture(LifecycleContext&) noexcept {
    owner_.reset();
    return LifecycleStatus::kOk;
  }
  ResourceSlot<FakeCapture> capture_;
  ResourceSlot<resource_test::SameNameResource> same_name_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<FakeCapture> owner_;
};

class ResourceChild final : public Graph {
 public:
  const std::optional<OperatorHandle<Capturing>>& capture() const { return capture_; }
  ClockKey timeline() const { return timeline_; }

 protected:
  void compose() override {
    capture_ = op<Capturing>("capture");
    timeline_ = import_clock("timeline");
    set_default_clock(timeline_);
  }

 private:
  std::optional<OperatorHandle<Capturing>> capture_;
  ClockKey timeline_;
};

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, EmbeddedFactoryRetainsTypedGroupAfterGraphDestruction) {
  Capturing::configure_calls = 0;
  Capturing::frames = 0;
  Capturing::fail_configure = false;
  Capturing::replace_declared_type = false;
  ExecutionPlan plan;
  ResourceSelector<FakeCapture> selection;
  {
    Graph graph{"embedded-resource"};
    const auto child = graph.embed<ResourceChild>("child");
    const auto clock = graph.add_clock<RealtimeClock>("clock");
    graph.bind_clock(child, child->timeline(), clock);
    graph.set_default_clock(clock);
    const auto& capture = child->capture();
    if (!capture.has_value()) {
      FAIL() << "Missing embedded capture operator";
    }
    selection = select_resource<FakeCapture>(*capture, "capture");
    EXPECT_THROW(
        static_cast<void>(select_resource<resource_test::SameNameResource>(*capture, "capture")),
        RuntimeError);
    plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
  }
  const std::shared_ptr<FakeCapture> owner = std::make_shared<resource_test::DerivedCapture>();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, selection, owner));
  ASSERT_EQ(::write(owner->fds[1], "e", 1), 1);
  auto session = run_async(plan, std::move(bindings));
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(Capturing::frames, 1U);
  EXPECT_EQ(Capturing::configure_calls, 1U);
  EXPECT_FALSE(owner->in_use());
  EXPECT_FALSE(owner->streaming);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, ReplayRejectsChangedColdRecipeWithIdenticalPortableFacts) {
  Capturing::configure_calls = 0;
  Capturing::replace_declared_type = false;
  Capturing::fail_configure = false;
  Capturing::legacy_group = false;
  Graph graph{"resource-recipe-replay"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  auto owner = std::make_shared<FakeCapture>();
  RunBindings bindings;
  ASSERT_TRUE(
      essential::bind_resource_fd(bindings, select_resource<FakeCapture>(op, "capture"), owner));
  struct RestoreRecipe {
    ~RestoreRecipe() { Capturing::legacy_group = false; }
  };
  const RestoreRecipe restore;
  Capturing::legacy_group = true;
  auto session = run_async(plan, std::move(bindings));
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(Capturing::configure_calls, 0U);
  EXPECT_FALSE(owner->in_use());
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH" &&
           diagnostic.detail &&
           diagnostic.detail->error.message == "RUNTIME_OPERATOR_REPLAY_MISMATCH";
  }));
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, DeclaredBaseAdmitsDerivedOwnerAndPreservesItsExactRunIdentity) {
  Capturing::configure_calls = 0;
  Capturing::frames = 0;
  Capturing::fail_configure = false;
  Capturing::replace_declared_type = false;
  Graph graph{"resource-subclass"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const auto selected = select_resource<FakeCapture>(op, "capture");
  for (unsigned iteration = 0; iteration < 2; ++iteration) {
    const std::shared_ptr<FakeCapture> owner = std::make_shared<resource_test::DerivedCapture>();
    RunBindings bindings;
    const auto staged = essential::bind_resource_fd(bindings, selected, owner);
    ASSERT_TRUE(staged) << staged.error().message;
    ASSERT_EQ(::write(owner->fds[1], "d", 1), 1);
    auto session = run_async(plan, std::move(bindings));
    const bool finished = session.wait_for(std::chrono::seconds{5});
    if (!finished)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(finished);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_FALSE(owner->in_use());
    EXPECT_FALSE(owner->streaming);
    EXPECT_EQ(Capturing::frames, iteration + 1);
    EXPECT_EQ(Capturing::configure_calls, iteration + 1);
  }
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, UnrelatedNativeTypeCannotSelectARegisteredNameItReuses) {
  Capturing::replace_declared_type = false;
  Graph graph{"same-resource-name"};
  auto op = graph.op<Capturing>("capture");
  EXPECT_THROW(static_cast<void>(select_resource<resource_test::SameNameResource>(op, "capture")),
               RuntimeError);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, CompileReplayRejectsNativeTypeChangeWithLocatedCause) {
  Capturing::replace_declared_type = false;
  Capturing::configure_calls = 0;
  Graph graph{"compile-resource-replay"};
  graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  struct RestoreDeclaredType {
    ~RestoreDeclaredType() { Capturing::replace_declared_type = false; }
  };
  const RestoreDeclaredType restore;
  Capturing::replace_declared_type = true;
  const auto plan = compile(graph);
  EXPECT_FALSE(plan.ok());
  const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& value) {
    return value.token == "TEMPORAL_CONTRACT_SETUP_FAILED";
  });
  ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
  if (!diagnostic->detail.has_value()) {
    FAIL() << "Missing resource replay detail";
  }
  EXPECT_EQ(diagnostic->detail->operation, DiagnosticOperation::kSetup);
  EXPECT_EQ(diagnostic->detail->operator_path, "capture");
  EXPECT_EQ(diagnostic->detail->error.code, ErrorCode::kIncompatible);
  EXPECT_EQ(diagnostic->detail->error.message, "RESOURCE_DECLARATION_REPLAY_MISMATCH");
  EXPECT_FALSE(std::ranges::any_of(plan.diagnostics(), [](const auto& value) {
    return value.token == "COMPILER_DIAGNOSTIC_TOKEN_UNREGISTERED";
  }));
  EXPECT_EQ(Capturing::configure_calls, 0U);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, ReplayedResourceTypeCannotChangeBehindIdenticalPortableFacts) {
  Capturing::configure_calls = 0;
  Capturing::fail_configure = false;
  Graph graph{"resource-type-replay"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  auto owner = std::make_shared<FakeCapture>();
  RunBindings bindings;
  ASSERT_TRUE(
      essential::bind_resource_fd(bindings, select_resource<FakeCapture>(op, "capture"), owner));
  struct RestoreDeclaredType {
    ~RestoreDeclaredType() { Capturing::replace_declared_type = false; }
  };
  const RestoreDeclaredType restore_declared_type;
  Capturing::replace_declared_type = true;
  auto session = run_async(plan, std::move(bindings));
  const bool finished = session.wait_for(std::chrono::seconds{5});
  if (!finished)
    session.request_stop();
  session.wait();
  Capturing::replace_declared_type = false;
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(Capturing::configure_calls, 0U);
  EXPECT_FALSE(owner->in_use());
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH" &&
           diagnostic.detail &&
           diagnostic.detail->error.message == "RUNTIME_OPERATOR_REPLAY_MISMATCH";
  }));
}

template <typename Binding>
void check_group_declaration_atomicity() {
  if constexpr (requires(Binding& binding,
                         OperatorSpec& spec,
                         ReadableSource& source,
                         ResourceSlot<FakeCapture>& slot) {
                  binding.declare(spec, source, "ready", slot);
                }) {
    OperatorSpec spec;
    ResourceSlot<FakeCapture> slot;
    ReadableSource source;
    Binding binding;
    EXPECT_THROW(binding.declare(spec, source, "ready", slot), RuntimeError);
    EXPECT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 0U);
    EXPECT_TRUE(detail::OperatorSpecCompilerAccess::resource_facts(spec).empty());
    spec.resource(slot, "capture");
    OperatorSpec other;
    ResourceSlot<FakeCapture> foreign;
    other.resource(foreign, "capture");
    EXPECT_THROW(binding.declare(spec, source, "ready", foreign), RuntimeError);
    EXPECT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 0U);
    ReadableSource taken;
    spec.readable_source(taken, "taken");
    EXPECT_THROW(binding.declare(spec, source, "taken", slot), RuntimeError);
    EXPECT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 1U);
    EXPECT_TRUE(detail::OperatorSpecCompilerAccess::resource_facts(spec).front().source.empty());
    ASSERT_NO_THROW(binding.declare(spec, source, "ready", slot));
    ASSERT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 2U);
    const auto declared = detail::OperatorSpecCompilerAccess::source(spec, 1U);
    EXPECT_EQ(declared.declaration, &source);
    EXPECT_EQ(declared.binding.supply, BindingSupply::kExternalRequired);
    EXPECT_EQ(declared.binding.resource, "capture");
    EXPECT_EQ(detail::OperatorSpecCompilerAccess::resource_facts(spec).front().source, "ready");
    Binding repeated;
    ReadableSource second;
    EXPECT_THROW(repeated.declare(spec, second, "second", slot), RuntimeError);
    EXPECT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 2U);
    EXPECT_NO_THROW(spec.readable_source(second, "second"));
  } else {
    ADD_FAILURE() << "typed grouped FD declaration is unavailable";
  }
}

// REQ: OPERATOR-094
TEST(RunResources, UngroupedFDDeclarationDefaultsToExternalSupply) {
  OperatorSpec spec;
  ReadableSource source;
  essential::FDReadinessBinding binding;
  spec.readable_source(source, "ready");
  binding.declare(spec, source);
  ASSERT_EQ(detail::OperatorSpecCompilerAccess::source_count(spec), 1U);
  EXPECT_EQ(detail::OperatorSpecCompilerAccess::source(spec, 0U).binding.supply,
            BindingSupply::kExternalRequired);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, GroupedFDDeclarationRejectsWithoutPublishingPartialState) {
  check_group_declaration_atomicity<essential::FDReadinessBinding>();
}

template <typename Context>
constexpr bool has_resource_accessor =
    requires(Context& context, ResourceSlot<FakeCapture>& slot) { context.resource(slot); };

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, LifecycleAccessorNamesTheAuthoritativeResource) {
  EXPECT_TRUE(has_resource_accessor<LifecycleContext>);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, GroupRejectsIndependentEntriesAndFailedCaptureRollsBack) {
  Graph graph{"resource-group"};
  auto op = graph.op<Capturing>("capture");
  const auto resource = select_resource<FakeCapture>(op, "capture");
  const auto source = select_source<ReadableSource>(op, "ready");
  EXPECT_THROW(static_cast<void>(select_resource<resource_test::DifferentResource>(op, "capture")),
               RuntimeError);
  auto owner = std::make_shared<FakeCapture>();
  RunBindings bindings;
  EXPECT_FALSE(bind_resource(bindings, resource, owner));
  EXPECT_FALSE(essential::bind_fd(bindings, source, essential::borrow_fd(owner->fds[0])));
  const int saved = owner->fds[0];
  owner->fds[0] = -1;
  EXPECT_FALSE(essential::bind_resource_fd(bindings, resource, owner));
  owner->fds[0] = saved;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  EXPECT_FALSE(essential::bind_resource_fd(bindings, resource, owner));
  EXPECT_FALSE(owner->in_use());  // Staging retains ownership; admission takes the lease.
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, CaptureLeaseIsExclusiveAndOrdinaryCleanupPreservesPlanAndOwner) {
  Capturing::configure_calls = 0;
  Capturing::frames = 0;
  Capturing::fail_configure = false;
  Graph graph{"resource-reuse"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  auto resource = select_resource<FakeCapture>(op, "capture");
  auto owner = std::make_shared<FakeCapture>();
  for (unsigned iteration = 0; iteration < 2; ++iteration) {
    {
      const std::lock_guard lock(Capturing::checkpoint_mutex);
      Capturing::started = false;
    }
    RunBindings first;
    ASSERT_TRUE(essential::bind_resource_fd(first, resource, owner));
    RunBindings prestaged;
    ASSERT_TRUE(essential::bind_resource_fd(prestaged, resource, owner));
    auto session = run_async(plan, std::move(first));
    {
      std::unique_lock lock(Capturing::checkpoint_mutex);
      ASSERT_TRUE(Capturing::checkpoint.wait_for(
          lock, std::chrono::seconds{5}, [] { return Capturing::started; }));
    }
    EXPECT_TRUE(owner->in_use());
    EXPECT_TRUE(owner->streaming);
    auto managed_mutation = owner->try_acquire_use();
    EXPECT_FALSE(managed_mutation);
    auto competing = run_async(plan, std::move(prestaged));
    competing.wait();
    EXPECT_EQ(competing.termination(), RunTermination::kFailed);
    EXPECT_TRUE(std::ranges::any_of(competing.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.detail &&
             diagnostic.detail->error.message == "RESOURCE_EXCLUSIVE_USE_CONFLICT";
    }));
    RunBindings conflict;
    const auto rejected = essential::bind_resource_fd(conflict, resource, owner);
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kNotReady);
    EXPECT_TRUE(rejected.error().message.starts_with("RESOURCE_EXCLUSIVE_USE_CONFLICT"));
    EXPECT_EQ(Capturing::configure_calls, iteration + 1);
    ASSERT_EQ(::write(owner->fds[1], "x", 1), 1);
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_FALSE(owner->streaming);
    EXPECT_FALSE(owner->in_use());
  }
  EXPECT_EQ(Capturing::frames, 2U);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, RetainsNativeOwnerAcrossGraphDestructionAndDetachesBeforeFinalRelease) {
  Capturing::fail_configure = false;
  Capturing::frames = 0;
  ExecutionPlan plan;
  ResourceSelector<FakeCapture> resource;
  SourceSelector<ReadableSource> source;
  {
    Graph graph{"retained-resource"};
    auto op = graph.op<Capturing>("capture");
    resource = select_resource<FakeCapture>(op, "capture");
    source = select_source<ReadableSource>(op, "ready");
    op.set_params(NoParams{});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    plan = compile(graph);
    ASSERT_TRUE(plan.ok());
  }
  auto owner = std::make_shared<FakeCapture>();
  const std::weak_ptr<FakeCapture> lifetime = owner;
  const int writer = ::dup(owner->fds[1]);
  ASSERT_GE(writer, 0);
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  FakeCapture::inspected_duplicate =
      essential::detail::FdReadinessTestAccess::descriptor(bindings, source);
  ASSERT_GE(FakeCapture::inspected_duplicate, 0);
  FakeCapture::detached_before_destruction = false;
  owner.reset();
  EXPECT_FALSE(lifetime.expired());
  auto session = run_async(plan, std::move(bindings));
  ASSERT_EQ(::write(writer, "f", 1), 1);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(lifetime.expired());
  EXPECT_TRUE(FakeCapture::detached_before_destruction);
  FakeCapture::inspected_duplicate = -1;
  ::close(writer);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, FailedConfigureReleasesOnlyItsOwnLeaseAndAllowsFreshAdmission) {
  Graph graph{"failed-resource-configure"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const auto resource = select_resource<FakeCapture>(op, "capture");
  auto owner = std::make_shared<FakeCapture>();
  Capturing::fail_configure = true;
  RunBindings first;
  ASSERT_TRUE(essential::bind_resource_fd(first, resource, owner));
  auto rejected = run_async(plan, std::move(first));
  rejected.wait();
  EXPECT_EQ(rejected.termination(), RunTermination::kFailed);
  EXPECT_FALSE(owner->in_use());
  EXPECT_FALSE(owner->streaming);
  Capturing::fail_configure = false;
  RunBindings second;
  ASSERT_TRUE(essential::bind_resource_fd(second, resource, owner));
  ASSERT_EQ(::write(owner->fds[1], "f", 1), 1);
  auto accepted = run_async(plan, std::move(second));
  accepted.wait();
  EXPECT_EQ(accepted.termination(), RunTermination::kRequestedCompleted);
  EXPECT_FALSE(owner->in_use());
  EXPECT_FALSE(owner->streaming);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, ManagedReplacementAfterStagingIsRejectedBeforeConfigure) {
  Capturing::fail_configure = false;
  Capturing::configure_calls = 0;
  Graph graph{"replaced-resource"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const auto resource = select_resource<FakeCapture>(op, "capture");
  auto owner = std::make_shared<FakeCapture>();
  RunBindings stale;
  ASSERT_TRUE(essential::bind_resource_fd(stale, resource, owner));
  owner->replace_device();
  ASSERT_EQ(::write(owner->fds[1], "x", 1), 1);
  auto rejected = run_async(plan, std::move(stale));
  rejected.wait();
  ASSERT_EQ(rejected.termination(), RunTermination::kFailed);
  ASSERT_EQ(Capturing::configure_calls, 0U);
  EXPECT_FALSE(owner->in_use());
  RunBindings fresh;
  ASSERT_TRUE(essential::bind_resource_fd(fresh, resource, owner));
  auto accepted = run_async(plan, std::move(fresh));
  accepted.wait();
  EXPECT_EQ(accepted.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(Capturing::configure_calls, 1U);
}

// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(RunResources, MissingInvalidAndForeignResourcesFailBeforeConfigure) {
  Capturing::configure_calls = 0;
  Graph graph{"resource-admission"};
  auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  auto missing = run_async(plan);
  missing.wait();
  EXPECT_EQ(missing.termination(), RunTermination::kFailed);
  auto owner = std::make_shared<FakeCapture>();
  owner->configured = false;
  RunBindings invalid;
  ASSERT_TRUE(
      essential::bind_resource_fd(invalid, select_resource<FakeCapture>(op, "capture"), owner));
  auto rejected = run_async(plan, std::move(invalid));
  rejected.wait();
  EXPECT_EQ(rejected.termination(), RunTermination::kFailed);
  EXPECT_FALSE(owner->in_use());
  owner->configured = true;
  Graph other{"foreign"};
  auto other_op = other.op<Capturing>("capture");
  RunBindings foreign;
  ASSERT_TRUE(essential::bind_resource_fd(
      foreign, select_resource<FakeCapture>(other_op, "capture"), owner));
  auto wrong = run_async(plan, std::move(foreign));
  wrong.wait();
  EXPECT_EQ(wrong.termination(), RunTermination::kFailed);
  EXPECT_TRUE(std::ranges::any_of(wrong.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.source.vertex.value == 0U && diagnostic.detail &&
           diagnostic.detail->operator_path.empty() &&
           diagnostic.detail->error.message.find("RESOURCE_FOREIGN_OPERATOR") != std::string::npos;
  }));
  EXPECT_FALSE(owner->in_use());
  EXPECT_EQ(Capturing::configure_calls, 0U);
}
// REQ: OPERATOR-087
// REQ: OPERATOR-089
TEST(RunResources, GroupedCaptureRejectsBlockingDescriptorAndReleasesReservation) {
  Graph graph{"blocking-grouped-fd"};
  const auto op = graph.op<Capturing>("reader");
  const auto owner = std::make_shared<FakeCapture>(false);
  const int flags = fcntl(owner->fds[0], F_GETFL);
  RunBindings bindings;
  const auto staged =
      essential::bind_resource_fd(bindings, select_resource<FakeCapture>(op, "capture"), owner);
  EXPECT_FALSE(staged);
  if (!staged) {
    EXPECT_EQ(staged.error().code, ErrorCode::kInvalidArgument);
    EXPECT_NE(staged.error().message.find("FD_NONBLOCK_REQUIRED"), std::string::npos);
    EXPECT_NE(staged.error().message.find("operator=reader source=ready slot=capture"),
              std::string::npos);
  }
  EXPECT_FALSE(owner->in_use());
  EXPECT_EQ(fcntl(owner->fds[0], F_GETFL), flags);
}

// REQ: OPERATOR-087
TEST(RunResources, FdGetterReentryRejectsUseWithoutDeadlockOrRevisionChange) {
  // The bounded child turns the original mutex self-deadlock into a deterministic test failure.
  // Both idle captures must keep one revision, while getter reentry observes the capture lease.
  EXPECT_EXIT(
      {
        alarm(3U);
        Graph graph{"reentrant-fd-getter"};
        const auto op = graph.op<Capturing>("reader");
        const auto owner = std::make_shared<FakeCapture>();
        owner->reenter_getter = true;
        const auto resource = select_resource<FakeCapture>(op, "capture");
        RunBindings first;
        RunBindings second;
        const auto one = essential::bind_resource_fd(first, resource, owner);
        const auto two = essential::bind_resource_fd(second, resource, owner);
        auto first_state = detail::RunBindingsAccess::consume(first);
        auto second_state = detail::RunBindingsAccess::consume(second);
        const bool ok =
            one && two && owner->getter_reentry == ErrorCode::kNotReady && !owner->in_use() &&
            first_state && second_state &&
            (*first_state)->resources[0].revision == (*second_state)->resources[0].revision;
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0),
      "");
}

// REQ: OPERATOR-087
TEST(RunResources, CaptureReservationRejectsConcurrentManagedMutationAndReleasesAfterward) {
  Graph graph{"reserved-fd-getter"};
  const auto op = graph.op<Capturing>("reader");
  const auto owner = std::make_shared<FakeCapture>();
  {
    const auto before = owner->try_acquire_use();
    ASSERT_TRUE(before);
  }
  const auto checkpoint = std::make_shared<resource_test::GetterCheckpoint>();
  owner->getter_checkpoint = checkpoint;
  const auto resource = select_resource<FakeCapture>(op, "capture");
  RunBindings bindings;
  auto staged = std::async(std::launch::async,
                           [&] { return essential::bind_resource_fd(bindings, resource, owner); });
  struct Release {
    std::shared_ptr<resource_test::GetterCheckpoint> checkpoint;
    ~Release() { checkpoint->release(); }
  };
  const Release release{checkpoint};
  {
    std::unique_lock lock(checkpoint->mutex);
    ASSERT_TRUE(checkpoint->changed.wait_for(
        lock, std::chrono::seconds{5}, [&] { return checkpoint->entered; }));
  }
  const auto mutation = owner->try_acquire_use();
  EXPECT_FALSE(mutation);
  if (!mutation)
    EXPECT_EQ(mutation.error().code, ErrorCode::kNotReady);
  checkpoint->release();
  EXPECT_TRUE(staged.get());
  EXPECT_FALSE(checkpoint->timed_out);
  EXPECT_FALSE(owner->in_use());
  const auto after = owner->try_acquire_use();
  EXPECT_TRUE(after);
}

// REQ: OPERATOR-087
TEST(RunResources, CaptureAllocationAndDuplicateStageFailuresReleaseLeaseAndDescriptor) {
  Graph graph{"capture-failure-cleanup"};
  const auto op = graph.op<Capturing>("reader");
  const auto owner = std::make_shared<FakeCapture>();
  const auto resource = select_resource<FakeCapture>(op, "capture");
  RunBindings bindings;
  const int unused = fcntl(owner->fds[0], F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(unused, 0);
  close(unused);
  expected<void, Error> failed;
  {
    const holoscan::test::ScopedAllocationFailure failure{0U};
    failed = essential::bind_resource_fd(bindings, resource, owner);
  }
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kResourceExhausted);
  EXPECT_FALSE(owner->in_use());
  EXPECT_EQ(fcntl(unused, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
  ASSERT_TRUE(essential::bind_resource_fd(bindings, resource, owner));
  const auto duplicate = essential::bind_resource_fd(bindings, resource, owner);
  ASSERT_FALSE(duplicate);
  EXPECT_EQ(duplicate.error().code, ErrorCode::kDuplicateName);
  EXPECT_FALSE(owner->in_use());
}

class StandaloneRequired final : public Operator<> {
 public:
  static inline unsigned configured{};
  void setup(OperatorSpec& spec) override {
    spec.resource(capture_, "capture", BindingSupply::kExternalRequired);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &StandaloneRequired::configure);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnClock{std::chrono::milliseconds{1}});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    ++configured;
    return LifecycleStatus::kOk;
  }
  ResourceSlot<FakeCapture> capture_;
};

// REQ: OPERATOR-087
TEST(RunResources, MissingSecondRequiredOwnerRejectsBeforeAnyResourceValidationOrLifecycle) {
  Graph graph{"required-owner-pre-admission"};
  const auto first = graph.op<StandaloneRequired>("first");
  graph.op<StandaloneRequired>("second");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto owner = std::make_shared<FakeCapture>();
  RunBindings bindings;
  ASSERT_TRUE(bind_resource(bindings, select_resource<FakeCapture>(first, "capture"), owner));
  FakeCapture::validations = 0U;
  StandaloneRequired::configured = 0U;
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(std::chrono::seconds{5}));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(FakeCapture::validations, 0U);
  EXPECT_EQ(StandaloneRequired::configured, 0U);
  EXPECT_FALSE(owner->in_use());
  const auto found = std::ranges::find_if(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE" && diagnostic.detail &&
           diagnostic.detail->operator_path == "second";
  });
  ASSERT_NE(found, session.diagnostics().end());
  EXPECT_EQ(found->detail->error.code, ErrorCode::kNotFound);
  for (const auto field :
       {"RESOURCE_EXTERNAL_REQUIRED", "slot=capture", "required=", "provided=missing", "remedy="})
    EXPECT_NE(found->detail->error.message.find(field), std::string::npos) << field;
}

// REQ: OPERATOR-087
TEST(RunResources, ChangedSelectionRetainsKnownOwnerBeforeDeclarationValidation) {
  Graph graph{"changed-resource-context"};
  const auto op = graph.op<StandaloneRequired>("second");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const auto selected =
      detail::ResourceSelectorAccess::state(select_resource<FakeCapture>(op, "capture"));
  auto changed = std::make_shared<detail::ResourceSelection>(*selected);
  // Key setup: registration still belongs to this Plan, but this is a different declaration.
  changed->declaration =
      std::make_shared<detail::ResourceDeclarationDescriptor>(*selected->declaration);
  RunBindings bindings;
  ASSERT_TRUE(detail::RunBindingsAccess::stage_resource(
      bindings, changed, std::make_shared<FakeCapture>()));
  StandaloneRequired::configured = 0U;
  auto session = run_async(plan, std::move(bindings));
  ASSERT_TRUE(session.wait_for(std::chrono::seconds{5}));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(StandaloneRequired::configured, 0U);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.source.vertex.value != 0U && diagnostic.detail &&
           diagnostic.detail->operator_path == "second" &&
           diagnostic.detail->error.message.find("RESOURCE_DECLARATION_CHANGED") !=
               std::string::npos;
  }));
}

// REQ: OPERATOR-087
// REQ: OPERATOR-089
TEST(RunResources, OnePlanSelectsTwoDistinctOwnersWithoutRetainingThePreviousCapture) {
  Capturing::configure_calls = 0U;
  Capturing::frames = 0U;
  Capturing::fail_configure = false;
  Capturing::replace_declared_type = false;
  Capturing::legacy_group = false;
  Graph graph{"distinct-run-resources"};
  const auto op = graph.op<Capturing>("capture");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  const auto selector = select_resource<FakeCapture>(op, "capture");
  const std::array owners{std::make_shared<FakeCapture>(), std::make_shared<FakeCapture>()};
  ASSERT_NE(owners[0]->fds[0], owners[1]->fds[0]);
  for (std::size_t index = 0U; index < owners.size(); ++index) {
    // Key setup: both owners stay alive; each run receives only its selected owner's event.
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_resource_fd(bindings, selector, owners[index]));
    const char value = static_cast<char>('a' + index);
    ASSERT_EQ(write(owners[index]->fds[1], &value, 1U), 1);
    auto session = run_async(plan, std::move(bindings));
    const bool finished = session.wait_for(std::chrono::seconds{5});
    if (!finished)
      session.request_stop();
    session.wait();
    ASSERT_TRUE(finished);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_FALSE(owners[index]->in_use());
    EXPECT_FALSE(owners[index]->streaming);
    EXPECT_EQ(Capturing::frames.load(), index + 1U);
    char unread{};
    EXPECT_EQ(read(owners[index]->fds[0], &unread, 1U), -1);
    EXPECT_EQ(errno, EAGAIN);
  }
  EXPECT_EQ(Capturing::configure_calls.load(), 2U);
}

}  // namespace
}  // namespace holoscan
