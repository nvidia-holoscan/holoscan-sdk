/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include <cuda_runtime_api.h>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/essential/fd_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "common/cuda_test_utils.hpp"
#include "native_wait_probe.hpp"
#include "runtime/runtime_callback_context.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime_cuda_green_context_test_support.hpp"

namespace holoscan::resource_retirement_test {
using namespace std::chrono_literals;
enum class CudaMode { kNone, kFake, kReal };
class Device;
struct Probe {
  Probe() {
    std::array<char, 40> name{};
    const std::string pattern = "/tmp/resource-retirement-XXXXXX";
    std::copy(pattern.begin(), pattern.end(), name.begin());
    const int descriptor = ::mkstemp(name.data());
    if (descriptor < 0)
      throw RuntimeError{Error{ErrorCode::kFailure, "fixture lock file"}};
    ::close(descriptor);
    lock_path = name.data();
  }
  ~Probe() { ::unlink(lock_path.c_str()); }
  CudaMode cuda{};
  std::string lock_path;
  std::atomic<unsigned> creates{};
  std::atomic<unsigned> release_attempts{};
  std::atomic<unsigned> closes{};
  std::atomic<unsigned> getters{};
  std::atomic<unsigned> computes{};
  std::atomic<unsigned> gpu_completions{};
  std::atomic_bool all_releases_leased{true};
  std::atomic_bool gate_next_stop{};
  std::atomic_bool fail_next_start{};
  std::atomic_bool premature_release{};
  std::atomic<cudaStream_t> stream{};
  std::mutex mutex;
  std::condition_variable changed;
  std::array<std::weak_ptr<Device>, 16> owners{};
  test::BlockingHostState gate;
  std::shared_ptr<std::atomic<unsigned>> backing_destructions =
      std::make_shared<std::atomic<unsigned>>();

  bool wait_computes(unsigned count) {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] { return computes.load() >= count; });
  }
  bool wait_gpu(unsigned count) {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] { return gpu_completions.load() >= count; });
  }
  std::shared_ptr<Device> owner(unsigned serial) {
    const std::lock_guard lock(mutex);
    return owners.at(serial).lock();
  }
};
struct Backing {
  explicit Backing(std::shared_ptr<std::atomic<unsigned>> counter, unsigned value)
      : destroyed(std::move(counter)), values{static_cast<std::int32_t>(value), 91, 92, 93} {}
  ~Backing() { destroyed->fetch_add(1U); }
  std::shared_ptr<std::atomic<unsigned>> destroyed;
  std::array<std::int32_t, 4> values;
};
class Device final : public NativeResource {
  // Fixture role: an exclusive file lock makes premature reopen observable; eventfd supplies
  // readiness, while independently shared Backing models storage that may outlive native close.
 public:
  explicit Device(std::shared_ptr<Probe> state) : probe(std::move(state)) {
    serial = probe->creates.load() + 1U;
    backing = std::make_shared<Backing>(probe->backing_destructions, serial);
    lock = ::open(probe->lock_path.c_str(), O_RDWR | O_CLOEXEC);
    if (lock < 0 || ::flock(lock, LOCK_EX | LOCK_NB) != 0) {
      if (lock >= 0)
        ::close(lock);
      lock = -1;
      throw RuntimeError{Error{ErrorCode::kNotReady, "exclusive device still open"}};
    }
    fd = ::eventfd(1U, EFD_CLOEXEC | EFD_NONBLOCK);
    if (fd < 0) {
      ::close(lock);
      lock = -1;
      throw RuntimeError{Error{ErrorCode::kFailure, "fixture eventfd"}};
    }
    probe->creates.fetch_add(1U);
  }
  ~Device() override { close_native(); }
  void close_native() noexcept {
    if (event != nullptr) {
      static_cast<void>(cudaEventDestroy(event));
      event = nullptr;
    }
    if (fd >= 0)
      ::close(std::exchange(fd, -1));
    if (lock >= 0)
      ::close(std::exchange(lock, -1));
    backing.reset();
    closed.store(true, std::memory_order_release);
  }
  expected<void, Error> signal() const noexcept {
    if (closed.load(std::memory_order_acquire))
      return make_unexpected(Error{ErrorCode::kClosed});
    const std::uint64_t value = 1U;
    return ::write(fd, &value, sizeof(value)) == sizeof(value)
               ? expected<void, Error>{}
               : make_unexpected(Error{ErrorCode::kFailure});
  }
  std::shared_ptr<Probe> probe;
  unsigned serial{};
  int lock{-1};
  int fd{-1};
  cudaEvent_t event{};
  std::atomic_bool closed{};
  std::shared_ptr<Backing> backing;
};
std::shared_ptr<Probe>& active_probe() {
  static std::shared_ptr<Probe> value;
  return value;
}
expected<std::shared_ptr<Device>, Error> create_device(LifecycleContext&) {
  auto owner = std::make_shared<Device>(active_probe());
  const std::lock_guard guard(owner->probe->mutex);
  owner->probe->owners.at(owner->serial) = owner;
  return owner;
}
expected<void, Error> release_device(Device& owner) noexcept {
  owner.probe->release_attempts.fetch_add(1U);
  if (!owner.in_use())
    owner.probe->all_releases_leased.store(false);
  if (owner.event != nullptr && cudaEventQuery(owner.event) != cudaSuccess) {
    owner.probe->premature_release.store(true);
    return make_unexpected(Error{ErrorCode::kNotReady, "inverse CUDA work still pending"});
  }
  owner.close_native();
  owner.probe->closes.fetch_add(1U);
  return {};
}
}  // namespace holoscan::resource_retirement_test

namespace holoscan {
template <>
struct ResourceTraits<resource_retirement_test::Device> {
  static constexpr std::string_view name = "holoscan.test.resource_retirement.Device.v1";
  static int readable_fd(const resource_retirement_test::Device& owner) noexcept {
    owner.probe->getters.fetch_add(1U);
    return owner.closed.load() ? -1 : owner.fd;
  }
};
namespace {
using namespace std::chrono_literals;
using namespace resource_retirement_test;

class RetirementOperator final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(resource_,
                  "device",
                  BindingSupply::kOperator,
                  ResourceFactory<Device>{create_device, release_device, LifecycleStage::kArm});
    binding_.declare(spec, ready_, "ready", resource_);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &RetirementOperator::arm)
        .stage(LifecycleStage::kStart, &RetirementOperator::start_stage)
        .stage(LifecycleStage::kStop, &RetirementOperator::stop_stage);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    std::uint64_t value{};
    if (!owner_ || owner_->closed.load() ||
        ::read(owner_->fd, &value, sizeof(value)) != sizeof(value))
      return make_unexpected(
          Error{ErrorCode::kFailure, "read from closed or empty fixture device"});
    auto& probe = *owner_->probe;
    if (probe.cuda != CudaMode::kNone)
      probe.stream.store(context.cuda_stream().get());
    if (probe.cuda == CudaMode::kReal && cudaLaunchHostFunc(
                                             probe.stream.load(),
                                             [](void* value) {
                                               auto& state = *static_cast<Probe*>(value);
                                               const std::lock_guard lock(state.mutex);
                                               state.gpu_completions.fetch_add(1U);
                                               state.changed.notify_all();
                                             },
                                             &probe) != cudaSuccess)
      return make_unexpected(
          Error{ErrorCode::kFailure, "post-barrier CUDA stream submission failed"});
    const std::lock_guard lock(probe.mutex);
    probe.computes.fetch_add(1U);
    probe.changed.notify_all();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto selected = context.resource(resource_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = std::move(*selected);
    return LifecycleStatus::kOk;
  }
  LifecycleStatus start_stage(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward &&
        owner_->probe->fail_next_start.exchange(false)) {
      context.report_error(ErrorCode::kFailure, "candidate Start failure");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_stage(LifecycleContext& context) noexcept {
    if (!owner_ || !owner_->probe->gate_next_stop.exchange(false))
      return LifecycleStatus::kOk;
    auto& probe = *owner_->probe;
    const auto stream = probe.stream.load();
    // Submit after the controller's restart fences and earlier barriers. Native release must
    // wait for this exact inverse callback's work, even though Stop itself has returned.
    if (stream == nullptr ||
        cudaEventCreateWithFlags(&owner_->event, cudaEventDisableTiming) != cudaSuccess ||
        cudaLaunchHostFunc(stream, test::blocking_host_callback, &probe.gate) != cudaSuccess ||
        cudaEventRecord(owner_->event, stream) != cudaSuccess) {
      context.report_error(ErrorCode::kFailure, "inverse CUDA submission failed");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  ResourceSlot<Device> resource_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<Device> owner_;
};

class DescriptorProbe final : public test::NativeWaitProbe {
 public:
  std::atomic<int> application_fd{-1};
  std::atomic<unsigned> submissions{};

 private:
  void before_wait(std::uint32_t, std::span<const pollfd> descriptors) noexcept override {
    if (descriptors.size() != 2U || descriptors[1].fd < 0)
      return;
    application_fd.store(descriptors[1].fd);
    submissions.fetch_add(1U, std::memory_order_release);
  }
};

template <typename Predicate>
bool wait_until(Predicate predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  return predicate();
}

class ResourceFactoryRetirement : public ::testing::Test {
  // Topology: one FD-triggered source in the device partition; the test controller requests
  // Start/Arm restarts. CUDA variants add inverse-stage work on that source's bound stream.
 protected:
  struct SessionCleanup {
    ResourceFactoryRetirement& fixture;
    ~SessionCleanup() {
      fixture.stop();
      fixture.control_.reset();
      fixture.session_.reset();
    }
  };
  void SetUp() override {
    active_probe() = probe_ = std::make_shared<Probe>();
    waits_ = std::make_shared<DescriptorProbe>();
  }
  void TearDown() override {
    // Opens even a not-yet-started host callback; always runs before any session/front joins.
    test::release_blocking_host(probe_->gate);
    stop();
    control_.reset();
    session_.reset();
    EXPECT_TRUE(probe_->all_releases_leased.load());
    EXPECT_FALSE(waits_->overflowed());
    active_probe().reset();
  }
  bool start(CudaMode mode, std::uint32_t sms = 0U) {
    probe_->cuda = mode;
    Graph graph{"resource-retirement"};
    const auto source = graph.op<RetirementOperator>("source");
    graph.partition("device").add(source);
    graph.lifecycle().allow_external_restart(source);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 8U,
                                                                 .max_pending_transactions = 8U,
                                                                 .max_receipts = 16U,
                                                                 .max_fenced_operators = 16U,
                                                                 .max_candidate_generations = 16U,
                                                                 .max_events = 128U,
                                                                 .max_audit_records = 32U,
                                                                 .max_quiesce_records = 32U,
                                                                 .max_rollback_records = 64U};
    if (mode != CudaMode::kNone)
      options.deployment.bind_cuda_green_context("device",
                                                 {.device = DeviceId{0}, .sm_count = sms});
    plan_ =
        detail::RuntimeTestPlanAccess::with_external_wait_observer(compile(graph, options), waits_);
    if (mode == CudaMode::kReal) {
      lifecycle_ = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
      plan_ =
          detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan_, lifecycle_);
    }
    if (!plan_.ok()) {
      ADD_FAILURE() << plan_.json();
      return false;
    }
    session_.emplace(run_async(plan_));
    if (!probe_->wait_computes(1U))
      return false;
    const auto target = session_->operator_ref(plan_.lifecycle_restart_targets().front().target);
    if (!target)
      return false;
    target_ = *target;
    const std::array targets{target_};
    const std::array stages{LifecycleStage::kArm, LifecycleStage::kStart};
    auto control =
        session_->lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
    if (!control)
      return false;
    control_.emplace(std::move(*control));
    return true;
  }
  expected<LifecycleRestartReceipt, Error> request(LifecycleStage stage) {
    return control_->request_restart(target_, LifecycleRestartOptions{.from_stage = stage});
  }
  bool restart(LifecycleStage stage, LifecycleTransactionState state) {
    auto receipt = request(stage);
    if (!receipt) {
      ADD_FAILURE() << "restart request rejected";
      return false;
    }
    const auto terminal = control_->await(*receipt, 5s);
    if (!terminal) {
      ADD_FAILURE() << "restart did not terminate";
      return false;
    }
    EXPECT_EQ(terminal->state, state);
    return terminal->state == state;
  }
  void stop() {
    if (!session_)
      return;
    test::release_blocking_host(probe_->gate);
    session_->request_stop();
    EXPECT_TRUE(session_->wait_for(5s));
    session_->wait();
  }
  std::shared_ptr<Probe> probe_;
  std::shared_ptr<DescriptorProbe> waits_;
  std::shared_ptr<detail::RuntimeResourceLifecycleTestControl> lifecycle_;
  ExecutionPlan plan_;
  std::optional<RunSession> session_;
  std::optional<LifecycleControlHandle> control_;
  OperatorRef target_;
};

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRetirement, StartRetainsAttachmentAndArmReopensWhileOldWrapperIsRetained) {
  // Key setup: hold the old wrapper through Start restart, signal again, then restart from factory
  // Arm. Key assertion: Start retains descriptor/getter identity; Arm closes native ownership
  // despite wrapper retention.
  ASSERT_TRUE(start(CudaMode::kNone));
  auto old = probe_->owner(1U);
  ASSERT_TRUE(old);
  ASSERT_TRUE(wait_until([&] { return waits_->submissions.load() != 0U; }));
  const int descriptor = waits_->application_fd.load();
  const auto getters = probe_->getters.load();
  ASSERT_TRUE(restart(LifecycleStage::kStart, LifecycleTransactionState::kPublished));
  const auto submissions = waits_->submissions.load();
  ASSERT_TRUE(old->signal());
  ASSERT_TRUE(probe_->wait_computes(2U));
  ASSERT_TRUE(wait_until([&] { return waits_->submissions.load() > submissions; }));
  EXPECT_EQ(waits_->application_fd.load(), descriptor);
  EXPECT_EQ(probe_->getters.load(), getters);
  EXPECT_EQ(probe_->creates.load(), 1U);
  EXPECT_EQ(probe_->closes.load(), 0U);
  EXPECT_EQ(probe_->owner(1U).get(), old.get());
  EXPECT_TRUE(old->in_use());
  ASSERT_TRUE(restart(LifecycleStage::kArm, LifecycleTransactionState::kPublished));
  ASSERT_TRUE(probe_->wait_computes(3U));
  EXPECT_EQ(probe_->creates.load(), 2U);
  EXPECT_EQ(probe_->closes.load(), 1U);
  EXPECT_TRUE(old->closed.load());
  EXPECT_FALSE(old->in_use());
  const auto rejected = old->signal();
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kClosed);
  const auto replacement = probe_->owner(2U);
  ASSERT_TRUE(replacement);
  EXPECT_NE(replacement.get(), old.get());
  EXPECT_TRUE(replacement->in_use());
  EXPECT_FALSE(replacement->closed.load());
  stop();
  EXPECT_EQ(probe_->closes.load(), 2U);
  EXPECT_TRUE(session_->diagnostics().empty());
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRetirement,
       ProviderKeepsIndependentTensorBackingAfterClosingRetainedWrapper) {
  // Key setup: export CPU backing through DLPack, retain its Tensor, then replace the factory
  // owner. Key assertion: native wrapper closes while Tensor data survives; backing dies only when
  // its last owner drops.
  ASSERT_TRUE(start(CudaMode::kNone));
  auto old = probe_->owner(1U);
  ASSERT_TRUE(old);
  struct Export {
    DLManagedTensor tensor{};
    std::int64_t shape{4};
    std::shared_ptr<Backing> backing;
  };
  auto exporter = std::make_unique<Export>();
  exporter->backing = old->backing;
  exporter->tensor.dl_tensor = DLTensor{.data = exporter->backing->values.data(),
                                        .device = {kDLCPU, 0},
                                        .ndim = 1,
                                        .dtype = {kDLInt, 32, 1},
                                        .shape = &exporter->shape,
                                        .strides = nullptr,
                                        .byte_offset = 0U};
  exporter->tensor.manager_ctx = exporter.get();
  exporter->tensor.deleter = [](DLManagedTensor* value) {
    delete static_cast<Export*>(value->manager_ctx);
  };
  auto imported = make_tensor_from_dlpack(&exporter->tensor);
  ASSERT_TRUE(imported);
  static_cast<void>(exporter.release());
  ASSERT_TRUE(restart(LifecycleStage::kArm, LifecycleTransactionState::kPublished));
  ASSERT_TRUE(probe_->wait_computes(2U));
  EXPECT_TRUE(old->closed.load());
  EXPECT_EQ(old->backing, nullptr);
  EXPECT_EQ(probe_->backing_destructions->load(), 0U);
  ASSERT_TRUE(imported->synchronize_for_host());
  const auto* data = imported->data_as<std::int32_t>();
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(data[0], 1);
  EXPECT_EQ(data[3], 93);
  *imported = Tensor{};
  EXPECT_EQ(probe_->backing_destructions->load(), 1U);
  stop();
  EXPECT_EQ(probe_->backing_destructions->load(), 2U);
  EXPECT_TRUE(session_->diagnostics().empty());
}

#if HOLOSCAN_CUDA_GREEN_CONTEXT_AVAILABLE
// REQ: OPERATOR-087
TEST_F(ResourceFactoryRetirement,
       NativeSyncFailureSuppressesReleaseAndRestoreAndRetainsExclusiveOwner) {
  // Key setup: inject a CUDA synchronization error using the driver shim during Arm restart.
  // Key assertion: no release/replacement occurs; quarantined ownership and the exclusive lock
  // survive session drop.
  auto driver = detail::cuda_test::make_state();
  driver.uuid_offset = 0x96U;
  const detail::cuda_test::FakeDriverScope driver_scope(driver);
  const SessionCleanup cleanup{*this};  // Join before the driver shim and its state disappear.
  driver.stream_synchronize_result = CUDA_ERROR_UNKNOWN;
  ASSERT_TRUE(start(CudaMode::kFake, 80U));
  const std::weak_ptr<Device> weak = probe_->owner(1U);
  ASSERT_TRUE(restart(LifecycleStage::kArm, LifecycleTransactionState::kFailedStopped));
  stop();
  EXPECT_EQ(probe_->creates.load(), 1U);
  EXPECT_EQ(probe_->release_attempts.load(), 0U);
  EXPECT_GT(driver.stream_synchronize_calls, 0U);
  EXPECT_TRUE(driver.destroyed_streams.empty());
  EXPECT_TRUE(std::any_of(
      session_->diagnostics().begin(), session_->diagnostics().end(), [](const auto& row) {
        return row.detail &&
               (row.detail->error.message.find("cuStreamSynchronize") != std::string::npos ||
                std::any_of(
                    row.detail->causes.begin(), row.detail->causes.end(), [](const auto& cause) {
                      return cause.message.find("cuStreamSynchronize") != std::string::npos;
                    }));
      }));
  control_.reset();
  session_.reset();
  const auto retained = weak.lock();
  ASSERT_TRUE(retained);
  EXPECT_TRUE(retained->in_use());
  EXPECT_FALSE(retained->closed.load());
  const int contender = ::open(probe_->lock_path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(contender, 0);
  EXPECT_EQ(::flock(contender, LOCK_EX | LOCK_NB), -1);
  ::close(contender);
}
#endif

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRetirement,
       InverseSubmittedCudaWorkFinishesBeforeReleaseAndRestoredStreamRemainsUsable) {
  // Key setup: on real CUDA, gate work submitted by Stop and fail the next forward Start.
  // Key assertion: the receipt cannot finish before gate release; rollback restores usable stream
  // progress.
  const auto capability = query_cuda_green_context_capability(DeviceId{0});
  if (!capability)
    GTEST_SKIP() << capability.error().message;
  const auto sms = capability->max_structured_context_count * capability->structured_sm_quantum;
  if (sms == 0U)
    GTEST_SKIP() << "device exposes no structured SM group";
  ASSERT_TRUE(start(CudaMode::kReal, sms));
  ASSERT_TRUE(restart(LifecycleStage::kArm, LifecycleTransactionState::kPublished));
  ASSERT_TRUE(probe_->wait_computes(2U));
  ASSERT_TRUE(probe_->wait_gpu(2U));
  const auto stream = probe_->stream.load();
  ASSERT_NE(stream, nullptr);
  EXPECT_EQ(probe_->closes.load(), 1U);
  auto old = probe_->owner(2U);
  ASSERT_TRUE(old);
  probe_->gate_next_stop.store(true);
  probe_->fail_next_start.store(true);
  const auto prior_barriers = lifecycle_->barrier_calls.load(std::memory_order_acquire);
  auto receipt = request(LifecycleStage::kArm);
  ASSERT_TRUE(receipt);
  // Fixture TearDown and stop() release the gate before join even if an ASSERT exits here.
  ASSERT_TRUE(test::wait_until_started(probe_->gate));
  ASSERT_TRUE(wait_until(
      [&] { return lifecycle_->barrier_calls.load(std::memory_order_acquire) > prior_barriers; }));
  // The Runtime has reached this cleanup. Leave the gate closed while waiting passively for
  // the receipt: missing synchronization reaches native release's unfinished-event rejection.
  const auto blocked = control_->await(*receipt, 50ms);
  EXPECT_FALSE(blocked);
  if (!blocked)
    EXPECT_EQ(blocked.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(probe_->release_attempts.load(), 1U);
  EXPECT_EQ(probe_->creates.load(), 2U);
  EXPECT_FALSE(old->closed.load());
  test::release_blocking_host(probe_->gate);
  const auto terminal = control_->await(*receipt, 5s);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->state, LifecycleTransactionState::kRolledBack);
  ASSERT_TRUE(probe_->wait_computes(3U));
  ASSERT_TRUE(probe_->wait_gpu(3U));
  EXPECT_EQ(probe_->stream.load(), stream);
  EXPECT_EQ(probe_->creates.load(), 4U);
  EXPECT_EQ(probe_->closes.load(), 3U);
  EXPECT_TRUE(old->closed.load());
  EXPECT_FALSE(old->in_use());
  EXPECT_FALSE(probe_->premature_release.load());
  auto current = probe_->owner(4U);
  ASSERT_TRUE(current);
  ASSERT_TRUE(current->signal());
  ASSERT_TRUE(probe_->wait_computes(4U));
  ASSERT_TRUE(probe_->wait_gpu(4U));
  stop();
  EXPECT_EQ(probe_->closes.load(), 4U);
  EXPECT_FALSE(probe_->premature_release.load());
}
}  // namespace
}  // namespace holoscan
