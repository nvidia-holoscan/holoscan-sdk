/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime_notification_source.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/parameter_schema.hpp>

#include "../core/readiness_source_internal.hpp"
#include "physical_readiness_binding.hpp"
#include "runtime_test_controls.hpp"

namespace holoscan::detail {
namespace {

enum class NotificationSenderTerminal : std::uint8_t {
  kNotReady,
  kActive,
  kStale,
  kClosed,
};

struct NotificationSenderRecord {
  std::atomic<std::size_t> lifetime_references{1U};  // registry owner
  std::atomic<std::size_t> sender_references{};
  std::atomic<std::size_t> active_calls{};
  std::atomic_bool claimed{};
  std::atomic<NotificationSenderTerminal> terminal{NotificationSenderTerminal::kNotReady};
  ClockRef clock;
  PhysicalReadinessControl control;
  std::uint64_t source_generation{};
  bool managed{};
  std::atomic<LifecycleTransitionPhase> installing{LifecycleTransitionPhase::kNone};
  LifecycleTransitionPhase failure_phase{LifecycleTransitionPhase::kNone};
  std::array<char, 512> failure_message{};
  std::atomic<ErrorCode> failure_code{ErrorCode::kSuccess};
  RuntimeCallbackFailureTestControl* test_callback_failure_control{};
};

[[nodiscard]] Error terminal_error(NotificationSenderTerminal terminal) noexcept {
  switch (terminal) {
    case NotificationSenderTerminal::kNotReady:
      return Error{ErrorCode::kNotReady};
    case NotificationSenderTerminal::kActive:
      return Error{ErrorCode::kSuccess};
    case NotificationSenderTerminal::kStale:
      return Error{ErrorCode::kStaleEndpoint};
    case NotificationSenderTerminal::kClosed:
      return Error{ErrorCode::kClosed};
  }
  return Error{ErrorCode::kFailure};
}

void retain_sender_record(void* opaque) noexcept {
  auto& record = *static_cast<NotificationSenderRecord*>(opaque);
  record.sender_references.fetch_add(1U, std::memory_order_relaxed);
  record.lifetime_references.fetch_add(1U, std::memory_order_relaxed);
}

void release_sender_record(void* opaque) noexcept {
  auto* const record = static_cast<NotificationSenderRecord*>(opaque);
  if (record->sender_references.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
    record->claimed.store(false, std::memory_order_release);
  }
  if (record->lifetime_references.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
    delete record;
  }
}

void release_registry_record(NotificationSenderRecord* record) noexcept {
  if (record != nullptr &&
      record->lifetime_references.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
    delete record;
  }
}

void leave_sender_call(NotificationSenderRecord& record) noexcept {
  if (record.active_calls.fetch_sub(1U, std::memory_order_seq_cst) == 1U) {
    record.active_calls.notify_all();
  }
}

[[nodiscard]] expected<void, Error> post_notification(void* opaque) noexcept {
  auto& record = *static_cast<NotificationSenderRecord*>(opaque);
  NotificationSenderTerminal terminal = record.terminal.load(std::memory_order_seq_cst);
  if (terminal != NotificationSenderTerminal::kActive) {
    return make_unexpected(terminal_error(terminal));
  }
  record.active_calls.fetch_add(1U, std::memory_order_seq_cst);
  terminal = record.terminal.load(std::memory_order_seq_cst);
  if (terminal != NotificationSenderTerminal::kActive) {
    leave_sender_call(record);
    return make_unexpected(terminal_error(terminal));
  }

  auto accepted_at = record.clock.now();
  auto posted = accepted_at ? record.control.post_notification(*accepted_at)
                            : expected<void, Error>{make_unexpected(accepted_at.error())};
  leave_sender_call(record);
  return posted;
}

void transition_record(NotificationSenderRecord& record,
                       NotificationSenderTerminal terminal) noexcept {
  record.terminal.store(terminal, std::memory_order_seq_cst);
  std::size_t active = record.active_calls.load(std::memory_order_seq_cst);
  while (active != 0U) {
    record.active_calls.wait(active, std::memory_order_relaxed);
    active = record.active_calls.load(std::memory_order_seq_cst);
  }
}

void copy_failure_message(std::array<char, 512>& destination, std::string_view message) noexcept {
  auto count = std::min(message.size(), destination.size() - 1U);
  while (count != 0U && !valid_utf8(message.substr(0, count)))
    --count;
  std::memcpy(destination.data(), message.data(), count);
  destination[count] = '\0';
}

[[nodiscard]] expected<void, Error> fail_callback(void* opaque, const Error& error) noexcept {
  auto& record = *static_cast<NotificationSenderRecord*>(opaque);
  auto terminal = record.terminal.load(std::memory_order_seq_cst);
  if (terminal != NotificationSenderTerminal::kActive)
    return make_unexpected(terminal_error(terminal));
  if (error.code == ErrorCode::kSuccess)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  record.active_calls.fetch_add(1U, std::memory_order_seq_cst);
  terminal = NotificationSenderTerminal::kActive;
  if (!record.terminal.compare_exchange_strong(
          terminal, NotificationSenderTerminal::kClosed, std::memory_order_seq_cst)) {
    leave_sender_call(record);
    return make_unexpected(terminal_error(terminal));
  }
  // Preserve the admitted call's origin before its physical failure wakes the owner, which may
  // finish installation concurrently with the bounded diagnostic copy below.
  const auto phase = record.installing.load(std::memory_order_acquire);
  const auto accepted = record.control.try_fail(error.code);
  if (!accepted) {
    leave_sender_call(record);
    return make_unexpected(accepted.error());
  }
  if (record.test_callback_failure_control != nullptr)
    record.test_callback_failure_control->physical_failure_claimed(record.source_generation);
  // Error-only bounded UTF-8 capture; normal posting and readiness observation stay unchanged.
  copy_failure_message(record.failure_message, error.message);
  record.failure_phase = phase;
  record.failure_code.store(error.code, std::memory_order_release);
  leave_sender_call(record);
  return {};
}

[[nodiscard]] bool contains(std::span<const VertexId> owners, VertexId owner) noexcept {
  return std::find(owners.begin(), owners.end(), owner) != owners.end();
}

}  // namespace

struct RuntimeNotificationSourceRegistry::Impl {
  struct InstallFailure {
    std::uint64_t generation{};
    LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
    InstallFailureOrigin origin{InstallFailureOrigin::kAdmission};
    ErrorCode code{ErrorCode::kSuccess};
    std::array<char, 512> message{};
    bool reported{};
  };
  struct CallbackEvidence {
    // Installation returns on its first error. A failed startup, forward publication, or restore
    // terminates the run, so at most one failed primary and one failed restore can be pending.
    // Keep them separate so restoration cannot erase its primary cause.
    std::array<InstallFailure, 2> installation;
  };
  struct SourceEntry {
    VertexId owner{};
    RuntimePortBindingRequest request;
    ClockRef clock;
    std::vector<NotificationSenderRecord*> sender_records;
    PhysicalReadinessControl control;
    PhysicalReadinessControl drain_control;
    LifecycleFenceId drain_cut{};
    std::uint64_t current_generation{};
    bool restarting{};
    bool source_ended{};
    std::uint64_t reported_callback_generation{};
    std::unique_ptr<CallbackEvidence> callback_evidence;
  };

  std::shared_ptr<PhysicalReadinessBindingFactory> factory;
  std::vector<SourceEntry> sources;
  std::vector<PhysicalReadinessControl> restart_control_scratch;
  std::vector<NotificationSenderRecord*> records;
  bool startup_armed{};
  bool closed{};

  ~Impl() {
    for (NotificationSenderRecord* record : records) {
      release_registry_record(record);
    }
  }

  [[nodiscard]] SourceEntry* find(SourceId source) noexcept {
    const auto found = std::find_if(sources.begin(), sources.end(), [&](const SourceEntry& row) {
      return row.request.source == source;
    });
    return found == sources.end() ? nullptr : &*found;
  }

  using CallbackFailureVisitor = void (*)(void*, VertexId, SourceId, ErrorCode, std::string_view,
                                          LifecycleTransitionPhase) noexcept;

  static void report_installation_failure(SourceEntry& entry, InstallFailure& failure,
                                          const PhysicalReadinessFailureSnapshot& physical,
                                          bool terminal, void* context,
                                          CallbackFailureVisitor visit, bool& failed) noexcept {
    if (failure.code == ErrorCode::kSuccess)
      return;
    failed = true;
    if (failure.reported)
      return;
    failure.reported = true;
    // Every installer return was offered to the same first-winner arbitration. An earlier
    // managed or unmanaged winner covers that offer; setup/admission errors are independent.
    if (failure.origin == InstallFailureOrigin::kTerminalOffer && terminal &&
        failure.generation == physical.generation)
      return;
    visit(context,
          entry.owner,
          entry.request.source,
          failure.code,
          failure.message.data(),
          failure.phase);
  }

  [[nodiscard]] static bool visit_source_callback_failures(SourceEntry& entry, void* context,
                                                           CallbackFailureVisitor visit) noexcept {
    if (!entry.callback_evidence)
      return false;
    bool failed = false;
    const auto physical = entry.control.failure_snapshot();
    const bool terminal = physical.code != ErrorCode::kSuccess;
    const NotificationSenderRecord* accepted = nullptr;
    if (terminal) {
      for (const auto* record : entry.sender_records) {
        if (record->managed && record->source_generation == physical.generation &&
            record->failure_code.load(std::memory_order_acquire) != ErrorCode::kSuccess) {
          accepted = record;
          break;
        }
      }
    }
    auto& installation = entry.callback_evidence->installation;
    // Preserve a primary setup error before a restoration winner when both are retained.
    if (accepted != nullptr && accepted->failure_phase == LifecycleTransitionPhase::kRestoreOld)
      report_installation_failure(
          entry, installation[0], physical, terminal, context, visit, failed);
    if (terminal) {
      failed = true;
      if (entry.reported_callback_generation != physical.generation) {
        entry.reported_callback_generation = physical.generation;
        visit(context,
              entry.owner,
              entry.request.source,
              accepted != nullptr ? accepted->failure_code.load(std::memory_order_acquire)
                                  : physical.code,
              accepted != nullptr ? std::string_view{accepted->failure_message.data()}
                                  : std::string_view{},
              accepted != nullptr ? accepted->failure_phase : LifecycleTransitionPhase::kNone);
      }
    }
    for (auto& failure : installation)
      report_installation_failure(entry, failure, physical, terminal, context, visit, failed);
    return failed;
  }
};

RuntimeNotificationSourceRegistry::RuntimeNotificationSourceRegistry(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

RuntimeNotificationSourceRegistry::~RuntimeNotificationSourceRegistry() {
  close();
}

expected<std::unique_ptr<RuntimeNotificationSourceRegistry>, Error>
RuntimeNotificationSourceRegistry::create(
    std::span<const RuntimeNotificationSourceDescriptor> descriptors) {
  if (descriptors.empty()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    std::vector<PhysicalReadinessBindingDescriptor> physical;
    physical.reserve(descriptors.size());
    auto impl = std::make_unique<Impl>();
    impl->sources.reserve(descriptors.size());
    std::size_t record_count = 0U;
    for (const auto& descriptor : descriptors) {
      if (!descriptor.owner || descriptor.request.kind != RuntimeEventKind::kNotification ||
          descriptor.sender_reference_capacity == 0U ||
          descriptor.clock.id() != descriptor.request.reference_clock ||
          record_count >
              std::numeric_limits<std::size_t>::max() - descriptor.sender_reference_capacity) {
        return make_unexpected(Error{ErrorCode::kInvalidArgument});
      }
      record_count += descriptor.sender_reference_capacity;
      physical.push_back(PhysicalReadinessBindingDescriptor{
          .request = descriptor.request,
          .wake_requirement = descriptor.wake_requirement,
          .wake_mode = descriptor.wake_mode,
          .execution_lane = descriptor.request.execution_lane,
          .wake_state = descriptor.wake_state,
          .wake = descriptor.wake,
          .publication_wake_state = descriptor.publication_wake_state,
          .publication_wake = descriptor.publication_wake,
          .test_callback_failure_control = descriptor.test_callback_failure_control,
      });
      impl->sources.push_back(Impl::SourceEntry{
          .owner = descriptor.owner,
          .request = descriptor.request,
          .clock = descriptor.clock,
          .current_generation = descriptor.request.source_generation,
          .callback_evidence =
              descriptor.callback_family ? std::make_unique<Impl::CallbackEvidence>() : nullptr,
      });
    }
    auto factory = PhysicalReadinessBindingFactory::create(physical);
    if (!factory) {
      return make_unexpected(std::move(factory.error()));
    }
    impl->factory = std::move(*factory);
    impl->restart_control_scratch.resize(descriptors.size());
    impl->records.reserve(record_count);
    for (std::size_t source_index = 0U; source_index < descriptors.size(); ++source_index) {
      auto& entry = impl->sources[source_index];
      entry.sender_records.reserve(descriptors[source_index].sender_reference_capacity);
      for (std::uint32_t index = 0U; index < descriptors[source_index].sender_reference_capacity;
           ++index) {
        auto record = std::make_unique<NotificationSenderRecord>();
        record->test_callback_failure_control =
            descriptors[source_index].test_callback_failure_control;
        entry.sender_records.push_back(record.get());
        impl->records.push_back(record.release());
      }
    }
    return std::unique_ptr<RuntimeNotificationSourceRegistry>(
        new RuntimeNotificationSourceRegistry(std::move(impl)));
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#endif
}

expected<std::unique_ptr<PortBinding>, Error> RuntimeNotificationSourceRegistry::bind(
    const RuntimePortBindingRequest& request, TimePoint start_coordinate) noexcept {
  if (impl_ == nullptr || impl_->closed) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  Impl::SourceEntry* const entry = impl_->find(request.source);
  if (entry == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  if (request.plan_generation != entry->request.plan_generation ||
      request.run_generation != entry->request.run_generation ||
      request.source_generation != entry->request.source_generation) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  auto binding = impl_->factory->bind(request, start_coordinate);
  if (!binding) {
    return make_unexpected(std::move(binding.error()));
  }
  auto control = impl_->factory->control(
      request.source, request.plan_generation, request.run_generation, request.source_generation);
  if (!control) {
    return make_unexpected(std::move(control.error()));
  }
  entry->control = std::move(*control);
  return binding;
}

expected<NotificationSender, Error> RuntimeNotificationSourceRegistry::acquire_sender(
    VertexId owner, NotificationSource& source, LifecycleStage stage,
    LifecycleTransitionPhase phase) noexcept {
  if (impl_ == nullptr || impl_->closed) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  if (stage != LifecycleStage::kArm || (phase != LifecycleTransitionPhase::kStartupForward &&
                                        phase != LifecycleTransitionPhase::kRestartForward)) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  const NotificationSourceRef ref = ReadinessSourceAccess::ref(source);
  Impl::SourceEntry* const entry = impl_->find(ref.id());
  if (entry == nullptr || entry->owner != owner ||
      ref != ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(
                 entry->request.source, entry->request.plan_generation)) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if ((phase == LifecycleTransitionPhase::kStartupForward && impl_->startup_armed) ||
      (phase == LifecycleTransitionPhase::kRestartForward && !entry->restarting)) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  const std::uint64_t desired_generation = [&] {
    if (phase == LifecycleTransitionPhase::kStartupForward) {
      return entry->current_generation;
    }
    return entry->current_generation == std::numeric_limits<std::uint64_t>::max()
               ? std::uint64_t{0U}
               : entry->current_generation + 1U;
  }();
  if (desired_generation == 0U ||
      (phase == LifecycleTransitionPhase::kStartupForward && !entry->control)) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  for (NotificationSenderRecord* record : entry->sender_records) {
    // Callback and legacy sender admission share this pool. A released callback's accepted
    // fatal cause remains source-owned even when a restart also requests a legacy sender.
    if (record->failure_code.load(std::memory_order_acquire) != ErrorCode::kSuccess)
      continue;
    bool expected = false;
    if (!record->claimed.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
      continue;
    }
    record->clock = entry->clock;
    record->managed = false;
    record->failure_code.store(ErrorCode::kSuccess, std::memory_order_relaxed);
    record->control = phase == LifecycleTransitionPhase::kStartupForward
                          ? entry->control
                          : PhysicalReadinessControl{};
    record->source_generation = desired_generation;
    record->sender_references.store(1U, std::memory_order_relaxed);
    record->lifetime_references.fetch_add(1U, std::memory_order_relaxed);
    record->terminal.store(NotificationSenderTerminal::kNotReady, std::memory_order_release);
    return ReadinessSourceAccess::make_sender(
        record, &retain_sender_record, &release_sender_record, &post_notification);
  }
  return make_unexpected(Error{ErrorCode::kResourceExhausted});
}

expected<NativeCallbackIngress, Error> RuntimeNotificationSourceRegistry::acquire_callback(
    SourceId source, LifecycleTransitionPhase phase) noexcept {
  if (!impl_ || impl_->closed)
    return make_unexpected(Error{ErrorCode::kClosed});
  auto* entry = impl_->find(source);
  if (entry == nullptr || !entry->control || entry->restarting)
    return make_unexpected(Error{ErrorCode::kNotReady});
  for (auto* record : entry->sender_records) {
    // An accepted failure remains source-owned evidence after its emitter releases its record.
    // A failed physical generation cannot publish a successor, so this finite tombstone is never
    // recycled into a restored emitter and its cause cannot be erased by cold admission.
    if (record->failure_code.load(std::memory_order_acquire) != ErrorCode::kSuccess)
      continue;
    bool available = false;
    if (!record->claimed.compare_exchange_strong(available, true, std::memory_order_acq_rel))
      continue;
    record->clock = entry->clock;
    record->control = entry->control;
    record->source_generation = entry->current_generation;
    record->managed = true;
    record->installing.store(phase, std::memory_order_relaxed);
    record->failure_code.store(ErrorCode::kSuccess, std::memory_order_relaxed);
    record->sender_references.store(1U, std::memory_order_relaxed);
    record->lifetime_references.fetch_add(1U, std::memory_order_relaxed);
    record->terminal.store(NotificationSenderTerminal::kActive, std::memory_order_release);
    return NativeCallbackIngress{
        .sender = ReadinessSourceAccess::make_sender(
            record, &retain_sender_record, &release_sender_record, &post_notification),
        .state = record,
        .fail = &fail_callback};
  }
  return make_unexpected(Error{ErrorCode::kResourceExhausted});
}

void RuntimeNotificationSourceRegistry::finish_callback_install(SourceId source) noexcept {
  auto* entry = impl_ ? impl_->find(source) : nullptr;
  if (entry == nullptr)
    return;
  for (auto* record : entry->sender_records) {
    if (record->managed && record->source_generation == entry->current_generation)
      record->installing.store(LifecycleTransitionPhase::kNone, std::memory_order_release);
  }
}

void RuntimeNotificationSourceRegistry::record_callback_install_failure(
    SourceId source, const Error& error, LifecycleTransitionPhase phase,
    InstallFailureOrigin origin) noexcept {
  auto* entry = impl_ ? impl_->find(source) : nullptr;
  if (entry == nullptr || !entry->callback_evidence || error.code == ErrorCode::kSuccess)
    return;
  auto& failure = entry->callback_evidence
                      ->installation[phase == LifecycleTransitionPhase::kRestoreOld ? 1U : 0U];
  // Repeated cleanup cannot replace an earlier retained failure even if a caller revisits it.
  if (failure.code != ErrorCode::kSuccess)
    return;
  failure.generation = entry->control.failure_snapshot().generation;
  failure.phase = phase;
  failure.origin = origin;
  failure.code = error.code;
  copy_failure_message(failure.message, error.message);
}

bool RuntimeNotificationSourceRegistry::has_callback_failure() const noexcept {
  if (!impl_)
    return false;
  for (const auto& entry : impl_->sources) {
    if (entry.callback_evidence &&
        (entry.control.failure_snapshot().code != ErrorCode::kSuccess ||
         std::ranges::any_of(entry.callback_evidence->installation, [](const auto& failure) {
           return failure.code != ErrorCode::kSuccess;
         })))
      return true;
  }
  return false;
}

bool RuntimeNotificationSourceRegistry::visit_callback_failures(
    void* context, void (*visit)(void*, VertexId, SourceId, ErrorCode, std::string_view,
                                 LifecycleTransitionPhase) noexcept) noexcept {
  if (!impl_)
    return false;
  bool failed = false;
  for (auto& entry : impl_->sources) {
    const bool source_failed = Impl::visit_source_callback_failures(entry, context, visit);
    failed = source_failed || failed;
  }
  return failed;
}

expected<void, Error> RuntimeNotificationSourceRegistry::arm_startup() noexcept {
  if (impl_ == nullptr || impl_->closed || impl_->startup_armed) {
    return make_unexpected(
        Error{impl_ == nullptr || impl_->closed ? ErrorCode::kClosed : ErrorCode::kDuplicateName});
  }
  for (const auto& entry : impl_->sources) {
    if (!entry.control) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
  }
  for (auto& entry : impl_->sources) {
    for (NotificationSenderRecord* record : entry.sender_records) {
      if (!record->managed && record->claimed.load(std::memory_order_acquire) &&
          record->source_generation == entry.current_generation) {
        record->terminal.store(NotificationSenderTerminal::kActive, std::memory_order_release);
      }
    }
  }
  impl_->startup_armed = true;
  return {};
}

expected<void, Error> RuntimeNotificationSourceRegistry::seal_notifications(
    VertexId owner, SourceId source) noexcept {
  if (impl_ == nullptr || impl_->closed)
    return make_unexpected(Error{ErrorCode::kClosed});
  auto* entry = impl_->find(source);
  if (entry == nullptr || entry->owner != owner)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto sealed = entry->control.seal_notifications();
  if (!sealed)
    return make_unexpected(std::move(sealed.error()));
  entry->source_ended = true;
  return {};
}

expected<bool, Error> RuntimeNotificationSourceRegistry::notifications_drained(
    VertexId owner, SourceId source) const noexcept {
  if (impl_ == nullptr || impl_->closed)
    return make_unexpected(Error{ErrorCode::kClosed});
  const auto* entry = impl_->find(source);
  if (entry == nullptr || entry->owner != owner)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  return entry->control.notifications_drained();
}

bool RuntimeNotificationSourceRegistry::has_ended_source(
    std::span<const VertexId> owners) const noexcept {
  return impl_ != nullptr &&
         std::any_of(impl_->sources.begin(), impl_->sources.end(), [&](const auto& entry) {
           return entry.source_ended && contains(owners, entry.owner);
         });
}

expected<void, Error> RuntimeNotificationSourceRegistry::cut_notifications(
    std::span<const VertexId> owners, LifecycleFenceId cut) noexcept {
  if (impl_ == nullptr || impl_->closed)
    return make_unexpected(Error{ErrorCode::kClosed});
  for (auto& entry : impl_->sources) {
    if (!contains(owners, entry.owner))
      continue;
    auto result = entry.control.cut_notifications(cut);
    if (!result) {
      release_notification_cut(owners, cut);
      return make_unexpected(result.error());
    }
    entry.drain_control = entry.control;
    entry.drain_cut = cut;
  }
  return {};
}

expected<bool, Error> RuntimeNotificationSourceRegistry::notification_cut_drained(
    std::span<const VertexId> owners, LifecycleFenceId cut) const noexcept {
  if (impl_ == nullptr || impl_->closed)
    return make_unexpected(Error{ErrorCode::kClosed});
  for (const auto& entry : impl_->sources) {
    if (!contains(owners, entry.owner))
      continue;
    if (entry.drain_cut != cut)
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    const auto drained = entry.drain_control.notification_cut_drained(cut);
    if (!drained || !*drained)
      return drained;
  }
  return true;
}

void RuntimeNotificationSourceRegistry::release_notification_cut(std::span<const VertexId> owners,
                                                                 LifecycleFenceId cut) noexcept {
  if (impl_ == nullptr)
    return;
  for (auto& entry : impl_->sources) {
    if (!contains(owners, entry.owner) || entry.drain_cut != cut)
      continue;
    const auto released = entry.drain_control.release_notification_cut(cut);
    // A successful generation publication consumes the old capability. Exact retained controls
    // otherwise release their own cut; permanent EOS remains independently sealed.
    const auto physical = entry.drain_control.failure_snapshot();
    const bool terminal_winner =
        !released && physical.terminal &&
        (released.error().code == ErrorCode::kClosed ||
         (physical.code != ErrorCode::kSuccess && released.error().code == physical.code));
    // A concurrent callback failure or normal close is stronger than this temporary cut.
    // Keep exact-cut diagnostics for a live source; do not turn any active error into success.
    assert(released || released.error().code == ErrorCode::kStaleEndpoint || terminal_winner);
    static_cast<void>(terminal_winner);
    entry.drain_control = {};
    entry.drain_cut = 0U;
  }
}

void RuntimeNotificationSourceRegistry::begin_restart(std::span<const VertexId> owners) noexcept {
  if (impl_ == nullptr || impl_->closed) {
    return;
  }
  for (auto& entry : impl_->sources) {
    if (!contains(owners, entry.owner)) {
      continue;
    }
    entry.restarting = true;
    for (NotificationSenderRecord* record : entry.sender_records) {
      if (record->claimed.load(std::memory_order_acquire) &&
          record->source_generation == entry.current_generation) {
        transition_record(*record,
                          record->managed ? NotificationSenderTerminal::kStale
                                          : NotificationSenderTerminal::kNotReady);
      }
    }
  }
}

expected<void, Error> RuntimeNotificationSourceRegistry::publish_restart(
    std::span<const VertexId> owners) noexcept {
  if (impl_ == nullptr || impl_->closed) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  for (std::size_t index = 0U; index < impl_->sources.size(); ++index) {
    auto& entry = impl_->sources[index];
    if (!contains(owners, entry.owner) || !entry.restarting) {
      continue;
    }
    if (entry.source_ended)
      return make_unexpected(Error{ErrorCode::kClosed});
    if (!entry.control) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    if (entry.current_generation == std::numeric_limits<std::uint64_t>::max()) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
    const std::uint64_t next_generation = entry.current_generation + 1U;
    auto control = impl_->factory->control(entry.request.source,
                                           entry.request.plan_generation,
                                           entry.request.run_generation,
                                           next_generation);
    if (!control) {
      return make_unexpected(std::move(control.error()));
    }
    impl_->restart_control_scratch[index] = std::move(*control);
  }
  for (std::size_t index = 0U; index < impl_->sources.size(); ++index) {
    auto& entry = impl_->sources[index];
    if (!contains(owners, entry.owner) || !entry.restarting) {
      continue;
    }
    const std::uint64_t next_generation = entry.current_generation + 1U;
    auto& control = impl_->restart_control_scratch[index];
    for (NotificationSenderRecord* record : entry.sender_records) {
      if (!record->claimed.load(std::memory_order_acquire)) {
        continue;
      }
      if (record->source_generation == entry.current_generation) {
        transition_record(*record, NotificationSenderTerminal::kStale);
      } else if (record->source_generation == next_generation) {
        record->control = control;
        record->terminal.store(NotificationSenderTerminal::kActive, std::memory_order_release);
      }
    }
    entry.control = std::move(control);
    entry.current_generation = next_generation;
    entry.restarting = false;
  }
  return {};
}

void RuntimeNotificationSourceRegistry::rollback_restart(
    std::span<const VertexId> owners) noexcept {
  if (impl_ == nullptr || impl_->closed) {
    return;
  }
  for (auto& entry : impl_->sources) {
    if (!contains(owners, entry.owner) || !entry.restarting) {
      continue;
    }
    for (NotificationSenderRecord* record : entry.sender_records) {
      if (!record->claimed.load(std::memory_order_acquire)) {
        continue;
      }
      const NotificationSenderTerminal terminal =
          !record->managed && record->source_generation == entry.current_generation
              ? NotificationSenderTerminal::kActive
              : NotificationSenderTerminal::kStale;
      record->terminal.store(terminal, std::memory_order_release);
    }
    entry.restarting = false;
  }
}

void RuntimeNotificationSourceRegistry::close() noexcept {
  if (impl_ == nullptr || std::exchange(impl_->closed, true)) {
    return;
  }
  for (NotificationSenderRecord* record : impl_->records) {
    transition_record(*record, NotificationSenderTerminal::kClosed);
  }
  impl_->factory->close_all();
}

}  // namespace holoscan::detail
