/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "../channel/blocked_head_wait_set.hpp"
#include "../channel/payload_descriptor_wire.hpp"
#include "../channel/pod_codec.hpp"
#include "core/diagnostic_reporting.hpp"
#include "runtime_channel_session_impl.hpp"

namespace holoscan::detail {

// Transport ingress, retained-sample caches, pump progress, and blocked-head retry.

RuntimeChannelSession::Impl::SubscriberState::~SubscriberState() {
  clear_samples(0U);
  for (SampleSlot& slot : slots) {
    if (slot.sample_storage_prepared) {
      input->type_ops->destroy_sample_storage(slot.sample.data());
      slot.sample_storage_prepared = false;
    }
  }
  if (descriptor_replacement_sample_prepared) {
    input->type_ops->destroy_sample_storage(descriptor_replacement_sample.data());
    descriptor_replacement_sample_prepared = false;
  }
  if (replacement_sample_prepared) {
    input->type_ops->destroy_sample_storage(replacement_sample.data());
    replacement_sample_prepared = false;
  } else if (replacement_sample_constructed) {
    input->type_ops->destroy_sample(replacement_sample.data());
    replacement_sample_constructed = false;
  }
}

[[nodiscard]] bool RuntimeChannelSession::Impl::SubscriberState::has_pending_direct_ingress()
    const noexcept {
  return std::any_of(slots.begin(), slots.end(), [](const auto& slot) {
    return slot.occupied && slot.direct_ingress_unread;
  });
}

[[nodiscard]] bool
RuntimeChannelSession::Impl::SubscriberState::uses_device_affine_descriptor_import()
    const noexcept {
  return (tensor_endpoint.has_value() ||
          (tensor_schema_endpoint != nullptr && cross_process_transport)) &&
         tensor_device.valid();
}

[[nodiscard]] expected<bool, Error>
RuntimeChannelSession::Impl::SubscriberState::has_pending_transport() const noexcept {
  if (direct_process_local) {
    return has_pending_direct_ingress();
  }
  if (externally_driven_import || clock_health_endpoint) {
    if (tensor_endpoint.has_value()) {
      return RuntimeChannelBindingAccess::has_pending_catalog_tensor_operation(*tensor_endpoint);
    }
    if (tensor_schema_endpoint != nullptr) {
      return RuntimeChannelBindingAccess::has_pending_catalog_tensor_schema_operation(
          *tensor_schema_endpoint);
    }
    if (endpoint == nullptr) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    return channel_internal::CatalogChannelBindingAccess::has_pending_operation(*endpoint);
  }
  if (tensor_endpoint.has_value()) {
    return tensor_endpoint->has_samples();
  }
  if (tensor_schema_endpoint != nullptr) {
    return tensor_schema_endpoint->has_samples();
  }
  if (endpoint == nullptr) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  return endpoint->has_samples();
}

[[nodiscard]] expected<std::uint32_t, Error>
RuntimeChannelSession::Impl::SubscriberState::discard_process_local_transport(
    CudaDeviceCursor* const scan_device) noexcept {
  if (direct_process_local) {
    return 0U;
  }
  if (externally_driven_import || clock_health_endpoint || drain_capacity == 0U) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  const std::scoped_lock lock{mutex};
  std::uint32_t discarded_count = 0U;
  for (; discarded_count < drain_capacity; ++discarded_count) {
    auto pending = has_pending_transport();
    if (!pending) {
      return make_unexpected(std::move(pending).error());
    }
    if (!*pending) {
      return discarded_count;
    }
    auto discarded = discard_one_process_local_transport(scan_device);
    if (!discarded) {
      return make_unexpected(std::move(discarded).error());
    }
  }
  auto excess = has_pending_transport();
  if (!excess) {
    return make_unexpected(std::move(excess).error());
  }
  if (*excess) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  return discarded_count;
}

[[nodiscard]] expected<void, Error>
RuntimeChannelSession::Impl::SubscriberState::discard_one_process_local_transport(
    CudaDeviceCursor* const scan_device) noexcept {
  if (tensor_endpoint.has_value()) {
    if (uses_device_affine_descriptor_import() &&
        (scan_device == nullptr || !scan_device->select(tensor_device))) {
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
    auto discarded = tensor_endpoint->receive_sample();
    if (!discarded) {
      return make_unexpected(std::move(discarded).error());
    }
    return {};
  }
  if (tensor_schema_endpoint != nullptr) {
    auto received = tensor_schema_endpoint->borrow_payload();
    if (!received) {
      return make_unexpected(std::move(received).error());
    }
    const std::span<const std::byte> wire_payload = received->payload();
    const RuntimePortTypeOps& ops = *input->type_ops;
    const std::size_t descriptor_bytes =
        static_cast<std::size_t>(ops.descriptor_tensor_static_count) * sizeof(PayloadDescriptor);
    if (ops.descriptor_tensor_static_count == 0U ||
        ops.descriptor_tensor_static_count > channel_internal::kMaximumDescriptorTensorFields ||
        ops.descriptor_offset > wire_payload.size() ||
        descriptor_bytes > wire_payload.size() - ops.descriptor_offset) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    for (std::uint32_t index = 0U; index < ops.descriptor_tensor_static_count; ++index) {
      auto descriptor = channel_internal::decode_payload_descriptor_wire(wire_payload.subspan(
          ops.descriptor_offset + static_cast<std::size_t>(index) * sizeof(PayloadDescriptor),
          sizeof(PayloadDescriptor)));
      if (!descriptor) {
        return make_unexpected(std::move(descriptor).error());
      }
      tensor_schema_endpoint->release_recipient_claim(*descriptor);
    }
    return {};
  }
  auto discarded = endpoint->receive(scratch_bytes());
  if (!discarded) {
    return make_unexpected(std::move(discarded).error());
  }
  return {};
}

void RuntimeChannelSession::Impl::SubscriberState::clear_samples(
    const std::uint64_t sequence_floor) noexcept {
  DeferredSampleReleases releases{*input->type_ops, slots.size()};
  const std::scoped_lock lock{mutex};
  for (SampleSlot& slot : slots) {
    reset_sample_slot(slot, releases);
  }
  cutover_sequence_floor = sequence_floor;
  next_arrival_sequence = 1U;
  last_producer_sequence = 0U;
  last_direct_ingress_sequence = 0U;
  publish_admitted_sequence();
  end_of_stream_arrival_order = 0U;
  end_of_stream_transport_sequence = 0U;
  end_of_stream_received = false;
  end_of_stream_event_emitted = false;
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::initialize_pump_indices() {
  if (!wait_subscriber_by_handle_.empty() || !pump_subscribers_.empty()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  wait_subscriber_by_handle_.reserve(wait_attachment_count_);
  pump_reported_ready_.reserve(wait_attachment_count_);
  pump_subscribers_.reserve(subscribers_.size());
  catalog_wake_subscribers_.reserve(subscribers_.size());
  for (const auto& subscriber : subscribers_) {
    subscriber->transport_mutex.attach(phase_counters_,
                                       RuntimePhaseCounter::kChannelTransportMutexAcquisitions,
                                       RuntimePhaseCounter::kChannelTransportMutexContended);
    subscriber->mutex.attach(phase_counters_,
                             RuntimePhaseCounter::kChannelCacheMutexAcquisitions,
                             RuntimePhaseCounter::kChannelCacheMutexContended);
    for (const std::uint64_t handle : subscriber->wait_handles()) {
      if (handle == 0U) {
        continue;
      }
      if (!wait_subscriber_by_handle_.emplace(handle, subscriber.get()).second) {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
    }
    const bool pumped_tensor_import =
        subscriber->catalog_tensor_import && subscriber->tensor_endpoint.has_value() &&
        !subscriber->clock_health_endpoint && !subscriber->catalog_owner_busy_poll;
    if (subscriber->externally_driven_import && !pumped_tensor_import &&
        !subscriber->catalog_owner_busy_poll &&
        subscriber->wait_set_subscriber()->event_wake_enabled() &&
        channel_internal::blocked_head_wait_set(*wait_set_) != nullptr) {
      subscriber->catalog_activity_mask = std::make_shared<std::atomic<bool>>(false);
      catalog_wake_subscribers_.push_back(subscriber.get());
    }
    if (!subscriber->direct_process_local && !subscriber->clock_health_endpoint &&
        (!subscriber->externally_driven_import || pumped_tensor_import)) {
      pump_subscribers_.push_back(subscriber.get());
      subscriber->transport_inventory = true;
    }
  }
  if (wait_subscriber_by_handle_.size() != wait_attachment_count_) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  update_process_local_pump_mode();
  return {};
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::bind_blocked_head_wake() {
  if (wait_set_ == nullptr || blocked_head_wait_set_ != nullptr ||
      (fanout_test_control_ != nullptr && fanout_test_control_->disable_blocked_head_wake &&
       catalog_wake_subscribers_.empty())) {
    return {};
  }
  if (fanout_test_control_ != nullptr && fanout_test_control_->blocked_head_spin) {
    blocked_head_spin_ = *fanout_test_control_->blocked_head_spin;
  }
  auto* const capability = channel_internal::blocked_head_wait_set(*wait_set_);
  const bool maskable = std::ranges::any_of(pump_subscribers_, [](SubscriberState* subscriber) {
    return subscriber->wait_handle != 0U && !subscriber->supports_cold_sample_replacement();
  });
  if (capability == nullptr || (!maskable && catalog_wake_subscribers_.empty())) {
    return {};
  }
  auto attached = capability->attach_wake();
  if (!attached) {
    return make_unexpected(std::move(attached).error());
  }
  blocked_head_wait_set_ = capability;
  for (SubscriberState* const subscriber : catalog_wake_subscribers_) {
    auto bound = bind_catalog_activity_mask(*subscriber);
    if (!bound) {
      return bound;
    }
  }
  if (fanout_test_control_ != nullptr && fanout_test_control_->disable_blocked_head_wake) {
    return {};
  }
  for (SubscriberState* const subscriber : pump_subscribers_) {
    // A head that can replace a retained sample progresses on a later attempt instead of waiting
    // for a retirement, so it is never hidden.
    if (subscriber->wait_handle == 0U || subscriber->supports_cold_sample_replacement()) {
      continue;
    }
    subscriber->blocked_head_mask = std::make_shared<std::atomic<bool>>(false);
    auto bound = bind_blocked_head_mask(*subscriber);
    if (!bound) {
      return make_unexpected(std::move(bound).error());
    }
  }
  return {};
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::bind_catalog_activity_mask(
    SubscriberState& subscriber) {
  if (!subscriber.catalog_activity_mask) {
    return {};
  }
  if (blocked_head_wait_set_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  subscriber.catalog_activity_mask->store(false, std::memory_order_seq_cst);
  for (const std::uint64_t handle : subscriber.wait_handles()) {
    if (handle != 0U) {
      auto bound =
          blocked_head_wait_set_->set_readiness_mask(handle, subscriber.catalog_activity_mask);
      if (!bound) {
        return bound;
      }
    }
  }
  return {};
}

void RuntimeChannelSession::Impl::announce_catalog_activity(SubscriberState& subscriber,
                                                            const bool terminal_activity) noexcept {
  if (subscriber.suppress_next_catalog_announcement_for_test.load(std::memory_order_relaxed) &&
      subscriber.suppress_next_catalog_announcement_for_test.exchange(false)) {
    return;
  }
  subscriber.input->readiness_revision.fetch_add(1U, std::memory_order_release);
  if (subscriber.catalog_owner_busy_poll || (subscriber.input->side_only && !terminal_activity)) {
    return;
  }
  if (owner_progress_wake_enabled()) {
    signal_owner_progress(subscriber.owner);
  } else if (readiness_wake_.signal != nullptr) {
    readiness_wake_.signal(readiness_wake_.state);
  }
}

bool RuntimeChannelSession::Impl::release_catalog_activity(SubscriberState& subscriber) noexcept {
  return subscriber.catalog_activity_mask &&
         subscriber.catalog_activity_mask->load(std::memory_order_seq_cst) &&
         subscriber.catalog_activity_mask->exchange(false, std::memory_order_seq_cst);
}

void RuntimeChannelSession::Impl::rearm_catalog_activity(SubscriberState& subscriber) noexcept {
  if (release_catalog_activity(subscriber)) {
    // A publication can race the unmask. Wake the checked wait so its shared-memory probe
    // observes anything queued before rearming, without depending on a second publication.
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelCatalogRearmWakes);
    auto woken = blocked_head_wait_set_->wake();
    if (!woken) {
      fail(woken.error(), subscriber.owner);
    }
  }
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::bind_blocked_head_mask(
    SubscriberState& subscriber) noexcept {
  if (blocked_head_wait_set_ == nullptr || subscriber.blocked_head_mask == nullptr) {
    return {};
  }
  subscriber.unmask_blocked_head();
  return blocked_head_wait_set_->set_readiness_mask(subscriber.wait_handle,
                                                    subscriber.blocked_head_mask);
}

/// Start the refused-head grace period and require both its expiry and a pump-ready observation.
/// The receive path serializes the spin origin. A test clock replaces only the time sample;
/// production reads the steady clock, and both paths use the configured spin duration.
[[nodiscard]] bool RuntimeChannelSession::Impl::blocked_head_hide_due(
    SubscriberState& subscriber) noexcept {
  if (subscriber.blocked_head_mask == nullptr) {
    return false;
  }
  const std::int64_t now =
      fanout_test_control_ != nullptr && fanout_test_control_->blocked_head_now_ns != nullptr
          ? fanout_test_control_->blocked_head_now_ns(fanout_test_control_->context)
          : std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
  if (subscriber.blocked_since_ns == 0) {
    subscriber.blocked_since_ns = now;
  }
  return subscriber.pump_reported_ready.load(std::memory_order_relaxed) &&
         now - subscriber.blocked_since_ns >= blocked_head_spin_.count();
}

void RuntimeChannelSession::Impl::mark_pump_reported_ready(
    const std::span<const std::uint64_t> handles) noexcept {
  for (SubscriberState* const subscriber : pump_reported_ready_) {
    subscriber->pump_reported_ready.store(false, std::memory_order_relaxed);
  }
  pump_reported_ready_.clear();
  for (const std::uint64_t handle : handles) {
    const auto found = wait_subscriber_by_handle_.find(handle);
    if (found == wait_subscriber_by_handle_.end() || found->second->wait_handle != handle ||
        pump_reported_ready_.size() == pump_reported_ready_.capacity()) {
      continue;
    }
    found->second->pump_reported_ready.store(true, std::memory_order_relaxed);
    pump_reported_ready_.push_back(found->second);
  }
}

[[nodiscard]] bool RuntimeChannelSession::Impl::mask_blocked_head(
    SubscriberState& subscriber) noexcept {
  if (subscriber.blocked_head_mask == nullptr ||
      subscriber.blocked_head_mask->exchange(true, std::memory_order_seq_cst)) {
    return false;
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelBlockedHeadsMasked);
  return true;
}

void RuntimeChannelSession::Impl::wake_pump_for_blocked_heads(
    const std::span<SubscriberState* const> released, const bool unknown_release) noexcept {
  if (blocked_head_wait_set_ == nullptr) {
    return;
  }
  // A catalog endpoint can own a staged head that is no longer visible to the transport wait.
  // Releasing typed capacity must therefore announce work directly to its receiving owner.
  const auto retry_catalog = [&](SubscriberState* subscriber) {
    if (subscriber->catalog_activity_mask &&
        subscriber->catalog_activity_mask->load(std::memory_order_seq_cst)) {
      announce_catalog_activity(*subscriber);
    }
  };
  if (released.empty() && unknown_release) {
    for (SubscriberState* subscriber : catalog_wake_subscribers_) {
      retry_catalog(subscriber);
    }
  } else {
    for (SubscriberState* subscriber : released) {
      retry_catalog(subscriber);
    }
  }
  // Releases free capacity under the subscriber's cache mutex before reaching here, and a receive
  // sets the mask before retrying its reservation under that mutex. So either that retry saw the
  // freed capacity, or this exchange sees the mask. The release that finds a head hidden shows it
  // again and wakes the pump once; later releases in the same hold find nothing hidden and post
  // nothing. A head that still does not fit is hidden again by the pump's next receive.
  // Emit-admitted subscribers are retried by the release itself, never by the pump.
  const std::span<SubscriberState* const> candidates =
      released.empty() && unknown_release ? std::span<SubscriberState* const>{pump_subscribers_}
                                          : released;
  bool wake = false;
  for (SubscriberState* const subscriber : candidates) {
    // Read before exchanging, so a release with nothing hidden does not write the mask's cache
    // line, which the pump also writes.
    if (!subscriber->emit_admitted && subscriber->blocked_head_mask != nullptr &&
        subscriber->blocked_head_mask->load(std::memory_order_seq_cst) &&
        subscriber->blocked_head_mask->exchange(false, std::memory_order_seq_cst)) {
      wake = true;
    }
  }
  if (!wake) {
    return;
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelPumpWakesSignaled);
  auto woken = blocked_head_wait_set_->wake();
  if (!woken) {
    // The pump still retries every head after its bounded wait; only the prompt wake is lost.
    HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel pump wake failed with {}",
                                 error_code_name(woken.error().code));
  }
}

template <typename Visit>
expected<void, Error> RuntimeChannelSession::Impl::for_each_process_local_endpoint(
    const Visit& visit) {
  const auto visit_family = [&](auto& endpoints) -> expected<void, Error> {
    for (auto& endpoint : endpoints) {
      if (!endpoint.process_local_transport) {
        continue;
      }
      if (auto visited = visit(endpoint); !visited) {
        return visited;
      }
    }
    return {};
  };
  for (auto& output : outputs_) {
    if (auto visited = visit_family(output->endpoints); !visited) {
      return visited;
    }
    if (auto visited = visit_family(output->tensor_endpoints); !visited) {
      return visited;
    }
    if (auto visited = visit_family(output->tensor_schema_endpoints); !visited) {
      return visited;
    }
  }
  return {};
}

// Freeze the complete subscriber inventory used to establish activation cuts.
[[nodiscard]] expected<void, Error>
RuntimeChannelSession::Impl::initialize_activation_cut_subscriber_index() {
  std::size_t pending_capacity = 0U;
  auto indexed = for_each_process_local_endpoint([&](auto& endpoint) -> expected<void, Error> {
    if (endpoint.process_local_service.empty()) {
      return {};
    }
    auto& indexed_subscribers = endpoint.activation_cut_subscribers;
    indexed_subscribers.reserve(endpoint.expected_recipient_count);
    for (const auto& subscriber : subscribers_) {
      if (subscriber->queue_policy == QueuePolicy::kBlocking &&
          transported_recipient_of(*subscriber, endpoint.process_local_service)) {
        indexed_subscribers.push_back(subscriber.get());
      }
    }
    if (indexed_subscribers.size() != endpoint.expected_recipient_count) {
      indexed_subscribers.clear();
      return {};
    }
    for (const auto* subscriber : indexed_subscribers) {
      if (pending_capacity > std::numeric_limits<std::size_t>::max() - subscriber->drain_capacity) {
        return make_unexpected(Error{ErrorCode::kResourceExhausted});
      }
      pending_capacity += subscriber->drain_capacity;
    }
    return {};
  });
  if (!indexed) {
    return indexed;
  }
  activation_cut_pending_subscribers_.reserve(pending_capacity);
  activation_cut_index_available_ = pending_capacity != 0U;
  return {};
}

// Emit admission delivers to every handle-less subscriber of the endpoint's service, of either
// queue policy. A count that differs from the cold recipient proof leaves the list empty, and the
// first emit then fails closed instead of scanning the inventory.
// Keep recipient proofs and the complementary pump inventory in one initialization pass so
// emit-admitted subscribers are excluded from autonomous scans using the same frozen facts.
[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::initialize_emit_recipient_index() {
  // Materialization admits emit delivery only for process-local transported endpoints.
  auto indexed = for_each_process_local_endpoint([&](auto& endpoint) -> expected<void, Error> {
    if (!endpoint.emit_admitted) {
      return {};
    }
    auto& recipients = endpoint.emit_recipients;
    recipients.clear();
    if (endpoint.process_local_service.empty()) {
      return {};
    }
    recipients.reserve(endpoint.expected_recipient_count);
    for (const auto& subscriber : subscribers_) {
      if (transported_recipient_of(*subscriber, endpoint.process_local_service)) {
        recipients.push_back(subscriber.get());
      }
    }
    if (recipients.size() != endpoint.expected_recipient_count) {
      recipients.clear();
    }
    for (SubscriberState* const recipient : recipients) {
      recipient->emit_admitted = true;
    }
    return {};
  });
  if (!indexed) {
    return indexed;
  }
  // The pump serves every other inventory subscriber; emit-admitted ones are admitted by their
  // producers and retried on retirement.
  pump_scan_subscribers_.reserve(pump_subscribers_.size());
  for (SubscriberState* const subscriber : pump_subscribers_) {
    if (!subscriber->emit_admitted) {
      pump_scan_subscribers_.push_back(subscriber);
    }
  }
  return {};
}

// Keep all endpoint families on the same blocking-subscriber credit policy before producers can
// use the published recipient index. RuntimeChannelSession::create() maps an allocation failure
// here, as anywhere in materialization, to kResourceExhausted.
[[nodiscard]] expected<void, Error>
RuntimeChannelSession::Impl::initialize_publication_credit_index() {
  if (!publication_credits_) {
    return {};
  }
  return for_each_process_local_endpoint([&](auto& endpoint) -> expected<void, Error> {
    endpoint.credit_subscribers.clear();
    if (endpoint.process_local_service.empty()) {
      return {};
    }
    for (const auto& subscriber : subscribers_) {
      if (subscriber->process_local_transport &&
          subscriber->queue_policy == QueuePolicy::kBlocking &&
          subscriber->service == endpoint.process_local_service) {
        endpoint.credit_subscribers.push_back(subscriber.get());
      }
    }
    return {};
  });
}

bool RuntimeChannelSession::publication_cancelled_by_stop(const VertexId owner,
                                                          const std::uint64_t generation,
                                                          const Error& error) const noexcept {
  return impl_ && generation != 0U && error.provenance != 0U &&
         std::ranges::any_of(impl_->outputs_, [&](const auto& output) {
           return output->owner == owner && output->stop_cancelled_generation == generation &&
                  output->stop_cancelled_error.provenance == error.provenance &&
                  output->stop_cancelled_error.code == error.code &&
                  output->stop_cancelled_error.message == error.message;
         });
}

[[nodiscard]] bool RuntimeChannelSession::Impl::process_local_pump_required() const noexcept {
  return process_local_pump_required_;
}

void RuntimeChannelSession::Impl::update_process_local_pump_mode() noexcept {
  process_local_pump_required_ =
      !pump_subscribers_.empty() &&
      (force_process_local_channel_pump_ ||
       std::ranges::any_of(pump_subscribers_, [](const auto* subscriber) {
         return subscriber->wait_handle != 0U || subscriber->terminal_wait_handle != 0U;
       }));
}

[[nodiscard]] bool RuntimeChannelSession::Impl::background_pump_required() const noexcept {
  return process_local_pump_required() || !catalog_wake_subscribers_.empty();
}

bool RuntimeChannelSession::Impl::drain_cut_retains(const SampleSlot& slot) noexcept {
  const InputPortState& input = *slot.subscriber->input;
  const SampleSlot* target = input.freshness_refill_target;
  return input.freshness_refill_drain_cut && target != nullptr && slot.occupied &&
         slot.direct_ingress_unread &&
         slot.temporal.producer_epoch == target->temporal.producer_epoch &&
         (slot.temporal == target->temporal ||
          is_strictly_newer_sample(target->temporal, slot.temporal));
}

[[nodiscard]] RuntimeChannelSession::Impl::SampleSlot*
RuntimeChannelSession::Impl::writable_direct_ingress_slot(
    SubscriberState& subscriber, const ClockTickRetention::Guard* tick_guard) noexcept {
  if (subscriber.active_direct_ingress_capacity == 0U) {
    return nullptr;
  }
  // A reserved record is spoken for and lives in the headroom slot, so it does not count against
  // the authored staging depth. Counting it would let one reservation shrink the survivor set the
  // contract promises.
  const std::size_t ingress_occupied = static_cast<std::size_t>(
      std::count_if(subscriber.slots.begin(), subscriber.slots.end(), [](const auto& slot) {
        return slot.occupied && slot.direct_ingress_unread && !slot.refill_reserved &&
               !slot.staged_arrival_evidence;
      }));
  if (ingress_occupied < subscriber.active_direct_ingress_capacity) {
    const auto free =
        std::find_if(subscriber.slots.begin(), subscriber.slots.end(), [](const auto& slot) {
          return !slot.occupied && !slot.typed_ingress_reserved;
        });
    return free == subscriber.slots.end() ? nullptr : &*free;
  }
  if (ingress_occupied > subscriber.active_direct_ingress_capacity) {
    return nullptr;
  }
  const auto replaceable = [](const SampleSlot& slot) noexcept {
    return slot.occupied && slot.direct_ingress_unread && !slot.refill_reserved &&
           !slot.refill_prefix_reserved && !slot.staged_arrival_evidence &&
           !drain_cut_retains(slot);
  };
  // Keep the newest survivor for the frozen activation and, while it is pinned, the future
  // coalesced tick. Later arrivals must not overwrite either before the owner takes its claims.
  const SampleSlot* tick_survivor = nullptr;
  const SampleSlot* next_survivor = nullptr;
  ClockTickRetention::Guard local_guard;
  if (subscriber.input->tick_reconciled) {
    if (tick_guard == nullptr) {
      local_guard = protect_tick(subscriber);
      tick_guard = &local_guard;
    }
    const std::int64_t fence = tick_guard->fence_ns;
    const auto next_fence = tick_guard->next_fence_ns.value_or(fence);
    for (const SampleSlot& slot : subscriber.slots) {
      if (!replaceable(slot)) {
        continue;
      }
      const auto coordinate = tick_fence_coordinate(*subscriber.input, slot);
      if (coordinate && *coordinate <= fence &&
          (tick_survivor == nullptr ||
           is_strictly_newer_sample(slot.temporal, tick_survivor->temporal))) {
        tick_survivor = &slot;
      }
      if (coordinate && *coordinate <= next_fence &&
          (next_survivor == nullptr ||
           is_strictly_newer_sample(slot.temporal, next_survivor->temporal))) {
        next_survivor = &slot;
      }
    }
  }
  SampleSlot* oldest = nullptr;
  for (SampleSlot& slot : subscriber.slots) {
    if (replaceable(slot) && &slot != tick_survivor && &slot != next_survivor &&
        (oldest == nullptr || slot.temporal.source_sequence < oldest->temporal.source_sequence)) {
      oldest = &slot;
    }
  }
  return oldest != nullptr && !oldest->typed_ingress_reserved ? oldest : nullptr;
}

bool RuntimeChannelSession::Impl::normalize_direct_ingress(
    SubscriberState& subscriber, DeferredSampleReleases& releases,
    const DirectIngressNormalization mode, const ClockTickRetention::Guard* tick_guard) noexcept {
  // A receive leaves live refill reservations in their separate headroom. Reservation release
  // instead returns that target to ordinary drop-oldest before the caller clears its marker.
  const bool receiving = mode == DirectIngressNormalization::kReceive;
  const auto normal = [receiving](const SampleSlot& slot) noexcept {
    return slot.occupied && slot.direct_ingress_unread && (!receiving || !slot.refill_reserved) &&
           !slot.staged_arrival_evidence;
  };
  const auto occupied = static_cast<std::size_t>(
      std::count_if(subscriber.slots.begin(), subscriber.slots.end(), normal));
  if (occupied <= subscriber.active_direct_ingress_capacity) {
    return true;
  }
  // One preallocated reservation slot admits a receive or the target of a freshness trade.
  if (occupied != static_cast<std::size_t>(subscriber.active_direct_ingress_capacity) + 1U) {
    return false;
  }
  ClockTickRetention::Guard local_guard;
  const SampleSlot* survivor = nullptr;
  const SampleSlot* next_survivor = nullptr;
  if (subscriber.input->tick_reconciled) {
    if (tick_guard == nullptr) {
      local_guard = protect_tick(subscriber);
      tick_guard = &local_guard;
    }
    const auto fence = tick_guard->fence_ns;
    const auto next_fence = tick_guard->next_fence_ns.value_or(fence);
    for (const auto& slot : subscriber.slots) {
      if (!normal(slot) ||
          (receiving && (slot.refill_prefix_reserved || drain_cut_retains(slot)))) {
        continue;
      }
      const auto coordinate = tick_fence_coordinate(*subscriber.input, slot);
      if (coordinate && *coordinate <= fence &&
          (survivor == nullptr || is_strictly_newer_sample(slot.temporal, survivor->temporal))) {
        survivor = &slot;
      }
      if (coordinate && *coordinate <= next_fence &&
          (next_survivor == nullptr ||
           is_strictly_newer_sample(slot.temporal, next_survivor->temporal))) {
        next_survivor = &slot;
      }
    }
  }
  SampleSlot* oldest = nullptr;
  for (auto& slot : subscriber.slots) {
    if (normal(slot) && &slot != survivor && &slot != next_survivor &&
        (!receiving || !slot.refill_prefix_reserved) && !slot.typed_ingress_reserved &&
        (!receiving || !drain_cut_retains(slot)) &&
        (oldest == nullptr || slot.temporal.source_sequence < oldest->temporal.source_sequence)) {
      oldest = &slot;
    }
  }
  if (oldest == nullptr) {
    return false;
  }
  reset_sample_slot(*oldest, releases);
  return true;
}

[[nodiscard]] std::optional<RuntimeChannelSession::Impl::TypedIngressReservation>
RuntimeChannelSession::Impl::reserve_typed_ingress_destination_locked(
    SubscriberState& subscriber) noexcept {
  // This is a claim, not a capacity probe: typed_ingress_reserved fences the selected slot and
  // the receive commits through that exact destination without asking writable_slot() again.
  // A clock-fenced transport must inspect the incoming coordinate before replacing a typed
  // record. Receive into bounded staging first, then let promotion apply the same tick fence as
  // direct retention. The reserved destination remains stable while Tensor import is in flight.
  if (subscriber.input->clock_tick_retention) {
    std::size_t unread = 0U;
    std::size_t possible_victims = 0U;
    for (const auto& slot : subscriber.slots) {
      if (!slot.occupied || !slot.direct_ingress_unread || slot.refill_reserved ||
          slot.staged_arrival_evidence) {
        continue;
      }
      ++unread;
      if (!slot.refill_prefix_reserved && !slot.typed_ingress_reserved &&
          !drain_cut_retains(slot)) {
        ++possible_victims;
      }
    }
    // The incoming coordinate is unknown until import. Two records can be clock survivors;
    // require a third eligible record to guarantee normalization can discard an older victim.
    // Otherwise leave the transport head queued until the owner advances its finite drain cut.
    if (unread >= subscriber.active_direct_ingress_capacity && possible_victims < 3U) {
      return std::nullopt;
    }
    // Do not evict a survivor before import. The owner can freeze a coalesced tick while import
    // is in flight. Receive into independent vacant headroom; store trims the survivor set only
    // after inspecting the record under the same guard as that clock transaction.
    auto free =
        std::find_if(subscriber.slots.begin(), subscriber.slots.end(), [](const auto& slot) {
          return !slot.occupied && !slot.typed_ingress_reserved;
        });
    if (free == subscriber.slots.end()) {
      return std::nullopt;
    }
    free->typed_ingress_reserved = true;
    return TypedIngressReservation{subscriber, *free, true};
  }
  const bool tick_staged = subscriber.input->tick_reconciled;
  SampleSlot* destination =
      tick_staged ? nullptr : writable_slot(subscriber, WritableSlotIntent::kClaim);
  bool staged = false;
  // A pinned typed slot must not stop the pump draining the transport, or the newer sample stays
  // where no query can observe it and drop-oldest freshness cannot apply. Staging holds it until
  // a promotion frees the typed slot.
  //
  // Tensor-bearing ingress stages only where the compiler budgeted it: a HoloMQ subscriber in
  // this process, whose staged backings come from its producer's pools, or in another process
  // group of this application, whose staged imports keep slots of the exporter's pools leased.
  // External imports do not stage.
  const bool tensor_backed =
      subscriber.tensor_endpoint.has_value() || subscriber.tensor_schema_endpoint != nullptr;
  if (destination == nullptr && (!tensor_backed || subscriber.tensor_ingress_staging)) {
    destination = writable_direct_ingress_slot(subscriber);
    staged = destination != nullptr;
  }
  if (destination == nullptr) {
    return std::nullopt;
  }
  destination->typed_ingress_reserved = true;
  return TypedIngressReservation{subscriber, *destination, staged};
}

[[nodiscard]] std::optional<RuntimeChannelSession::Impl::TypedIngressReservation>
RuntimeChannelSession::Impl::reserve_typed_ingress_destination(
    SubscriberState& subscriber) noexcept {
  const auto cache_lock =
      acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kTransport);
  return reserve_typed_ingress_destination_locked(subscriber);
}

// Promotion validates and publishes one bounded direct-ingress survivor set atomically.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<std::uint32_t, Error> RuntimeChannelSession::Impl::promote_direct_ingress(
    SubscriberState& subscriber, DeferredSampleReleases& releases,
    std::optional<std::uint64_t> first_arrival_order, SampleSlot* freshness_refill,
    std::int64_t* promoted_capture_ns, SampleSlot* released_typed_capacity,
    const ClockTickRetention::Guard* tick_guard) noexcept {
  ClockTickRetention::Guard local_guard;
  if (subscriber.direct_ingress_capacity == 0U) {
    return 0U;
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelDirectIngressPromotionPasses);
  if (released_typed_capacity != nullptr && freshness_refill == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  std::uint32_t promoted = 0U;
  while (true) {
    const bool ordinary_promotion =
        freshness_refill == nullptr && released_typed_capacity == nullptr;
    InputPortState& input = *subscriber.input;
    SampleSlot* const refill_target = input.freshness_refill_target;
    const bool refill_transaction_active = input.freshness_reservation_generation != 0U;
    const auto ordinary_eligible = [&](const SampleSlot& slot) noexcept {
      if (!slot.occupied || !slot.direct_ingress_unread || slot.refill_prefix_reserved ||
          slot.staged_arrival_evidence) {
        return false;
      }
      if (refill_target == nullptr) {
        return !slot.refill_reserved;
      }
      if (!input.freshness_refill_prefix_committed ||
          slot.temporal.producer_epoch != refill_target->temporal.producer_epoch) {
        return false;
      }
      const bool at_or_before_target =
          slot.temporal == refill_target->temporal ||
          is_strictly_newer_sample(refill_target->temporal, slot.temporal);
      return at_or_before_target &&
             (!slot.refill_reserved || &slot == input.freshness_refill_target);
    };
    auto pending = subscriber.slots.end();
    if (freshness_refill != nullptr) {
      pending = std::find_if(
          subscriber.slots.begin(), subscriber.slots.end(), [&](const SampleSlot& slot) {
            return &slot == freshness_refill && slot.occupied && slot.direct_ingress_unread &&
                   (slot.refill_reserved || slot.refill_prefix_reserved) &&
                   !slot.staged_arrival_evidence;
          });
    } else if (refill_target == nullptr || !refill_transaction_active) {
      // Ordinary promotion must not consume a record reserved for a later freshness handoff.
      // That reservation names both the subscriber and slot whose coordinate justified an
      // eviction; admitting it for unrelated capacity would leave the token pointing nowhere.
      // Once a prefix step has committed and no transaction is live, however, ordinary capacity
      // may drain the fenced prefix through the target. Records newer than the target remain
      // staged until the target publishes, so neither another activation nor terminal drain can
      // recreate the out-of-order admission this fence exists to prevent.
      pending = std::min_element(
          subscriber.slots.begin(), subscriber.slots.end(), [&](const auto& lhs, const auto& rhs) {
            const std::uint64_t lhs_sequence = ordinary_eligible(lhs)
                                                   ? lhs.temporal.source_sequence
                                                   : std::numeric_limits<std::uint64_t>::max();
            const std::uint64_t rhs_sequence = ordinary_eligible(rhs)
                                                   ? rhs.temporal.source_sequence
                                                   : std::numeric_limits<std::uint64_t>::max();
            return lhs_sequence < rhs_sequence;
          });
    }
    if (pending == subscriber.slots.end() || !pending->occupied ||
        !pending->direct_ingress_unread || (ordinary_promotion && !ordinary_eligible(*pending)) ||
        pending->staged_arrival_evidence) {
      if (input.freshness_refill_target == nullptr && subscriber.end_of_stream_received &&
          !subscriber.end_of_stream_event_emitted && subscriber.end_of_stream_arrival_order == 0U) {
        auto arrival_order = reserve_arrival_order();
        if (!arrival_order) {
          return make_unexpected(std::move(arrival_order).error());
        }
        subscriber.last_producer_sequence = subscriber.end_of_stream_transport_sequence;
        subscriber.publish_admitted_sequence();
        subscriber.end_of_stream_arrival_order = *arrival_order;
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelEndOfStreamRetained);
        trace_phase(phase_counters_,
                    RuntimePhaseTracePoint::kChannelEndOfStreamRetained,
                    subscriber.end_of_stream_transport_sequence);
        static_cast<void>(subscriber.input->publish_readiness_change());
      }
      return promoted;
    }
    SampleSlot* destination = nullptr;
    if (released_typed_capacity != nullptr) {
      const auto released = std::find_if(
          subscriber.slots.begin(), subscriber.slots.end(), [&](const SampleSlot& slot) {
            return &slot == released_typed_capacity;
          });
      const bool released_slot_is_free =
          released != subscriber.slots.end() && &*released != &*pending && !released->occupied &&
          !released->event_emitted && !released->witness_retired && !released->active_selected &&
          !released->reuse_retained && !released->temporal_retained &&
          !released->retirement_selected && !released->typed_ingress_reserved &&
          !released->direct_ingress_unread && !released->refill_reserved &&
          !released->refill_prefix_reserved && !released->owed_to_released_claim;
      if (!released_slot_is_free) {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
      // This is a one-use capacity credit, not the payload destination. The successor already
      // lives in its stable staging slot; releasing this exact typed slot proves that promoting
      // the reserved successor preserves the authored depth even if another receive currently
      // owns a separate staging reservation.
      destination = &*released;
      released_typed_capacity = nullptr;
    } else {
      destination = ordinary_promotion
                        ? writable_slot<true>(subscriber, WritableSlotIntent::kClaim, &*pending)
                        : writable_slot(subscriber, WritableSlotIntent::kClaim);
    }
    if (destination == nullptr) {
      return promoted;
    }
    if (ordinary_promotion && destination->occupied && input.tick_reconciled &&
        is_strictly_newer_sample(pending->temporal, destination->temporal)) {
      // A long-parked owner witnesses this input only at its tick. Keep the newest record at or
      // before that tick; one whose coordinate is past it waits in staging for the next tick.
      if (tick_guard == nullptr) {
        local_guard = protect_tick(subscriber);
        tick_guard = &local_guard;
      }
      const std::int64_t fence = tick_guard->fence_ns;
      const auto kept = tick_fence_coordinate(input, *destination);
      const auto incoming = tick_fence_coordinate(input, *pending);
      if (kept && incoming && *kept <= fence && *incoming > fence) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelTickFenceDeferredPromotions);
        return promoted;
      }
    }
    if (ordinary_promotion && destination->occupied) {
      // A later receive can enter newly writable typed storage while an earlier survivor remains
      // staged. Merge the populations by producer identity so promotion cannot regress the
      // newest-N survivor set.
      const bool pending_is_committed_refill_target =
          &*pending == refill_target && input.freshness_refill_prefix_committed;
      if (is_strictly_newer_sample(destination->temporal, pending->temporal)) {
        // A transport receive can still own this staged slot while it materializes the payload.
        // Its reservation commits immediately after the store; defer destruction until then.
        if (pending->typed_ingress_reserved) {
          return promoted;
        }
        if (!pending_is_committed_refill_target) {
          reset_sample_slot(*pending, releases);
          continue;
        }
      } else if (!is_strictly_newer_sample(pending->temporal, destination->temporal)) {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
    }
    std::uint64_t arrival_order = 0U;
    if (first_arrival_order) {
      arrival_order = *first_arrival_order;
      first_arrival_order.reset();
    } else {
      auto reserved = reserve_arrival_order();
      if (!reserved) {
        return make_unexpected(std::move(reserved).error());
      }
      arrival_order = *reserved;
    }
    if (destination->occupied) {
      reset_sample_slot(*destination, releases);
    }
    pending->temporal.producer_epoch = subscriber.producer_epoch;
    // Every staged record receives this identity when it is stored. Keeping it stable across
    // promotion preserves producer-arrival identity independently of readiness publication order.
    if (pending->temporal.arrival_sequence == 0U) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    pending->readiness_sequence = 0U;
    pending->arrival_order = arrival_order;
    pending->clock_health_disposition = EndpointClockHealthDisposition::kNotApplicable;
    pending->clock_health_generation = 0U;
    pending->event_emitted = false;
    pending->witness_retired = false;
    pending->active_selected = false;
    pending->reuse_retained = false;
    pending->temporal_retained = false;
    pending->retirement_selected = false;
    const bool completed_refill_prefix =
        ordinary_promotion && &*pending == input.freshness_refill_target;
    pending->direct_ingress_unread = false;
    pending->refill_reserved = false;
    pending->refill_prefix_reserved = false;
    if (completed_refill_prefix) {
      input.freshness_refill_target = nullptr;
      input.freshness_refill_target_reference = {};
      input.freshness_refill_prefix_committed = false;
    }
    const bool for_released_claim = &*pending == freshness_refill;
    pending->owed_to_released_claim = for_released_claim || completed_refill_prefix;
    if (pending->owed_to_released_claim) {
      subscriber.input->last_refill_outcome.store(0U, std::memory_order_relaxed);
    }
    if (for_released_claim) {
      freshness_refill = nullptr;
    }
    if (promoted_capture_ns != nullptr) {
      *promoted_capture_ns = pending->temporal.capture_time.timestamp_ns;
    }
    subscriber.last_producer_sequence = pending->temporal.source_sequence;
    subscriber.publish_admitted_sequence();
    ++promoted;
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelDirectIngressPromotions);
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelSamplesReceived);
    trace_phase(phase_counters_,
                RuntimePhaseTracePoint::kChannelIngressRetained,
                pending->temporal.source_sequence);
    static_cast<void>(subscriber.input->publish_readiness_change());
    if (for_released_claim || completed_refill_prefix) {
      // One released claim buys exactly the reserved successor. Do not let this transaction
      // promote unrelated staging or acquire another fallible arrival-order reservation after
      // the retained slot has already been reclaimed. The same boundary applies when ordinary
      // capacity reaches a fenced target: publish that target before any newer staged record.
      return promoted;
    }
  }
}

[[nodiscard]] expected<std::optional<std::uint64_t>, Error>
RuntimeChannelSession::Impl::reserve_immediate_direct_ingress_promotion(
    SubscriberState& subscriber, DeferredSampleReleases& releases,
    const ClockTickRetention::Guard* tick_guard) noexcept {
  auto promoted =
      promote_direct_ingress(subscriber, releases, {}, nullptr, nullptr, nullptr, tick_guard);
  if (!promoted) {
    return make_unexpected(std::move(promoted).error());
  }
  if (writable_slot(subscriber, WritableSlotIntent::kProbe) == nullptr) {
    return std::nullopt;
  }
  if (subscriber.next_arrival_sequence == std::numeric_limits<std::uint64_t>::max()) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  auto arrival_order = reserve_arrival_order();
  if (!arrival_order) {
    return make_unexpected(std::move(arrival_order).error());
  }
  return std::optional<std::uint64_t>{*arrival_order};
}

namespace {

// Ingress rejections are cold: the message is formatted and logged only on failure, and an
// allocation failure leaves the code without its message.
template <typename... Args>
[[nodiscard]] Error ingress_rejection(fmt::format_string<Args...> format, Args&&... args) noexcept {
  Error error{ErrorCode::kProtocolError};
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    error.message = fmt::format(format, std::forward<Args>(args)...);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (...) {
    error.message.clear();
  }
#endif
  HOLOSCAN_LOG_AUTOMATIC_ERROR("{}",
                               error.message.empty()
                                   ? std::string_view{"Channel ingress rejected a sample"}
                                   : std::string_view{error.message});
  return error;
}

// Preserve each ingress path's existing port-versus-connection diagnostic scope.
[[nodiscard]] Error schema_field_ingress_rejection(const auto& subscriber,
                                                   const TensorContractMismatchCapture& mismatch,
                                                   bool include_connection = false) noexcept {
  if (include_connection && !subscriber.tensor_edge_label.empty()) {
    return ingress_rejection(
        "Schema sample on connection {} violated its field requirement: {} provided={}, "
        "required={}",
        subscriber.tensor_edge_label,
        mismatch.field.data(),
        mismatch.provided.data(),
        mismatch.required.data());
  }
  return ingress_rejection(
      "Schema sample on port {} violated its field requirement: {} provided={}, required={}",
      subscriber.target.value(),
      mismatch.field.data(),
      mismatch.provided.data(),
      mismatch.required.data());
}

}  // namespace

[[nodiscard]] expected<void, Error>
RuntimeChannelSession::Impl::validate_and_translate_catalog_capture(
    const SubscriberState& subscriber, SampleMetadata& metadata,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic) const noexcept {
  if (terminal_diagnostic != nullptr) {
    terminal_diagnostic->reset();
  }
  if (metadata.publish_clock_id.valid() || metadata.publish_timestamp_ns != 0) {
    return make_unexpected(ingress_rejection(
        "External Channel sample on port {} carried publication clock {} at {}; imports carry none",
        subscriber.target.value(),
        metadata.publish_clock_id.value,
        metadata.publish_timestamp_ns));
  }

  const bool catalog_capture_present = subscriber.catalog_capture_clock.valid();
  const bool plan_capture_present = subscriber.plan_capture_clock.valid();
  if (catalog_capture_present != plan_capture_present) {
    return make_unexpected(ingress_rejection(
        "External Channel binding on port {} carried inconsistent catalog and plan capture "
        "clocks {} and {}",
        subscriber.target.value(),
        subscriber.catalog_capture_clock.value,
        subscriber.plan_capture_clock.value));
  }
  if (!catalog_capture_present) {
    if (metadata.source_clock_id.valid() || metadata.capture_timestamp_ns != 0) {
      return make_unexpected(ingress_rejection(
          "External Channel sample on port {} carried capture clock {} at {} for an uncaptured "
          "endpoint",
          subscriber.target.value(),
          metadata.source_clock_id.value,
          metadata.capture_timestamp_ns));
    }
    return {};
  }
  if (!metadata.source_clock_id.valid()) {
    if (terminal_diagnostic != nullptr) {
      *terminal_diagnostic = StructuralDiagnosticId::kTemporalCaptureTimeRequired;
    }
    return make_unexpected(
        ingress_rejection("External Channel sample on port {} omitted promised capture clock {}",
                          subscriber.target.value(),
                          subscriber.catalog_capture_clock.value));
  }
  if (metadata.source_clock_id != subscriber.catalog_capture_clock) {
    return make_unexpected(ingress_rejection(
        "External Channel sample on port {} carried catalog capture clock {}; expected {} "
        "before translation to plan clock {}",
        subscriber.target.value(),
        metadata.source_clock_id.value,
        subscriber.catalog_capture_clock.value,
        subscriber.plan_capture_clock.value));
  }

  // Endpoint catalogs and execution plans own independently dense clock namespaces. Translate
  // only the metadata copy at the typed-retention boundary so every retained temporal identity
  // belongs to the enclosing plan.
  metadata.source_clock_id = subscriber.plan_capture_clock;
  return {};
}

Error RuntimeChannelSession::Impl::ingress_header_rejection(
    const SubscriberState& subscriber, const SampleMetadata& metadata, const IngressFamily family,
    const PayloadKind expected_kind, const std::uint64_t size_bound) noexcept {
  const std::string_view label = ingress_family_label(family);
  if (metadata.version.major != 1U || metadata.version.minor != 0U) {
    return ingress_rejection("{} on port {} carried metadata version {}.{}; expected 1.0",
                             label,
                             subscriber.target.value(),
                             metadata.version.major,
                             metadata.version.minor);
  }
  if (metadata.sequence == 0U) {
    return ingress_rejection(
        "{} on port {} carried producer sequence 0", label, subscriber.target.value());
  }
  const auto flags = static_cast<std::uint32_t>(metadata.flags);
  if ((flags & ~0x3U) != 0U) {
    return ingress_rejection(
        "{} on port {} carried undefined flags {:#x}", label, subscriber.target.value(), flags);
  }
  if (metadata.payload_kind != expected_kind) {
    return ingress_rejection("{} on port {} carried payload kind {}; expected {}",
                             label,
                             subscriber.target.value(),
                             static_cast<std::uint32_t>(metadata.payload_kind),
                             static_cast<std::uint32_t>(expected_kind));
  }
  return ingress_rejection("{} on port {} declared {} payload bytes; its frozen payload admits {}",
                           label,
                           subscriber.target.value(),
                           metadata.byte_size,
                           size_bound);
}

Error RuntimeChannelSession::Impl::ingress_clock_rejection(
    const SubscriberState& subscriber, const SampleMetadata& metadata, const IngressFamily family,
    const bool externally_imported) const noexcept {
  const std::string_view label = ingress_family_label(family);
  if (!metadata.source_clock_id.valid() && metadata.capture_timestamp_ns != 0) {
    return ingress_rejection("{} on port {} carried capture timestamp {} without a clock",
                             label,
                             subscriber.target.value(),
                             metadata.capture_timestamp_ns);
  }
  if (!publication_coordinate_admitted(metadata, externally_imported)) {
    return ingress_rejection(
        "{} on port {} carried publication clock {} at {}; this input admits clock {}",
        label,
        subscriber.target.value(),
        metadata.publish_clock_id.value,
        metadata.publish_timestamp_ns,
        externally_imported ? 0U : publish_clock_.id().value);
  }
  return ingress_rejection(
      "{} on port {} carried capture clock {}; the input's capture clock is {}",
      label,
      subscriber.target.value(),
      metadata.source_clock_id.value,
      subscriber.input->capture_clock.value);
}

expected<RuntimeChannelSession::Impl::IngressDestination, Error>
RuntimeChannelSession::Impl::reserve_ingress_destination(
    SubscriberState& subscriber, DeferredSampleReleases& releases, const SampleMetadata& metadata,
    const IngressFamily family, SampleSlot* const reserved_destination,
    const bool reserved_destination_staged) noexcept {
  const bool direct_ingress =
      subscriber.direct_process_local && subscriber.direct_ingress_capacity != 0U;
  if (direct_ingress && reserved_destination != nullptr) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  IngressDestination destination;
  // Which population this slot belongs to, which is what the rest of the store needs. It
  // coincides with direct_ingress on the direct path, where the two cannot diverge, and differs
  // for a transported sample the pump staged because the typed slot was pinned. The pump reserves
  // through one shared entry point, so every payload family reaches staging on the same fallback.
  // Reading the delivery mode instead would hand a staged sample a typed slot's readiness
  // accounting even though its stable arrival identity is assigned here for both populations.
  destination.staged =
      reserved_destination != nullptr ? reserved_destination_staged : direct_ingress;
  // A transported subscriber stages or claims a typed slot per sample, by live occupancy, and its
  // producer sequence is monotonic across both. So, as for end of stream, a sample must follow
  // every sequence either population accepted, and the cutover floor.
  const std::uint64_t prior_sequence = std::max({subscriber.cutover_sequence_floor,
                                                 subscriber.last_producer_sequence,
                                                 subscriber.last_direct_ingress_sequence});
  if (prior_sequence != 0U && metadata.sequence <= prior_sequence) {
    return make_unexpected(
        ingress_rejection("{} on port {} carried non-monotonic producer sequence {} after {}",
                          ingress_family_label(family),
                          subscriber.target.value(),
                          metadata.sequence,
                          prior_sequence));
  }
  if (destination.staged) {
    destination.tick_guard = protect_tick(subscriber);
    auto reserved =
        reserve_immediate_direct_ingress_promotion(subscriber, releases, &destination.tick_guard);
    if (!reserved) {
      return make_unexpected(std::move(reserved).error());
    }
    destination.immediate_arrival_order = *reserved;
  }
  destination.slot =
      reserved_destination != nullptr
          ? reserved_destination
          : (direct_ingress ? writable_direct_ingress_slot(subscriber, &destination.tick_guard)
                            : writable_slot(subscriber, WritableSlotIntent::kClaim));
  if (destination.slot == nullptr) {
    return make_unexpected(Error{ErrorCode::kBackpressured});
  }
  if (subscriber.next_arrival_sequence == std::numeric_limits<std::uint64_t>::max()) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  destination.reserved_staged =
      reserved_destination == destination.slot && reserved_destination_staged;
  if (!destination.staged) {
    auto reserved = reserve_arrival_order();
    if (!reserved) {
      return make_unexpected(std::move(reserved).error());
    }
    destination.arrival_order = *reserved;
  } else {
    const TemporalSampleRecord incoming{
        .capture_time = metadata.capture_time(),
        .source_sequence = metadata.sequence,
        .producer_epoch = subscriber.producer_epoch,
        .arrival_sequence = subscriber.next_arrival_sequence,
    };
    auto reserved = reserve_staged_arrival_evidence_order_if_eligible(
        subscriber, *destination.slot, incoming, destination.reserved_staged);
    if (!reserved) {
      return make_unexpected(std::move(reserved).error());
    }
    destination.staged_evidence_arrival_order = *reserved;
  }
  [[maybe_unused]] const SampleSlot& slot = *destination.slot;
  assert(!slot.occupied || slot.subscriber == &subscriber);
  assert(!slot.occupied || slot.sample.data() != nullptr);
  assert(!slot.occupied || reserved_destination == nullptr || &slot == reserved_destination);
  assert(!slot.occupied || !slot.owed_to_released_claim);
  assert(!slot.occupied || !slot.refill_reserved);
  assert(!slot.occupied || !slot.refill_prefix_reserved);
  assert(!slot.occupied || !slot.staged_arrival_evidence);
  return destination;
}

expected<void, Error> RuntimeChannelSession::Impl::commit_ingress_slot(
    SubscriberState& subscriber, DeferredSampleReleases& releases,
    const IngressDestination& destination, const SampleMetadata& metadata,
    const EndpointClockHealthDisposition clock_health_disposition,
    const std::uint64_t clock_health_generation) noexcept {
  SampleSlot& slot = *destination.slot;
  slot.temporal = TemporalSampleRecord{
      .capture_time = metadata.capture_time(),
      .source_sequence = metadata.sequence,
      .producer_epoch = subscriber.producer_epoch,
      .arrival_sequence = subscriber.next_arrival_sequence,
  };
  slot.capture_absent_reference = stored_capture_absent_reference(*subscriber.input, metadata);
  ++subscriber.next_arrival_sequence;
  slot.readiness_sequence = 0U;
  slot.arrival_order = destination.arrival_order;
  slot.clock_health_disposition = clock_health_disposition;
  slot.clock_health_generation = clock_health_generation;
  slot.occupied = true;
  slot.event_emitted = false;
  slot.witness_retired = false;
  slot.active_selected = false;
  slot.reuse_retained = false;
  slot.temporal_retained = false;
  slot.retirement_selected = false;
  slot.direct_ingress_unread = destination.staged;
  if (destination.staged) {
    subscriber.last_direct_ingress_sequence = metadata.sequence;
    subscriber.publish_admitted_sequence();
    if (subscriber.input->clock_tick_retention && destination.reserved_staged &&
        !normalize_direct_ingress(
            subscriber, releases, DirectIngressNormalization::kReceive, &destination.tick_guard)) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    auto promoted = promote_direct_ingress(subscriber,
                                           releases,
                                           destination.immediate_arrival_order,
                                           nullptr,
                                           nullptr,
                                           nullptr,
                                           &destination.tick_guard);
    if (!promoted) {
      return make_unexpected(std::move(promoted).error());
    }
    if (*promoted == 0U) {
      auto published = publish_staged_arrival_evidence_if_eligible(
          subscriber, slot, destination.reserved_staged, destination.staged_evidence_arrival_order);
      if (!published) {
        return make_unexpected(std::move(published).error());
      }
    }
  } else {
    subscriber.last_producer_sequence = metadata.sequence;
    subscriber.publish_admitted_sequence();
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelSamplesReceived);
    trace_phase(
        phase_counters_, RuntimePhaseTracePoint::kChannelIngressRetained, metadata.sequence);
    static_cast<void>(subscriber.input->publish_readiness_change());
  }
  return {};
}

// Decode, validate, stage, and signal one scalar/schema sample as one ingress transaction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::store_received(
    SubscriberState& subscriber, DeferredSampleReleases& releases, SampleMetadata received,
    EndpointClockHealthDisposition clock_health_disposition, std::uint64_t clock_health_generation,
    std::span<const std::byte> borrowed_payload,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic,
    SampleSlot* const reserved_destination, const bool reserved_destination_staged,
    const void* const borrowed_value) noexcept {
#if HOLOSCAN_LOG_ACTIVE_LEVEL <= HOLOSCAN_LOG_LEVEL_TRACE
  // The logger formats before applying its runtime threshold. Avoid a per-message diagnostic
  // string allocation when Trace is compiled in but disabled, without adding a Release check.
  if (Logger::level() == LogLevel::TRACE) {
    HOLOSCAN_LOG_TRACE(
        "Store Channel sample on port {} with source clock {}; catalog clock {}, "
        "plan clock {}",
        subscriber.target.value(),
        received.source_clock_id.value,
        subscriber.catalog_capture_clock.value,
        subscriber.plan_capture_clock.value);
  }
#endif
  const RuntimePortTypeOps& type_ops = *subscriber.input->type_ops;
  const bool payload_size_valid = [&] {
    if (type_ops.codec_family == RuntimePayloadCodecFamily::kGeneratedSchema) {
      return received.byte_size != 0U && received.byte_size <= type_ops.wire_capacity;
    }
    if (type_ops.codec_family == RuntimePayloadCodecFamily::kProcessLocalObject) {
      return received.byte_size == 0U && borrowed_value != nullptr;
    }
    return received.byte_size == type_ops.wire_capacity;
  }();
  if (!ingress_header_admitted(received, type_ops.payload_kind, payload_size_valid)) [[unlikely]] {
    return make_unexpected(ingress_header_rejection(subscriber,
                                                    received,
                                                    IngressFamily::kScalar,
                                                    type_ops.payload_kind,
                                                    type_ops.wire_capacity));
  }
  if (subscriber.externally_driven_import) {
    auto validated =
        validate_and_translate_catalog_capture(subscriber, received, terminal_diagnostic);
    if (!validated) {
      return make_unexpected(std::move(validated).error());
    }
  }
  // Materialization binds an import's input capture clock to its plan capture clock, so a
  // translated import sample passes the capture-domain check by construction.
  if (!ingress_clocks_admitted(subscriber, received, subscriber.externally_driven_import))
      [[unlikely]] {
    return make_unexpected(ingress_clock_rejection(
        subscriber, received, IngressFamily::kScalar, subscriber.externally_driven_import));
  }
  withdraw_foreign_publication_coordinate(subscriber, received);
  auto reserved = reserve_ingress_destination(subscriber,
                                              releases,
                                              received,
                                              IngressFamily::kScalar,
                                              reserved_destination,
                                              reserved_destination_staged);
  if (!reserved) {
    return make_unexpected(std::move(reserved).error());
  }
  SampleSlot* const destination = reserved->slot;
  std::span<const std::byte> materialized_payload;
  if (!borrowed_payload.empty()) {
    if (borrowed_payload.size() != received.byte_size) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    materialized_payload = borrowed_payload;
  } else if (type_ops.codec_family == RuntimePayloadCodecFamily::kGeneratedSchema &&
             !subscriber.externally_driven_import && !subscriber.cross_process_transport) {
    if (!subscriber.process_local_schema_identity) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    auto payload_size =
        channel_internal::decode_schema_envelope(subscriber.scratch_bytes(),
                                                 *subscriber.process_local_schema_identity,
                                                 type_ops.wire_capacity);
    if (!payload_size || *payload_size != received.byte_size) {
      return make_unexpected(payload_size ? Error{ErrorCode::kProtocolError}
                                          : std::move(payload_size).error());
    }
    materialized_payload =
        subscriber.scratch_bytes().subspan(kSchemaEnvelopeHeaderSize, *payload_size);
  } else {
    materialized_payload = subscriber.scratch_bytes().first(received.byte_size);
  }
  if (type_ops.codec_family == RuntimePayloadCodecFamily::kCustomPod &&
      !subscriber.externally_driven_import) {
    if (!subscriber.pod_identity || subscriber.native_scratch.size() != type_ops.payload_size) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    auto decoded = channel_internal::PodFieldwiseCodec::decode_prevalidated(
        *subscriber.pod_identity, materialized_payload, subscriber.native_scratch);
    if (!decoded) {
      Error error = std::move(decoded).error();
      error.code = ErrorCode::kProtocolError;
      return make_unexpected(std::move(error));
    }
    materialized_payload = subscriber.native_scratch;
  }
  const bool replacing = destination->occupied;
  assert(!replacing || subscriber.replacement_sample.data() != nullptr);
  if (replacing && subscriber.replacement_sample_constructed) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  void* const construction_storage =
      replacing ? subscriber.replacement_sample.data() : destination->sample.data();
  if (type_ops.persistent_sample_storage &&
      ((!replacing && !destination->sample_storage_prepared) ||
       (replacing && !subscriber.replacement_sample_prepared) ||
       type_ops.assign_sample_storage == nullptr)) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  expected<void, Error> constructed;
  if (type_ops.codec_family == RuntimePayloadCodecFamily::kProcessLocalObject) {
    if (type_ops.construct_sample_from_value == nullptr) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    constructed =
        type_ops.construct_sample_from_value(construction_storage, borrowed_value, received);
  } else if (type_ops.persistent_sample_storage) {
    constructed =
        type_ops.assign_sample_storage(construction_storage, materialized_payload, received);
  } else {
    if (type_ops.construct_sample == nullptr) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    constructed = type_ops.construct_sample(construction_storage, materialized_payload, received);
  }
  if (!constructed) {
    Error error = std::move(constructed).error();
    if (error.code == ErrorCode::kCodecError) {
      error.code = ErrorCode::kProtocolError;
    }
    return make_unexpected(std::move(error));
  }
  if (!subscriber.field_requirements.empty()) {
    std::int64_t field_value = -1;
    if (const auto* field =
            first_unadmitted_schema_field(type_ops,
                                          type_ops.sample_payload(construction_storage),
                                          subscriber.field_requirements,
                                          field_value);
        field != nullptr) [[unlikely]] {
      TensorContractMismatchCapture mismatch;
      capture_schema_field_mismatch(*field, field_value, mismatch);
      if (type_ops.persistent_sample_storage) {
        type_ops.reset_sample_storage(construction_storage);
      } else {
        type_ops.destroy_sample(construction_storage);
      }
      return make_unexpected(schema_field_ingress_rejection(subscriber, mismatch));
    }
  }
  if (replacing) {
    std::swap(destination->sample, subscriber.replacement_sample);
    releases.retain(subscriber.replacement_sample.data());
    if (type_ops.persistent_sample_storage) {
      type_ops.reset_sample_storage(subscriber.replacement_sample.data());
    } else {
      subscriber.replacement_sample_constructed = true;
      type_ops.destroy_sample(subscriber.replacement_sample.data());
      subscriber.replacement_sample_constructed = false;
    }
  }
  return commit_ingress_slot(
      subscriber, releases, *reserved, received, clock_health_disposition, clock_health_generation);
}

// Preserve Tensor backing ownership and typed-slot publication across every ingress mode.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] bool RuntimeChannelSession::Impl::tensor_recipient_admits(
    const SubscriberState& subscriber, const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const SampleMetadata& metadata) noexcept {
  return capture_domain_admitted(subscriber, metadata) &&
         tensor_snapshot_matches_plan(snapshot,
                                      subscriber.tensor_max_byte_span,
                                      subscriber.tensor_memory_kind,
                                      subscriber.tensor_device) &&
         (!subscriber.pass_through_tensor_contract ||
          tensor_matches_port_contract(
              tensor, snapshot, *subscriber.pass_through_tensor_contract)) &&
         (subscriber.pass_through_tensor_contract || !subscriber.pass_through_tensor_layout ||
          tensor_matches_port_layout(tensor, snapshot, *subscriber.pass_through_tensor_layout)) &&
         (!subscriber.tensor_logical_requirements ||
          tensor_matches_logical_requirements(tensor, *subscriber.tensor_logical_requirements));
}

void RuntimeChannelSession::Impl::capture_recipient_mismatch(
    const SubscriberState& subscriber, const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const SampleMetadata& metadata, TensorContractMismatchCapture& mismatch) noexcept {
  // Each check records only the first mismatch, in the same order tensor_recipient_admits() uses.
  static_cast<void>((!capture_domain_admitted(subscriber, metadata) &&
                     !capture_tensor_mismatch(
                         &mismatch, "capture_clock", "other clock", "input capture clock")) ||
                    !tensor_snapshot_matches_plan(snapshot,
                                                  subscriber.tensor_max_byte_span,
                                                  subscriber.tensor_memory_kind,
                                                  subscriber.tensor_device,
                                                  &mismatch) ||
                    (subscriber.pass_through_tensor_contract &&
                     !tensor_matches_port_contract(
                         tensor, snapshot, *subscriber.pass_through_tensor_contract, &mismatch)) ||
                    (!subscriber.pass_through_tensor_contract &&
                     subscriber.pass_through_tensor_layout &&
                     !tensor_matches_port_layout(
                         tensor, snapshot, *subscriber.pass_through_tensor_layout, &mismatch)) ||
                    (subscriber.tensor_logical_requirements &&
                     !tensor_matches_logical_requirements(
                         tensor, *subscriber.tensor_logical_requirements, &mismatch)));
}

[[nodiscard]] Error RuntimeChannelSession::Impl::tensor_recipient_rejection(
    const SubscriberState& subscriber, const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const SampleMetadata& metadata) noexcept {
  TensorContractMismatchCapture mismatch;
  capture_recipient_mismatch(subscriber, tensor, snapshot, metadata, mismatch);
  if (mismatch.field[0] == '\0') {
    return ingress_rejection("Tensor Channel sample on port {} violated its frozen Tensor contract",
                             subscriber.target.value());
  }
  const std::string_view truncated = mismatch.truncated ? " [truncated]" : "";
  if (subscriber.tensor_edge_label.empty()) {
    return ingress_rejection(
        "Tensor Channel sample on port {} violated its frozen Tensor contract: {} provided={}, "
        "required={}{}",
        subscriber.target.value(),
        mismatch.field.data(),
        mismatch.provided.data(),
        mismatch.required.data(),
        truncated);
  }
  return ingress_rejection(
      "Tensor Channel sample on connection {} violated its frozen Tensor contract: {} provided={}, "
      "required={}{}",
      subscriber.tensor_edge_label,
      mismatch.field.data(),
      mismatch.provided.data(),
      mismatch.required.data(),
      truncated);
}

[[nodiscard]] bool RuntimeChannelSession::Impl::tensor_schema_recipient_admits(
    const SubscriberState& subscriber, const std::span<const Tensor> tensors,
    const SampleMetadata& metadata) noexcept {
  if (tensors.empty() ||
      (!subscriber.tensor_fields.empty() && subscriber.tensor_fields.size() != tensors.size()) ||
      (!subscriber.tensor_logical_fields.empty() &&
       subscriber.tensor_logical_fields.size() != tensors.size())) {
    return false;
  }
  for (std::size_t index = 0U; index < tensors.size(); ++index) {
    const TensorAccessSnapshot snapshot = TensorAccess::snapshot(tensors[index]);
    for (const auto& field : subscriber.tensor_field_contracts) {
      if (field.tensor_index == index &&
          ((field.tensor_contract &&
            !tensor_matches_port_contract(tensors[index], snapshot, *field.tensor_contract)) ||
           (field.tensor_layout &&
            !tensor_matches_port_layout(tensors[index], snapshot, *field.tensor_layout)))) {
        return false;
      }
    }
    const bool matches = subscriber.tensor_fields.empty()
                             ? tensor_snapshot_matches_plan(snapshot,
                                                            subscriber.tensor_max_byte_span,
                                                            subscriber.tensor_memory_kind,
                                                            subscriber.tensor_device)
                             : subscriber.tensor_fields[index].tensor_index == index &&
                                   tensor_matches_field_contract(
                                       tensors[index], snapshot, subscriber.tensor_fields[index]);
    const bool logical_matches =
        subscriber.tensor_logical_fields.empty() ||
        (subscriber.tensor_logical_fields[index].tensor_index == index &&
         tensor_matches_logical_requirements(tensors[index],
                                             subscriber.tensor_logical_fields[index].tensor));
    if (!matches || !logical_matches) {
      return false;
    }
  }
  const bool pass_through_layout_matches =
      subscriber.pass_through_tensor_contract
          ? tensors.size() == 1U &&
                tensor_matches_port_contract(tensors.front(),
                                             TensorAccess::snapshot(tensors.front()),
                                             *subscriber.pass_through_tensor_contract)
          : !subscriber.pass_through_tensor_layout ||
                (tensors.size() == 1U &&
                 tensor_matches_port_layout(tensors.front(),
                                            TensorAccess::snapshot(tensors.front()),
                                            *subscriber.pass_through_tensor_layout));
  return capture_domain_admitted(subscriber, metadata) && pass_through_layout_matches;
}

// Keep payload validation, destination reservation, and replacement preparation before slot
// publication so rejected arrivals preserve both the incumbent Tensor and its transport evidence.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::store_received_tensor(
    SubscriberState& subscriber, DeferredSampleReleases& releases, Sample<Tensor> received,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic,
    SampleSlot* const reserved_destination, const bool reserved_destination_staged,
    const EndpointClockHealthDisposition clock_health_disposition,
    const std::uint64_t clock_health_generation) noexcept {
  const TensorAccessSnapshot snapshot = TensorAccess::snapshot(received.data);
  SampleMetadata metadata = received.metadata;
  const std::uint64_t wire_byte_size =
      subscriber.catalog_tensor_import ? snapshot.byte_span : snapshot.byte_size;
  if (!ingress_header_admitted(
          metadata, PayloadKind::kDescriptorBacked, metadata.byte_size == wire_byte_size))
      [[unlikely]] {
    return make_unexpected(ingress_header_rejection(subscriber,
                                                    metadata,
                                                    IngressFamily::kTensor,
                                                    PayloadKind::kDescriptorBacked,
                                                    wire_byte_size));
  }
  if (subscriber.catalog_tensor_import) {
    auto validated =
        validate_and_translate_catalog_capture(subscriber, metadata, terminal_diagnostic);
    if (!validated) {
      return make_unexpected(std::move(validated).error());
    }
  }
  if (!ingress_clocks_admitted(subscriber, metadata, subscriber.catalog_tensor_import))
      [[unlikely]] {
    return make_unexpected(ingress_clock_rejection(
        subscriber, metadata, IngressFamily::kTensor, subscriber.catalog_tensor_import));
  }
  if (!tensor_recipient_admits(subscriber, received.data, snapshot, metadata)) {
    return make_unexpected(
        tensor_recipient_rejection(subscriber, received.data, snapshot, metadata));
  }
  // Raw catalog descriptors count the addressed span; internal Graph samples count logical bytes.
  metadata.byte_size = snapshot.byte_size;
  withdraw_foreign_publication_coordinate(subscriber, metadata);
  received.metadata = metadata;
  auto reserved = reserve_ingress_destination(subscriber,
                                              releases,
                                              metadata,
                                              IngressFamily::kTensor,
                                              reserved_destination,
                                              reserved_destination_staged);
  if (!reserved) {
    return make_unexpected(std::move(reserved).error());
  }
  SampleSlot* const destination = reserved->slot;
  const bool replacing = destination->occupied;
  assert(!replacing || subscriber.replacement_sample.data() != nullptr);
  if (replacing && subscriber.replacement_sample_constructed) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  void* const construction_storage =
      replacing ? subscriber.replacement_sample.data() : destination->sample.data();
  std::construct_at(static_cast<Sample<Tensor>*>(construction_storage), std::move(received));
  if (replacing) {
    subscriber.replacement_sample_constructed = true;
    std::swap(destination->sample, subscriber.replacement_sample);
    subscriber.input->type_ops->destroy_sample(subscriber.replacement_sample.data());
    subscriber.replacement_sample_constructed = false;
  }
  return commit_ingress_slot(
      subscriber, releases, *reserved, metadata, clock_health_disposition, clock_health_generation);
}

// Validate all descriptor fields before publishing one schema-backed Tensor sample.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::store_received_tensor_schema(
    SubscriberState& subscriber, DeferredSampleReleases& releases,
    const std::span<const std::byte> encoded, const std::span<Tensor> received,
    SampleMetadata metadata, SampleSlot* const reserved_destination,
    const bool reserved_destination_staged,
    const EndpointClockHealthDisposition clock_health_disposition,
    const std::uint64_t clock_health_generation,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic) noexcept {
  const RuntimePortTypeOps& ops = *subscriber.input->type_ops;
  if (ops.assign_descriptor_tensors_sample == nullptr) {
    return make_unexpected(ingress_rejection(
        "Tensor-bearing schema sample on port {} has no descriptor Tensor assignment",
        subscriber.target.value()));
  }
  if (received.empty() || received.size() != ops.descriptor_tensor_static_count ||
      (!subscriber.tensor_fields.empty() && subscriber.tensor_fields.size() != received.size()) ||
      (!subscriber.tensor_logical_fields.empty() &&
       subscriber.tensor_logical_fields.size() != received.size())) {
    return make_unexpected(
        ingress_rejection("Tensor-bearing schema sample on port {} carried {} Tensors; its schema "
                          "declares {}",
                          subscriber.target.value(),
                          received.size(),
                          ops.descriptor_tensor_static_count));
  }
  std::uint64_t aggregate_byte_size = 0U;
  for (const Tensor& tensor : received) {
    const std::uint64_t byte_size = TensorAccess::snapshot(tensor).byte_size;
    if (byte_size > std::numeric_limits<std::uint64_t>::max() - aggregate_byte_size) {
      return make_unexpected(ingress_rejection(
          "Tensor-bearing schema sample on port {} carried Tensor sizes that overflow 64 bits",
          subscriber.target.value()));
    }
    aggregate_byte_size += byte_size;
  }
  if (!ingress_header_admitted(
          metadata, PayloadKind::kDescriptorBacked, metadata.byte_size == aggregate_byte_size))
      [[unlikely]] {
    return make_unexpected(ingress_header_rejection(subscriber,
                                                    metadata,
                                                    IngressFamily::kTensorSchema,
                                                    PayloadKind::kDescriptorBacked,
                                                    aggregate_byte_size));
  }
  const SampleMetadata wire_metadata = metadata;
  if (subscriber.catalog_tensor_import) {
    auto validated =
        validate_and_translate_catalog_capture(subscriber, metadata, terminal_diagnostic);
    if (!validated) {
      return make_unexpected(std::move(validated).error());
    }
  }
  if (!ingress_clocks_admitted(subscriber, metadata, subscriber.catalog_tensor_import))
      [[unlikely]] {
    return make_unexpected(ingress_clock_rejection(
        subscriber, metadata, IngressFamily::kTensorSchema, subscriber.catalog_tensor_import));
  }
  if (!tensor_schema_recipient_admits(subscriber, received, metadata)) {
    return make_unexpected(ingress_rejection(
        "Tensor-bearing schema sample on port {} violated its frozen Tensor field contract",
        subscriber.target.value()));
  }
  withdraw_foreign_publication_coordinate(subscriber, metadata);
  auto reserved = reserve_ingress_destination(subscriber,
                                              releases,
                                              metadata,
                                              IngressFamily::kTensorSchema,
                                              reserved_destination,
                                              reserved_destination_staged);
  if (!reserved) {
    return make_unexpected(std::move(reserved).error());
  }
  SampleSlot* const destination = reserved->slot;
  // Generated assignment hooks may mutate ordinary fields before rejecting malformed Tensor
  // metadata. Stage occupied-slot replacements in a cold-prepared sample, then swap block
  // ownership only after the complete assignment succeeds. This preserves the incumbent and
  // keeps the steady-state receive path allocation-free.
  const bool replacing = destination->occupied;
  assert(!replacing || subscriber.descriptor_replacement_sample.data() != nullptr);
  assert(!replacing || subscriber.descriptor_replacement_sample_prepared);
  void* const assignment_storage =
      replacing ? subscriber.descriptor_replacement_sample.data() : destination->sample.data();
  if (assignment_storage == nullptr ||
      (replacing && !subscriber.descriptor_replacement_sample_prepared)) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  auto assigned = ops.assign_descriptor_tensors_sample(assignment_storage,
                                                       encoded,
                                                       received,
                                                       DescriptorTensorWireMetadata{wire_metadata},
                                                       DescriptorTensorSampleMetadata{metadata});
  if (!assigned) {
    ops.reset_sample_storage(assignment_storage);
    return make_unexpected(std::move(assigned).error());
  }
  // The consumer's enum field requirements that the producer did not promise are read from the
  // decoded value; a rejected value never replaces the incumbent.
  std::int64_t field_value = -1;
  if (const auto* field = first_unadmitted_schema_field(
          ops, ops.sample_payload(assignment_storage), subscriber.field_requirements, field_value);
      field != nullptr) [[unlikely]] {
    TensorContractMismatchCapture mismatch;
    capture_schema_field_mismatch(*field, field_value, mismatch);
    ops.reset_sample_storage(assignment_storage);
    return make_unexpected(schema_field_ingress_rejection(subscriber, mismatch, true));
  }
  if (replacing) {
    std::swap(destination->sample, subscriber.descriptor_replacement_sample);
    ops.reset_sample_storage(subscriber.descriptor_replacement_sample.data());
  }
  return commit_ingress_slot(
      subscriber, releases, *reserved, metadata, clock_health_disposition, clock_health_generation);
}

[[nodiscard]] bool RuntimeChannelSession::Impl::owner_progress_wake_enabled() const noexcept {
  return readiness_wake_.signal_owner_progress != nullptr;
}

void RuntimeChannelSession::Impl::signal_owner_progress(VertexId owner) noexcept {
  if (!owner_progress_wake_enabled()) {
    return;
  }
  trace_phase(phase_counters_, RuntimePhaseTracePoint::kChannelReadinessWakeSignaled);
  readiness_wake_.signal_owner_progress(readiness_wake_.state, owner);
}

void RuntimeChannelSession::Impl::signal_owner_data_progress(
    const SubscriberState& subscriber) noexcept {
  if (!owner_progress_wake_enabled()) {
    return;
  }
  if (subscriber.input->side_only) {
    // The readiness revision already advanced; the owner's next trigger scan ingests the sample.
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelSideOnlyDataHintsElided);
    return;
  }
  signal_owner_progress(subscriber.owner);
}

void RuntimeChannelSession::Impl::signal_owner_receive_progress(
    const SubscriberState& subscriber, const ChannelReceiveKind received) noexcept {
  if (received == ChannelReceiveKind::kEndOfStream) {
    signal_owner_progress(subscriber.owner);
    return;
  }
  signal_owner_data_progress(subscriber);
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::store_end_of_stream(
    SubscriberState& subscriber, const std::uint64_t transport_sequence) noexcept {
  if (subscriber.end_of_stream_received) {
    if (subscriber.end_of_stream_transport_sequence == transport_sequence) {
      return {};
    }
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  const std::uint64_t prior_sequence = std::max({subscriber.cutover_sequence_floor,
                                                 subscriber.last_producer_sequence,
                                                 subscriber.last_direct_ingress_sequence});
  if (prior_sequence == std::numeric_limits<std::uint64_t>::max() ||
      transport_sequence != prior_sequence + 1U) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  std::uint64_t arrival_order = 0U;
  if (!subscriber.has_pending_direct_ingress()) {
    auto reserved = reserve_arrival_order();
    if (!reserved) {
      return make_unexpected(std::move(reserved).error());
    }
    arrival_order = *reserved;
  }
  if (arrival_order != 0U) {
    subscriber.last_producer_sequence = transport_sequence;
    subscriber.publish_admitted_sequence();
  }
  subscriber.end_of_stream_transport_sequence = transport_sequence;
  subscriber.end_of_stream_arrival_order = arrival_order;
  subscriber.end_of_stream_received = true;
  if (arrival_order != 0U) {
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelEndOfStreamRetained);
    trace_phase(
        phase_counters_, RuntimePhaseTracePoint::kChannelEndOfStreamRetained, transport_sequence);
    static_cast<void>(subscriber.input->publish_readiness_change());
  }
  return {};
}

[[nodiscard]] expected<ChannelReceiveKind, Error> RuntimeChannelSession::Impl::receive_tensor(
    SubscriberState& subscriber, ChannelSubscriber<Tensor>& endpoint, CudaDeviceCursor* scan_device,
    TypedIngressReservation* const reservation,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic) noexcept {
  const bool device_affine = subscriber.uses_device_affine_descriptor_import();
  // Classify the bounded transport head before touching CUDA state. With accept_data=false the
  // Tensor endpoint retains a data operation and reports kBackpressured, but it can accept EOS
  // immediately even when the final typed slot is still retained by a temporal selector.
  auto received = RuntimeChannelBindingAccess::receive_tensor_sample(
      endpoint, device_affine ? false : reservation != nullptr);
  std::optional<CudaDeviceCursor> local_device;
  if (device_affine && !received && received.error().code == ErrorCode::kBackpressured &&
      reservation != nullptr) {
    CudaDeviceCursor* device = scan_device;
    if (device == nullptr) {
      local_device.emplace();
      device = &*local_device;
    }
    if (!device->select(subscriber.tensor_device)) {
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
    received = RuntimeChannelBindingAccess::receive_tensor_sample(endpoint, true);
  }
  if (!received) {
    if (received.error().code == ErrorCode::kClosed) {
      const std::uint64_t end_of_stream_sequence =
          RuntimeChannelBindingAccess::accepted_tensor_end_of_stream_sequence(endpoint);
      if (end_of_stream_sequence != 0U) {
        if (reservation != nullptr) {
          reservation->release();
        }
        const std::scoped_lock cache_lock{subscriber.mutex};
        return received_as(store_end_of_stream(subscriber, end_of_stream_sequence),
                           ChannelReceiveKind::kEndOfStream);
      }
    }
    return make_unexpected(std::move(received).error());
  }
  if (reservation == nullptr) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  observe_typed_ingress_for_test(subscriber);
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  const auto cache_lock =
      acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kTransport);
  const bool destination_staged = reservation->staged();
  SampleSlot* const destination = reservation->destination_locked();
  auto stored = store_received_tensor(subscriber,
                                      releases,
                                      std::move(*received),
                                      terminal_diagnostic,
                                      destination,
                                      destination_staged);
  if (!stored) {
    return make_unexpected(std::move(stored).error());
  }
  return received_as(commit_typed_ingress_reservation(subscriber, *reservation, releases),
                     ChannelReceiveKind::kData);
}

// Decode and stage every descriptor field before committing the reserved typed slot.
[[nodiscard]] expected<void, Error>
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
RuntimeChannelSession::Impl::store_received_tensor_schema_payload(
    SubscriberState& subscriber, const std::span<const std::byte> wire_payload,
    std::optional<SampleMetadata> metadata, TypedIngressReservation& reservation,
    CudaDeviceCursor* scan_device, const EndpointClockHealthDisposition clock_health_disposition,
    const std::uint64_t clock_health_generation,
    std::optional<StructuralDiagnosticId>* const terminal_diagnostic) noexcept {
  std::optional<CudaDeviceCursor> local_device;
  CudaDeviceCursor* device = scan_device;
  if (subscriber.uses_device_affine_descriptor_import()) {
    if (device == nullptr) {
      local_device.emplace();
      device = &*local_device;
    }
    if (!device->select(subscriber.tensor_device)) {
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
  }
  const RuntimePortTypeOps& ops = subscriber.projected_schema_ops != nullptr
                                      ? *subscriber.projected_schema_ops
                                      : *subscriber.input->type_ops;
  const std::uint32_t tensor_count = ops.descriptor_tensor_static_count;
  if (tensor_count == 0U || tensor_count > channel_internal::kMaximumDescriptorTensorFields ||
      (subscriber.tensor_projection &&
       subscriber.tensor_projection->tensor_index >= tensor_count) ||
      ops.descriptor_offset > wire_payload.size() ||
      static_cast<std::size_t>(tensor_count) * sizeof(PayloadDescriptor) >
          wire_payload.size() - ops.descriptor_offset ||
      ops.descriptor_tensor_sample_metadata == nullptr ||
      ops.descriptor_tensor_view_metadata_at == nullptr ||
      ops.assign_descriptor_tensors_sample == nullptr) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  auto& descriptors = subscriber.descriptor_tensor_scratch;
  auto& tensors = subscriber.tensor_schema_scratch;
  if (descriptors.size() != tensor_count || tensors.size() != tensor_count) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  const TensorScratchReset reset{tensors};
  for (std::uint32_t index = 0U; index < tensor_count; ++index) {
    auto descriptor = channel_internal::decode_payload_descriptor_wire(wire_payload.subspan(
        ops.descriptor_offset + static_cast<std::size_t>(index) * sizeof(PayloadDescriptor),
        sizeof(PayloadDescriptor)));
    if (!descriptor) {
      for (std::uint32_t release_index = 0U; release_index < index; ++release_index) {
        subscriber.tensor_schema_endpoint->release_recipient_claim(descriptors[release_index]);
      }
      return make_unexpected(std::move(descriptor).error());
    }
    descriptors[index] = *descriptor;
  }
  const std::uint64_t carriage_mask = tensor_count == 64U
                                          ? std::numeric_limits<std::uint64_t>::max()
                                          : (std::uint64_t{1U} << tensor_count) - 1U;
  const auto release_claims_from = [&](const std::uint32_t first) noexcept {
    for (std::uint32_t index = first; index < tensor_count; ++index) {
      subscriber.tensor_schema_endpoint->release_recipient_claim(descriptors[index]);
    }
  };
  const std::uint64_t endpoint_generation =
      subscriber.catalog_tensor_import ? channel_internal::kCompatibilitySchemaEndpointGeneration
                                       : plan_generation_;
  if (!metadata) {
    auto decoded =
        ops.descriptor_tensor_sample_metadata(wire_payload, carriage_mask, endpoint_generation);
    if (!decoded) {
      release_claims_from(0U);
      return make_unexpected(std::move(decoded).error());
    }
    metadata = std::move(*decoded);
  }
  for (std::uint32_t index = 0U; index < tensor_count; ++index) {
    if (subscriber.tensor_projection && index != subscriber.tensor_projection->tensor_index) {
      // This recipient owns one claim per transported field, even when it only consumes one.
      // Retire unused claims without importing or retaining those fields' backing allocations.
      subscriber.tensor_schema_endpoint->release_recipient_claim(descriptors[index]);
      continue;
    }
    expected<Tensor, Error> tensor = make_unexpected(Error{ErrorCode::kProtocolError});
    if (descriptors[index].payload_kind == ChannelPayloadKind::kBufferHandle) {
      auto tensor_metadata =
          ops.descriptor_tensor_view_metadata_at(wire_payload, index, endpoint_generation);
      if (!tensor_metadata) {
        release_claims_from(index);
        return make_unexpected(std::move(tensor_metadata).error());
      }
      tensor = subscriber.tensor_schema_endpoint->import_buffer_handle_tensor(
          descriptors[index], *tensor_metadata, index);
    } else {
      tensor = subscriber.tensor_schema_endpoint->acquire_tensor(descriptors[index]);
    }
    if (!tensor) {
      release_claims_from(index);
      return make_unexpected(std::move(tensor).error());
    }
    tensors[index] = std::move(*tensor);
  }
  observe_typed_ingress_for_test(subscriber);
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  const auto cache_lock =
      acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kTransport);
  const bool destination_staged = reservation.staged();
  SampleSlot* const destination = reservation.destination_locked();
  expected<void, Error> stored;
  if (subscriber.tensor_projection) {
    Tensor& selected = tensors[subscriber.tensor_projection->tensor_index];
    SampleMetadata projected_metadata = *metadata;
    projected_metadata.byte_size = TensorAccess::snapshot(selected).byte_size;
    stored = store_received_tensor(subscriber,
                                   releases,
                                   Sample<Tensor>{std::move(selected), projected_metadata},
                                   terminal_diagnostic,
                                   destination,
                                   destination_staged,
                                   clock_health_disposition,
                                   clock_health_generation);
  } else {
    stored = store_received_tensor_schema(subscriber,
                                          releases,
                                          wire_payload,
                                          std::span<Tensor>{tensors},
                                          *metadata,
                                          destination,
                                          destination_staged,
                                          clock_health_disposition,
                                          clock_health_generation,
                                          terminal_diagnostic);
  }
  if (!stored) {
    return stored;
  }
  return commit_typed_ingress_reservation(subscriber, reservation, releases);
}

// Keep endpoint-family decode and transport acknowledgement in one ordered receive operation.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<ChannelReceiveKind, Error> RuntimeChannelSession::Impl::receive_one(
    SubscriberState& subscriber, std::optional<StructuralDiagnosticId>* const terminal_diagnostic,
    CudaDeviceCursor* const scan_device, const std::optional<TemporalSampleRecord> reuse_handoff,
    const channel_internal::StagedDataState* const expected_staged_data,
    ReceiveReceipt* const receipt) noexcept {
  const std::scoped_lock transport_lock{subscriber.transport_mutex};
  return receive_one_with_transport_held(
      subscriber, terminal_diagnostic, scan_device, reuse_handoff, expected_staged_data, receipt);
}

[[nodiscard]] expected<ChannelReceiveKind, Error>
RuntimeChannelSession::Impl::receive_one_with_transport_held(
    SubscriberState& subscriber, std::optional<StructuralDiagnosticId>* const terminal_diagnostic,
    CudaDeviceCursor* const scan_device, const std::optional<TemporalSampleRecord> reuse_handoff,
    const channel_internal::StagedDataState* const expected_staged_data,
    ReceiveReceipt* const receipt) noexcept {
  // Receives write the attribution fields under the cache mutex while holding this transport
  // mutex, so reading them under both brackets exactly this receive. A freshness handoff can
  // receive outside the scan lock, so attribution must not read them after the locks are released.
  std::uint64_t prior_sequence = 0U;
  if (receipt != nullptr) {
    *receipt = {};
    const std::scoped_lock cache_lock{subscriber.mutex};
    prior_sequence = subscriber.last_producer_sequence;
  }
  auto received = receive_one_locked(
      subscriber, terminal_diagnostic, scan_device, reuse_handoff, expected_staged_data);
  // Only a plain receive hides a blocked head: a freshness handoff is a one-time trade that is not
  // retried here, and the plain receive that follows it hides the head if it is still blocked.
  const bool plain = !reuse_handoff && expected_staged_data == nullptr;
  if (plain && !received && received.error().code == ErrorCode::kBackpressured &&
      blocked_head_hide_due(subscriber) && mask_blocked_head(subscriber)) {
    received =
        receive_one_locked(subscriber, terminal_diagnostic, scan_device, std::nullopt, nullptr);
  }
  if (received || (plain && received.error().code != ErrorCode::kBackpressured)) {
    subscriber.unmask_blocked_head();
  }
  if (receipt != nullptr && received) {
    const std::scoped_lock cache_lock{subscriber.mutex};
    if (!subscriber.end_of_stream_received && subscriber.last_producer_sequence != prior_sequence) {
      receipt->data_sequence = subscriber.last_producer_sequence;
    }
  }
  if (concurrent_admission_) {
    // Record the outcome under the transport lock that ordered it; kNotReady changes nothing.
    if (received) {
      set_transport_head_blocked(subscriber, false);
    } else if (received.error().code == ErrorCode::kBackpressured) {
      set_transport_head_blocked(subscriber, true);
    }
  }
  return received;
}

// Keep transport-kind dispatch and reuse-replacement handling under one serialized receive
// boundary so probing, typed reservation, and terminal ordering follow the same protocol.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<ChannelReceiveKind, Error> RuntimeChannelSession::Impl::receive_one_locked(
    SubscriberState& subscriber, std::optional<StructuralDiagnosticId>* const terminal_diagnostic,
    CudaDeviceCursor* const scan_device, const std::optional<TemporalSampleRecord> reuse_handoff,
    const channel_internal::StagedDataState* const expected_staged_data) noexcept {
  if (expected_staged_data != nullptr) {
    const auto staged = subscriber.staged_data_state();
    if (!staged || staged->sequence != expected_staged_data->sequence ||
        staged->capture_time != expected_staged_data->capture_time) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
  }
  const auto reserve_reuse_replacement =
      [&](std::optional<TypedIngressReservation>& reservation,
          const std::optional<channel_internal::StagedDataState>& staged_data_before)
      -> expected<bool, Error> {
    if (reservation || !staged_data_before) {
      return false;
    }
    auto replacement =
        reserve_staged_newer_data_replacement(subscriber, reuse_handoff, staged_data_before);
    if (!replacement) {
      return false;
    }
    reservation.emplace(std::move(*replacement));
    if (std::exchange(subscriber.fail_next_reuse_replacement_receive_for_test, false)) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    return true;
  };
  if (subscriber.tensor_endpoint.has_value()) {
    auto reservation = reserve_typed_ingress_destination(subscriber);
    // Reuse replacement is a follow-up transition only. The first bounded probe must stage the
    // successor and report backpressure without turning every reuse-retained slot writable.
    const auto staged_data_before =
        subscriber.staged_data_before_reuse_replacement(reservation.has_value());
    // The source-private Tensor subscriber stages one bounded transport head. Even when typed
    // retention is full it can accept ordered EOS without consuming a data head; staged data
    // remains pending until activation retirement makes a typed slot writable.
    auto received = receive_tensor(subscriber,
                                   subscriber.tensor_endpoint.value(),
                                   scan_device,
                                   reservation.has_value() ? &reservation.value() : nullptr,
                                   terminal_diagnostic);
    if (!received && received.error().code == ErrorCode::kBackpressured && !reservation &&
        staged_data_before) {
      auto replacement = reserve_reuse_replacement(reservation, staged_data_before);
      if (!replacement) {
        return make_unexpected(std::move(replacement).error());
      }
      if (replacement.value() && reservation.has_value()) {
        received = receive_tensor(subscriber,
                                  subscriber.tensor_endpoint.value(),
                                  scan_device,
                                  &reservation.value(),
                                  terminal_diagnostic);
      }
    }
    return received;
  }
  if (subscriber.tensor_schema_endpoint != nullptr) {
    auto reservation = reserve_typed_ingress_destination(subscriber);
    const auto staged_data_before =
        subscriber.staged_data_before_reuse_replacement(reservation.has_value());
    // Tensor schemas retain sidecar claims in-process and import BufferHandles across a process
    // boundary. Stage at most one transport operation before requiring typed capacity so EOS
    // remains observable while the final data sample is retained by a temporal selector.
    auto payload_loan =
        subscriber.tensor_schema_endpoint->borrow_payload_if_data_accepted(reservation.has_value());
    if (!payload_loan && payload_loan.error().code == ErrorCode::kBackpressured && !reservation &&
        staged_data_before) {
      auto replacement = reserve_reuse_replacement(reservation, staged_data_before);
      if (!replacement) {
        return make_unexpected(std::move(replacement).error());
      }
      if (*replacement) {
        payload_loan = subscriber.tensor_schema_endpoint->borrow_payload_if_data_accepted(true);
      }
    }
    if (!payload_loan) {
      if (payload_loan.error().code == ErrorCode::kClosed) {
        if (reservation) {
          reservation->release();
        }
        const auto sequence = subscriber.tensor_schema_endpoint->end_of_stream_sequence();
        if (!sequence) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        const std::scoped_lock cache_lock{subscriber.mutex};
        return received_as(store_end_of_stream(subscriber, *sequence),
                           ChannelReceiveKind::kEndOfStream);
      }
      return make_unexpected(std::move(payload_loan).error());
    }
    if (!reservation) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    return received_as(
        store_received_tensor_schema_payload(subscriber,
                                             payload_loan->payload(),
                                             std::nullopt,
                                             *reservation,
                                             scan_device,
                                             EndpointClockHealthDisposition::kNotApplicable,
                                             0U,
                                             terminal_diagnostic),
        ChannelReceiveKind::kData);
  }
  if (subscriber.endpoint == nullptr) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  // Reserve exact typed capacity before accepting a data head. The endpoint may still stage one
  // bounded head and accept terminal control when capacity is unavailable.
  auto reservation = reserve_typed_ingress_destination(subscriber);
  const auto staged_data_before =
      subscriber.staged_data_before_reuse_replacement(reservation.has_value());
  const auto store_inline_end_of_stream = [&]() -> expected<void, Error> {
    if (reservation) {
      reservation->release();
    }
    const std::scoped_lock cache_lock{subscriber.mutex};
    if (subscriber.end_of_stream_received) {
      return store_end_of_stream(subscriber, subscriber.end_of_stream_transport_sequence);
    }
    const std::uint64_t prior_sequence = std::max({subscriber.cutover_sequence_floor,
                                                   subscriber.last_producer_sequence,
                                                   subscriber.last_direct_ingress_sequence});
    if (prior_sequence == std::numeric_limits<std::uint64_t>::max()) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
    return store_end_of_stream(subscriber, prior_sequence + 1U);
  };
  const RuntimePayloadCodecFamily codec_family = subscriber.input->type_ops->codec_family;
  if (codec_family == RuntimePayloadCodecFamily::kGeneratedSchema ||
      !subscriber.externally_driven_import) {
    auto received = subscriber.endpoint->receive_borrowed_if_data_accepted(reservation.has_value());
    if (!received && received.error().code == ErrorCode::kBackpressured && !reservation &&
        staged_data_before) {
      auto replacement = reserve_reuse_replacement(reservation, staged_data_before);
      if (!replacement) {
        return make_unexpected(std::move(replacement).error());
      }
      if (*replacement) {
        received = subscriber.endpoint->receive_borrowed_if_data_accepted(true);
      }
    }
    if (!received) {
      if (received.error().code == ErrorCode::kClosed) {
        return received_as(store_inline_end_of_stream(), ChannelReceiveKind::kEndOfStream);
      }
      if (received.error().code != ErrorCode::kNotSupported) {
        return make_unexpected(std::move(received).error());
      }
      // Optional copy-only endpoints retain the established receive() contract below.
    } else {
      if (!reservation) {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
      std::span<const std::byte> payload = received->payload();
      if (subscriber.process_local_schema_identity) {
        auto payload_size =
            channel_internal::decode_schema_envelope(payload,
                                                     *subscriber.process_local_schema_identity,
                                                     subscriber.input->type_ops->wire_capacity);
        if (!payload_size || *payload_size != received->metadata().byte_size) {
          return make_unexpected(payload_size ? Error{ErrorCode::kProtocolError}
                                              : std::move(payload_size).error());
        }
        payload = payload.subspan(kSchemaEnvelopeHeaderSize, *payload_size);
      }
      observe_typed_ingress_for_test(subscriber);
      DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
      const auto cache_lock =
          acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kTransport);
      const bool destination_staged = reservation->staged();
      SampleSlot* const destination = reservation->destination_locked();
      auto stored = store_received(subscriber,
                                   releases,
                                   received->metadata(),
                                   EndpointClockHealthDisposition::kNotApplicable,
                                   0U,
                                   payload,
                                   terminal_diagnostic,
                                   destination,
                                   destination_staged);
      if (!stored) {
        return make_unexpected(std::move(stored).error());
      }
      return received_as(commit_typed_ingress_reservation(subscriber, *reservation, releases),
                         ChannelReceiveKind::kData);
    }
  }
  if (!reservation && staged_data_before) {
    auto replacement = reserve_reuse_replacement(reservation, staged_data_before);
    if (!replacement) {
      return make_unexpected(std::move(replacement).error());
    }
  }
  if (!reservation) {
    return make_unexpected(Error{ErrorCode::kBackpressured});
  }
  auto received = subscriber.endpoint->receive(subscriber.scratch_bytes());
  if (!received) {
    if (received.error().code == ErrorCode::kClosed) {
      return received_as(store_inline_end_of_stream(), ChannelReceiveKind::kEndOfStream);
    }
    return make_unexpected(std::move(received).error());
  }
  // The scratch is subscriber-owned and reused across samples, so a frame that did not fill it
  // would leave the tail holding the previous sample. Admit only a complete typed frame.
  if (received->payload_size != subscriber.scratch_bytes().size()) {
    return make_unexpected(Error{ErrorCode::kProtocolError,
                                 "received payload byte size does not match its endpoint type"});
  }
  observe_typed_ingress_for_test(subscriber);
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  const auto cache_lock =
      acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kTransport);
  const bool destination_staged = reservation->staged();
  SampleSlot* const destination = reservation->destination_locked();
  auto stored = store_received(subscriber,
                               releases,
                               received->metadata,
                               EndpointClockHealthDisposition::kNotApplicable,
                               0U,
                               {},
                               terminal_diagnostic,
                               destination,
                               destination_staged);
  if (!stored) {
    return make_unexpected(std::move(stored).error());
  }
  return received_as(commit_typed_ingress_reservation(subscriber, *reservation, releases),
                     ChannelReceiveKind::kData);
}

// Clock-health and data operations share one ordered monitored-input drain boundary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::drain_monitored_inputs(
    const ActivationOwnerState& owner) noexcept {
  // The event bridge does not decode catalog payloads. Initialize CUDA import state on this
  // receiving owner before it reads a catalog BufferHandle.
  if (!initialize_controller_descriptor_import()) {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  std::optional<CudaDeviceCursor> controller_device;
  for (SubscriberState* const subscriber_pointer : owner.subscribers) {
    SubscriberState& subscriber = *subscriber_pointer;
    if (!subscriber.externally_driven_import ||
        (subscriber.transport_inventory && armed_.load(std::memory_order_acquire))) {
      continue;
    }
    const bool monitored = static_cast<bool>(subscriber.clock_health_endpoint);
    if (monitored && (subscriber.clock_health_coordinator == nullptr ||
                      subscriber.health_dispatch_budget == 0U)) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }

    CudaDeviceCursor* receive_device = nullptr;
    if (subscriber.uses_device_affine_descriptor_import()) {
      if (!controller_device.has_value()) {
        controller_device.emplace();
      }
      if (!controller_device->select(subscriber.tensor_device)) {
        return make_unexpected(Error{ErrorCode::kNotSupported});
      }
      receive_device = &*controller_device;
    }

    const std::unique_lock transport_lock{subscriber.transport_mutex, std::try_to_lock};
    if (!transport_lock.owns_lock()) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    bool rearm = true;
    // Set once this pass has released its activity mask for a final receive.
    bool unmasked = false;
    // Set once full typed storage has been checked again with the activity mask held, for the
    // current head only.
    bool capacity_rechecked = false;
    std::uint32_t data_count = 0U;
    while (data_count < subscriber.drain_capacity) {
      std::optional<TypedIngressReservation> reservation;
      {
        const std::scoped_lock cache_lock{subscriber.mutex};
        if (subscriber.end_of_stream_received) {
          rearm = false;
          break;
        }
        auto selected = reserve_typed_ingress_destination_locked(subscriber);
        if (selected) {
          reservation.emplace(std::move(*selected));
        }
      }
      auto operation = subscriber.receive_catalog_operation(reservation.has_value());
      if (!operation) {
        return make_unexpected(std::move(operation).error());
      }
      if (operation->kind == channel_internal::CatalogReceivedOperationKind::kNone) {
        if (!unmasked && release_catalog_activity(subscriber)) {
          // Unmask, then receive once more instead of waking the pump. A publication whose
          // notification the masked pump already consumed is visible to this receive; a later
          // publication notifies the unmasked pump.
          std::atomic_thread_fence(std::memory_order_seq_cst);
          unmasked = true;
          continue;
        }
        rearm = !unmasked;
        break;
      }
      if (unmasked) {
        // The final receive found work. Mask again so the pump stays quiet for the rest of this
        // pass; if the pump masked first, it has already announced another owner pass.
        unmasked = false;
        subscriber.catalog_activity_mask->store(true, std::memory_order_seq_cst);
      }
      if (operation->kind == channel_internal::CatalogReceivedOperationKind::kDataPending) {
        // The catalog subscriber retains this contiguous head in its bounded staging slot. Leave
        // its sequence uncommitted until activation retirement makes typed storage writable.
        // Another input's revision can start this pass before the pump masks the import, and a
        // storage release announces a retry only to a masked import. Hold the mask, then reserve
        // once more: a release before the mask is visible to that reservation, and a later one
        // sees the mask.
        if (subscriber.catalog_activity_mask && !capacity_rechecked) {
          subscriber.catalog_activity_mask->store(true, std::memory_order_seq_cst);
          capacity_rechecked = true;
          continue;
        }
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelReceiveBackpressured);
        rearm = false;
        break;
      }
      if (operation->kind ==
          channel_internal::CatalogReceivedOperationKind::kPeerIncarnationChanged) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelCatalogIncarnationFences);
        // The endpoint discarded only foreign staged heads. Its next ordered receive can
        // accept a retained legitimate head even when all transport queues are empty.
        announce_catalog_activity(subscriber);
        break;
      }

      const bool data_operation =
          operation->kind == channel_internal::CatalogReceivedOperationKind::kData;
      std::optional<channel_internal::TensorSchemaPayloadReceiveGuard> schema_payload_loan;
      if (data_operation && subscriber.tensor_schema_endpoint != nullptr) {
        schema_payload_loan.emplace(*subscriber.tensor_schema_endpoint, operation->schema_payload);
      }
      if (!data_operation && reservation) {
        reservation->release();
      }
      if (operation->kind == channel_internal::CatalogReceivedOperationKind::kClockHealth) {
        const std::scoped_lock cache_lock{subscriber.mutex};
        if (!monitored) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        if (clock_health_serialization_mutex_ == nullptr) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        const auto& health = operation->clock_health;
        // The wire producer field carries the producer-incarnation identity token, not an
        // ordinal. The catalog subscriber only surfaces operations of the latched incarnation,
        // so an applied report must match that token exactly; the Runtime-local producer_epoch
        // below stays a small local ordinal advanced by reset/rebind, never a wire value.
        auto latched = subscriber.latched_catalog_producer_generation();
        if (!latched) {
          return make_unexpected(std::move(latched).error());
        }
        if (*latched == 0U || health.producer_epoch != *latched) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        // Keep report enqueue and dispatch in one coordinator transaction. Expiry and reset use
        // the same cold-bound mutex, so neither can interleave between report validation and the
        // state transition that the following data operation observes. The transport/cache
        // locks are always acquired before this innermost lock; no clock-health path acquires
        // them in the reverse order.
        const std::lock_guard clock_health_lock{*clock_health_serialization_mutex_};
        auto submitted = subscriber.clock_health_coordinator->submit_report(
            subscriber.clock_health_endpoint,
            ClockHealthReport{.assessment = health.assessment, .reason = health.reason},
            subscriber.producer_epoch,
            health.publisher_operation_sequence,
            health.report_sequence);
        if (!submitted) {
          return make_unexpected(
              Error{submitted.error().code, std::string{submitted.error().token}});
        }
        auto applied =
            subscriber.clock_health_coordinator->dispatch_pending(subscriber.clock_health_endpoint);
        if (!applied || *applied != 1U) {
          return make_unexpected(
              applied ? Error{ErrorCode::kProtocolError}
                      : Error{applied.error().code, std::string{applied.error().token}});
        }
        subscriber.input->readiness_revision.fetch_add(1U, std::memory_order_release);
        // The baseline scalar plan admits one report per Dispatcher pass. Stop after applying it so
        // report bursts cannot starve data, expiry, lifecycle, or stop work; the next lane poll
        // resumes from the catalog subscriber's two retained service heads.
        break;
      }

      if (operation->kind == channel_internal::CatalogReceivedOperationKind::kEndOfStream) {
        const std::scoped_lock cache_lock{subscriber.mutex};
        rearm = false;
        auto stored_end_of_stream = store_end_of_stream(subscriber, operation->metadata.sequence);
        if (!stored_end_of_stream) {
          return make_unexpected(std::move(stored_end_of_stream).error());
        }
        if (subscriber.endpoint != nullptr && subscriber.input->side_only) {
          // Scalar catalog EOS is decoded from an attributed payload. Preserve its terminal
          // wake even when no dedicated terminal-handle announcement reached this owner.
          announce_catalog_activity(subscriber, true);
        }
        break;
      }

      EndpointClockHealthDisposition health_disposition =
          EndpointClockHealthDisposition::kNotApplicable;
      std::uint64_t health_generation = 0U;
      if (monitored) {
        if (clock_health_serialization_mutex_ == nullptr) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        // Freeze the disposition and generation as one health snapshot. A concurrent expiry or
        // reset may proceed only after this sample has retained the complete prior snapshot.
        const std::lock_guard clock_health_lock{*clock_health_serialization_mutex_};
        EndpointClockHealthReceiver* const receiver =
            subscriber.clock_health_coordinator->receiver(subscriber.clock_health_endpoint);
        if (receiver == nullptr) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        health_disposition = receiver->current_disposition();
        health_generation = receiver->state().health_generation;
      }
      std::optional<StructuralDiagnosticId> terminal_diagnostic;
      if (!reservation) {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
      expected<void, Error> stored;
      if (subscriber.tensor_schema_endpoint != nullptr) {
        stored = store_received_tensor_schema_payload(subscriber,
                                                      operation->schema_payload,
                                                      operation->metadata,
                                                      reservation.value(),
                                                      receive_device,
                                                      health_disposition,
                                                      health_generation,
                                                      &terminal_diagnostic);
      } else {
        observe_typed_ingress_for_test(subscriber);
        DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
        const std::scoped_lock cache_lock{subscriber.mutex};
        const bool destination_staged = reservation->staged();
        SampleSlot* const destination = reservation->destination_locked();
        if (subscriber.tensor_endpoint.has_value()) {
          auto& tensor_sample = operation->tensor_sample;
          if (!tensor_sample) {
            return make_unexpected(Error{ErrorCode::kProtocolError});
          }
          stored = store_received_tensor(subscriber,
                                         releases,
                                         std::move(tensor_sample.value()),
                                         &terminal_diagnostic,
                                         destination,
                                         destination_staged,
                                         health_disposition,
                                         health_generation);
        } else {
          stored = store_received(subscriber,
                                  releases,
                                  operation->metadata,
                                  health_disposition,
                                  health_generation,
                                  operation->schema_payload,
                                  &terminal_diagnostic,
                                  destination,
                                  destination_staged);
        }
        if (stored) {
          stored = commit_typed_ingress_reservation(subscriber, reservation.value(), releases);
        }
      }
      if (!stored) {
        // Every terminal transport/storage rejection closes the session. The optional
        // structural identity enriches attribution; it must not determine lifecycle state.
        fail(stored.error(), subscriber.owner, terminal_diagnostic);
        return make_unexpected(std::move(stored).error());
      }
      ++data_count;
      // A later head may be reserved while the pass has released its mask for a final receive,
      // so it needs its own recheck.
      capacity_rechecked = false;
    }
    if (data_count == subscriber.drain_capacity) {
      // The endpoint can already own a staged next head. Keep a controller pass pending
      // even if all underlying transport queues are now empty.
      announce_catalog_activity(subscriber);
      rearm = false;
    }
    if (rearm) {
      rearm_catalog_activity(subscriber);
    }
  }
  return {};
}

// Preserve fair subscriber scanning, blocked-head retry, and terminal ordering in one pass.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<bool, Error> RuntimeChannelSession::Impl::drain_unmonitored_inputs(
    PortId& failed_port, VertexId& failed_owner,
    std::optional<StructuralDiagnosticId>& terminal_diagnostic, const DrainScope scope,
    CudaDeviceCursor* scan_device, const bool activation_cut,
    const std::span<SubscriberState* const> recipients, const bool skip_known_blocked) noexcept {
  failed_port = {};
  failed_owner = {};
  terminal_diagnostic.reset();
  // Only the serialized controller activation cut consumes the prior retry request. Pump scans
  // preserve it so coincident inbound and outbound progress cannot hide a blocked transport head
  // before the controller establishes the cut. A still-blocked head relatches it below.
  if (activation_cut && scope == DrainScope::kInventory && !concurrent_admission_) {
    blocked_transport_retry_required_.store(false, std::memory_order_release);
  }
  bool readiness_published = false;
  if (activation_cut && scope == DrainScope::kInventory) {
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutInventoryScans);
  }
  const auto inventory =
      scope == DrainScope::kInventory  ? std::span<SubscriberState* const>{pump_subscribers_}
      : scope == DrainScope::kPumpScan ? std::span<SubscriberState* const>{pump_scan_subscribers_}
                                       : recipients;
  for (SubscriberState* const subscriber_pointer : inventory) {
    if (activation_cut) {
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutSubscriberProbes);
    }
    SubscriberState& subscriber = *subscriber_pointer;
    for (std::uint32_t count = 0U; count < subscriber.drain_capacity; ++count) {
      if (activation_cut) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutTransportProbes);
      }
      // Readiness is advisory—the endpoint transaction below remains authoritative—but probing
      // it first avoids capacity scans, locks, and false backpressure while transport is empty.
      // Endpoint staging preserves a concurrently observed data head or terminal record. The probe
      // reads that staging, which an owner's freshness trade can receive into outside the scan
      // lock, so it takes the subscriber's transport mutex like every receive. Concurrent admission
      // drains one subscriber from several lanes without the scan lock, and the backend port and
      // its staging are not thread-safe, so it keeps that mutex across the receive: a head another
      // lane consumes in between, typically EOS, would otherwise be received again, and a closed
      // stream would re-report its accepted EOS as a new delivery.
      std::unique_lock<CountedMutex> transport_lock{subscriber.transport_mutex};
      auto pending = subscriber.has_pending_transport();
      if (!concurrent_admission_) {
        transport_lock.unlock();
      }
      if (!pending) {
        return make_unexpected(pending.error());
      }
      if (!*pending) {
        break;
      }
      // This head stays blocked until its own subscriber releases typed capacity, and that release
      // retries it. Everything pending here is ordered behind it. Inputs that can replace a
      // retained sample instead progress on a later attempt, so they are never skipped. Only
      // concurrent admission skips, and it reads the flag under the transport mutex that wrote it.
      if (count == 0U && skip_known_blocked && transport_lock.owns_lock() &&
          subscriber.transport_head_blocked.load(std::memory_order_relaxed) &&
          !subscriber.supports_cold_sample_replacement()) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelKnownBlockedSkips);
        break;
      }
      ReceiveReceipt receipt;
      ReceiveReceipt* const observed = fanout_observation_enabled() ? &receipt : nullptr;
      // Emit-time admission hints the owner only when the input's readiness changes, as direct
      // delivery does: a staged drop-oldest arrival publishes no revision and needs no scan. A
      // newly received terminal record always hints. Both reads sit inside the receive's own
      // serialization (the transport mutex, or the scan lock).
      const bool gate_hint = scope == DrainScope::kRecipients;
      const std::uint64_t prior_revision =
          gate_hint ? subscriber.input->readiness_revision.load(std::memory_order_acquire) : 0U;
      const bool prior_end_of_stream = gate_hint && subscriber.end_of_stream_received;
      auto received =
          transport_lock.owns_lock()
              ? receive_one_with_transport_held(
                    subscriber, &terminal_diagnostic, scan_device, std::nullopt, nullptr, observed)
              : receive_one(
                    subscriber, &terminal_diagnostic, scan_device, std::nullopt, nullptr, observed);
      const bool terminal_received =
          gate_hint && received && !prior_end_of_stream && subscriber.end_of_stream_received;
      if (transport_lock.owns_lock()) {
        transport_lock.unlock();
      }
      if (!received) {
        if (received.error().code == ErrorCode::kStaleEndpoint &&
            subscriber.catalog_tensor_import) {
          // A replacement producer is fenced without consuming its head. Preserve the accepted
          // incarnation until an explicit generation-fenced rebind cuts over to the new one.
          break;
        }
        if (received.error().code == ErrorCode::kNotReady) {
          // The endpoint arbiter owns the authoritative data/terminal transaction. A wait-set,
          // sibling-lane wake, or the device-affine readiness hint above can still precede a
          // commit-ready operation, so an empty staged receive is the bounded loop terminator
          // rather than a session failure.
          break;
        }
        if (received.error().code == ErrorCode::kBackpressured) {
          // Typed retention is full, but receive_one() has retained the transport head either in
          // the backend queue or in the raw-Tensor endpoint's one-record staging claim. Retry
          // after activation retirement frees a slot, while giving other process-local
          // subscribers their bounded opportunity now. Concurrent admission already counted this
          // block in receive_one(), and that count is their only retry signal.
          if (!concurrent_admission_) {
            blocked_transport_retry_required_.store(true, std::memory_order_release);
          }
          count_phase(phase_counters_, RuntimePhaseCounter::kChannelReceiveBackpressured);
          break;
        }
        failed_port = subscriber.target;
        failed_owner = subscriber.owner;
        return make_unexpected(std::move(received).error());
      }
      if (subscriber.process_local_transport) {
        record_process_local_receive();
      }
      if (activation_cut) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutMaterializations);
      }
      readiness_published = true;
      if (gate_hint && !terminal_received &&
          subscriber.input->readiness_revision.load(std::memory_order_acquire) == prior_revision) {
        count_phase(phase_counters_, RuntimePhaseCounter::kChannelEmitStagedHintsElided);
        continue;
      }
      signal_received_progress(subscriber, receipt, *received);
    }
  }
  return readiness_published;
}

void RuntimeChannelSession::Impl::signal_received_progress(
    SubscriberState& subscriber, const ReceiveReceipt& receipt,
    const ChannelReceiveKind received) noexcept {
  // Attribute only data this receive admitted; terminal/control records carry no receipt.
  const auto observe = [&](const RuntimeFanoutObservationPoint point) noexcept {
    if (receipt.data_sequence != 0U && fanout_observation_enabled()) {
      fanout_test_control_->observe(
          fanout_test_control_->context, subscriber.target, receipt.data_sequence, point);
    }
  };
  observe(RuntimeFanoutObservationPoint::kAdmissionCompleted);
  observe(RuntimeFanoutObservationPoint::kReadyHintStarted);
  signal_owner_receive_progress(subscriber, received);
  observe(RuntimeFanoutObservationPoint::kReadyHintReturned);
}

[[nodiscard]] bool RuntimeChannelSession::Impl::prepare_lane_descriptor_import(
    const std::span<SubscriberState* const> subscribers,
    std::optional<CudaDeviceCursor>& import_device) noexcept {
  if (!descriptor_import_present_) {
    return true;
  }
  if (!initialize_controller_descriptor_import()) {
    return false;
  }
  if (std::ranges::any_of(subscribers, [](const SubscriberState* subscriber) {
        return subscriber->uses_device_affine_descriptor_import();
      })) {
    import_device.emplace();
  }
  return true;
}

void RuntimeChannelSession::Impl::admit_emit_recipients(
    const DrainScope scope, const std::span<SubscriberState* const> recipients) noexcept {
  if (!emit_admission_) {
    return;
  }
  if (scope == DrainScope::kRecipients && recipients.empty()) {
    fail(ErrorCode::kProtocolError);
    return;
  }
  // The backend submission and publication accounting have already finished. Admission runs
  // without the channel scan lock: retirement on a consumer lane may need it to release transport
  // pressure. Each recipient's probe and receive serialize on that subscriber's transport mutex;
  // the retry latch, delivery accounting, and wake publication are atomic.
  std::optional<CudaDeviceCursor> import_device;
  if (!prepare_lane_descriptor_import(scope == DrainScope::kInventory
                                          ? std::span<SubscriberState* const>{pump_subscribers_}
                                          : recipients,
                                      import_device)) {
    return;
  }
  PortId failed_port;
  VertexId failed_owner;
  std::optional<StructuralDiagnosticId> diagnostic;
  auto drained =
      drain_unmonitored_inputs(failed_port,
                               failed_owner,
                               diagnostic,
                               scope,
                               import_device ? &*import_device : nullptr,
                               true,
                               recipients,
                               concurrent_admission_ && scope == DrainScope::kRecipients);
  if (!drained) {
    // Accepted publication authority cannot become a retryable emit error. Contain admission
    // failure in session status, just as an independently running pump does after an emit.
    fail(drained.error(), failed_owner, diagnostic);
  }
}

[[nodiscard]] bool RuntimeChannelSession::Impl::activation_cut_index_ready() const noexcept {
  if (!activation_cut_index_enabled_ || !activation_cut_index_current_ ||
      activation_cut_pending_subscribers_.empty() || blocked_transport_retry_pending() ||
      !process_local_progress_tracking_valid_.load(std::memory_order_acquire)) {
    return false;
  }
  const std::uint64_t published =
      process_local_published_deliveries_.load(std::memory_order_acquire);
  const std::uint64_t settled = settled_process_local_deliveries();
  return published > settled && published - settled == activation_cut_pending_subscribers_.size();
}

[[nodiscard]] expected<bool, Error> RuntimeChannelSession::Impl::drain_indexed_activation_cut(
    PortId& failed_port, VertexId& failed_owner,
    std::optional<StructuralDiagnosticId>& terminal_diagnostic) noexcept {
  for (SubscriberState* const subscriber : activation_cut_pending_subscribers_) {
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutSubscriberProbes);
    ReceiveReceipt receipt;
    auto received = receive_one(*subscriber,
                                &terminal_diagnostic,
                                nullptr,
                                std::nullopt,
                                nullptr,
                                fanout_observation_enabled() ? &receipt : nullptr);
    if (!received) {
      if (received.error().code == ErrorCode::kBackpressured ||
          received.error().code == ErrorCode::kNotReady) {
        activation_cut_pending_subscribers_.clear();
        activation_cut_index_current_ = false;
        if (received.error().code == ErrorCode::kBackpressured) {
          if (!concurrent_admission_) {
            blocked_transport_retry_required_.store(true, std::memory_order_release);
          }
          count_phase(phase_counters_, RuntimePhaseCounter::kChannelReceiveBackpressured);
        }
        return false;
      }
      failed_port = subscriber->target;
      failed_owner = subscriber->owner;
      return make_unexpected(std::move(received).error());
    }
    record_process_local_receive();
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutMaterializations);
    signal_received_progress(*subscriber, receipt, *received);
  }
  activation_cut_pending_subscribers_.clear();
  return true;
}

void RuntimeChannelSession::Impl::rearm_activation_cut_index_if_drained() noexcept {
  if (!activation_cut_index_enabled_ || blocked_transport_retry_pending() ||
      !process_local_progress_tracking_valid_.load(std::memory_order_acquire)) {
    return;
  }
  const std::uint64_t published =
      process_local_published_deliveries_.load(std::memory_order_acquire);
  if (settled_process_local_deliveries() == published) {
    activation_cut_pending_subscribers_.clear();
    activation_cut_index_current_ = true;
  }
}

// Keep complete-cut fallback and bounded subscriber retries together so a racing blocked head
// cannot be skipped after retirement, regardless of the scratch-list locking path.
[[nodiscard]] expected<void, Error>
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
RuntimeChannelSession::Impl::retry_blocked_process_local_transport(
    const std::span<SubscriberState* const> released, const bool unknown_release) noexcept {
  // A running pump owns retries of the heads it scans: after its bounded wait, or at once when
  // this release wakes it for a head it hides. Only the emit-admitted subscribers it never scans,
  // and the pump-free eventless path, need retirement to establish the follow-up cut synchronously.
  const bool pump_serves_others = process_local_pump_required();
  wake_pump_for_blocked_heads(released, unknown_release);
  if (pump_serves_others && !emit_admission_) {
    return {};
  }
  const bool latched = blocked_transport_retry_pending();
  if (released.empty()) {
    // An owner without inputs releases no typed capacity and keeps the latched complete cut. A
    // release on unknown subscribers under concurrent admission always takes that complete,
    // non-skipping cut: a racing block may not be counted yet, but its undelivered head forces
    // the drain.
    if (!latched && !(concurrent_admission_ && unknown_release)) {
      return {};
    }
    return ensure_process_local_activation_cut(RuntimeChannelActivationCutOrigin::kRetirementRetry);
  }
  if (!concurrent_admission_) {
    if (!latched) {
      return {};
    }
    return ensure_process_local_activation_cut(RuntimeChannelActivationCutOrigin::kRetirementRetry);
  }
  // Concurrent admission skips known-blocked heads everywhere else, so this retry of the
  // subscribers whose capacity it released is their only path forward. A block racing this
  // release may not be counted yet, so each released flag is read under the transport mutex that
  // wrote it: either that receive attempt followed this release and saw the freed capacity, or the
  // locked read sees its flag.
  auto current = status();
  if (!current) {
    return make_unexpected(std::move(current).error());
  }
  // The retry runs without the scan lock, as admission does: each receive serializes on its
  // subscriber's transport mutex, and the flags and count are atomic. The scratch list is then
  // private to this call. Released lists are one owner's or one input's subscribers; a larger
  // list keeps the locked scratch list.
  constexpr std::size_t kLocalRetryCapacity = 16U;
  const bool unlocked = released.size() <= kLocalRetryCapacity;
  std::array<SubscriberState*, kLocalRetryCapacity> local_retry{};
  std::size_t local_count = 0U;
  std::unique_lock<std::timed_mutex> lock;
  if (!unlocked) {
    lock = acquire_pump_scan_lock(PumpScanLockSite::kCut);
    scoped_retry_subscribers_.clear();
  }
  for (SubscriberState* const subscriber : released) {
    // Only a transport receive can block a head, so a subscriber outside the transport inventory
    // (direct-retained delivery) needs no locked read.
    if (!subscriber->transport_inventory || (pump_serves_others && !subscriber->emit_admitted) ||
        !transport_head_known_blocked(*subscriber)) {
      continue;
    }
    if (unlocked) {
      local_retry[local_count++] = subscriber;
    } else {
      scoped_retry_subscribers_.push_back(subscriber);
    }
  }
  const std::span<SubscriberState* const> retry =
      unlocked ? std::span<SubscriberState* const>{local_retry.data(), local_count}
               : std::span<SubscriberState* const>{scoped_retry_subscribers_};
  if (retry.empty()) {
    // Account only retirements that an outstanding blocked head sent here.
    if (latched) {
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCuts);
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutsRetirementRetry);
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutSkips);
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutScopedSkips);
    }
    return {};
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCuts);
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutsRetirementRetry);
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelActivationCutScopedRetries);
  std::optional<CudaDeviceCursor> import_device;
  if (!prepare_lane_descriptor_import(retry, import_device)) {
    return status();
  }
  PortId failed_port;
  VertexId failed_owner;
  std::optional<StructuralDiagnosticId> terminal_diagnostic;
  auto drained = drain_unmonitored_inputs(failed_port,
                                          failed_owner,
                                          terminal_diagnostic,
                                          DrainScope::kRecipients,
                                          import_device ? &*import_device : nullptr,
                                          true,
                                          retry);
  if (!drained) {
    fail(drained.error(), failed_owner, terminal_diagnostic);
    return make_unexpected(std::move(drained).error());
  }
  return status();
}

void RuntimeChannelSession::Impl::record_process_local_publication(
    const std::uint32_t deliveries,
    const std::span<SubscriberState* const> activation_cut_subscribers) noexcept {
  record_process_local_progress(process_local_published_deliveries_, deliveries);
  if (!activation_cut_index_enabled_) {
    return;
  }
  if (!activation_cut_index_current_ || activation_cut_subscribers.size() != deliveries ||
      activation_cut_pending_subscribers_.capacity() - activation_cut_pending_subscribers_.size() <
          activation_cut_subscribers.size()) {
    activation_cut_pending_subscribers_.clear();
    activation_cut_index_current_ = false;
    return;
  }
  activation_cut_pending_subscribers_.insert(activation_cut_pending_subscribers_.end(),
                                             activation_cut_subscribers.begin(),
                                             activation_cut_subscribers.end());
}

void RuntimeChannelSession::Impl::record_process_local_receive() noexcept {
  record_process_local_progress(process_local_received_deliveries_, 1U);
}

void RuntimeChannelSession::Impl::record_process_local_replacement() noexcept {
  record_process_local_progress(process_local_replaced_deliveries_, 1U);
}

void RuntimeChannelSession::Impl::record_process_local_discards(
    const std::uint32_t deliveries) noexcept {
  record_process_local_progress(process_local_discarded_deliveries_, deliveries);
}

void RuntimeChannelSession::Impl::invalidate_process_local_progress() noexcept {
  process_local_progress_tracking_valid_.store(false, std::memory_order_release);
  if (activation_cut_index_enabled_) {
    activation_cut_pending_subscribers_.clear();
    activation_cut_index_current_ = false;
  }
}

void RuntimeChannelSession::Impl::record_process_local_progress(
    std::atomic<std::uint64_t>& counter, const std::uint32_t delta) noexcept {
  std::uint64_t current = counter.load(std::memory_order_relaxed);
  while (current <= std::numeric_limits<std::uint64_t>::max() - delta) {
    if (counter.compare_exchange_weak(
            current, current + delta, std::memory_order_release, std::memory_order_relaxed)) {
      return;
    }
  }
  process_local_progress_tracking_valid_.store(false, std::memory_order_release);
}

[[nodiscard]] expected<void, Error>
RuntimeChannelSession::Impl::wait_for_transport_activity() noexcept {
  if (wait_attachment_count_ == 0U) {
    std::this_thread::sleep_for(kPumpWait);
    return {};
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelPumpWaits);
  auto waited = wait_set_->wait_for(kPumpWait);
  if (!waited) {
    HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel pump WaitSet wait failed with {}",
                                 error_code_name(waited.error().code));
    return make_unexpected(std::move(waited).error());
  }
  if (!*waited) {
    mark_pump_reported_ready({});
    count_phase(phase_counters_, RuntimePhaseCounter::kChannelPumpWaitTimeouts);
    if (blocked_transport_retry_pending()) {
      count_phase(phase_counters_, RuntimePhaseCounter::kChannelPumpWaitTimeoutsWithBlockedHead);
    }
    return {};
  }
  count_phase(phase_counters_, RuntimePhaseCounter::kChannelPumpWaitsReady);
  auto ready = wait_set_->ready_handles(ready_handles_);
  if (!ready) {
    HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel pump WaitSet ready-handle collection failed with {}",
                                 error_code_name(ready.error().code));
    return make_unexpected(std::move(ready).error());
  }
  for (std::size_t index = 0U; index < *ready; ++index) {
    if (!wait_subscriber_by_handle_.contains(ready_handles_[index])) {
      HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel WaitSet returned unknown readiness handle {}",
                                   ready_handles_[index]);
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
  }
  mark_pump_reported_ready(std::span<const std::uint64_t>{ready_handles_.data(), *ready});
  for (std::size_t index = 0U; index < *ready; ++index) {
    SubscriberState& subscriber = *wait_subscriber_by_handle_.at(ready_handles_[index]);
    if (subscriber.catalog_activity_mask &&
        !subscriber.catalog_activity_mask->exchange(true, std::memory_order_seq_cst)) {
      // A co-ready terminal must still wake a side-only owner, regardless of handle order.
      const bool terminal_activity =
          subscriber.input->side_only &&
          std::find(ready_handles_.begin(),
                    ready_handles_.begin() + *ready,
                    subscriber.terminal_wait_handle) != ready_handles_.begin() + *ready;
      announce_catalog_activity(subscriber, terminal_activity);
    }
  }
  trace_phase(phase_counters_, RuntimePhaseTracePoint::kChannelTransportWaitReturned);
  return {};
}

[[nodiscard]] bool RuntimeChannelSession::Impl::enter_channel_support_thread(
    const bool publisher_maintenance) noexcept {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    auto placement = apply_support_thread_affinity(
        support_thread_affinities_,
        SupportThreadRole::kChannelPump,
        &support_thread_placement_failure_,
        nullptr,
        publisher_maintenance && unbound_maintenance_affinity_ ? &*unbound_maintenance_affinity_
                                                               : nullptr);
    if (!placement) {
      HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel support thread placement failed with {}: {}",
                                   error_code_name(placement.error().code),
                                   placement.error().message);
      fail(placement.error(), {}, StructuralDiagnosticId::kRuntimeStartupFailed);
      return false;
    }
    if (support_thread_control_ == nullptr) {
      return true;
    }
    auto entered = publisher_maintenance
                       ? support_thread_control_->enter_publisher_maintenance()
                       : support_thread_control_->enter(SupportThreadRole::kChannelPump);
    if (!entered) {
      HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel support thread setup failed with {}: {}",
                                   error_code_name(entered.error().code),
                                   entered.error().message);
      fail(entered.error(), {}, StructuralDiagnosticId::kRuntimeStartupFailed);
      return false;
    }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    fail(Error{ErrorCode::kResourceExhausted}, {}, StructuralDiagnosticId::kRuntimeStartupFailed);
    return false;
  } catch (...) {
    HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel support thread setup raised an exception");
    fail(Error{ErrorCode::kFailure}, {}, StructuralDiagnosticId::kRuntimeStartupFailed);
    return false;
  }
#endif
  return true;
}

namespace {

// Process-unique descriptor-import inventory tokens; zero means none has been frozen.
[[nodiscard]] std::uint64_t allocate_descriptor_import_token() noexcept {
  static std::atomic<std::uint64_t> next_token{1U};
  return next_token.fetch_add(1U, std::memory_order_relaxed);
}

// CUDA binds its current context per thread. Owner polls and activation cuts on different lanes
// may import at the same time, so each thread records the inventories it has initialized instead of
// sharing one session field. An evicted token only repeats the idempotent initialization.
struct DescriptorImportThreadRecord {
  std::array<std::uint64_t, 8U> tokens{};
  std::size_t next{};
};

[[nodiscard]] DescriptorImportThreadRecord& descriptor_import_record_on_this_thread() noexcept {
  static thread_local DescriptorImportThreadRecord record;
  return record;
}

[[nodiscard]] bool descriptor_import_initialized_on_this_thread(
    const std::uint64_t token) noexcept {
  const auto& tokens = descriptor_import_record_on_this_thread().tokens;
  return std::ranges::find(tokens, token) != tokens.end();
}

void remember_descriptor_import_on_this_thread(const std::uint64_t token) noexcept {
  auto& record = descriptor_import_record_on_this_thread();
  record.tokens[record.next] = token;
  record.next = (record.next + 1U) % record.tokens.size();
}

}  // namespace

void RuntimeChannelSession::Impl::freeze_descriptor_import_inventory() {
  const bool previous_present = descriptor_import_present_;
  const std::vector<DeviceId> previous_devices = descriptor_import_devices_;
  descriptor_import_present_ = false;
  descriptor_import_devices_.clear();
  descriptor_import_devices_.reserve(subscribers_.size());
  for (const auto& subscriber : subscribers_) {
    if (!subscriber->requires_pump_vmm_import_context()) {
      continue;
    }
    descriptor_import_present_ = true;
    if (subscriber->uses_device_affine_descriptor_import()) {
      descriptor_import_devices_.push_back(subscriber->tensor_device);
    }
  }
  std::ranges::sort(descriptor_import_devices_, {}, &DeviceId::value);
  const auto unique = std::ranges::unique(descriptor_import_devices_);
  descriptor_import_devices_.erase(unique.begin(), unique.end());
  if (descriptor_import_token_ == 0U || descriptor_import_present_ != previous_present ||
      descriptor_import_devices_ != previous_devices) {
    descriptor_import_token_ = allocate_descriptor_import_token();
  }
}

[[nodiscard]] bool RuntimeChannelSession::Impl::initialize_descriptor_import(
    CudaDeviceCursor& device) noexcept {
  bool initialized = device.active();
  for (const DeviceId import_device : descriptor_import_devices_) {
    if (!initialized) {
      break;
    }
    initialized = device.initialize(import_device);
  }
  if (initialized) {
    initialized = descriptor_import_devices_.empty()
                      ? device.initialize()
                      : device.select(descriptor_import_devices_.front());
  }
  return initialized;
}

[[nodiscard]] bool RuntimeChannelSession::Impl::initialize_pump_descriptor_import(
    std::optional<CudaDeviceCursor>& pump_device) noexcept {
  if (!descriptor_import_present_) {
    return true;
  }

  pump_device.emplace();
  const bool initialized = initialize_descriptor_import(*pump_device);
  if (!initialized) {
    HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel pump could not initialize CUDA VMM descriptor import");
    fail(ErrorCode::kNotSupported);
    return false;
  }
  return true;
}

[[nodiscard]] bool RuntimeChannelSession::Impl::initialize_controller_descriptor_import() noexcept {
  if (!descriptor_import_present_) {
    return true;
  }
  if (descriptor_import_initialized_on_this_thread(descriptor_import_token_)) {
    return true;
  }

  // CUDA context state is thread-local. Activation cuts and owner polls may import on threads
  // other than the pump, so initialize every compiler-frozen raw-Tensor device once per thread
  // and frozen inventory before any descriptor import can occur.
  CudaDeviceCursor controller_device;
  if (!initialize_descriptor_import(controller_device) || !controller_device.restore()) {
    HOLOSCAN_LOG_AUTOMATIC_ERROR(
        "Channel controller could not initialize CUDA VMM descriptor import");
    fail(ErrorCode::kNotSupported);
    return false;
  }
  remember_descriptor_import_on_this_thread(descriptor_import_token_);
  controller_descriptor_import_initialization_count_.fetch_add(1U, std::memory_order_relaxed);
  return true;
}

void RuntimeChannelSession::Impl::pump() noexcept {
  if (!enter_channel_support_thread(false)) {
    pump_startup_.release();
    return;
  }
  // HoloMQ descriptor import uses CUDA VMM even for pageable-host payload storage. CUDA Runtime
  // context state is thread-local, so cold startup attaches the pump to every compiler-frozen
  // raw-Tensor device and leaves the first one selected. Runtime owns that planned/current-device
  // selection; each HoloMQ handle carries the exporter's ordinal so the import layer can verify
  // the physical allocation location. The scan cursor changes devices only at an actual
  // plan-ordered transition and restores the thread's ambient device once.
  std::optional<CudaDeviceCursor> pump_device;
  if (!initialize_pump_descriptor_import(pump_device)) {
    pump_startup_.release();
    return;
  }
  // arm() owns the cold startup barrier. Release it only after support-thread control and every
  // frozen raw-Tensor import device are initialized so an unavailable device cannot race the
  // first activation.
  pump_startup_.release();
  while (!cancel_requested_.load(std::memory_order_acquire)) {
    auto waited = wait_for_transport_activity();
    if (!waited) {
      fail(waited.error().code);
      return;
    }
    if (!process_local_pump_required()) {
      continue;  // catalog-only bridges leave eventless local delivery on the owner
    }
    bool readiness_published = false;
    {
      // Scan every finite process-local endpoint after each bounded wait, including a timeout.
      // The cut mutex makes the whole scan indivisible with respect to the serial controller's
      // post-compute flush, so the controller never freezes a prefix produced by one activation.
      const auto cut_lock = acquire_pump_scan_lock(PumpScanLockSite::kPump);
      PortId failed_port;
      VertexId failed_owner;
      std::optional<StructuralDiagnosticId> terminal_diagnostic;
      auto drained = drain_unmonitored_inputs(failed_port,
                                              failed_owner,
                                              terminal_diagnostic,
                                              DrainScope::kPumpScan,
                                              pump_device.has_value() ? &*pump_device : nullptr);
      if (!drained) {
        HOLOSCAN_LOG_AUTOMATIC_ERROR("Channel subscriber drain failed with {} on port {}",
                                     runtime_error_message(drained.error()),
                                     failed_port.value());
        fail(drained.error(), failed_owner, terminal_diagnostic);
        return;
      }
      readiness_published = *drained;
    }
    // Coalesce every typed sample retained by this finite scan into one durable controller hint.
    // Exact readiness cardinality remains owned by the revision-gated input binding.
    if (readiness_published && !owner_progress_wake_enabled() &&
        readiness_wake_.signal != nullptr) {
      trace_phase(phase_counters_, RuntimePhaseTracePoint::kChannelReadinessWakeSignaled);
      readiness_wake_.signal(readiness_wake_.state);
    }
  }
}

void RuntimeChannelSession::Impl::pump_with_thread_usage() noexcept {
  const RuntimeThreadUsageScope thread_usage{phase_counters_, RuntimeThreadUsageRole::kChannelPump};
  pump();
}

expected<void, Error> RuntimeChannelSession::refresh_connections() noexcept {
  if (!impl_) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  for (const auto& output : impl_->outputs_) {
    auto refreshed = output->refresh_connections();
    if (!refreshed) {
      return make_unexpected(std::move(refreshed).error());
    }
  }
  return {};
}

expected<void, Error> RuntimeChannelSession::arm() noexcept {
  if (!impl_) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  auto current = impl_->status();
  if (!current) {
    return make_unexpected(std::move(current).error());
  }
  if (impl_->armed_.exchange(true, std::memory_order_acq_rel) || impl_->support_thread_joinable()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  impl_->update_process_local_pump_mode();
  impl_->cancel_requested_.store(false, std::memory_order_release);
  impl_->closed_.store(false, std::memory_order_release);
  impl_->terminal_owner_.store(0U, std::memory_order_relaxed);
  impl_->terminal_diagnostic_.store(0U, std::memory_order_relaxed);
  impl_->terminal_error_.store(ErrorCode::kSuccess, std::memory_order_release);
  impl_->terminal_failure_claimed_.store(false, std::memory_order_release);
  // Ingress and publisher maintenance have independent worker predicates. Direct-retained
  // inputs need no transport drain. Event-capable imports use the pump as a wake bridge,
  // and an all-eventless local inventory is drained by the successful-compute cut.
  impl_->concurrent_admission_ = false;
  // Delivery inside emit() admits on producer lanes without the scan lock whenever any service is
  // emit-admitted, whether or not a pump serves the others.
  if (impl_->emit_admission_) {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      impl_->scoped_retry_subscribers_.reserve(impl_->pump_subscribers_.size());
      impl_->concurrent_admission_ = true;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (const std::bad_alloc&) {
      impl_->armed_.store(false, std::memory_order_release);
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
#endif
  }
  auto maintenance = impl_->arm_publisher_maintenance();
  if (!maintenance) {
    impl_->armed_.store(false, std::memory_order_release);
    return maintenance;
  }
  impl_->activation_cut_index_enabled_ = false;
  if (!impl_->process_local_pump_required()) {
    impl_->activation_cut_pending_subscribers_.clear();
    // Keep the mutable exact-cut scratch on the single serialized owner. Multi-partition
    // sessions retain the thread-safe complete-inventory scan; owner-progress routing is
    // orthogonal and may also be installed for serialized eventless sessions.
    impl_->activation_cut_index_enabled_ = impl_->activation_cut_index_available_ &&
                                           !impl_->track_concurrent_process_local_publications_;
    impl_->activation_cut_index_current_ = true;
    // The former background pump initialized every descriptor-import context before releasing its
    // startup barrier. Preserve that fail-fast behavior on the controller thread before any
    // eventless source callback can publish a descriptor for the synchronous cut.
    if (!impl_->initialize_controller_descriptor_import()) {
      impl_->quiesce_publisher_maintenance();
      impl_->armed_.store(false, std::memory_order_release);
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
  }
  if (!impl_->background_pump_required()) {
    return {};
  }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    // Keep ordinary sessions on the original entry point. Thread-usage accounting is selected
    // once during cold startup and adds no scope or sampling work to the uninstrumented loop.
    if (impl_->phase_counters_ != nullptr) {
      impl_->pump_thread_ = std::thread{[impl = impl_.get()] { impl->pump_with_thread_usage(); }};
    } else {
      impl_->pump_thread_ = std::thread{[impl = impl_.get()] { impl->pump(); }};
    }
    impl_->pump_startup_.acquire();
    auto started = impl_->status();
    if (!started) {
      impl_->pump_thread_.join();
      impl_->quiesce_publisher_maintenance();
      impl_->armed_.store(false, std::memory_order_release);
      return make_unexpected(std::move(started).error());
    }
    return started;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (...) {
    impl_->quiesce_publisher_maintenance();
    impl_->armed_.store(false, std::memory_order_release);
    impl_->closed_.store(true, std::memory_order_release);
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#endif
}

expected<void, Error> RuntimeChannelSession::flush_process_local_activation_cut(
    const RuntimeChannelActivationCutOrigin origin) noexcept {
  if (!impl_) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  return impl_->ensure_process_local_activation_cut(origin);
}

void RuntimeChannelSession::defer_activation_cut(const VertexId producer) noexcept {
  if (impl_) {
    impl_->defer_activation_cut(producer);
  }
}

expected<void, Error> RuntimeChannelSession::flush_process_local_activation_cut(
    const VertexId producer) noexcept {
  if (!impl_ || !producer) {
    return make_unexpected(Error{impl_ ? ErrorCode::kInvalidArgument : ErrorCode::kClosed});
  }
  return impl_->ensure_process_local_activation_cut(RuntimeChannelActivationCutOrigin::kPostCompute,
                                                    producer);
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::retain_direct_inline_payload(
    SubscriberState& subscriber, std::span<const std::byte> payload,
    SampleMetadata metadata) noexcept {
  const bool generated_schema =
      subscriber.input->type_ops->codec_family == RuntimePayloadCodecFamily::kGeneratedSchema;
  const bool payload_size_valid = generated_schema ? payload.size() >= kSchemaEnvelopeHeaderSize &&
                                                         payload.size() <= subscriber.scratch_size
                                                   : payload.size() == subscriber.scratch_size;
  if (!subscriber.direct_process_local || subscriber.endpoint != nullptr ||
      subscriber.tensor_endpoint.has_value() || subscriber.tensor_schema_endpoint != nullptr ||
      generated_schema != subscriber.process_local_schema_identity.has_value() ||
      !payload_size_valid) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  std::size_t schema_payload_size = 0U;
  if (generated_schema) {
    // Validate the exact incoming frame before copying it into capacity-sized scratch storage.
    // store_received() reuses the decoded payload span below instead of decoding the envelope
    // again.
    auto decoded =
        channel_internal::decode_schema_envelope(payload,
                                                 *subscriber.process_local_schema_identity,
                                                 subscriber.input->type_ops->wire_capacity);
    if (!decoded) {
      return make_unexpected(std::move(decoded).error());
    }
    if (*decoded != payload.size() - kSchemaEnvelopeHeaderSize) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    schema_payload_size = *decoded;
  }
  // The producer's span outlives this call and store_received() copies it into the typed sample,
  // so it is passed as is rather than through the subscriber's scratch.
  const std::span<const std::byte> validated_payload =
      generated_schema ? payload.subspan(kSchemaEnvelopeHeaderSize, schema_payload_size) : payload;
  expected<void, Error> stored;
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  {
    const auto cache_lock =
        acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kDirect);
    stored = store_received(subscriber,
                            releases,
                            metadata,
                            EndpointClockHealthDisposition::kNotApplicable,
                            0U,
                            validated_payload);
  }
  return stored;
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::store_direct_object_payload(
    SubscriberState& subscriber, DeferredSampleReleases& releases, const void* payload,
    SampleMetadata metadata) noexcept {
  if (payload == nullptr || !subscriber.direct_process_local || subscriber.endpoint != nullptr ||
      subscriber.tensor_endpoint.has_value() || subscriber.tensor_schema_endpoint != nullptr ||
      subscriber.input->type_ops->codec_family != RuntimePayloadCodecFamily::kProcessLocalObject ||
      subscriber.scratch_size != 0U || subscriber.process_local_schema_identity.has_value()) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  expected<void, Error> stored;
  {
    const auto cache_lock =
        acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kDirect);
    stored = store_received(subscriber,
                            releases,
                            metadata,
                            EndpointClockHealthDisposition::kNotApplicable,
                            0U,
                            {},
                            nullptr,
                            nullptr,
                            false,
                            payload);
  }
  return stored;
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::retain_direct_tensor_sample(
    SubscriberState& subscriber, Sample<Tensor> received) noexcept {
  if (!subscriber.direct_process_local || subscriber.endpoint != nullptr ||
      subscriber.tensor_endpoint.has_value() || subscriber.tensor_schema_endpoint != nullptr ||
      subscriber.input->type_ops != runtime_port_type_ops<Tensor>()) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  expected<void, Error> stored;
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  {
    const auto cache_lock =
        acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kDirect);
    stored = store_received_tensor(subscriber, releases, std::move(received));
  }
  return stored;
}

[[nodiscard]] expected<void, Error> RuntimeChannelSession::Impl::retain_direct_tensor_schema_sample(
    SubscriberState& subscriber, const std::span<const std::byte> encoded,
    const std::span<const Tensor> received) noexcept {
  const RuntimePortTypeOps& ops = *subscriber.input->type_ops;
  if (!subscriber.direct_process_local || subscriber.endpoint != nullptr ||
      subscriber.tensor_endpoint.has_value() || subscriber.tensor_schema_endpoint != nullptr ||
      ops.codec_family != RuntimePayloadCodecFamily::kDescriptorTensorSchema ||
      ops.descriptor_tensor_sample_metadata == nullptr ||
      ops.assign_descriptor_tensors_sample == nullptr ||
      received.size() != ops.descriptor_tensor_static_count ||
      received.size() > channel_internal::kMaximumDescriptorTensorFields || encoded.empty() ||
      encoded.size() > ops.wire_capacity) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  auto& retained = subscriber.tensor_schema_scratch;
  if (retained.size() != received.size()) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  const TensorScratchReset reset{retained};
  std::copy(received.begin(), received.end(), retained.begin());
  expected<void, Error> stored;
  DeferredSampleReleases releases{*subscriber.input->type_ops, subscriber.slots.size() + 1U};
  {
    const auto cache_lock =
        acquire_admission_cache_lock(subscriber, InputCacheAdmissionSite::kDirect);
    auto metadata = ops.descriptor_tensor_sample_metadata(encoded, 0U, plan_generation_);
    if (!metadata) {
      return make_unexpected(std::move(metadata).error());
    }
    stored = store_received_tensor_schema(
        subscriber, releases, encoded, std::span<Tensor>{retained}, std::move(*metadata));
  }
  return stored;
}

expected<bool, Error> RuntimeChannelSession::Impl::direct_capacity_ready(
    const OutputState& output, bool* publication_stopped) noexcept {
  if (publication_stopped != nullptr)
    *publication_stopped = false;
  if (output.direct_attempt_claims.empty() || output.has_endpoints()) {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  if (output.direct_attempt_error != ErrorCode::kSuccess) {
    return make_unexpected(Error{output.direct_attempt_error});
  }
  if (auto current = status(); !current) {
    return make_unexpected(current.error());
  }
  // Preserve sticky and session failures before identifying an accepted Stop as the cause.
  // Other closed routes remain errors even if the caller observes Stop concurrently afterward.
  if (publication_stop_requested()) {
    if (publication_stopped != nullptr)
      *publication_stopped = true;
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  if (output.terminal_close_started()) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  bool ready = true;
  for (const DirectSlotClaim& claim : output.direct_attempt_claims) {
    const auto& subscriber = *claim.subscriber;
    const std::scoped_lock lock{subscriber.mutex};
    if (subscriber.end_of_stream_received) {
      return make_unexpected(Error{ErrorCode::kClosed});
    }
    ready = blocking_typed_capacity_locked(subscriber) != 0U && ready;
  }
  return ready;
}

expected<bool, Error> RuntimeChannelSession::Impl::reserve_direct_attempt(
    OutputState& output, DirectPublicationAttempt& attempt) noexcept {
  if (output.direct_attempt_claims.empty() || output.has_endpoints() ||
      output.direct_attempt_failure_sink.state == nullptr ||
      output.direct_attempt_failure_sink.poison == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  if (attempt.reserved != 0U ||
      output.next_direct_attempt == std::numeric_limits<std::uint64_t>::max()) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  if (auto current = status(); !current) {
    return make_unexpected(current.error());
  }
  attempt.identity = output.next_direct_attempt++;
  for (const std::size_t index : output.direct_attempt_reservation_order) {
    auto& claim = output.direct_attempt_claims[index];
    auto& subscriber = *claim.subscriber;
    ErrorCode error = ErrorCode::kSuccess;
    bool full = false;
    {
      const std::scoped_lock lock{subscriber.mutex};
      if (publication_stop_requested() || output.terminal_close_started() ||
          subscriber.end_of_stream_received) {
        error = ErrorCode::kClosed;
      } else if (claim.attempt != 0U || !subscriber.direct_process_local ||
                 subscriber.queue_policy != QueuePolicy::kBlocking ||
                 subscriber.active_direct_ingress_capacity != 0U) {
        error = ErrorCode::kProtocolError;
      } else {
        auto* slot = writable_slot(subscriber, WritableSlotIntent::kClaim);
        if (slot == nullptr) {
          full = true;
        } else if (slot->occupied) {
          error = ErrorCode::kProtocolError;
        } else {
          claim.slot_index = static_cast<std::size_t>(slot - subscriber.slots.data());
          claim.producer_epoch = subscriber.producer_epoch;
          claim.attempt = attempt.identity;
          slot->direct_attempt = attempt.identity;
          slot->typed_ingress_reserved = true;
          ++attempt.reserved;
        }
      }
    }
    if (full || error != ErrorCode::kSuccess) {
      auto released = rollback_direct_attempt(attempt);
      if (!released) {
        output.poison_direct_attempt(released.error().code);
        return make_unexpected(released.error());
      }
      if (error != ErrorCode::kSuccess) {
        return make_unexpected(Error{error});
      }
      return false;
    }
  }
  return true;
}

expected<void, Error> RuntimeChannelSession::Impl::rollback_direct_attempt(
    DirectPublicationAttempt& attempt) noexcept {
  bool mismatch = false;
  while (attempt.reserved != 0U) {
    const auto index = attempt.output.direct_attempt_reservation_order[--attempt.reserved];
    auto& claim = attempt.output.direct_attempt_claims[index];
    if (claim.attempt == 0U) {
      continue;  // This recipient already committed.
    }
    auto& subscriber = *claim.subscriber;
    bool released = false;
    {
      const std::scoped_lock lock{subscriber.mutex};
      if (claim.producer_epoch == subscriber.producer_epoch &&
          claim.slot_index < subscriber.slots.size()) {
        auto& slot = subscriber.slots[claim.slot_index];
        if (claim.attempt == attempt.identity && slot.typed_ingress_reserved &&
            slot.direct_attempt == attempt.identity && !slot.occupied) {
          slot.typed_ingress_reserved = false;
          slot.direct_attempt = 0U;
          released = true;
        }
      }
      mismatch |= !released;
      if (claim.attempt == attempt.identity) {
        claim.attempt = 0U;
      }
    }
    if (released) {
      signal_owner_progress(subscriber.source_owner);
    }
  }
  return mismatch ? expected<void, Error>{make_unexpected(Error{ErrorCode::kProtocolError})}
                  : expected<void, Error>{};
}

template <typename Store>
expected<void, Error> RuntimeChannelSession::Impl::store_reserved_direct(
    DirectPublicationAttempt& attempt, const std::size_t recipient, Store&& store) noexcept {
  auto& output = attempt.output;
  if (attempt.run != run_generation_ || !output.active ||
      output.active_generation != attempt.activation_generation ||
      recipient >= output.direct_attempt_claims.size()) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  auto& claim = output.direct_attempt_claims[recipient];
  auto& subscriber = *claim.subscriber;
  const std::scoped_lock lock{subscriber.mutex};
  if (claim.attempt != attempt.identity || claim.producer_epoch != subscriber.producer_epoch ||
      claim.slot_index >= subscriber.slots.size()) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  auto& slot = subscriber.slots[claim.slot_index];
  if (!slot.typed_ingress_reserved || slot.direct_attempt != attempt.identity || slot.occupied) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  if (publication_stop_requested() || subscriber.end_of_stream_received) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  // The storage routines require this lock and never reacquire it. No outer retain helper here.
  auto stored = std::forward<Store>(store)(subscriber, slot);
  if (!stored) {
    return stored;
  }
  slot.typed_ingress_reserved = false;
  slot.direct_attempt = 0U;
  claim.attempt = 0U;
  return {};
}

expected<void, Error> RuntimeChannelSession::Impl::store_reserved_inline(
    DirectPublicationAttempt& attempt, const std::size_t recipient,
    std::span<const std::byte> payload, SampleMetadata metadata,
    DeferredSampleReleases& releases) noexcept {
  return store_reserved_direct(
      attempt, recipient, [&](SubscriberState& subscriber, SampleSlot& slot) {
        const bool schema =
            subscriber.input->type_ops->codec_family == RuntimePayloadCodecFamily::kGeneratedSchema;
        if (schema) {
          if (!subscriber.process_local_schema_identity) {
            return expected<void, Error>{make_unexpected(Error{ErrorCode::kProtocolError})};
          }
          auto decoded =
              channel_internal::decode_schema_envelope(payload,
                                                       *subscriber.process_local_schema_identity,
                                                       subscriber.input->type_ops->wire_capacity);
          if (!decoded || *decoded != payload.size() - kSchemaEnvelopeHeaderSize) {
            return expected<void, Error>{make_unexpected(Error{ErrorCode::kProtocolError})};
          }
          payload = payload.subspan(kSchemaEnvelopeHeaderSize, *decoded);
        }
        return store_received(subscriber,
                              releases,
                              metadata,
                              EndpointClockHealthDisposition::kNotApplicable,
                              0U,
                              payload,
                              nullptr,
                              &slot,
                              false);
      });
}

expected<void, Error> RuntimeChannelSession::Impl::store_reserved_object(
    DirectPublicationAttempt& attempt, const std::size_t recipient, const void* payload,
    SampleMetadata metadata, DeferredSampleReleases& releases) noexcept {
  return store_reserved_direct(
      attempt, recipient, [&](SubscriberState& subscriber, SampleSlot& slot) {
        return store_received(subscriber,
                              releases,
                              metadata,
                              EndpointClockHealthDisposition::kNotApplicable,
                              0U,
                              {},
                              nullptr,
                              &slot,
                              false,
                              payload);
      });
}

expected<void, Error> RuntimeChannelSession::Impl::store_reserved_tensor(
    DirectPublicationAttempt& attempt, const Sample<Tensor>& sample,
    DeferredSampleReleases& releases) noexcept {
  return store_reserved_direct(attempt, 0U, [&](SubscriberState& subscriber, SampleSlot& slot) {
    return store_received_tensor(subscriber, releases, sample, nullptr, &slot, false);
  });
}

}  // namespace holoscan::detail
