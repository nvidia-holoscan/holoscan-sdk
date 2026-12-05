/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <holoscan/essential/rdma_readiness.hpp>
#include "core/run_bindings_internal.hpp"
#if defined(__linux__)
#include "rdma_event_observation.hpp"
#endif
#include "rdma_readiness_internal.hpp"

namespace holoscan::essential {
#if defined(__linux__)
namespace {
Error descriptor_failure(ErrorCode code, const char* operation, int native_errno) noexcept {
  std::array<char, 96> context{};
  static_cast<void>(
      std::snprintf(context.data(), context.size(), "RDMA %s: errno=%d", operation, native_errno));
  try {
    return Error{code, context.data()};
  } catch (const std::bad_alloc&) {
    return Error{code};
  }
}

struct ChannelLease {
  std::shared_ptr<holoscan::detail::RunReadinessIdentity> identity;
};
struct LeaseRegistry {
  const pid_t process{::getpid()};
  std::mutex mutex;
  std::unordered_map<const void*, std::weak_ptr<ChannelLease>> channels;
};
// Fork children never lock or destroy the inherited registry. Cold admission creates their own.
// The process-owned registry is intentionally retained through library/interpreter teardown.
LeaseRegistry& current_registry() {
  static constinit std::atomic<LeaseRegistry*> lease_registry{nullptr};
  auto* registry = lease_registry.load(std::memory_order_acquire);
  const auto process = ::getpid();
  while (registry == nullptr || registry->process != process) {
    auto fresh = std::make_unique<LeaseRegistry>();
    if (lease_registry.compare_exchange_strong(registry, fresh.get(), std::memory_order_acq_rel))
      return *fresh.release();
  }
  return *registry;
}
expected<std::shared_ptr<ChannelLease>, Error> acquire_channel(
    const void* channel, std::shared_ptr<holoscan::detail::RunReadinessIdentity> identity) {
  if (channel == nullptr || !identity)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto& registry = current_registry();
  const std::lock_guard lock{registry.mutex};
  for (auto iter = registry.channels.begin(); iter != registry.channels.end();) {
    if (iter->second.expired())
      iter = registry.channels.erase(iter);
    else
      ++iter;
  }
  auto& entry = registry.channels[channel];
  if (auto existing = entry.lock()) {
    if (existing->identity != identity)
      return make_unexpected(Error{ErrorCode::kPermissionDenied, "RDMA_CHANNEL_ALREADY_LEASED"});
    return existing;
  }
  auto lease = std::make_shared<ChannelLease>(std::move(identity));
  entry = lease;
  return lease;
}

class RdmaAttachment final : public holoscan::detail::RunReadinessAttachment {
 public:
  RdmaAttachment(std::shared_ptr<detail::RdmaBackend> backend, std::shared_ptr<ChannelLease> lease,
                 int descriptor, std::uint32_t batch, detail::RDMAResourceOwner owner) noexcept
      : owner_(std::move(owner)),
        backend_(std::move(backend)),
        lease_(std::move(lease)),
        descriptor_(descriptor),
        batch_(batch) {}
  ~RdmaAttachment() override { ::close(descriptor_); }
  RdmaAttachment(const RdmaAttachment&) = delete;
  RdmaAttachment& operator=(const RdmaAttachment&) = delete;
  expected<bool, Error> observe() const noexcept override {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  int wait_descriptor() const noexcept override { return descriptor_; }
  expected<void, Error> observe_health() const noexcept override {
    return detail::observe_rdma_health(descriptor_);
  }
  expected<void, Error> prepare_start() noexcept override {
    // Arm before producer Start, including a Start-only restart, so first work cannot be lost.
    return backend_->rearm();
  }
  expected<std::uint64_t, Error> observe_progress() const noexcept override {
    return detail::observe_rdma_completions(
        *backend_, descriptor_, batch_, lease_->identity->progress);
  }

 private:
  detail::RDMAResourceOwner owner_;
  std::shared_ptr<detail::RdmaBackend> backend_;
  std::shared_ptr<ChannelLease> lease_;
  int descriptor_;
  std::uint32_t batch_;
};
}  // namespace
#endif

RDMACompletionBinding::RDMACompletionBinding(RDMACompletionOptions options) : options_(options) {
  if (options.acknowledgement_batch_size == 0U)
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RDMA_ACK_BATCH_REQUIRED"}};
}
void RDMACompletionBinding::declare(OperatorSpec& spec, DoorbellSource& source) {
  if (source_ != nullptr)
    throw RuntimeError{Error{ErrorCode::kDuplicateName}};
  holoscan::detail::ReadinessDeclarationAccess::declare(
      spec,
      &source,
      ReadinessSourceKind::kDoorbell,
      {.family = ReadinessBindingFamily::kRDMA,
       .rdma_acknowledgement_batch_size = options_.acknowledgement_batch_size});
  source_ = &source;
}
LifecycleStatus RDMACompletionBinding::bind(LifecycleContext& context,
                                            BorrowedRDMACompletion resource) noexcept {
  // Borrowed C++ calls own independent pins; no mutable loader state is shared between callers.
  detail::RDMAResourceOwner owner;
  return detail::RdmaBindingAccess::bind_owned(*this, context, resource, owner);
}
LifecycleStatus detail::RdmaBindingAccess::bind_owned(RDMACompletionBinding& binding,
                                                      LifecycleContext& context,
                                                      BorrowedRDMACompletion resource,
                                                      RDMAResourceOwner& owner) noexcept {
  const auto admitted = holoscan::detail::ReadinessLifecycleAccess::preflight(
      context, binding.source_, ReadinessBindingFamily::kRDMA);
  if (!admitted)
    return LifecycleStatus::kFatalFailure;
  if (!*admitted)
    return LifecycleStatus::kOk;
  try {
    // Sequence acquisition before copying the owner bundle into the attachment. Function
    // argument evaluation order must not copy an owner whose library pin is still empty.
    auto backend = make_verbs_backend(resource.channel_, resource.cq_, &owner.library_pin);
    return bind(binding, context, std::move(backend), owner);
  } catch (const std::bad_alloc&) {
    return bind(binding, context, make_unexpected(Error{ErrorCode::kResourceExhausted}));
  }
}
LifecycleStatus detail::RdmaBindingAccess::bind(
    RDMACompletionBinding& binding, LifecycleContext& context,
    expected<std::shared_ptr<RdmaBackend>, Error> backend,
    [[maybe_unused]] RDMAResourceOwner owner) noexcept {
  const auto admitted = holoscan::detail::ReadinessLifecycleAccess::preflight(
      context, binding.source_, ReadinessBindingFamily::kRDMA);
  if (!admitted)
    return LifecycleStatus::kFatalFailure;
  if (!*admitted)
    return LifecycleStatus::kOk;
  auto attachment =
      [&]() -> expected<std::shared_ptr<holoscan::detail::RunReadinessAttachment>, Error> {
    if (!backend)
      return make_unexpected(std::move(backend.error()));
#if defined(__linux__)
    if (!*backend || (*backend)->cq_identity() == nullptr)
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    auto identity = holoscan::detail::ReadinessLifecycleAccess::identity(
        context, binding.source_, ReadinessBindingFamily::kRDMA);
    if (!identity)
      return make_unexpected(std::move(identity.error()));
    try {
      const int original = (*backend)->descriptor();
      const int flags = ::fcntl(original, F_GETFL);
      if (flags < 0) {
        const int native_errno = errno;
        return make_unexpected(
            descriptor_failure(ErrorCode::kInvalidArgument, "F_GETFL", native_errno));
      }
      if ((flags & O_NONBLOCK) == 0)
        return make_unexpected(Error{ErrorCode::kInvalidArgument, "RDMA_NONBLOCK_REQUIRED"});
      auto lease = acquire_channel((*backend)->channel_identity(), std::move(*identity));
      if (!lease)
        return make_unexpected(std::move(lease.error()));
      const int duplicate = ::fcntl(original, F_DUPFD_CLOEXEC, 0);
      if (duplicate < 0) {
        const int native_errno = errno;
        return make_unexpected(
            descriptor_failure(ErrorCode::kResourceExhausted, "F_DUPFD_CLOEXEC", native_errno));
      }
      try {
        return std::make_shared<RdmaAttachment>(std::move(*backend),
                                                std::move(*lease),
                                                duplicate,
                                                binding.options_.acknowledgement_batch_size,
                                                std::move(owner));
      } catch (...) {
        ::close(duplicate);
        throw;
      }
    } catch (const std::bad_alloc&) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
#else
    try {
      return make_unexpected(Error{ErrorCode::kNotSupported, "PLATFORM_CAPABILITY_UNAVAILABLE"});
    } catch (const std::bad_alloc&) {
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
#endif
  }();
  auto result = holoscan::detail::ReadinessLifecycleAccess::attach(
      context, binding.source_, ReadinessBindingFamily::kRDMA, std::move(attachment));
  return result ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
}
}  // namespace holoscan::essential
