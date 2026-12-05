/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/essential/fd_run_bindings.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <new>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

#include "core/resource_internal.hpp"
#include "core/run_bindings_internal.hpp"
#include "fd_readiness_internal.hpp"

namespace holoscan::essential {
namespace {

Error capture_context(Error error, std::string_view owner, std::string_view source,
                      std::string_view slot, std::string_view type = {}) noexcept {
  const auto bounded = [](std::string_view value, std::size_t limit) noexcept {
    auto size = std::min(value.size(), limit);
    while (size != 0U && size < value.size() &&
           (static_cast<unsigned char>(value[size]) & 0xc0U) == 0x80U)
      --size;
    return value.empty() ? std::string_view{""} : value.substr(0U, size);
  };
  const auto cause = bounded(error.message, 512U);
  owner = bounded(owner, 96U);
  source = bounded(source, 96U);
  slot = bounded(slot, 96U);
  type = bounded(type, 96U);
  std::array<char, 1536U> text{};
  std::snprintf(text.data(),
                text.size(),
                "%.*s operator=%.*s source=%.*s slot=%.*s required_type=%.*s",
                static_cast<int>(cause.size()),
                cause.data(),
                static_cast<int>(owner.size()),
                owner.data(),
                static_cast<int>(source.size()),
                source.data(),
                static_cast<int>(slot.size()),
                slot.data(),
                static_cast<int>(type.size()),
                type.data());
  try {
    error.message.assign(text.data());
  } catch (const std::bad_alloc&) {
    return error;
  }
  return error;
}

#if defined(__linux__)
// Only failure paths format context; successful owner-thread observations remain allocation-free.
Error native_fd_failure(ErrorCode code, const char* reason, int native_errno,
                        short returned_events) noexcept {
  std::array<char, 96> context{};
  static_cast<void>(std::snprintf(context.data(),
                                  context.size(),
                                  "FD %s: errno=%d revents=0x%x",
                                  reason,
                                  native_errno,
                                  static_cast<unsigned>(returned_events)));
  try {
    return Error{code, context.data()};
  } catch (const std::bad_alloc&) {
    // Preserve the typed failure and Runtime source identity even if context cannot be allocated.
    return Error{code};
  }
}
#endif

class FdAttachment final : public holoscan::detail::RunReadinessAttachment {
 public:
  explicit FdAttachment(int fd, bool fail_on_hangup = false,
                        std::shared_ptr<void> owner = {}) noexcept
      : fd_(fd), fail_on_hangup_(fail_on_hangup), owner_(std::move(owner)) {}
  ~FdAttachment() override {
#if defined(__linux__)
    if (fd_ >= 0) {
      // A close interrupted on Linux has already released the descriptor; never retry a reused FD.
      static_cast<void>(close(fd_));
    }
#endif
  }
  FdAttachment(const FdAttachment&) = delete;
  FdAttachment& operator=(const FdAttachment&) = delete;
  [[nodiscard]] int descriptor() const noexcept { return fd_; }
  void adopt_from(FdAttachment& other) noexcept { fd_ = std::exchange(other.fd_, -1); }
  int wait_descriptor() const noexcept override { return fd_; }
  expected<void, Error> observe_health() const noexcept override {
    auto observed = observe();
    if (!observed)
      return make_unexpected(std::move(observed.error()));
    return {};
  }
  expected<bool, Error> observe() const noexcept override {
#if defined(__linux__)
    pollfd observation{fd_, POLLIN, 0};
    const int result = poll(&observation, 1, 0);
    if (result < 0) {
      if (errno == EINTR) {
        return false;
      }
      return make_unexpected(
          native_fd_failure(ErrorCode::kFailure, "poll", errno, observation.revents));
    }
    if ((observation.revents & POLLNVAL) != 0) {
      return make_unexpected(
          native_fd_failure(ErrorCode::kInvalidArgument, "POLLNVAL", 0, observation.revents));
    }
    if ((observation.revents & POLLERR) != 0) {
      return make_unexpected(
          native_fd_failure(ErrorCode::kFailure, "POLLERR", 0, observation.revents));
    }
    if ((observation.revents & POLLHUP) != 0 && fail_on_hangup_) {
      return make_unexpected(
          native_fd_failure(ErrorCode::kClosed, "POLLHUP", 0, observation.revents));
    }
    return (observation.revents & (POLLIN | POLLHUP)) != 0;
#else
    return make_unexpected(Error{ErrorCode::kNotSupported});
#endif
  }

 private:
  int fd_;
  bool fail_on_hangup_{};
  std::shared_ptr<void> owner_;
};

}  // namespace

FDReadinessBinding::FDReadinessBinding(FDReadinessOptions options) : options_(options) {
  if (options.hangup != FDHangupPolicy::kReadable && options.hangup != FDHangupPolicy::kFail) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "FD_HANGUP_POLICY_INVALID"}};
  }
  if (options.consumption != FDConsumptionPolicy::kNonblockingDescriptor &&
      options.consumption != FDConsumptionPolicy::kNonblockingOperations) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "FD_CONSUMPTION_POLICY_INVALID"}};
  }
}

void FDReadinessBinding::declare(OperatorSpec& spec, ReadableSource& source, BindingSupply supply) {
  if (source_ != nullptr) {
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "BINDING_ALREADY_DECLARED"}};
  }
  holoscan::detail::ReadinessDeclarationAccess::declare(
      spec,
      &source,
      ReadinessSourceKind::kReadable,
      {.family = ReadinessBindingFamily::kFD,
       .supply = supply,
       .fail_on_hangup = options_.hangup == FDHangupPolicy::kFail,
       .fd_nonblocking_operations =
           options_.consumption == FDConsumptionPolicy::kNonblockingOperations});
  source_ = &source;
}

namespace {
expected<std::shared_ptr<holoscan::detail::RunReadinessAttachment>, Error> capture_fd(
    int fd, bool fail_on_hangup, bool nonblocking_operations,
    std::shared_ptr<void> owner) noexcept {
#if defined(__linux__)
  // Every captured descriptor has a non-throwing local owner before any allocation or staging.
  try {
    if (fd < 0) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument, "FD_DESCRIPTOR_INVALID"});
    }
    int duplicate{};
    do {
      duplicate = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    } while (duplicate < 0 && errno == EINTR);
    if (duplicate < 0) {
      const int native_errno = errno;
      return make_unexpected(native_fd_failure(
          native_errno == EBADF ? ErrorCode::kInvalidArgument : ErrorCode::kResourceExhausted,
          "FD_DUPLICATE_FAILED (F_DUPFD_CLOEXEC)",
          native_errno,
          0));
    }
    // The local guard closes even when make_shared cannot allocate its control block.
    FdAttachment guard{duplicate};
    if (!nonblocking_operations) {
      int flags{};
      do {
        flags = fcntl(duplicate, F_GETFL);
      } while (flags < 0 && errno == EINTR);
      if (flags < 0) {
        return make_unexpected(native_fd_failure(
            ErrorCode::kInvalidArgument, "FD_STATUS_FLAGS_FAILED (F_GETFL)", errno, 0));
      }
      if ((flags & O_NONBLOCK) == 0) {
        return make_unexpected(
            Error{ErrorCode::kInvalidArgument,
                  "FD_NONBLOCK_REQUIRED: required=O_NONBLOCK; provided=blocking descriptor; "
                  "set nonblocking mode before capture, or declare independently nonblocking "
                  "consumption"});
      }
    }
    auto attachment = std::make_shared<FdAttachment>(-1, fail_on_hangup, std::move(owner));
    // Transfer without opening an unowned exception window.
    attachment->adopt_from(guard);
    return std::shared_ptr<holoscan::detail::RunReadinessAttachment>{std::move(attachment)};
  } catch (const std::bad_alloc&) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#else
  return make_unexpected(Error{ErrorCode::kNotSupported});
#endif
}
// This is the only resource-source recipe kind implemented by Essential. Getter semantics are
// fixed by the enclosing descriptor's declared T and ResourceTraits<T> under the matched-build
// C++ ODR contract. Equivalent template thunks in independent DSOs need not share an address.
class FdResourceSourceRecipe final : public holoscan::detail::ResourceSourceRecipe {
 public:
  FdResourceSourceRecipe(detail::NativeResourceFdAccessor getter, bool fail_on_hangup,
                         bool nonblocking_operations)
      : getter_(getter),
        fail_on_hangup_(fail_on_hangup),
        nonblocking_operations_(nonblocking_operations) {}
  bool matches(const holoscan::detail::ResourceSourceRecipe& other) const noexcept override {
    const auto* fd = dynamic_cast<const FdResourceSourceRecipe*>(&other);
    return fd != nullptr && fail_on_hangup_ == fd->fail_on_hangup_ &&
           nonblocking_operations_ == fd->nonblocking_operations_;
  }
  expected<std::shared_ptr<holoscan::detail::RunReadinessAttachment>, Error> attach(
      const std::shared_ptr<NativeResource>& owner) const noexcept override {
    // Runtime must first acquire the lease and validate the declared native type and run state.
    return capture_fd(getter_(*owner), fail_on_hangup_, nonblocking_operations_, {});
  }

 private:
  detail::NativeResourceFdAccessor getter_;
  bool fail_on_hangup_;
  bool nonblocking_operations_;
};
}  // namespace

void FDReadinessBinding::declare_resource_source(OperatorSpec& spec, ReadableSource& source,
                                                 std::string_view name, const void* resource_slot,
                                                 const std::type_info& native_type,
                                                 detail::NativeResourceFdAccessor getter) {
  if (source_ != nullptr) {
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "BINDING_ALREADY_DECLARED"}};
  }
  const bool fail_on_hangup = options_.hangup == FDHangupPolicy::kFail;
  const bool nonblocking_operations =
      options_.consumption == FDConsumptionPolicy::kNonblockingOperations;
  holoscan::detail::ReadinessDeclarationAccess::declare_resource_source(
      spec,
      source,
      name,
      resource_slot,
      native_type,
      {.family = ReadinessBindingFamily::kFD,
       .fail_on_hangup = fail_on_hangup,
       .fd_nonblocking_operations = nonblocking_operations},
      std::make_shared<const FdResourceSourceRecipe>(
          getter, fail_on_hangup, nonblocking_operations));
  source_ = &source;
}

expected<void, Error> detail::stage_resource_fd(
    RunBindings& bindings, std::shared_ptr<const holoscan::detail::ResourceSelection> selection,
    // A separate strong pin must outlive the unlocked getter and staging failure cleanup.
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::shared_ptr<NativeResource> owner, int (*extract)(const NativeResource&) noexcept) {
  const auto contextualize = [&](Error error) noexcept {
    const auto* facts =
        selection && selection->declaration ? &selection->declaration->facts : nullptr;
    return capture_context(std::move(error),
                           selection ? std::string_view{selection->operator_name} : "<unavailable>",
                           facts != nullptr ? std::string_view{facts->source} : "<unavailable>",
                           facts != nullptr ? std::string_view{facts->name} : "<unavailable>",
                           facts != nullptr ? std::string_view{facts->type_name} : "<unavailable>");
  };
  if (!selection || !selection->source || !owner || extract == nullptr) {
    return make_unexpected(
        contextualize(Error{ErrorCode::kInvalidArgument, "RESOURCE_FD_GROUP_REQUIRED"}));
  }
  if (!selection->declaration || !selection->declaration->accepts(*owner)) {
    return make_unexpected(
        contextualize(Error{ErrorCode::kIncompatible, "RESOURCE_TYPE_MISMATCH"}));
  }
  auto capture = holoscan::detail::NativeResourceAccess::acquire_capture(*owner);
  if (!capture)
    return make_unexpected(contextualize(std::move(capture.error())));
  auto attachment = capture_fd(extract(*owner),
                               selection->source->binding.fail_on_hangup,
                               selection->source->binding.fd_nonblocking_operations,
                               {});
  if (!attachment)
    return make_unexpected(contextualize(std::move(attachment.error())));
  auto valid = holoscan::detail::NativeResourceAccess::validate_capture(*owner, *capture);
  if (!valid)
    return make_unexpected(contextualize(std::move(valid.error())));
  // Keep this strong owner and reservation alive through staging and all failure cleanup.
  // Provider code and attachment destructors never run with the resource mutex held.
  return holoscan::detail::RunBindingsAccess::stage_resource(
      bindings, std::move(selection), owner, std::move(*attachment), capture->revision);
}

expected<void, Error> bind_fd(RunBindings& bindings, const SourceSelector<ReadableSource>& source,
                              BorrowedFD fd) {
  return detail::FdReadinessAccess::stage(bindings,
                                          holoscan::detail::SourceSelectorAccess::state(source),
                                          detail::FdReadinessAccess::descriptor(fd));
}

expected<void, Error> detail::FdReadinessAccess::stage(
    RunBindings& bindings, std::shared_ptr<const holoscan::detail::SourceSelection> selection,
    int fd, std::shared_ptr<void> owner) {
  auto attachment = capture_fd(fd,
                               selection && selection->binding.fail_on_hangup,
                               selection && selection->binding.fd_nonblocking_operations,
                               std::move(owner));
  if (!attachment) {
    return make_unexpected(capture_context(
        std::move(attachment.error()),
        selection ? std::string_view{selection->operator_name} : "<unavailable>",
        selection ? std::string_view{selection->name} : "<unavailable>",
        selection ? std::string_view{selection->binding.resource} : "<unavailable>"));
  }
  return holoscan::detail::RunBindingsAccess::stage(
      bindings, std::move(selection), std::move(*attachment), ReadinessBindingFamily::kFD);
}

LifecycleStatus FDReadinessBinding::bind(LifecycleContext& context, BorrowedFD fd) noexcept {
  return detail::FdReadinessAccess::bind(*this, context, fd.value_)
             ? LifecycleStatus::kOk
             : LifecycleStatus::kFatalFailure;
}

expected<bool, Error> detail::FdReadinessAccess::preflight(FDReadinessBinding& binding,
                                                           LifecycleContext& context) noexcept {
  return holoscan::detail::ReadinessLifecycleAccess::preflight(
      context, binding.source_, ReadinessBindingFamily::kFD);
}

expected<void, Error> detail::FdReadinessAccess::bind(FDReadinessBinding& binding,
                                                      LifecycleContext& context, int fd,
                                                      std::shared_ptr<void> owner) noexcept {
  auto admitted = preflight(binding, context);
  if (!admitted)
    return make_unexpected(std::move(admitted.error()));
  if (!*admitted)
    return {};
  auto result = holoscan::detail::ReadinessLifecycleAccess::attach(
      context,
      binding.source_,
      ReadinessBindingFamily::kFD,
      capture_fd(fd,
                 binding.options_.hangup == FDHangupPolicy::kFail,
                 binding.options_.consumption == FDConsumptionPolicy::kNonblockingOperations,
                 std::move(owner)));
  return result;
}

int detail::FdReadinessTestAccess::descriptor(const RunBindings& bindings,
                                              const SourceSelector<ReadableSource>& source) {
  const auto* attachment = holoscan::detail::RunBindingsAccess::find(
      bindings, holoscan::detail::SourceSelectorAccess::state(source));
  const auto* fd = dynamic_cast<const FdAttachment*>(attachment);
  return fd == nullptr ? -1 : fd->descriptor();
}

}  // namespace holoscan::essential
