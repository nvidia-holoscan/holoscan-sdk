/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "rdma_readiness_internal.hpp"

namespace holoscan::essential::detail {
namespace {
Error verbs_failure(const char* operation, const char* convention, int status) noexcept {
  std::array<char, 128> message{};
  static_cast<void>(std::snprintf(
      message.data(), message.size(), "RDMA %s: %s=%d", operation, convention, status));
  try {
    return Error{ErrorCode::kFailure, message.data()};
  } catch (const std::bad_alloc&) {
    return Error{ErrorCode::kFailure};
  }
}
Error loader_failure(const char* operation, const char* cause) {
  std::string message = "RDMA libibverbs.so.1 ";
  message += operation;
  message += ": ";
  message += cause != nullptr ? cause : "unavailable";
  return Error{ErrorCode::kNotSupported, std::move(message)};
}

struct VerbsLibrary {
  VerbsLibrary() = default;
  VerbsLibrary(const VerbsLibrary&) = delete;
  VerbsLibrary& operator=(const VerbsLibrary&) = delete;
  ~VerbsLibrary() {
    // A fork child must not unload inherited provider state or enter inherited loader teardown.
    if (handle != nullptr && process == ::getpid())
      ::dlclose(handle);
  }
  const pid_t process{::getpid()};
  void* handle{};
  decltype(&::ibv_get_cq_event) get_event{};
  decltype(&::ibv_ack_cq_events) acknowledge{};
};

expected<std::shared_ptr<VerbsLibrary>, Error> load_verbs(std::shared_ptr<void>* retained) {
  auto library = retained != nullptr && *retained
                     ? std::static_pointer_cast<VerbsLibrary>(*retained)
                     : std::make_shared<VerbsLibrary>();
  if (library->process != ::getpid())
    return make_unexpected(Error{ErrorCode::kClosed, "RDMA_INHERITED_LIBRARY"});
  if (library->handle == nullptr) {
    library->handle = ::dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library->handle == nullptr)
      return make_unexpected(loader_failure("dlopen", ::dlerror()));
    // Retain an acquired handle before symbol/backend allocation can fail. A wrapper keeps this
    // pin through its last owner drop even when attachment is rejected. Existing pins are reused.
    if (retained != nullptr)
      *retained = library;
  }
  if (library->get_event == nullptr) {
    static_cast<void>(::dlerror());
    void* symbol = ::dlsym(library->handle, "ibv_get_cq_event");
    if (const char* error = ::dlerror(); error != nullptr || symbol == nullptr)
      return make_unexpected(loader_failure("ibv_get_cq_event", error));
    library->get_event = reinterpret_cast<decltype(library->get_event)>(symbol);
  }
  if (library->acknowledge == nullptr) {
    static_cast<void>(::dlerror());
    void* symbol = ::dlsym(library->handle, "ibv_ack_cq_events");
    if (const char* error = ::dlerror(); error != nullptr || symbol == nullptr)
      return make_unexpected(loader_failure("ibv_ack_cq_events", error));
    library->acknowledge = reinterpret_cast<decltype(library->acknowledge)>(symbol);
  }
  return library;
}

class VerbsBackend final : public RdmaBackend {
 public:
  VerbsBackend(std::shared_ptr<VerbsLibrary> library, ibv_comp_channel* channel,
               ibv_cq* cq) noexcept
      : library_(std::move(library)), channel_(channel), cq_(cq) {}
  const void* channel_identity() const noexcept override { return channel_; }
  const void* cq_identity() const noexcept override { return cq_; }
  int descriptor() const noexcept override { return channel_->fd; }
  expected<std::optional<const void*>, Error> next_event() noexcept override {
    ibv_cq* cq{};
    void* context{};
    if (library_->get_event(channel_, &cq, &context) == 0)
      return std::optional<const void*>{cq};
    const int error = errno;
    if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR)
      return std::optional<const void*>{};
    return make_unexpected(verbs_failure("ibv_get_cq_event", "errno", error));
  }
  void acknowledge(const void* cq, std::uint32_t count) noexcept override {
    library_->acknowledge(static_cast<ibv_cq*>(const_cast<void*>(cq)), count);
  }
  expected<void, Error> rearm() noexcept override {
    // This API is inline context-operation dispatch, not an exported libibverbs symbol. Its
    // failure convention is the returned error number, unlike get_cq_event's errno convention.
    const int status = ::ibv_req_notify_cq(cq_, 0);
    if (status != 0)
      return make_unexpected(verbs_failure("ibv_req_notify_cq", "status", status));
    return {};
  }

 private:
  std::shared_ptr<VerbsLibrary> library_;
  ibv_comp_channel* channel_;
  ibv_cq* cq_;
};
}  // namespace
expected<std::shared_ptr<RdmaBackend>, Error> make_verbs_backend(
    ibv_comp_channel* channel, ibv_cq* cq, std::shared_ptr<void>* library_pin) {
  if (channel == nullptr || cq == nullptr || channel->context == nullptr ||
      cq->context != channel->context || cq->channel != channel || channel->fd < 0 ||
      channel->context->ops.req_notify_cq == nullptr)
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "RDMA_CHANNEL_CQ_MISMATCH"});
  auto library = load_verbs(library_pin);
  if (!library)
    return make_unexpected(std::move(library.error()));
  return std::make_shared<VerbsBackend>(std::move(*library), channel, cq);
}
}  // namespace holoscan::essential::detail
