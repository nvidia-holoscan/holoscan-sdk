/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "essential/rdma_readiness_internal.hpp"

namespace {
struct LoaderState {
  bool missing_library{};
  bool fail_backend_allocation{}, fail_next_allocation{};
  const char* missing_symbol{};
  const char* loader_error{};
  unsigned opens{}, closes{}, acknowledgments{};
  int flags{}, get_errno{}, rearm_status{}, rearm_errno{};
  ibv_cq* event{};
  ibv_cq* acknowledged{};
};
LoaderState& loader_state() {
  static constinit LoaderState state;
  return state;
}

int get_event(ibv_comp_channel*, ibv_cq** cq, void** context) {
  if (loader_state().get_errno != 0) {
    errno = loader_state().get_errno;
    return -1;
  }
  *cq = loader_state().event;
  *context = nullptr;
  return 0;
}
void ack_events(ibv_cq* cq, unsigned count) {
  loader_state().acknowledged = cq;
  loader_state().acknowledgments += count;
}
int rearm(ibv_cq*, int) {
  errno = loader_state().rearm_errno;
  return loader_state().rearm_status;
}

class RDMABackendLoader : public ::testing::Test {
 protected:
  void SetUp() override {
    loader_state() = {};
    context.ops.req_notify_cq = rearm;
    channel.context = &context;
    channel.fd = 7;
    cq.context = &context;
    cq.channel = &channel;
    loader_state().event = &cq;
  }
  ibv_context context{};
  ibv_comp_channel channel{};
  ibv_cq cq{};
};
}  // namespace

// Link wrapping is confined to this test executable, which compiles the production backend.
// Neither the installed library nor its ABI has an injection switch.
extern "C" void* __wrap_dlopen(const char* name, int flags) {
  EXPECT_STREQ(name, "libibverbs.so.1");
  ++loader_state().opens;
  loader_state().flags = flags;
  if (loader_state().missing_library) {
    loader_state().loader_error = "test library unavailable";
    return nullptr;
  }
  return &loader_state();
}
extern "C" void* __wrap_dlsym(void* handle, const char* name) {
  EXPECT_EQ(handle, &loader_state());
  if (loader_state().missing_symbol != nullptr &&
      std::strcmp(name, loader_state().missing_symbol) == 0) {
    loader_state().loader_error = "test symbol unavailable";
    return nullptr;
  }
  if (std::strcmp(name, "ibv_get_cq_event") == 0)
    return reinterpret_cast<void*>(&get_event);
  if (std::strcmp(name, "ibv_ack_cq_events") == 0) {
    loader_state().fail_next_allocation = loader_state().fail_backend_allocation;
    return reinterpret_cast<void*>(&ack_events);
  }
  ADD_FAILURE() << "Unexpected symbol lookup: " << name;
  return nullptr;
}
extern "C" char* __wrap_dlerror() {
  const char* error = loader_state().loader_error;
  loader_state().loader_error = nullptr;
  return const_cast<char*>(error);
}
extern "C" int __wrap_dlclose(void* handle) {
  EXPECT_EQ(handle, &loader_state());
  ++loader_state().closes;
  return 0;
}
extern "C" void* __real__Znwm(std::size_t size);
extern "C" void* __wrap__Znwm(std::size_t size) {
  if (std::exchange(loader_state().fail_next_allocation, false))
    throw std::bad_alloc{};
  return __real__Znwm(size);
}

namespace holoscan::essential::detail {
// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, MissingLibraryIsTypedAndPreservesLoaderCause) {
  loader_state().missing_library = true;
  auto backend = make_verbs_backend(&channel, &cq);
  ASSERT_FALSE(backend);
  EXPECT_EQ(backend.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(backend.error().message.find("libibverbs.so.1"), std::string::npos);
  EXPECT_NE(backend.error().message.find("test library unavailable"), std::string::npos);
  EXPECT_EQ(loader_state().opens, 1U);
  EXPECT_EQ(loader_state().closes, 0U);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, MissingEitherRequiredSymbolClosesAndPreservesCause) {
  for (const char* symbol : {"ibv_get_cq_event", "ibv_ack_cq_events"}) {
    loader_state() = {};
    loader_state().missing_symbol = symbol;
    auto backend = make_verbs_backend(&channel, &cq);
    ASSERT_FALSE(backend);
    EXPECT_EQ(backend.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(backend.error().message.find(symbol), std::string::npos);
    EXPECT_NE(backend.error().message.find("test symbol unavailable"), std::string::npos);
    EXPECT_EQ(loader_state().opens, 1U);
    EXPECT_EQ(loader_state().closes, 1U);
  }
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, BackendOwnsLocalLibraryUntilFinalRelease) {
  {
    auto backend = make_verbs_backend(&channel, &cq);
    ASSERT_TRUE(backend);
    EXPECT_EQ(loader_state().opens, 1U);
    EXPECT_EQ(loader_state().flags, RTLD_NOW | RTLD_LOCAL);
    EXPECT_EQ(loader_state().closes, 0U);
    auto event = (*backend)->next_event();
    ASSERT_TRUE(event);
    if (!event->has_value()) {
      FAIL() << "Missing backend completion event";
    }
    EXPECT_EQ(**event, &cq);
    (*backend)->acknowledge(&cq, 3U);
    EXPECT_EQ(loader_state().acknowledged, &cq);
    EXPECT_EQ(loader_state().acknowledgments, 3U);
    EXPECT_TRUE((*backend)->rearm());
  }
  EXPECT_EQ(loader_state().closes, 1U);
}

// REQ: OPERATOR-084
TEST_F(RDMABackendLoader, EmptyAndInterruptedGetHaveNoCompletion) {
  auto backend = make_verbs_backend(&channel, &cq);
  ASSERT_TRUE(backend);
  for (const int error : {EAGAIN, EWOULDBLOCK, EINTR}) {
    loader_state().get_errno = error;
    auto event = (*backend)->next_event();
    ASSERT_TRUE(event);
    EXPECT_FALSE(event->has_value());
  }
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, FailedGetCapturesErrno) {
  auto backend = make_verbs_backend(&channel, &cq);
  ASSERT_TRUE(backend);
  loader_state().get_errno = EIO;
  auto event = (*backend)->next_event();
  ASSERT_FALSE(event);
  EXPECT_EQ(event.error().code, ErrorCode::kFailure);
  EXPECT_NE(event.error().message.find("ibv_get_cq_event"), std::string::npos);
  EXPECT_NE(event.error().message.find("errno=" + std::to_string(EIO)), std::string::npos);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, FailedRearmCapturesReturnedStatusInsteadOfStaleErrno) {
  auto backend = make_verbs_backend(&channel, &cq);
  ASSERT_TRUE(backend);
  loader_state().rearm_status = EINVAL;
  loader_state().rearm_errno = EIO;
  auto armed = (*backend)->rearm();
  ASSERT_FALSE(armed);
  EXPECT_EQ(armed.error().code, ErrorCode::kFailure);
  EXPECT_NE(armed.error().message.find("ibv_req_notify_cq"), std::string::npos);
  EXPECT_NE(armed.error().message.find("status=" + std::to_string(EINVAL)), std::string::npos);
  EXPECT_EQ(armed.error().message.find("errno="), std::string::npos);
}

struct OwnerWitness {
  explicit OwnerWitness(bool& destroyed) : destroyed(destroyed) {}
  ~OwnerWitness() {
    EXPECT_EQ(loader_state().closes, 0U);
    destroyed = true;
  }
  bool& destroyed;
};
static_assert(!std::is_copy_assignable_v<RDMAResourceOwner>);
static_assert(!std::is_move_assignable_v<RDMAResourceOwner>);

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, WrapperOwnerOutlivesBackendAndDropsBeforeLibrary) {
  bool destroyed = false;
  {
    RDMAResourceOwner owner{std::make_shared<OwnerWitness>(destroyed)};
    auto backend = make_verbs_backend(&channel, &cq, &owner.library_pin);
    ASSERT_TRUE(backend);
    backend->reset();
    EXPECT_EQ(loader_state().closes, 0U);
    EXPECT_FALSE(destroyed);
  }
  EXPECT_TRUE(destroyed);
  EXPECT_EQ(loader_state().closes, 1U);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, MissingSymbolKeepsAcquiredLibraryThroughOwnerCleanup) {
  bool destroyed = false;
  {
    RDMAResourceOwner owner{std::make_shared<OwnerWitness>(destroyed)};
    loader_state().missing_symbol = "ibv_ack_cq_events";
    auto backend = make_verbs_backend(&channel, &cq, &owner.library_pin);
    ASSERT_FALSE(backend);
    EXPECT_TRUE(owner.library_pin);
    EXPECT_EQ(loader_state().closes, 0U);
  }
  EXPECT_TRUE(destroyed);
  EXPECT_EQ(loader_state().closes, 1U);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, AllocationFailureKeepsAcquiredLibraryThroughOwnerCleanup) {
  bool destroyed = false;
  {
    RDMAResourceOwner owner{std::make_shared<OwnerWitness>(destroyed)};
    loader_state().fail_backend_allocation = true;
    EXPECT_THROW(make_verbs_backend(&channel, &cq, &owner.library_pin), std::bad_alloc);
    EXPECT_TRUE(owner.library_pin);
    EXPECT_EQ(loader_state().closes, 0U);
  }
  EXPECT_TRUE(destroyed);
  EXPECT_EQ(loader_state().closes, 1U);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, RepeatedBindReusesPinAndFailedReplacementPreservesIt) {
  bool destroyed = false;
  auto owner = std::make_unique<RDMAResourceOwner>(std::make_shared<OwnerWitness>(destroyed));
  {
    auto first = make_verbs_backend(&channel, &cq, &owner->library_pin);
    ASSERT_TRUE(first);
    const auto pin = owner->library_pin;
    loader_state().missing_library = true;
    auto second = make_verbs_backend(&channel, &cq, &owner->library_pin);
    ASSERT_TRUE(second);
    EXPECT_EQ(owner->library_pin, pin);
    EXPECT_EQ(loader_state().opens, 1U);
    auto rejected = make_verbs_backend(&channel, nullptr, &owner->library_pin);
    ASSERT_FALSE(rejected);
    EXPECT_EQ(owner->library_pin, pin);
    EXPECT_EQ(loader_state().closes, 0U);
  }
  // Replace the complete bundle; its old owner must die while its own library remains pinned.
  owner = std::make_unique<RDMAResourceOwner>();
  EXPECT_TRUE(destroyed);
  EXPECT_EQ(loader_state().closes, 1U);
}

// REQ: OPERATOR-085
TEST_F(RDMABackendLoader, ForkChildNeitherReusesNorUnloadsInheritedLibrary) {
  RDMAResourceOwner owner;
  auto backend = make_verbs_backend(&channel, &cq, &owner.library_pin);
  ASSERT_TRUE(backend);
  const auto child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    auto inherited = make_verbs_backend(&channel, &cq, &owner.library_pin);
    const bool rejected = !inherited && inherited.error().code == ErrorCode::kClosed;
    backend->reset();
    owner.library_pin.reset();
    ::_exit(rejected && loader_state().closes == 0U ? 0 : 1);
  }
  int status{};
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(loader_state().closes, 0U);
  backend->reset();
  owner.library_pin.reset();
  EXPECT_EQ(loader_state().closes, 1U);
}
}  // namespace holoscan::essential::detail
