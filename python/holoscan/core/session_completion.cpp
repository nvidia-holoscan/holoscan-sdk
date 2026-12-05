/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "session_completion.hpp"

#include <memory>

#include "../../../src/channel/process_identity.hpp"
#include "../../../src/runtime/runtime_callback_context.hpp"
#include "session_registry.hpp"

#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <sys/eventfd.h>
#include <unistd.h>
#endif

namespace holoscan::python::detail {

namespace {
std::atomic<RunSessionReaper::RetirementNotifier>& retirement_notifier() noexcept {
  static constinit std::atomic<RunSessionReaper::RetirementNotifier> notifier{nullptr};
  return notifier;
}
}  // namespace

/// Process-lifetime control worker. Only terminal runs enter its intrusive queue, so a passive
/// wait on an active run cannot occupy the worker. No observation or compute runs here.
class SessionJoinCoordinator {
 public:
  SessionJoinCoordinator() : owner(channel_internal::current_process_identity()) {
    std::thread worker{[this] { run(); }};
    worker.detach();
  }

  void enqueue(std::shared_ptr<SessionCompletion> completion) noexcept {
    {
      const std::lock_guard lock(mutex_);
      if (tail_) {
        tail_->next_ = completion;
      } else {
        head_ = completion;
      }
      tail_ = std::move(completion);
      ++pending_;
    }
    ready_.notify_one();
  }

  void drain() {
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return pending_ == 0 && notifications_in_flight_ == 0; });
  }

  void destroy_retired() noexcept {
    std::shared_ptr<SessionCompletion> retired;
    {
      const std::lock_guard lock(mutex_);
      retired = std::move(retired_);
    }
    // Destruction can reenter the interpreter. Hold no coordinator lock and avoid recursive
    // shared_ptr-chain destruction when a closed event loop has accumulated completed runs.
    while (retired) {
      auto next = std::move(retired->next_);
      if (retired->node_->joined.load(std::memory_order_acquire)) {
        retired->node_->language_state.reset();
      }
      retired.reset();
      retired = std::move(next);
    }
  }

  void set_notifier(RunSessionReaper::RetirementNotifier notifier) noexcept {
    const std::lock_guard lock(mutex_);
    retirement_notifier().store(notifier, std::memory_order_release);
  }

  const std::uint64_t owner;

 private:
  void run() noexcept {
    for (;;) {
      std::shared_ptr<SessionCompletion> completion;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return head_ != nullptr; });
        completion = std::move(head_);
        head_ = std::move(completion->next_);
        if (!head_) {
          tail_.reset();
        }
      }
      try {
        completion->node_->session.wait();
        completion->node_->joined.store(true, std::memory_order_release);
      } catch (...) {
        completion->failure_ = std::current_exception();
      }
      RunSessionReaper::RetirementNotifier notifier{};
      {
        const std::lock_guard lock(mutex_);
        completion->next_ = std::move(retired_);
        retired_ = std::move(completion);
        // Transfer the worker's last reference before publishing completion. A GIL-owning
        // result/drain entry cannot reclaim this record until the lock is released, including
        // its descriptor: the write cannot race close and reuse of the descriptor number.
        retired_->completed_.store(true, std::memory_order_release);
#if defined(__linux__)
        const std::uint64_t one = 1;
        while (::write(retired_->descriptor_, &one, sizeof(one)) < 0 && errno == EINTR) {
        }
#endif
        notifier = retirement_notifier().load(std::memory_order_acquire);
        if (notifier != nullptr) {
          ++notifications_in_flight_;
        }
        --pending_;
      }
      idle_.notify_all();
      if (notifier != nullptr) {
        notifier();
        {
          const std::lock_guard lock(mutex_);
          --notifications_in_flight_;
        }
        idle_.notify_all();
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable idle_;
  std::shared_ptr<SessionCompletion> head_;
  std::shared_ptr<SessionCompletion> tail_;
  std::shared_ptr<SessionCompletion> retired_;
  std::size_t pending_{};
  std::size_t notifications_in_flight_{};
};

namespace {
// Creation and pointer replacement require the GIL. Shutdown reads without it only after closing
// admission; no creator can then replace this process's coordinator. Test PID before any mutex.
SessionJoinCoordinator*& current_coordinator() {
  static SessionJoinCoordinator* value{};
  return value;
}
}  // namespace

SessionCompletion::SessionCompletion(std::shared_ptr<RunSessionReaper::Node> node,
                                     SessionJoinCoordinator& coordinator, int descriptor)
    : node_(std::move(node)), coordinator_(coordinator), descriptor_(descriptor) {}

SessionCompletion::~SessionCompletion() {
  // Never retry close after EINTR: on Linux the number may already name another file.
#if defined(__linux__)
  static_cast<void>(::close(descriptor_));
#endif
}

std::shared_ptr<SessionCompletion> SessionCompletion::create(
    const std::shared_ptr<RunSessionReaper::Node>& node) {
#if defined(__linux__)
  ProcessRunRegistry::current().require_open();
  auto*& coordinator = current_coordinator();
  if (coordinator == nullptr ||
      coordinator->owner != channel_internal::current_process_identity()) {
    coordinator = new SessionJoinCoordinator;
  }
  const int descriptor = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (descriptor < 0) {
    throw RuntimeError{Error{ErrorCode::kResourceExhausted, "PYTHON_SESSION_COMPLETION_FD_FAILED"}};
  }
  std::unique_ptr<SessionCompletion> owned;
  try {
    owned.reset(new SessionCompletion{node, *coordinator, descriptor});
  } catch (...) {
    static_cast<void>(::close(descriptor));
    throw;
  }
  std::shared_ptr<SessionCompletion> result{std::move(owned)};
  if (auto observed = holoscan::detail::observe_session_terminal(node->session, result);
      !observed) {
    throw RuntimeError{std::move(observed).error()};
  }
  return result;
#else
  static_cast<void>(node);
  throw RuntimeError{Error{ErrorCode::kNotSupported, "PYTHON_ASYNC_SESSION_REQUIRES_LINUX"}};
#endif
}

void SessionCompletion::result() const {
  if (coordinator_.owner != channel_internal::current_process_identity()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_RUN_SESSION_FORKED_PROCESS"}};
  }
  if (!completed()) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_SESSION_JOIN_PENDING"}};
  }
  destroy_retired();
  if (failure_) {
    std::rethrow_exception(failure_);
  }
  if (!holoscan::detail::runtime_callback_context_restricted()) {
    node_->language_state.reset();
  }
}

void SessionCompletion::destroy_retired() noexcept {
  if (holoscan::detail::runtime_callback_context_restricted()) {
    return;
  }
  auto* coordinator = current_coordinator();
  if (coordinator != nullptr &&
      coordinator->owner == channel_internal::current_process_identity()) {
    coordinator->destroy_retired();
  }
}

void SessionCompletion::set_retirement_notifier(
    RunSessionReaper::RetirementNotifier notifier) noexcept {
  auto* coordinator = current_coordinator();
  if (coordinator != nullptr &&
      coordinator->owner == channel_internal::current_process_identity()) {
    coordinator->set_notifier(notifier);
  } else {
    retirement_notifier().store(notifier, std::memory_order_release);
  }
}

void SessionCompletion::terminal_ready() noexcept {
  coordinator_.enqueue(weak_from_this().lock());
}

void SessionCompletion::drain_existing() {
  auto* coordinator = current_coordinator();
  if (coordinator != nullptr &&
      coordinator->owner == channel_internal::current_process_identity()) {
    coordinator->drain();
  }
}

}  // namespace holoscan::python::detail
