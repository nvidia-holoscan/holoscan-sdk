/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holomq/wait_trigger.hpp>

#include <utility>

namespace holomq {

WaitTriggerAttachment::WaitTriggerAttachment(std::shared_ptr<WaitTrigger> trigger,
                                             std::function<void()> detach_fn) noexcept
    : trigger_(std::move(trigger)), detach_fn_(std::move(detach_fn)) {}

WaitTriggerAttachment::WaitTriggerAttachment(WaitTriggerAttachment&& other) noexcept
    : trigger_(std::move(other.trigger_)), detach_fn_(std::move(other.detach_fn_)) {
  other.trigger_ = nullptr;
  other.detach_fn_ = nullptr;
}

WaitTriggerAttachment& WaitTriggerAttachment::operator=(WaitTriggerAttachment&& other) noexcept {
  if (this != &other) {
    if (detach_fn_) {
      detach_fn_();
    }
    trigger_ = std::move(other.trigger_);
    detach_fn_ = std::move(other.detach_fn_);
    other.trigger_ = nullptr;
    other.detach_fn_ = nullptr;
  }
  return *this;
}

WaitTriggerAttachment::~WaitTriggerAttachment() {
  if (detach_fn_) {
    detach_fn_();
  }
}

}  // namespace holomq
