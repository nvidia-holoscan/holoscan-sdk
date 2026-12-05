/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan {
class ManualTensorPublisher;
class Tensor;
template <typename T>
class ChannelPublisher;

namespace channel_internal {
class TensorSchemaPayloadPublisher;

// Source-private capability bound only to a concrete native Tensor transport publisher. An attempt
// loans and drops a transport envelope without sending it. Success reports an attempted entry into
// transport reclamation, not that a retained Tensor or physical allocation became reusable.
struct TensorPublisherMaintenance {
  void* state{};
  expected<void, Error> (*attempt)(void*) noexcept {};
  bool needs_cuda_context{};

  [[nodiscard]] explicit operator bool() const noexcept {
    return state != nullptr && attempt != nullptr;
  }
};

[[nodiscard]] HOLOSCAN_CORE_EXPORT TensorPublisherMaintenance
bind_tensor_publisher_maintenance(ManualTensorPublisher& publisher) noexcept;
[[nodiscard]] HOLOSCAN_CORE_EXPORT TensorPublisherMaintenance
bind_tensor_publisher_maintenance(ChannelPublisher<Tensor>& publisher) noexcept;
[[nodiscard]] HOLOSCAN_CORE_EXPORT TensorPublisherMaintenance
bind_tensor_publisher_maintenance(TensorSchemaPayloadPublisher& publisher) noexcept;

}  // namespace channel_internal
}  // namespace holoscan
