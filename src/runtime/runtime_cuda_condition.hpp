// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string_view>

#include "../core/run_bindings_internal.hpp"

namespace holoscan::detail {
struct RuntimeOperatorInstance;
class RuntimeCudaExecutionTestControl;

[[nodiscard]] Error cuda_condition_protocol_error(std::string_view name) noexcept;
[[nodiscard]] Error cuda_condition_error(std::string_view name, std::uint32_t error);
[[nodiscard]] expected<std::shared_ptr<RunReadinessAttachment>, Error>
make_cuda_condition_attachment(const RuntimeOperatorInstance& owner,
                               std::shared_ptr<RuntimeCudaExecutionTestControl> test_control = {});
}  // namespace holoscan::detail
