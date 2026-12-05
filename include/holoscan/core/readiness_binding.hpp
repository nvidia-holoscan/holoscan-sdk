/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>

namespace holoscan {

/// @brief Select the authority that supplies one run attachment before configure.
enum class BindingSupply : std::uint8_t {
  kExternalRequired = 0,          ///< Exactly one external attachment is required.
  kOperator = 1,                  ///< Only the Operator may attach the source.
  kExternalOrOperatorDefault = 2  ///< An external attachment replaces the declared default.
};

/// @brief Report the resolved authority without changing it during a run.
enum class BindingOrigin : std::uint8_t { kExternal = 0, kOperator = 1 };

/// @brief Identify the closed native binding families recorded in a Plan.
enum class ReadinessBindingFamily : std::uint8_t {
  kNone = 0,      ///< No concrete binding was declared.
  kFD = 1,        ///< Level-readable descriptor observation.
  kCallback = 2,  ///< Managed counted callback notification.
  kRDMA = 3,      ///< Native RDMA completion notification.
  kCondition = 4  ///< Native Boolean observation.
};

/// @brief Own cold binding facts only; no native handle or owner is serialized.
struct ReadinessBindingDeclaration {
  ReadinessBindingFamily family{ReadinessBindingFamily::kNone};  ///< Concrete family, if declared.
  BindingSupply supply{BindingSupply::kOperator};                ///< Attachment authority.
  bool fail_on_hangup{};                                         ///< FD hangup fails this source.
  std::string resource;  ///< Associated owner-local resource slot, or empty.
  std::uint32_t
      rdma_acknowledgement_batch_size{};  ///< Frozen finite RDMA event batch; zero otherwise.
  bool fd_nonblocking_operations{};  ///< FD consumption uses independently nonblocking operations.
  friend bool operator==(const ReadinessBindingDeclaration&,
                         const ReadinessBindingDeclaration&) = default;
};

}  // namespace holoscan
