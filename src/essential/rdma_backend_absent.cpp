/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>

#include "rdma_readiness_internal.hpp"

namespace holoscan::essential::detail {
expected<std::shared_ptr<RdmaBackend>, Error> make_verbs_backend(ibv_comp_channel*, ibv_cq*,
                                                                 std::shared_ptr<void>*) {
  return make_unexpected(Error{ErrorCode::kNotSupported, "RDMA_BACKEND_NOT_BUILT"});
}
}  // namespace holoscan::essential::detail
