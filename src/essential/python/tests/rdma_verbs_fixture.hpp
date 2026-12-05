/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <infiniband/verbs.h>
#include <thread>

namespace holoscan::test {
struct RDMAFixtureState;
struct RDMAFixtureChannel : ibv_comp_channel {
  RDMAFixtureState* state{};
};
struct RDMAFixtureState {
  ibv_context context{};
  RDMAFixtureChannel channel{};
  ibv_cq cq{};
  std::thread::id observing_thread;
  unsigned acknowledgments{}, rearms{}, application_cqe_polls{};
};
}  // namespace holoscan::test
