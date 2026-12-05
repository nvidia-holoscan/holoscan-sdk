/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <unistd.h>
#include <cstdlib>
#include <thread>

#include "rdma_verbs_fixture.hpp"

namespace {
struct UnloadWitness {
  UnloadWitness() {
    if (const char* value = std::getenv("HOLOSCAN_TEST_RDMA_LIFETIME_FD"))
      descriptor = std::atoi(value);
  }
  ~UnloadWitness() {
    if (descriptor >= 0 && process == ::getpid()) {
      const char event = 'L';
      [[maybe_unused]] const auto written = ::write(descriptor, &event, 1U);
    }
  }
  const pid_t process{::getpid()};
  int descriptor{-1};
};
const UnloadWitness witness;
}  // namespace

extern "C" int ibv_get_cq_event(ibv_comp_channel* channel, ibv_cq** cq, void** context) {
  auto& state = *static_cast<holoscan::test::RDMAFixtureChannel*>(channel)->state;
  char value{};
  if (::read(channel->fd, &value, 1U) != 1)
    return -1;
  state.observing_thread = std::this_thread::get_id();
  *cq = &state.cq;
  *context = state.cq.cq_context;
  return 0;
}
extern "C" void ibv_ack_cq_events(ibv_cq* cq, unsigned nevents) {
  auto& state = *static_cast<holoscan::test::RDMAFixtureState*>(cq->cq_context);
  state.acknowledgments += nevents;
}
