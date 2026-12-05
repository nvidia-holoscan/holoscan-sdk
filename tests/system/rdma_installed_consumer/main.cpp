/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/rdma_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <iostream>
#include <string>

namespace {
class Consumer final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(holoscan::LifecycleStage::kArm, &Consumer::arm);
  }
  holoscan::Contract contract() const override {
    return holoscan::Contract{}.trigger(holoscan::OnDoorbell{ready_});
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kProtocolError, "INVALID_PAIR_REACHED_COMPUTE"});
  }

 private:
  holoscan::LifecycleStatus arm(holoscan::LifecycleContext& context) noexcept {
    return binding_.bind(context, holoscan::essential::borrow_rdma_completion(nullptr, nullptr));
  }
  holoscan::DoorbellSource ready_;
  holoscan::essential::RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2U}};
};
}  // namespace

// REQ: OPERATOR-083
// REQ: OPERATOR-090
int main() {
  holoscan::Graph graph{"installed-rdma"};
  graph.op<Consumer>("consumer");
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  auto plan = holoscan::compile(graph);
  if (!plan.ok())
    return 1;
  auto session = holoscan::run_async(plan);
  if (!session.wait_for(std::chrono::seconds{5})) {
    session.request_stop();
    return 2;
  }
  session.wait();
  const auto report = holoscan::format_diagnostics(session.diagnostics(), plan.graph());
  std::cout << report << '\n';
  const std::string expected = HAS_IBVERBS ? "kInvalidArgument" : "kNotSupported";
  return session.termination() == holoscan::RunTermination::kFailed &&
                 report.find(expected) != std::string::npos
             ? 0
             : 3;
}
