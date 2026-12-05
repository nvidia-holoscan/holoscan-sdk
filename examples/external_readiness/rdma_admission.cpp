/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <string>

#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/rdma_readiness.hpp>
#include "demo_options.hpp"
#include "demo_resources.hpp"

namespace {
using namespace holoscan;
class CompletionConsumer final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "completions").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &CompletionConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    // A hardware consumer retrieves CQEs here, after native event acknowledgment/rearm.
    return make_unexpected(Error{ErrorCode::kProtocolError, "ABSENT_CHANNEL_REACHED_COMPUTE"});
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    // This probe deliberately supplies an absent pair. A real module supplies its own stable
    // ibv_comp_channel/ibv_cq, already configured nonblocking, and retains them through teardown.
    return binding_.bind(context, essential::borrow_rdma_completion(nullptr, nullptr));
  }
  DoorbellSource ready_;
  essential::RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2U}};
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = readiness_demo::parse_options(argc, argv);
    Graph graph{"rdma-admission"};
    auto op = graph.op<CompletionConsumer>("consumer");
    graph.partition("worker").add(op);
    auto plan = compile(graph, options.compile_options());
    readiness_demo::print_placement(plan, options);
    auto session = run_async(plan);
    // Detect a stalled demo; the following wait() joins cleanup.
    readiness_demo::require(session.wait_for(std::chrono::seconds(5)), "RDMA admission timed out");
    session.wait();
    const auto report = format_diagnostics(session.diagnostics(), plan.graph());
    const std::string expected = HAS_IBVERBS ? "kInvalidArgument" : "RDMA_BACKEND_NOT_BUILT";
    const bool expected_failure = session.termination() == RunTermination::kFailed &&
                                  report.find(expected) != std::string::npos;
    if (!expected_failure)
      std::cerr << report << '\n';
    readiness_demo::require(expected_failure,
                            "RDMA admission did not report its expected typed outcome");
    std::cout << "rdma_admission: " << expected << " joined=1 hardware_events=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
