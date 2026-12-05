/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <memory>
#include <utility>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include "demo_options.hpp"
#include "demo_resources.hpp"

namespace {
using namespace holoscan;
using readiness_demo::PipeBurst;
class PipeReader final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(pipe_, "pipe", BindingSupply::kExternalRequired);
    binding_.declare(spec, ready_, "ready", pipe_);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &PipeReader::configure);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (const auto record = owner_->consume(); record && *record == PipeBurst::kRecords)
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    auto selected = context.resource(pipe_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = *selected;
    return LifecycleStatus::kOk;
  }
  ResourceSlot<PipeBurst> pipe_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<PipeBurst> owner_;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = readiness_demo::parse_options(argc, argv);
    Graph graph{"fd-wait-modes"};
    const auto op = graph.op<PipeReader>("reader");
    graph.partition("worker").add(op);
    auto plan = compile(graph, options.compile_options());
    readiness_demo::print_placement(plan, options);
    auto owner = std::make_shared<PipeBurst>();
    RunBindings bindings;
    auto bound =
        essential::bind_resource_fd(bindings, select_resource<PipeBurst>(op, "pipe"), owner);
    if (!bound)
      throw RuntimeError(bound.error());
    auto session = run_async(plan, std::move(bindings));
    // Detect a stalled demo; the following wait() joins cleanup.
    readiness_demo::require(session.wait_for(std::chrono::seconds(5)), "FD run timed out");
    session.wait();
    if (session.termination() != RunTermination::kRequestedCompleted)
      std::cerr << format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
    readiness_demo::require(session.termination() == RunTermination::kRequestedCompleted,
                            "FD run failed; inspect session diagnostics");
    readiness_demo::require(owner->consumed() == PipeBurst::kRecords && !owner->in_use(),
                            "records or resource cleanup incomplete");
    std::cout << "fd_wait_modes: records=8 ordered=1 compute_thread=" << owner->compute_thread()
              << " observer=partition-owner native_fd_poll=nonconsuming\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
