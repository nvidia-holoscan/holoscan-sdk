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
#include "callback_backend.hpp"
#include "demo_options.hpp"
#include "demo_resources.hpp"

namespace {
using namespace holoscan;
class CallbackConsumer final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(2).sender_reference_capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &CallbackConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnNotified{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (backend_->activate() == 2U)
      context.request_completion();
    return {};
  }
  void stop() override { backend_->verify(); }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    try {
      backend_ = std::make_shared<readiness_demo::CallbackBackend>();
      return binding_.bind(context, [owner = backend_](essential::CallbackEmitter emitter) {
        return readiness_demo::CallbackBackend::install(owner, std::move(emitter));
      });
    } catch (...) {
      return LifecycleStatus::kFatalFailure;
    }
  }
  NotificationSource ready_;
  essential::CallbackNotificationBinding binding_;
  std::shared_ptr<readiness_demo::CallbackBackend> backend_;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = readiness_demo::parse_options(argc, argv);
    Graph graph{"native-callbacks"};
    auto op = graph.op<CallbackConsumer>("consumer");
    graph.partition("worker").add(op);
    auto plan = compile(graph, options.compile_options());
    readiness_demo::print_placement(plan, options);
    auto session = run_async(plan);
    // Detect a stalled demo; the following wait() joins cleanup.
    readiness_demo::require(session.wait_for(std::chrono::seconds(5)), "callback run timed out");
    session.wait();
    if (session.termination() != RunTermination::kRequestedCompleted)
      std::cerr << format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
    readiness_demo::require(session.termination() == RunTermination::kRequestedCompleted,
                            "callback run failed; inspect session diagnostics");
    std::cout << "callback_notifications: accepted=2 activations=2 foreign_producer=1 drained=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
