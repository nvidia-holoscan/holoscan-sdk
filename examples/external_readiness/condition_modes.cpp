/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include "demo_options.hpp"
#include "demo_resources.hpp"

namespace {
using namespace holoscan;
using readiness_demo::SampledWork;
// Compile-time variants keep the frozen declaration and every reconstructed Operator identical.
template <bool Backlog, ConditionFiring Firing, bool Busy>
class ConditionReader final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(work_, "work", BindingSupply::kExternalRequired);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ConditionReader::configure);
  }
  Contract contract() const override {
    const ConditionOptions options{
        .poll_period = Busy ? std::nullopt
                            : std::optional<std::chrono::nanoseconds>{std::chrono::milliseconds(1)},
        .invocation_budget = std::chrono::milliseconds(100)};
    return Contract{}.trigger(
        OnCondition{condition("ready", work_, &SampledWork::ready, options), Firing});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto count = owner_->activate();
    if ((!Backlog && count == 2) ||
        (Backlog && Firing == ConditionFiring::kLevelTriggered && count == 3))
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    auto selected = context.resource(work_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = *selected;
    return LifecycleStatus::kOk;
  }
  ResourceSlot<SampledWork> work_;
  std::shared_ptr<SampledWork> owner_;
};

template <bool Backlog, ConditionFiring Firing, bool Busy>
void demonstrate(const readiness_demo::Options& options) {
  Graph graph{"condition-modes"};
  const auto op = graph.op<ConditionReader<Backlog, Firing, Busy>>("consumer");
  graph.partition("worker").add(op);
  auto plan = compile(graph, options.compile_options());
  readiness_demo::print_placement(plan, options);
  auto owner = std::make_shared<SampledWork>(Backlog);
  RunBindings bindings;
  auto bound = bind_resource(bindings, select_resource<SampledWork>(op, "work"), owner);
  if (!bound)
    throw RuntimeError(bound.error());
  auto session = run_async(plan, std::move(bindings));
  constexpr bool rising = Firing == ConditionFiring::kRisingEdge;
  if constexpr (rising) {
    readiness_demo::require(owner->wait_held(), "held-true observation checkpoint timed out");
    readiness_demo::require(owner->activations() == 1, "held true fabricated an edge");
    if constexpr (Backlog) {
      readiness_demo::require(owner->remaining() == 2, "rising backlog should leave two items");
      session.request_stop();
    } else {
      owner->set_status(false);
      readiness_demo::require(owner->wait_false(), "false observation checkpoint timed out");
      owner->set_status(true);
    }
  }
  // Detect a stalled demo; the following wait() joins cleanup.
  readiness_demo::require(session.wait_for(std::chrono::seconds(5)), "Condition run timed out");
  session.wait();
  const auto expected =
      Backlog && rising ? RunTermination::kStopped : RunTermination::kRequestedCompleted;
  if (session.termination() != expected)
    std::cerr << format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
  readiness_demo::require(session.termination() == expected, "unexpected Condition termination");
  readiness_demo::require(owner->activations() == (Backlog ? (rising ? 1U : 3U) : 2U),
                          "activation count differs from firing contract");
  readiness_demo::require(!owner->in_use(), "resource lease survived joining");
  std::cout << "condition_modes: source=" << (Backlog ? "backlog" : "status")
            << " firing=" << (rising ? "rising" : "level")
            << " evaluations=" << owner->evaluations() << " activations=" << owner->activations()
            << " remaining=" << (Backlog ? owner->remaining() : 0U) << " same_owner=1"
            << (rising && !Backlog ? " phases=true,held,false,true" : "") << '\n';
}
template <bool Busy>
void demonstrate_all(const readiness_demo::Options& options) {
  demonstrate<false, ConditionFiring::kRisingEdge, Busy>(options);
  demonstrate<false, ConditionFiring::kLevelTriggered, Busy>(options);
  demonstrate<true, ConditionFiring::kRisingEdge, Busy>(options);
  demonstrate<true, ConditionFiring::kLevelTriggered, Busy>(options);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = readiness_demo::parse_options(argc, argv);
    if (options.busy())
      demonstrate_all<true>(options);
    else
      demonstrate_all<false>(options);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
