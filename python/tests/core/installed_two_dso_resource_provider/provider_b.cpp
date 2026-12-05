/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/python/resource_binding.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "declarations.hpp"

namespace installed_two_dso {
namespace {
using namespace holoscan;
using namespace std::chrono_literals;

struct Control {
  std::shared_ptr<State> state;
  Declarations active;
  Recipe recipe;
  Mode mode;
  std::shared_ptr<Device> alias;
};

class ProbeOperator final : public Operator<> {
 public:
  explicit ProbeOperator(std::shared_ptr<Control> control) : control_(std::move(control)) {}
  void setup(OperatorSpec& spec) override {
    control_->active.setup(spec, resource_, ready_, binding_, control_->recipe, control_->mode);
    spec.lifecycle().stage(LifecycleStage::kArm, &ProbeOperator::arm);
  }
  Contract contract() const override {
    return control_->active.contract(resource_, ready_, control_->recipe, control_->mode);
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++control_->state->computes;
    const auto* mixin = static_cast<const ReadinessMixin*>(owner_.get());
    control_->state->computed_receiver = reinterpret_cast<std::uintptr_t>(mixin);
    control_->state->computed_sentinel = mixin->sentinel();
    if (!owner_->in_use() || owner_->closed())
      return make_unexpected(Error{ErrorCode::kFailure, "F2D_COMPUTE_OWNER"});
    if (control_->mode == Mode::kGroupedFD) {
      auto consumed = owner_->consume();
      if (!consumed)
        return consumed;
    }
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto selected = context.resource(resource_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = *selected;
    control_->alias = owner_;
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<Control> control_;
  mutable ResourceSlot<Device> resource_;
  mutable ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<Device> owner_;
};

struct Result {
  bool plan_ok{};
  bool terminal_within_bound{};
  int termination{-1};
  std::string plan_json;
  std::vector<std::string> tokens;
  std::vector<std::string> causes;
  std::vector<std::string> paths;
  std::vector<unsigned> declaration_counts;
  bool retained_alias_closed{};
  bool retained_alias_leased{};
  std::shared_ptr<State> state;
};

void record_declarations(Result& result, const Declarations& a, const Declarations& b) {
  result.declaration_counts.insert(
      result.declaration_counts.end(),
      {a.setup_count(), a.contract_count(), b.setup_count(), b.contract_count()});
}

Result run_history(const Provider& provider, bool author_a, bool compile_a, bool run_a, Mode mode,
                   int mutation, bool mutate_at_compile, std::uint64_t sentinel) {
  const auto b = local_declarations();
  const auto a = provider.declarations;
  auto control = std::make_shared<Control>();
  control->state = std::make_shared<State>(sentinel);
  control->active = author_a ? a : b;
  control->recipe = provider.canonical;
  control->mode = mode;
  provider.select_state(control->state);
  const Recipe changed = mutation == 1   ? provider.different_create
                         : mutation == 2 ? provider.different_release
                         : mutation == 3 ? provider.different_member
                                         : provider.canonical;
  Result result;
  result.state = control->state;
  record_declarations(result, a, b);
  {
    Graph graph{"installed-two-dso"};
    graph.op<ProbeOperator>("device", control);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    record_declarations(result, a, b);
    control->active = compile_a ? a : b;
    if (mutate_at_compile)
      control->recipe = changed;
    auto plan = compile(graph);
    result.plan_ok = plan.ok();
    result.plan_json = plan.json();
    record_declarations(result, a, b);
    if (!plan.ok()) {
      for (const auto& diagnostic : plan.diagnostics()) {
        result.tokens.emplace_back(diagnostic.token);
        result.causes.push_back(diagnostic.detail ? diagnostic.detail->error.message : "");
        result.paths.push_back(diagnostic.detail ? diagnostic.detail->operator_path : "");
      }
    }
    if (plan.ok()) {
      control->active = run_a ? a : b;
      if (!mutate_at_compile)
        control->recipe = changed;
      auto session = run_async(plan);
      result.terminal_within_bound = session.wait_for(5s);
      if (!result.terminal_within_bound)
        session.request_stop();
      session.wait();
      result.termination = static_cast<int>(session.termination());
      for (const auto& diagnostic : session.diagnostics()) {
        result.tokens.emplace_back(diagnostic.token);
        result.causes.push_back(diagnostic.detail ? diagnostic.detail->error.message : "");
        result.paths.push_back(diagnostic.detail ? diagnostic.detail->operator_path : "");
      }
    }
    record_declarations(result, a, b);
  }
  if (control->alias) {
    result.retained_alias_closed = control->alias->closed();
    result.retained_alias_leased = control->alias->in_use();
    control->alias.reset();
  }
  return result;
}

const Provider& checked_provider(nanobind::handle capsule) {
  if (PyCapsule_IsValid(capsule.ptr(), kProviderCapsule) == 0)
    throw nanobind::type_error("F2D_PROVIDER_CAPSULE_INVALID");
  return *static_cast<const Provider*>(PyCapsule_GetPointer(capsule.ptr(), kProviderCapsule));
}

nanobind::dict state_snapshot(const State& state) {
  namespace nb = nanobind;
  nb::dict row;
  row["creates"] = state.creates.load();
  row["releases"] = state.releases.load();
  row["destroys"] = state.destroys.load();
  row["samples"] = state.samples.load();
  row["computes"] = state.computes.load();
  row["consumes"] = state.consumes.load();
  row["fd_getters"] = state.fd_getters.load();
  row["released_while_leased"] = state.released_while_leased.load();
  row["complete_receiver"] = state.complete_receiver.load();
  row["evaluated_receiver"] = state.evaluated_receiver.load();
  row["computed_receiver"] = state.computed_receiver.load();
  row["evaluated_sentinel"] = state.evaluated_sentinel.load();
  row["computed_sentinel"] = state.computed_sentinel.load();
  row["sentinel"] = state.sentinel;
  return row;
}
}  // namespace

NB_MODULE(installed_provider_b, module) {
  namespace nb = nanobind;
  nb::class_<State>(module, "FixtureState").def("snapshot", &state_snapshot);
  module.def(
      "exercise",
      [](nb::handle capsule,
         bool author_a,
         bool compile_a,
         bool run_a,
         bool condition_mode,
         int mutation,
         bool mutate_at_compile,
         std::uint64_t sentinel) {
        const auto& api = checked_provider(capsule);
        Result result;
        {
          const nb::gil_scoped_release release;
          result = run_history(api,
                               author_a,
                               compile_a,
                               run_a,
                               condition_mode ? Mode::kCondition : Mode::kGroupedFD,
                               mutation,
                               mutate_at_compile,
                               sentinel);
        }
        nb::dict row = state_snapshot(*result.state);
        row["plan_ok"] = result.plan_ok;
        row["plan_json"] = result.plan_json;
        row["terminal_within_bound"] = result.terminal_within_bound;
        row["termination"] = result.termination;
        row["tokens"] = nb::cast(result.tokens);
        row["causes"] = nb::cast(result.causes);
        row["paths"] = nb::cast(result.paths);
        row["declaration_counts"] = nb::cast(result.declaration_counts);
        row["retained_alias_closed"] = result.retained_alias_closed;
        row["retained_alias_leased"] = result.retained_alias_leased;
        row["a_setup_address"] = reinterpret_cast<std::uintptr_t>(api.declarations.setup);
        row["b_setup_address"] = reinterpret_cast<std::uintptr_t>(local_declarations().setup);
        row["a_contract_address"] = reinterpret_cast<std::uintptr_t>(api.declarations.contract);
        row["b_contract_address"] = reinterpret_cast<std::uintptr_t>(local_declarations().contract);
        return row;
      });
  module.def("prepare_lifetime", [](nb::handle capsule, std::uint64_t sentinel) {
    auto state = std::make_shared<State>(sentinel);
    checked_provider(capsule).select_state(state);
    return state;
  });
  module.def("resource_condition", [](nb::handle capsule, nb::handle slot) {
    return holoscan::python::resource_condition<Device>(
        slot,
        "ready",
        checked_provider(capsule).canonical.ready,
        ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms});
  });
}
}  // namespace installed_two_dso
