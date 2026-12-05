/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/resolved_defaults.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compile_test_graph.hpp"

namespace holoscan {
namespace {

std::string clock_diagnostic_text(const ExecutionPlan& plan, std::string_view token) {
  const auto found = std::ranges::find(plan.diagnostics(), token, &Diagnostic::token);
  EXPECT_NE(found, plan.diagnostics().end());
  return found == plan.diagnostics().end() ? std::string{}
                                           : format_diagnostic(*found, plan.graph());
}

class DefaultClockSource : public Operator<> {
 public:
  explicit DefaultClockSource(std::uint64_t limit = 3U, ClockKey key = {})
      : limit_(limit), key_(std::move(key)) {}
  void setup(OperatorSpec& spec) override { spec.output(out); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{10}, .clock = key_})
        .complete_after(ComputeCalls{.limit = limit_});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return out.emit(++next_); }
  Output<std::uint32_t> out{"out"};

 private:
  std::uint64_t limit_;
  ClockKey key_;
  std::uint32_t next_{};
};

class DefaultClockSink : public Operator<> {
 public:
  explicit DefaultClockSink(std::shared_ptr<std::vector<std::uint32_t>> values)
      : values_(std::move(values)) {}
  void setup(OperatorSpec& spec) override { spec.input(in); }
  expected<void, Error> compute(ExecutionContext&) override {
    HOLOSCAN_TRY(const auto value, in.receive_data());
    values_->push_back(value);
    return {};
  }
  Input<std::uint32_t> in{"in"};

 private:
  std::shared_ptr<std::vector<std::uint32_t>> values_;
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, RecordsPolicyWithoutMutatingAuthoringAndReconstructsAfterGraphRelease) {
  ExecutionPlan plan;
  auto values = std::make_shared<std::vector<std::uint32_t>>();
  {
    Graph graph{"automatic-clock"};
    const auto source = graph.op<DefaultClockSource>("source");
    const auto sink = graph.op<DefaultClockSink>("sink", values);
    graph.add_flow(source->out, sink->in);
    plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    EXPECT_TRUE(graph.view().clocks().empty());
    EXPECT_TRUE(graph.default_clock().is_default());
    EXPECT_EQ(plan.digest(), compile(graph).digest());
  }
  const auto clocks = plan.clock_catalog();
  ASSERT_EQ(clocks.clocks.size(), 1U);
  EXPECT_EQ(clocks.clocks.front().origin, ClockOrigin::kCoreSynthesized);
  EXPECT_EQ(clocks.clocks.front().key.name(), "holoscan.default_realtime");
  EXPECT_TRUE(clocks.clocks.front().is_default);
  EXPECT_TRUE(clocks.clocks.front().independent_progress);
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);
  EXPECT_NE(format_resolved_defaults(*report).find("origin=core_synthesized"), std::string::npos);
  auto session = run_and_wait(plan);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(*values, (std::vector<std::uint32_t>{1U, 2U, 3U}));
}

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ExplicitSelectionAndAmbiguityRemainAuthoritative) {
  Graph manual{"manual"};
  const auto key = test::add_compile_test_default_clock(manual);
  (void)manual.op<DefaultClockSource>("source", 0U);
  const auto plan = compile(manual);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto catalog = plan.clock_catalog();
  ASSERT_EQ(catalog.clocks.size(), 1U);
  EXPECT_EQ(catalog.clocks.front().key, key);
  EXPECT_EQ(catalog.clocks.front().origin, ClockOrigin::kAuthored);
  EXPECT_FALSE(catalog.clocks.front().independent_progress);
  auto session = run_and_wait(plan);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);

  Graph unselected{"unselected"};
  (void)unselected.add_clock<RealtimeClock>("explicit");
  (void)unselected.op<DefaultClockSource>("source");
  const auto rejected = compile(unselected);
  EXPECT_FALSE(rejected.ok());
  EXPECT_TRUE(test::has_diagnostic(rejected, "TEMPORAL_CLOCK_UNDECLARED"));
  ASSERT_EQ(rejected.clock_catalog().clocks.size(), 1U);
  EXPECT_EQ(rejected.clock_catalog().clocks.front().origin, ClockOrigin::kAuthored);

  Graph named{"named"};
  (void)named.op<DefaultClockSource>("source", 1U, ClockKey::named("missing"));
  const auto missing = compile(named);
  EXPECT_FALSE(missing.ok());
  EXPECT_TRUE(test::has_diagnostic(missing, "TEMPORAL_CLOCK_UNDECLARED"));
  EXPECT_TRUE(missing.clock_catalog().clocks.empty());
}

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, NonStandardAndTightenedRootScopesRequireExplicitClocks) {
  for (const auto profile :
       {Profile::kRobotics, Profile::kRealTime, Profile::kRegulated, Profile::kResearch}) {
    Graph graph{"strict"};
    (void)graph.op<DefaultClockSource>("source");
    CompileOptions options;
    options.profile = profile;
    const auto plan = compile(graph, options);
    EXPECT_FALSE(plan.ok());
    EXPECT_TRUE(test::has_diagnostic(plan, "TEMPORAL_CLOCK_UNDECLARED"));
    EXPECT_TRUE(plan.clock_catalog().clocks.empty());
    EXPECT_NE(plan.json().find("compile profile "), std::string::npos);
  }
  Graph graph{"tightened"};
  (void)graph.op<DefaultClockSource>("standard", 0U);
  const auto source = graph.op<DefaultClockSource>("source");
  graph.region("strict").add(source).profile(Profile::kRealTime);
  const auto plan = compile(graph);
  EXPECT_TRUE(test::has_diagnostic(plan, "TEMPORAL_CLOCK_UNDECLARED"));
  EXPECT_TRUE(plan.clock_catalog().clocks.empty());
  EXPECT_NE(plan.json().find("automatic root clock disabled"), std::string::npos);
  EXPECT_NE(plan.json().find("strict"), std::string::npos);
  EXPECT_NE(plan.json().find("profile RealTime"), std::string::npos);
}

class DefaultReadinessClockOperator : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.readable_source(readable, "readable"); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnReadable{readable});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  ReadableSource readable;
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ReadinessOnlyUsesResolvedSnapshotAndHonorsExplicitClockPolicy) {
  Graph graph{"readiness-only"};
  (void)graph.op<DefaultReadinessClockOperator>("source");
  const auto automatic = compile(graph);
  ASSERT_TRUE(automatic.ok()) << automatic.json();
  ASSERT_EQ(automatic.clock_catalog().clocks.size(), 1U);
  EXPECT_EQ(automatic.clock_catalog().clocks.front().origin, ClockOrigin::kCoreSynthesized);
  ASSERT_EQ(automatic.readiness().size(), 1U);
  EXPECT_EQ(automatic.readiness().front().resolved_clock,
            automatic.clock_catalog().clocks.front().id);
  EXPECT_EQ(automatic.digest(), compile(graph).digest());
  const auto strict = compile(graph, CompileOptions{.require_explicit_clock = true});
  EXPECT_FALSE(strict.ok());
  EXPECT_TRUE(strict.clock_catalog().clocks.empty());
  EXPECT_NE(clock_diagnostic_text(strict, "READINESS_DEFAULT_CLOCK_UNDECLARED")
                .find("automatic root clock disabled: require_explicit_clock is set"),
            std::string::npos);
  for (const auto profile :
       {Profile::kRobotics, Profile::kRealTime, Profile::kRegulated, Profile::kResearch}) {
    const auto constrained = compile(graph, CompileOptions{.profile = profile});
    EXPECT_FALSE(constrained.ok());
    EXPECT_NE(clock_diagnostic_text(constrained, "READINESS_DEFAULT_CLOCK_UNDECLARED")
                  .find("automatic root clock disabled: compile profile "),
              std::string::npos);
  }
  const auto critical = graph.op<DefaultReadinessClockOperator>("critical");
  graph.region("bounded").add(critical).profile(Profile::kRealTime);
  const auto regional = compile(graph);
  EXPECT_FALSE(regional.ok());
  const auto regional_text = clock_diagnostic_text(regional, "READINESS_DEFAULT_CLOCK_UNDECLARED");
  EXPECT_NE(regional_text.find("region \"bounded\" with profile RealTime"), std::string::npos);

  graph.set_default_clock(graph.add_clock<RealtimeClock>("explicit"));
  const auto explicit_plan = compile(graph, CompileOptions{.require_explicit_clock = true});
  EXPECT_FALSE(test::has_diagnostic(explicit_plan, "READINESS_DEFAULT_CLOCK_UNDECLARED"));
}

class ReadinessWithoutChildClock : public Graph {
 protected:
  void compose() override { (void)op<DefaultReadinessClockOperator>("source"); }
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ReadinessChildFailureDoesNotClaimRootSynthesisWasDisabled) {
  Graph graph{"child-readiness"};
  (void)graph.embed<ReadinessWithoutChildClock>("child");
  const auto plan = compile(graph, CompileOptions{.require_explicit_clock = true});
  EXPECT_FALSE(plan.ok());
  const auto text = clock_diagnostic_text(plan, "READINESS_DEFAULT_CLOCK_UNDECLARED");
  EXPECT_EQ(text.find("automatic root clock disabled"), std::string::npos);
  EXPECT_NE(text.find("child/source"), std::string::npos);
}

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ReadinessUnselectedAuthoredClockDoesNotClaimSynthesisWasDisabled) {
  Graph graph{"unselected-readiness"};
  (void)graph.op<DefaultReadinessClockOperator>("source");
  (void)graph.add_clock<RealtimeClock>("unselected");
  const auto plan = compile(graph, CompileOptions{.require_explicit_clock = true});
  EXPECT_FALSE(plan.ok());
  EXPECT_EQ(clock_diagnostic_text(plan, "READINESS_DEFAULT_CLOCK_UNDECLARED")
                .find("automatic root clock disabled"),
            std::string::npos);
}

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ExplicitPolicyRejectsOmissionAndAcceptsAuthoredClock) {
  Graph graph{"explicit-clock-policy"};
  (void)graph.op<DefaultClockSource>("source", 0U);
  const CompileOptions options{.require_explicit_clock = true};
  const auto rejected = compile(graph, options);
  EXPECT_FALSE(rejected.ok());
  EXPECT_TRUE(test::has_diagnostic(rejected, "TEMPORAL_CLOCK_UNDECLARED"));
  EXPECT_TRUE(rejected.clock_catalog().clocks.empty());
  EXPECT_NE(rejected.json().find("require_explicit_clock is set"), std::string::npos);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("explicit"));
  const auto accepted = compile(graph, options);
  ASSERT_TRUE(accepted.ok()) << accepted.json();
  EXPECT_EQ(accepted.clock_catalog().clocks.front().origin, ClockOrigin::kAuthored);
}

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, SynthesizedCapabilitiesMatchExplicitRealtimeClock) {
  Graph graph{"capabilities"};
  (void)graph.op<DefaultClockSource>("source", 0U);
  const auto automatic = compile(graph);
  ASSERT_TRUE(automatic.ok()) << automatic.json();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("explicit"));
  const auto explicit_plan = compile(graph);
  ASSERT_TRUE(explicit_plan.ok()) << explicit_plan.json();
  const auto& actual = automatic.clock_catalog().clocks.front();
  const auto& expected = explicit_plan.clock_catalog().clocks.front();
  EXPECT_EQ(actual.shared, expected.shared);
  EXPECT_EQ(actual.is_default, expected.is_default);
  EXPECT_EQ(actual.can_read_now, expected.can_read_now);
  EXPECT_EQ(actual.can_wait_until, expected.can_wait_until);
  EXPECT_EQ(actual.steady, expected.steady);
  EXPECT_EQ(actual.independent_progress, expected.independent_progress);
  EXPECT_EQ(actual.finite_deadline, expected.finite_deadline);
  EXPECT_EQ(actual.external_driver_admitted, expected.external_driver_admitted);
  EXPECT_EQ(actual.capability_evidence_id, expected.capability_evidence_id);
}

class SameNameClockChild : public Graph {
 protected:
  void compose() override {
    set_default_clock(add_clock<RealtimeClock>("holoscan.default_realtime"));
    // Only the root drives execution: distinct active scheduling domains are unsupported.
  }
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, RootClockNameDoesNotCollideWithExplicitChildClock) {
  Graph graph{"scoped-clocks"};
  (void)graph.op<DefaultClockSource>("source", 0U);
  (void)graph.embed<SameNameClockChild>("child");
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.clock_catalog().clocks.size(), 2U);
  const auto& root = plan.clock_catalog().clocks[0];
  const auto& child = plan.clock_catalog().clocks[1];
  EXPECT_EQ(root.key, child.key);
  EXPECT_NE(root.graph, child.graph);
  EXPECT_NE(root.id, child.id);
  EXPECT_EQ(root.origin, ClockOrigin::kCoreSynthesized);
  EXPECT_EQ(child.origin, ClockOrigin::kAuthored);
  EXPECT_EQ(run_and_wait(plan).termination(), RunTermination::kCompleted);
}

class ActiveClockChild : public Graph {
 protected:
  void compose() override {
    set_default_clock(add_clock<RealtimeClock>("child-clock"));
    (void)op<DefaultClockSource>("source", 0U);
  }
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, ActiveChildClockAndImplicitRootExplainSharedDomainRequirement) {
  Graph graph{"two-active-domains"};
  (void)graph.op<DefaultClockSource>("source", 0U);
  (void)graph.embed<ActiveClockChild>("child");
  const auto plan = compile(graph);
  EXPECT_FALSE(plan.ok());
  EXPECT_FALSE(test::has_diagnostic(plan, "TEMPORAL_CLOCK_UNDECLARED"));
  EXPECT_TRUE(test::has_diagnostic(plan, "TEMPORAL_SCHEDULING_DOMAIN_UNSUPPORTED"));
  EXPECT_NE(plan.json().find("holoscan.default_realtime"), std::string::npos);
  EXPECT_NE(plan.json().find("child/child-clock"), std::string::npos);
  EXPECT_NE(plan.json().find("bind_clock()"), std::string::npos);
}

// Exports an Operator output that needs no clock, so the child can sit in a stricter region
// without adding a scheduling domain. Representative test:
// StricterChildBehindRootBoundaryKeepsRootSynthesis.
class StrictBoundaryChild : public Graph {
 public:
  Output<std::uint32_t> output{"output"};

 protected:
  void compose() override {
    const auto producer = op<test::CompileTestOperator>("producer");
    export_output(output, producer->output);
  }
};

// Only root Operators decide root clock synthesis. A root boundary takes the profile of the child
// Operator behind it, which must not disable the root default.
//
//   source (root, OnClock default)
//   child/producer (RealTime region) --> child.output --> exported topic (root)
//
// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, StricterChildBehindRootBoundaryKeepsRootSynthesis) {
  Graph graph{"strict-boundary"};
  (void)graph.op<DefaultClockSource>("source", 0U);
  const auto child = graph.embed<StrictBoundaryChild>("child");
  auto exported = graph.export_topic<std::uint32_t>("holomq://strict-boundary/output");
  graph.add_flow(child->output, exported.input());
  // Key setup: the only non-Standard scopes are the child Operator and the root topic it feeds.
  graph.region("strict").add(child).profile(Profile::kRealTime);

  const auto plan = compile(graph);
  // Key assertion: the root still resolves its default clock, and nothing reports it disabled.
  EXPECT_FALSE(test::has_diagnostic(plan, "TEMPORAL_CLOCK_UNDECLARED")) << plan.json();
  EXPECT_EQ(plan.json().find("automatic root clock disabled"), std::string::npos);
  const auto clocks = plan.clock_catalog().clocks;
  ASSERT_EQ(clocks.size(), 1U) << plan.json();
  EXPECT_EQ(clocks.front().origin, ClockOrigin::kCoreSynthesized);
}

class UnboundClockChild : public Graph {
 protected:
  void compose() override {
    set_default_clock(import_clock("timeline"));
    (void)op<DefaultClockSource>("source");
  }
};

// REQ: COMPILE-126
// REQ: COMPILE-138
TEST(CompileDefaultClock, RetainsEmptyInertAndExplicitChildDependencies) {
  Graph empty{"empty"};
  EXPECT_TRUE(compile(empty).clock_catalog().clocks.empty());
  (void)empty.op<test::CompileTestOperator>("inert");
  EXPECT_TRUE(compile(empty).clock_catalog().clocks.empty());
  Graph parent{"parent"};
  (void)parent.op<DefaultClockSource>("source");
  (void)parent.embed<UnboundClockChild>("child");
  const auto plan = compile(parent);
  EXPECT_FALSE(plan.ok());
  EXPECT_TRUE(test::has_diagnostic(plan, "CLOCK_IMPORT_UNBOUND"));
}

}  // namespace
}  // namespace holoscan
