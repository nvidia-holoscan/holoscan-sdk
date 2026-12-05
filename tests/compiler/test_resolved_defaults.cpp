/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/resolved_defaults.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/schema/flatbuffer_schema_package.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compile_test_graph.hpp"
#include "prepared_descriptor_schema_traits.hpp"

namespace holoscan {

// A descriptor-backed schema with two Tensor fields, so each field carries its own contract. It
// borrows the test Packet descriptor, whose fields 6 and 7 are Tensors.
struct DefaultsTwoTensorSchema {
  std::shared_ptr<Tensor> left;
  std::shared_ptr<Tensor> right;
};

template <>
consteval SchemaIdentity schema_identity<DefaultsTwoTensorSchema>() {
  return schema::FlatBufferSchemaBinding<prepared_schema_test::Packet>::identity;
}

template <>
struct DescriptorTensorSchemaNativeTraits<DefaultsTwoTensorSchema> {
  using root_type = prepared_schema_test::Packet;
  static constexpr std::size_t metadata_capacity =
      schema::flatbuffer_descriptor_metadata_capacity_v<root_type>;
  static constexpr std::size_t tensor_count = 2U;
  static constexpr std::array<std::uint16_t, 2U> tensor_field_ids{6U, 7U};

  [[nodiscard]] static const Tensor* tensor_at(const DefaultsTwoTensorSchema& value,
                                               std::size_t index) noexcept {
    return index == 0U ? value.left.get() : (index == 1U ? value.right.get() : nullptr);
  }
};

namespace detail {

template <>
const RuntimePortTypeOps* runtime_port_type_ops<DefaultsTwoTensorSchema>() noexcept {
  static const RuntimePortTypeOps ops = schema::make_descriptor_tensor_port_type_ops<
      DefaultsTwoTensorSchema,
      prepared_schema_test::Packet,
      schema::flatbuffer_descriptor_metadata_capacity_v<prepared_schema_test::Packet>>(
      [](void*) noexcept -> expected<void, Error> {
        return make_unexpected(Error{ErrorCode::kNotImplemented});
      },
      [](void*) noexcept {},
      [](const DefaultsTwoTensorSchema&,
         schema::DescriptorTensorReferences,
         std::span<std::byte>) noexcept -> expected<std::size_t, Error> {
        return make_unexpected(Error{ErrorCode::kNotImplemented});
      },
      [](void*, const prepared_schema_test::Packet&, std::span<Tensor>, SampleMetadata) noexcept
          -> expected<void, Error> { return make_unexpected(Error{ErrorCode::kNotImplemented}); });
  return &ops;
}

}  // namespace detail

namespace {

class DefaultsSource : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.output(out); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{1}})
        .complete_after(ComputeCalls{.limit = 1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return out.emit(1U); }
  Output<std::uint32_t> out{"out"};
};

class DefaultsSink : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.input(in).queue_depth(8U); }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<std::uint32_t> in{"in"};
};

// REQ: COMPILE-112
TEST(ResolvedDefaults, ExplainsEveryShadowedAuthorityAndOwnsItsEvidence) {
  ResolvedDefaultsReport retained;
  std::string rendered;
  {
    Graph graph{"defaults"};
    test::add_compile_test_default_clock(graph);
    const auto source = graph.op<DefaultsSource>("source");
    const auto sink = graph.op<DefaultsSink>("sink");
    graph.configure(sink->in).queue_depth(6U);
    const auto flow = graph.add_flow(source->out, sink->in, ConnectionOptions{.queue_depth = 4U});
    const auto before = compile(graph);
    ASSERT_TRUE(before.ok()) << before.json();
    const auto first = inspect_resolved_defaults(before);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->queues.size(), 1U);
    EXPECT_EQ(first->queues.front().depth, 4U);
    EXPECT_EQ(first->queues.front().origin, QueueDepthOrigin::kAddFlowOption);
    graph.configure(flow).queue_depth(2U);
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto json = plan.json();
    const auto digest = plan.digest();
    auto report = inspect_resolved_defaults(plan);
    ASSERT_TRUE(report);
    ASSERT_EQ(report->queues.size(), 1U);
    const auto& queue = report->queues.front();
    EXPECT_EQ(queue.depth, 2U);
    EXPECT_EQ(queue.origin, QueueDepthOrigin::kGraphEdgeOverride);
    ASSERT_EQ(queue.shadowed.size(), 3U);
    EXPECT_EQ(queue.shadowed[0].depth, 4U);
    EXPECT_EQ(queue.shadowed[1].depth, 6U);
    EXPECT_EQ(queue.shadowed[2].depth, 8U);
    EXPECT_EQ(queue.source, "source.out");
    EXPECT_EQ(queue.target, "sink.in");
    rendered = format_resolved_defaults(*report);
    EXPECT_EQ(rendered, format_resolved_defaults(*report));
    EXPECT_NE(rendered.find("shadowed=operator_setup:8"), std::string::npos);
    EXPECT_EQ(plan.json(), json);
    EXPECT_EQ(plan.digest(), digest);
    retained = std::move(*report);
  }
  EXPECT_EQ(format_resolved_defaults(retained), rendered);
  EXPECT_EQ(retained.operators.size(), 2U);
  EXPECT_EQ(retained.clocks.size(), 1U);
}

class DefaultsChild : public Graph {
 public:
  Input<std::uint32_t> in{"in"};
  ClockKey imported_clock() const { return clock_; }

 protected:
  void compose() override {
    clock_ = import_clock("timeline");
    set_default_clock(clock_);
    const auto sink = op<DefaultsSink>("sink");
    export_input(in, sink->in);
  }

 private:
  ClockKey clock_;
};

// REQ: COMPILE-112
TEST(ResolvedDefaults, ResolvesEmbeddedInputAuthorityAtTheActualOperator) {
  Graph graph{"embedded-defaults"};
  const auto clock = test::add_compile_test_default_clock(graph);
  const auto source = graph.op<DefaultsSource>("source");
  const auto child = graph.embed<DefaultsChild>("child");
  graph.bind_clock(child, child->imported_clock(), clock);
  graph.add_flow(source->out, child->in, ConnectionOptions{.queue_depth = 4U});
  const auto other = graph.embed<DefaultsChild>("other");
  graph.bind_clock(other, other->imported_clock(), clock);
  graph.add_flow(source->out, other->in, ConnectionOptions{.queue_depth = 4U});
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);
  ASSERT_EQ(report->queues.size(), 2U);
  EXPECT_EQ(report->queues.front().target, "child/sink.in");
  EXPECT_EQ(report->queues.back().target, "other/sink.in");
  ASSERT_EQ(report->clocks.size(), 1U);
  ASSERT_EQ(report->operators.size(), 3U);
  for (const auto& row : report->operators) {
    ASSERT_TRUE(row.trigger);
    ASSERT_TRUE(row.reference_clock);
    EXPECT_EQ(*row.reference_clock, report->clocks.front().key.name());
    EXPECT_EQ(row.trigger->reference_clock, report->clocks.front().id);
  }
  ASSERT_EQ(report->queues.front().shadowed.size(), 1U);
  EXPECT_EQ(report->queues.front().shadowed.front().depth, 8U);
}

// REQ: COMPILE-112
TEST(ResolvedDefaults, FormatsNativeConditionTrigger) {
  // Key setup: Format an authored native Condition trigger in owned report data.
  ResolvedDefaultsReport report;
  report.operators.push_back(
      {.path = "condition",
       .trigger = TemporalTriggerPlanRecord{.kind = TemporalRecordTriggerKind::kCondition,
                                            .origin = TemporalRecordOrigin::kAuthored}});

  // Key assertion: The trigger appears by name with its authored origin.
  EXPECT_NE(format_resolved_defaults(report).find("trigger=OnCondition origin=authored"),
            std::string::npos);
}

// REQ: COMPILE-112
TEST(ResolvedDefaults, FormatsNamedDecisionsAndEveryResourceFamily) {
  Graph graph{"format-defaults"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto source = graph.op<DefaultsSource>("source");
  const auto sink = graph.op<DefaultsSink>("sink");
  graph.add_flow(source->out, sink->in);
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);
  // Every omitted family carries the reason no declaration would supply it.
  ASSERT_EQ(report->not_reported.size(), 3U);
  EXPECT_EQ(report->not_reported.front().family, "physical_allocator_reservations");
  EXPECT_EQ(report->not_reported.front().reason, "known_after_allocation");
  // Exercise formatting with fixed owned resource evidence; extraction is tested separately.
  report->tensor_pools.push_back(
      {.pool_id = "frames",
       .family = "output",
       .max_slot_bytes = 64U,
       .entries = 2U,
       .logical_payload_bytes = 128U,
       .logical_max_byte_span = 32U,
       .contributors = {{.pool_id = "frames",
                         .contributor_id = "consumer",
                         .maximum_distinct_slots = 1U,
                         .reasons = {TensorSlotClaimReason::kProducerLoan}}}});
  report->tensor_transfers.push_back(
      {.topic = "topic://frames",
       .plan = {.evidence_id = "copy-required", .requires_exportable_copy_pool = true}});
  report->connections.push_back({.source = "source.frames",
                                 .target = "sink.frames",
                                 .status = ConnectionContractStatus::kAwaitingLifecycle,
                                 .stage = LifecycleStage::kDiscover,
                                 .facts = {"dtype", "rank"}});
  report->output_facts.push_back({.port = "source.frames",
                                  .fact = "dtype",
                                  .value = "uint8",
                                  .origin = TensorContractValueOrigin::kAuthored});
  report->output_facts.push_back({.port = "source.stereo",
                                  .field_id = 7U,
                                  .form = 1U,
                                  .fact = "rank",
                                  .value = "3|4",
                                  .origin = TensorContractValueOrigin::kAuthored});
  EXPECT_EQ(format_resolved_defaults(*report),
            "Resolved defaults: accepted\n"
            "operator=\"sink\" trigger=OnEach origin=core_synthesized input=\"sink.in\" "
            "reference_clock=\"clock\"\n"
            "operator=\"source\" trigger=OnClock origin=authored reference_clock=\"clock\" "
            "complete_after=ComputeCalls(limit=1)\n"
            "edge=1 source=\"source.out\" target=\"sink.in\" depth=8 policy=blocking "
            "origin=operator_setup\n"
            "clock=1 name=\"clock\" origin=authored default=true independent_progress=true "
            "capabilities=\"holoscan.clock.realtime.v1\"\n"
            "pool=\"frames\" family=output max_slot_bytes=64 entries=2 logical_payload_bytes=128 "
            "logical_max_byte_span=32\n"
            "  contributor=\"consumer\" distinct_slots=1 reasons=producer_loan\n"
            "tensor_transfer topic=\"topic://frames\" reason=\"copy-required\" copy_pool=true\n"
            "connection source=\"source.frames\" target=\"sink.frames\" "
            "contract=awaiting_lifecycle stage=discover facts=dtype,rank\n"
            "fact port=\"source.frames\" dtype=uint8 origin=authored\n"
            "fact port=\"source.stereo\" field_id=7 form=1 rank=3|4 origin=authored\n"
            "not_reported=physical_allocator_reservations reason=known_after_allocation\n"
            "not_reported=process_local_memory_converter_insertion "
            "reason=sdk_does_not_insert_converters\n"
            "not_reported=clock_implementation_type reason=not_recorded_in_plan\n");
  report->queues.front().policy = static_cast<QueuePolicy>(0xffU);
  EXPECT_NE(format_resolved_defaults(*report).find("policy=unknown"), std::string::npos);
}

constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};
constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr TensorRepresentation kHostUInt8Matrix{
    .memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U};

class TwoFieldSource final : public Operator<> {
 public:
  static constexpr TensorFieldSelector<DefaultsTwoTensorSchema> kLeft{6U, 0U};
  static constexpr TensorFieldSelector<DefaultsTwoTensorSchema> kRight{7U, 1U};

  void setup(OperatorSpec& spec) override {
    const TensorOutputSpec contract{.representation = kHostUInt8Matrix,
                                    .bounds = tensor_bounds(4U),
                                    .storage = TensorOutputStorage::kRuntimePool};
    auto& port = spec.output(out, "out");
    port.tensor_field(kLeft).produces_tensor(contract);
    port.tensor_field(kRight).produces_tensor(contract);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<DefaultsTwoTensorSchema> out;
};

class TwoFieldSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    auto& port = spec.input(in, "in");
    port.tensor_field(TwoFieldSource::kLeft)
        .expects_tensor(TensorInputSpec{.representation = kHostUInt8Matrix});
    port.tensor_field(TwoFieldSource::kRight)
        .expects_tensor(TensorInputSpec{.representation = kHostUInt8Matrix});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<DefaultsTwoTensorSchema> in;
};

// A consumer that constrains only its schema's Tensor fields, never the port itself, still has a
// connection row, and each field's promised facts are listed under its field id.
// REQ: COMPILE-112
TEST(ResolvedDefaults, ReportsConnectionsConstrainedOnlyThroughSchemaTensorFields) {
  Graph graph{"two-field-defaults"};
  test::add_compile_test_default_clock(graph);
  const auto source = graph.op<TwoFieldSource>("source");
  const auto sink = graph.op<TwoFieldSink>("sink");
  graph.add_flow(source->out, sink->in);
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);

  ASSERT_EQ(report->connections.size(), 1U);
  EXPECT_EQ(report->connections.front().source, "source.out");
  EXPECT_EQ(report->connections.front().target, "sink.in");
  EXPECT_EQ(report->connections.front().status, ConnectionContractStatus::kProved);

  for (const std::uint16_t field_id : {6U, 7U}) {
    std::vector<std::string> facts;
    for (const auto& fact : report->output_facts) {
      if (fact.port == "source.out" && fact.field_id == field_id) {
        EXPECT_FALSE(fact.form);
        facts.push_back(fact.fact + "=" + fact.value);
      }
    }
    EXPECT_EQ(facts,
              (std::vector<std::string>{
                  "memory_kind=host", "dtype=uint8", "rank=2", "max_rank=2", "max_byte_span=4"}))
        << "field_id=" << field_id << '\n'
        << format_resolved_defaults(*report);
  }
  const auto text = format_resolved_defaults(*report);
  EXPECT_NE(text.find("connection source=\"source.out\" target=\"sink.in\" contract=proved\n"),
            std::string::npos)
      << text;
  EXPECT_NE(text.find("fact port=\"source.out\" field_id=7 dtype=uint8 origin=authored\n"),
            std::string::npos)
      << text;
}

// Promises a host rank-2 Image whose element type the application states.
class ImageSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(out, "out")
        .tensor_field(TensorFieldSelector<schema::ImageT>{4U, 0U})
        .produces_tensor(
            TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<schema::ImageT> out;
};

class RawSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(out, "out").produces_tensor(TensorOutputSpec{.representation = kHostUInt8Matrix});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> out;
};

// The facts of a schema's only Tensor field are stored on the port, yet they are still listed
// under that field's id, while a raw Tensor output's facts carry none.
// REQ: COMPILE-112
TEST(ResolvedDefaults, ReportsASingleTensorSchemaFieldUnderItsFieldId) {
  Graph graph{"single-field-defaults"};
  test::add_compile_test_default_clock(graph);
  const auto image = graph.op<ImageSource>("image");
  graph.configure(image->out)
      .produces_tensor(
          TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8}});
  (void)graph.op<RawSource>("raw");
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);

  std::vector<std::string> image_facts;
  for (const auto& fact : report->output_facts) {
    if (fact.port == "image.out") {
      EXPECT_EQ(fact.field_id, std::optional<std::uint16_t>{4U}) << fact.fact;
      image_facts.push_back(fact.fact + "=" + fact.value);
      if (fact.fact == "dtype") {
        EXPECT_EQ(fact.origin, TensorContractValueOrigin::kApplicationAssertion);
      }
    } else {
      EXPECT_EQ(fact.port, "raw.out");
      EXPECT_FALSE(fact.field_id) << fact.fact;
    }
  }
  EXPECT_EQ(image_facts,
            (std::vector<std::string>{"memory_kind=host", "dtype=uint8", "rank=2", "max_rank=2"}))
      << format_resolved_defaults(*report);
  const auto text = format_resolved_defaults(*report);
  EXPECT_NE(
      text.find("fact port=\"image.out\" field_id=4 dtype=uint8 origin=application_assertion\n"),
      std::string::npos)
      << text;
  EXPECT_EQ(text.find("fact port=\"image.out\" dtype"), std::string::npos) << text;
  EXPECT_NE(text.find("fact port=\"raw.out\" dtype=uint8 origin=authored\n"), std::string::npos)
      << text;
}

class FamilySource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    static constexpr std::array kForms{
        TensorAlternative{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U}},
        TensorAlternative{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 4U}},
    };
    spec.output(out, "out").produces_tensor(TensorOutputSpec{.alternatives = kForms});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> out;
};

// A family's shared facts are listed once; each form lists its own dtype and rank together, so
// the report never suggests a uint8 rank-4 Tensor the producer did not declare.
// REQ: COMPILE-112
TEST(ResolvedDefaults, GroupsTheFactsOfEachDeclaredFormByForm) {
  Graph graph{"family-defaults"};
  test::add_compile_test_default_clock(graph);
  (void)graph.op<FamilySource>("source");
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);

  std::vector<std::string> facts;
  for (const auto& fact : report->output_facts) {
    EXPECT_FALSE(fact.field_id);
    EXPECT_EQ(fact.origin, TensorContractValueOrigin::kAuthored) << fact.fact;
    facts.push_back((fact.form ? "form" + std::to_string(*fact.form) + " " : std::string{}) +
                    fact.fact + "=" + fact.value);
  }
  EXPECT_EQ(facts,
            (std::vector<std::string>{"memory_kind=host",
                                      "max_rank=4",
                                      "form0 dtype=uint8",
                                      "form0 rank=3",
                                      "form1 dtype=float32",
                                      "form1 rank=4"}))
      << format_resolved_defaults(*report);
}

class DirectSetsSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(out, "out")
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                                          .ranks = {3U, 4U},
                                          .dtypes = {dtype::kUInt8, dtype::kFloat32}});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> out;
};

// Independent sets share one form; their choices retain the report's space-free separator.
// REQ: COMPILE-112
TEST(ResolvedDefaults, ReportsDirectRankAndDtypeSetsTogether) {
  Graph graph{"direct-set-defaults"};
  test::add_compile_test_default_clock(graph);
  (void)graph.op<DirectSetsSource>("source");
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report);
  const auto has = [&](const char* name, const char* value) {
    return std::ranges::any_of(report->output_facts, [&](const auto& fact) {
      return fact.form == 0U && fact.fact == name && fact.value == value;
    });
  };
  EXPECT_TRUE(has("dtype", "uint8|float32")) << format_resolved_defaults(*report);
  EXPECT_TRUE(has("rank", "3|4")) << format_resolved_defaults(*report);
}

// REQ: COMPILE-112
TEST(ResolvedDefaults, DistinguishesEmptyRejectedAndAcceptedZeroWorkPlans) {
  EXPECT_FALSE(inspect_resolved_defaults(ExecutionPlan{}));
  Graph empty{"empty"};
  const auto zero = inspect_resolved_defaults(compile(empty));
  ASSERT_TRUE(zero);
  EXPECT_TRUE(zero->accepted);
  EXPECT_TRUE(zero->operators.empty());

  Graph missing_clock{"missing-clock"};
  (void)missing_clock.add_clock<RealtimeClock>("unselected");
  (void)missing_clock.op<DefaultsSource>("source");
  const auto rejected = inspect_resolved_defaults(compile(missing_clock));
  ASSERT_TRUE(rejected);
  EXPECT_FALSE(rejected->accepted);
  EXPECT_FALSE(rejected->diagnostics.empty());
  EXPECT_TRUE(rejected->operators.empty());
  EXPECT_TRUE(rejected->queues.empty());
}

class ProvenanceFamilySource final : public Operator<> {
 public:
  ProvenanceFamilySource(TensorOutputSpec contract, bool declare_at_setup)
      : contract_(contract), declare_at_setup_(declare_at_setup) {}
  void setup(OperatorSpec& spec) override {
    auto& port = spec.output(out, "out");
    if (declare_at_setup_)
      port.produces_tensor(contract_);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> out;

 private:
  TensorOutputSpec contract_;
  bool declare_at_setup_;
};

// REQ: COMPILE-112
TEST(ResolvedDefaults, VaryingFormFactsRetainTheirApplicationOrOperatorAuthority) {
  for (const std::string varied : {"memory_kind", "strides", "axis_layout"}) {
    std::array forms{
        TensorAlternative{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U}},
        TensorAlternative{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U}}};
    if (varied == "memory_kind") {
      forms[1].representation.memory_kind = MemoryKind::kPinnedHost;
    } else if (varied == "strides") {
      forms[0].representation.strides = TensorStridePolicy::kContiguousOnly;
    } else {
      forms[0].representation.rank = 3U;
      forms[1].representation.rank = 3U;
      forms[0].representation.axis_layout = TensorAxisLayout::kHWC;
      forms[1].representation.axis_layout = TensorAxisLayout::kCHW;
    }
    const TensorOutputSpec contract{.alternatives = forms};
    Graph graph{"varying-fact-authority"};
    test::add_compile_test_default_clock(graph);
    const auto asserted = graph.op<ProvenanceFamilySource>("asserted", contract, false);
    graph.configure(asserted->out).produces_tensor(contract);
    (void)graph.op<ProvenanceFamilySource>("authored", contract, true);
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto report = inspect_resolved_defaults(plan);
    ASSERT_TRUE(report);
    const auto text = format_resolved_defaults(*report);
    std::size_t asserted_count{};
    std::size_t authored_count{};
    for (const auto& fact : report->output_facts) {
      if (fact.fact != varied)
        continue;
      ASSERT_TRUE(fact.form) << text;
      const bool application = fact.port == "asserted.out";
      EXPECT_EQ(fact.origin,
                application ? TensorContractValueOrigin::kApplicationAssertion
                            : TensorContractValueOrigin::kAuthored)
          << text;
      ++(application ? asserted_count : authored_count);
      const auto expected = "fact port=\"" + fact.port + "\" form=" + std::to_string(*fact.form) +
                            " " + fact.fact + "=" + fact.value +
                            " origin=" + (application ? "application_assertion" : "authored") +
                            "\n";
      EXPECT_NE(text.find(expected), std::string::npos) << text;
    }
    EXPECT_EQ(asserted_count, varied == "strides" ? 1U : 2U) << text;
    EXPECT_EQ(authored_count, asserted_count) << text;
  }
}

}  // namespace
}  // namespace holoscan
