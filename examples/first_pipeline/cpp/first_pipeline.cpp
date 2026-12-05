/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <system_error>

#include <holoscan/holoscan.hpp>

namespace {
// [docs:begin operators]
using namespace std::chrono_literals;
struct CounterSourceParams {
  std::int64_t limit{10};  // negative leaves the source unbounded; zero closes without computing
};

HOLOSCAN_PARAM_SCHEMA(CounterSourceParams,
                      holoscan::param_schema("holoscan.examples.CounterSourceParams", 1),
                      holoscan::field<&CounterSourceParams::limit>("limit").recompile_required());

class CounterSource final : public holoscan::Operator<CounterSourceParams> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.output(out); }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 10ms});
    if (params().limit >= 0) {
      result.complete_after(
          holoscan::ComputeCalls{.limit = static_cast<std::uint64_t>(params().limit)});
    }
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    return out.emit(++next_);
  }

  holoscan::Output<std::uint32_t> out{"out"};

 private:
  std::uint32_t next_{};
};

class DoubleIt final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(in);
    spec.output(out);
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    HOLOSCAN_TRY(const std::uint32_t value, in.receive_data());
    return out.emit(value * 2U);
  }

  holoscan::Input<std::uint32_t> in{"in"};
  holoscan::Output<std::uint32_t> out{"out"};
};

class PrintSink final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.input(in); }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    HOLOSCAN_TRY(const std::uint32_t value, in.receive_data());
    std::cout << "tick " << value << '\n';
    return {};
  }

  holoscan::Input<std::uint32_t> in{"in"};
};
// [docs:end operators]
}  // namespace

// [docs:begin compose]
int main(int argc, char** argv) {
  CounterSourceParams source_params;
  if (argc != 1) {
    if (argc != 3 || std::string_view(argv[1]) != "--limit") {
      std::cerr << "usage: first_pipeline [--limit COUNT] (negative means unbounded)\n";
      return 1;
    }
    const std::string_view value{argv[2]};
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), source_params.limit);
    if (error != std::errc() || end != value.data() + value.size()) {
      std::cerr << "first_pipeline: --limit requires a signed 64-bit integer\n";
      return 1;
    }
  }

  holoscan::Graph graph{"first-pipeline"};
  auto source = graph.op<CounterSource>("source");
  source.set_params(source_params);
  const auto doubler = graph.op<DoubleIt>("doubler");
  const auto sink = graph.op<PrintSink>("sink");
  graph.add_flow(source->out, doubler->in);
  graph.add_flow(doubler->out, sink->in);

  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  holoscan::log_diagnostics(plan);
  if (!plan.ok()) {
    return 1;
  }

  const auto defaults = holoscan::inspect_resolved_defaults(plan);
  if (!defaults) {
    std::cerr << "first_pipeline: " << defaults.error().message << '\n';
    return 1;
  }
  std::cout << holoscan::format_resolved_defaults(*defaults);

  // For manual control, for example with a negative limit, a UI/control thread can use:
  // auto session = holoscan::run_async(plan);
  // ... wait for an application event ...
  // session.request_stop();
  // session.wait();
  // Explicit stop does not promise EOS or downstream drain.

  // Cooperatively handle process signals and retain the outcome after source EOS and drain.
  holoscan::RunSession session = holoscan::run_and_wait(plan);
  holoscan::log_diagnostics(session.diagnostics(), plan.graph());
  if (session.termination() != holoscan::RunTermination::kCompleted) {
    std::cerr << "first_pipeline: run did not complete naturally\n";
    return 2;
  }
  if (!session.diagnostics().empty()) {
    std::cerr << "first_pipeline: completed with diagnostics\n";
    return 2;
  }
  std::cout << "termination=completed\n";
  return 0;
}
// [docs:end compose]
