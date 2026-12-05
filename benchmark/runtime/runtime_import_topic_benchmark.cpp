/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include <spawn.h>
#include <sys/resource.h>
#include <unistd.h>

#include <holoscan/channel/runtime.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "import_topic_publication.hpp"
#include "import_topic_publisher_process.hpp"

namespace {
using namespace std::chrono_literals;
using holoscan::benchmark_support::PublisherProcess;
constexpr std::size_t kWarmup = 32U;
constexpr std::size_t kSamples = 512U;

std::uint64_t now_ns() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

double process_cpu_seconds() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return 0.0;
  }
  return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
         static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1e-6;
}

struct Results {
  std::mutex mutex;
  std::condition_variable ready;
  std::array<std::uint64_t, kSamples> latency{};
  std::size_t received{};
  std::uint64_t steady_started_ns{};
  double steady_cpu_started{};
  double steady_wall_seconds{};
  double steady_cpu_seconds{};
};

// Bound before Runtime starts and cleared only after it joins.
Results* results{};

class ImportSink final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.input(input, "input").queue_depth(4U); }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{input});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    const auto received_at = now_ns();
    auto sample = input.receive();
    if (!sample) {
      return holoscan::make_unexpected(std::move(sample).error());
    }
    const std::lock_guard lock{results->mutex};
    if (results->received >= kWarmup && results->received < kWarmup + kSamples) {
      results->latency[results->received - kWarmup] = received_at - sample->data;
    }
    ++results->received;
    if (results->received == kWarmup) {
      results->steady_started_ns = now_ns();
      results->steady_cpu_started = process_cpu_seconds();
    } else if (results->received == kWarmup + kSamples) {
      results->steady_cpu_seconds = process_cpu_seconds() - results->steady_cpu_started;
      results->steady_wall_seconds =
          static_cast<double>(now_ns() - results->steady_started_ns) * 1e-9;
      results->ready.notify_all();
    }
    return {};
  }

  holoscan::Input<std::uint64_t> input;
};

// Runs after exec, with no threads or Channel state inherited from an earlier benchmark case.
int publish(const holoscan::ChannelEndpointCatalog& catalog, const std::string& endpoint,
            const std::chrono::microseconds period) {
  auto runtime = holoscan::ChannelRuntime::create();
  if (!runtime) {
    std::cerr << "import benchmark: publisher runtime creation failed: "
              << holoscan::runtime_error_message(runtime.error()) << '\n';
    return 1;
  }
  auto publisher = runtime->create_publisher<std::uint64_t>(catalog, endpoint);
  if (!publisher) {
    std::cerr << "import benchmark: publisher creation failed for " << endpoint << ": "
              << holoscan::runtime_error_message(publisher.error()) << '\n';
    return 2;
  }
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!publisher->has_subscribers()) {
    const auto updated = publisher->update_connections();
    if (!updated) {
      std::cerr << "import benchmark: publisher connection refresh failed: "
                << holoscan::runtime_error_message(updated.error()) << '\n';
      return 3;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      std::cerr << "import benchmark: publisher subscriber wait timed out after 5 seconds\n";
      return 3;
    }
    std::this_thread::sleep_for(100us);
  }
  for (std::size_t index = 0U; index < kWarmup + kSamples; ++index) {
    // Pace publications so the graph owner can sleep between arrivals. This measures input
    // wake latency rather than a permanently ready saturated queue.
    std::this_thread::sleep_for(period);
    const auto timestamp = now_ns();
    const auto emitted = holoscan::benchmark_support::publish_timestamp_until(
        timestamp,
        deadline,
        [&](const std::uint64_t value) { return publisher->emit(value); },
        [] { return std::chrono::steady_clock::now(); },
        [](const std::chrono::steady_clock::time_point retry_deadline) {
          std::this_thread::sleep_until(
              std::min(retry_deadline, std::chrono::steady_clock::now() + 100us));
        });
    if (!emitted) {
      std::cerr << "import benchmark emit failed at " << index << ": "
                << holoscan::runtime_error_message(emitted.error()) << '\n';
      return 4;
    }
  }
  const auto closed = publisher->close();
  if (!closed) {
    std::cerr << "import benchmark close failed: "
              << holoscan::runtime_error_message(closed.error()) << '\n';
    return 5;
  }
  return 0;
}

void BM_ImportTopicInterprocessLatency(benchmark::State& state) {
  for (auto _ : state) {
    Results run;
    results = &run;
    const std::string endpoint =
        "import-wake-benchmark-" + std::to_string(getpid()) + "-" + std::to_string(now_ns());
    holoscan::Graph graph{"import-wake-benchmark"};
    graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
    holoscan::TopicOptions options;
    options.endpoint_name = endpoint;
    const auto imported = graph.import_topic<std::uint64_t>("holomq://" + endpoint, options);
    const auto sink = graph.op<ImportSink>("sink");
    graph.add_flow(imported.output(), sink->input, holoscan::ConnectionOptions{.queue_depth = 4U});
    graph.partition("consumer").add(sink);
    holoscan::CompileOptions compile_options;
    compile_options.deployment.bind_thread_placement(
        "consumer",
        holoscan::ThreadPlacement{.wake_mode = state.range(0) == 0
                                                   ? holoscan::WakeMode::kSleepingWaitset
                                                   : holoscan::WakeMode::kBusyPoll});
    const auto plan = holoscan::compile(graph, std::move(compile_options));
    if (!plan.ok()) {
      state.SkipWithError("import graph compilation failed");
      break;
    }
    // Start each publisher with fresh runtime and library state, independently of the
    // benchmark harness's thread lifecycle.
    std::array<std::string, 5U> arguments{"/proc/self/exe",
                                          "--import-topic-publisher",
                                          plan.endpoint_catalog().json(),
                                          endpoint,
                                          std::to_string(state.range(1))};
    std::array<char*, 6U> child_arguments{};
    for (std::size_t index = 0U; index < arguments.size(); ++index) {
      child_arguments[index] = arguments[index].data();
    }
    pid_t child{};
    if (posix_spawn(&child, "/proc/self/exe", nullptr, nullptr, child_arguments.data(), environ) !=
        0) {
      state.SkipWithError("publisher spawn failed");
      break;
    }
    PublisherProcess publisher{child};
    const auto started = now_ns();
    const double cpu_started = process_cpu_seconds();
    auto session = holoscan::run_async(plan);
    bool complete;
    std::size_t received_before_shutdown{};
    {
      std::unique_lock lock{run.mutex};
      complete = run.ready.wait_for(lock, 5s, [&] { return run.received == kWarmup + kSamples; });
      received_before_shutdown = run.received;
    }
    const int publisher_status = complete ? publisher.join() : publisher.stop();
    session.request_stop();
    std::cerr << "import benchmark: waiting for session shutdown (received="
              << received_before_shutdown << '/' << kWarmup + kSamples
              << ", publisher_status=" << publisher_status << ")\n"
              << std::flush;
    session.wait();
    const double cpu_seconds = process_cpu_seconds() - cpu_started;
    const double wall_seconds = static_cast<double>(now_ns() - started) * 1e-9;
    results = nullptr;
    if (!complete || !session.diagnostics().empty()) {
      const auto message =
          "import run failed or timed out: received=" + std::to_string(run.received) + "/" +
          std::to_string(kWarmup + kSamples) +
          ", publisher_status=" + std::to_string(publisher_status) +
          ", diagnostics=" + std::to_string(session.diagnostics().size());
      state.SkipWithError(message.c_str());
      break;
    }
    if (publisher_status != 0) {
      state.SkipWithError("external publisher failed");
      break;
    }
    std::ranges::sort(run.latency);
    double sum{};
    for (const auto value : run.latency) {
      sum += static_cast<double>(value);
    }
    state.SetIterationTime(sum / static_cast<double>(kSamples) * 1e-9);
    state.counters["p50_us"] = static_cast<double>(run.latency[kSamples / 2U]) * 1e-3;
    state.counters["p99_us"] = static_cast<double>(run.latency[kSamples * 99U / 100U]) * 1e-3;
    state.counters["samples"] = static_cast<double>(kSamples);
    // Parent process only: includes owner, pump and workers, excludes the publisher child.
    state.counters["cpu_cores"] = cpu_seconds / wall_seconds;
    state.counters["received_per_s"] = static_cast<double>(kWarmup + kSamples) / wall_seconds;
    state.counters["steady_cpu_cores"] = run.steady_cpu_seconds / run.steady_wall_seconds;
    state.counters["steady_received_per_s"] =
        static_cast<double>(kSamples) / run.steady_wall_seconds;
    state.counters["steady_cpu_us_per_message"] = run.steady_cpu_seconds * 1e6 / kSamples;
  }
}
BENCHMARK(BM_ImportTopicInterprocessLatency)
    ->Args({0, 1000})
    ->Args({1, 1000})
    ->Args({0, 250})
    ->Args({1, 250})
    ->UseManualTime()
    ->Iterations(1);

void BM_ImportTopicIdleCPU(benchmark::State& state) {
  for (auto _ : state) {
    const std::string endpoint =
        "import-idle-" + std::to_string(getpid()) + "-" + std::to_string(now_ns());
    holoscan::Graph graph{"import-idle"};
    graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
    holoscan::TopicOptions options;
    options.endpoint_name = endpoint;
    const auto imported = graph.import_topic<std::uint64_t>("holomq://" + endpoint, options);
    const auto sink = graph.op<ImportSink>("sink");
    graph.add_flow(imported.output(), sink->input);
    graph.partition("consumer").add(sink);
    holoscan::CompileOptions compile_options;
    compile_options.deployment.bind_thread_placement(
        "consumer",
        holoscan::ThreadPlacement{.wake_mode = state.range(0) == 0
                                                   ? holoscan::WakeMode::kSleepingWaitset
                                                   : holoscan::WakeMode::kBusyPoll});
    const auto plan = holoscan::compile(graph, std::move(compile_options));
    if (!plan.ok()) {
      state.SkipWithError("idle import graph compilation failed");
      break;
    }
    auto session = holoscan::run_async(plan);
    std::this_thread::sleep_for(50ms);
    const auto started = now_ns();
    const double cpu_started = process_cpu_seconds();
    std::this_thread::sleep_for(250ms);
    const double cpu_seconds = process_cpu_seconds() - cpu_started;
    const double wall_seconds = static_cast<double>(now_ns() - started) * 1e-9;
    session.request_stop();
    std::cerr << "import benchmark: waiting for idle session shutdown\n" << std::flush;
    session.wait();
    if (!session.diagnostics().empty()) {
      state.SkipWithError("idle import run failed");
      break;
    }
    state.SetIterationTime(wall_seconds);
    state.counters["cpu_cores"] = cpu_seconds / wall_seconds;
  }
}
BENCHMARK(BM_ImportTopicIdleCPU)->Arg(0)->Arg(1)->UseManualTime()->Iterations(1);
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--import-topic-publisher") {
    if (argc != 5) {
      std::_Exit(1);
    }
    auto catalog = holoscan::ChannelEndpointCatalog::parse_json(argv[2]);
    std::int64_t period{};
    const std::string_view encoded_period{argv[4]};
    const auto parsed = std::from_chars(
        encoded_period.data(), encoded_period.data() + encoded_period.size(), period);
    if (!catalog || parsed.ec != std::errc() ||
        parsed.ptr != encoded_period.data() + encoded_period.size() || period <= 0) {
      std::_Exit(1);
    }
    std::_Exit(publish(*catalog, argv[3], std::chrono::microseconds{period}));
  }
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
