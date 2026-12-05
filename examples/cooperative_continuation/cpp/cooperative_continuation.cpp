/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/domain/dlpack.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace {
using namespace holoscan;
using namespace std::chrono_literals;

// Each vector has one operator writer; main reads only after session.wait().
struct Evidence {
  std::vector<std::uint32_t> received;
  std::vector<std::uint32_t> admitted;
  std::vector<Tag> tags;
  std::vector<Tag> origins;
  std::vector<WorkActivationReason> reasons;
  std::size_t capacity_waits{};
};

class Counter final : public Operator<> {
 public:
  explicit Counter(std::shared_ptr<Evidence> evidence) : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> out;

  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
    spec.output(out, "out").max_emits_per_compute(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto reason = context.activation_reason();
    auto origin = context.origin_tag();
    if (!reason)
      return make_unexpected(reason.error());
    if (!origin)
      return make_unexpected(origin.error());
    if (*reason == WorkActivationReason::kRunStartSeed)
      next_ = 0U;
    evidence_->tags.push_back(context.tag());
    evidence_->origins.push_back(*origin);
    evidence_->reasons.push_back(*reason);
    // The route holds the whole finite stream; capacity retries cannot add turns.
    auto emitted = out.emit(next_);
    if (!emitted)
      return emitted;
    ++next_;
    if (next_ < 100U)
      return context.request_continuation();
    return context.request_source_end_of_stream();
  }

 private:
  std::shared_ptr<Evidence> evidence_;
  NotificationSource ready_;
  std::uint32_t next_{};
};

class CounterSink final : public Operator<> {
 public:
  explicit CounterSink(std::shared_ptr<Evidence> evidence) : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> in;
  void setup(OperatorSpec& spec) override { spec.input(in, "in").queue_depth(100U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    evidence_->received.push_back(sample->data);
    return {};
  }

 private:
  std::shared_ptr<Evidence> evidence_;
};

class EndOfInputRecords final : public Operator<> {
 public:
  Output<std::uint32_t> out;
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
    spec.output(out, "out").max_emits_per_compute(2U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    // Application end-of-input records request reconstruction from finished acquisitions.
    // Both fit the input queue; runtime EOS follows these real records in order.
    auto first = out.emit(std::uint32_t{100U});
    if (!first)
      return first;
    auto second = out.emit(std::uint32_t{1U});
    if (!second)
      return second;
    return context.request_source_end_of_stream();
  }

 private:
  NotificationSource ready_;
};

class HostImageMemory final : public TensorMemoryReference {
 public:
  explicit HostImageMemory(std::uint32_t value) : pixels(64U, value) {}
  std::vector<std::uint32_t> pixels;
};

Tensor make_owned_image(std::uint32_t value) {
  auto owner = std::make_shared<HostImageMemory>(value);
  auto context = std::make_shared<DLManagedTensorContext>();
  context->memory_reference = owner;
  context->dl_shape = {8, 8};
  auto& tensor = context->tensor.dl_tensor;
  tensor.data = owner->pixels.data();
  tensor.device = DLDevice{.device_type = kDLCPU, .device_id = 0};
  tensor.ndim = 2;
  tensor.dtype = DLDataType{.code = kDLUInt, .bits = 32U, .lanes = 1U};
  tensor.shape = context->dl_shape.data();
  tensor.strides = nullptr;
  tensor.byte_offset = 0U;
  return Tensor{std::move(context)};
}

constexpr TensorRepresentation kImageRepresentation{
    .memory_kind = MemoryKind::kHost,
    .dtype = DLDataType{.code = kDLUInt, .bits = 32U, .lanes = 1U},
    .rank = 2U,
};

class Reconstruct final : public Operator<> {
 public:
  explicit Reconstruct(std::shared_ptr<Evidence> evidence) : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> in;
  Output<Tensor> images;
  void setup(OperatorSpec& spec) override {
    spec.input(in, "in").queue_depth(2U);
    spec.output(images, "images")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = kImageRepresentation,
            .bounds = tensor_bounds(64U * sizeof(std::uint32_t)),
            .storage = TensorOutputStorage::kPassThrough,
        });
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in}).allow_continuation();
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto reason = context.activation_reason();
    auto origin = context.origin_tag();
    if (!reason)
      return make_unexpected(reason.error());
    if (!origin)
      return make_unexpected(origin.error());
    if (*reason == WorkActivationReason::kInput) {
      auto sample = in.receive();
      if (!sample)
        return make_unexpected(sample.error());
      if ((sample->data != 100U && sample->data != 1U) ||
          (!evidence_->admitted.empty() && index_ != 100U)) {
        return make_unexpected(Error{ErrorCode::kFailure, "input replaced an unfinished job"});
      }
      count_ = sample->data;
      job_ = static_cast<std::uint32_t>(evidence_->admitted.size());
      evidence_->admitted.push_back(count_);
      evidence_->origins.push_back(*origin);
      index_ = 0U;
      pending_.reset();
    } else if (*reason != WorkActivationReason::kContinuation ||
               *origin != evidence_->origins.at(job_)) {
      return make_unexpected(Error{ErrorCode::kFailure, "continuation lost its job origin"});
    }
    if (!pending_)
      pending_.emplace(make_owned_image(job_ * 1000U + index_));
    auto attempt = images.try_emit(*pending_);
    if (!attempt)
      return make_unexpected(attempt.error());
    if (attempt->blocked()) {
      const auto wait_token = attempt->wait_token();
      if (!wait_token)
        return make_unexpected(
            Error{ErrorCode::kProtocolError, "blocked publication has no wait token"});
      ++evidence_->capacity_waits;
      // Keep the same owned Tensor and index. This token belongs to this rejection.
      return context.request_continuation_when_writable(*wait_token);
    }
    pending_.reset();
    ++index_;
    if (index_ < count_)
      return context.request_continuation();
    return {};  // Completes this job; upstream EOS must still drain the queued job.
  }

 private:
  std::shared_ptr<Evidence> evidence_;
  std::optional<Tensor> pending_;
  std::uint32_t count_{};
  std::uint32_t job_{};
  std::uint32_t index_{};
};

class ImageSink final : public Operator<> {
 public:
  explicit ImageSink(std::shared_ptr<Evidence> evidence) : evidence_(std::move(evidence)) {}
  Input<Tensor> in;
  void setup(OperatorSpec& spec) override {
    spec.input(in, "in").queue_depth(1U).expects_tensor(
        TensorInputSpec{.representation = kImageRepresentation});
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    const auto& image = sample->data;
    const auto* pixels = image.data_as<std::uint32_t>();
    const auto index = evidence_->received.size();
    const auto expected = index < 100U ? static_cast<std::uint32_t>(index) : 1000U;
    if (image.shape() != std::vector<std::int64_t>{8, 8} || pixels == nullptr ||
        !std::all_of(pixels, pixels + 64U, [expected](auto value) { return value == expected; })) {
      return make_unexpected(Error{ErrorCode::kFailure, "image pixels or order differ"});
    }
    evidence_->received.push_back(expected);
    return {};
  }

 private:
  std::shared_ptr<Evidence> evidence_;
};

bool drain(Graph& graph) {
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.serialization_domain_splits = SerializationDomainSplitPolicy::kAllow;
  auto plan = compile(graph, options);
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return false;
  }
  auto session = run_async(plan);
  const bool finished = session.wait_for(5s);
  if (!finished)
    session.request_stop();  // Failure cleanup, never the successful completion mechanism.
  session.wait();
  return finished && session.termination() == RunTermination::kCompleted &&
         session.diagnostics().empty();
}

bool run_counter(bool split) {
  auto evidence = std::make_shared<Evidence>();
  Graph graph{"continuation-counter"};
  const auto counter = graph.op<Counter>("counter", evidence);
  const auto sink = graph.op<CounterSink>("sink", evidence);
  graph.add_flow(counter->out, sink->in, ConnectionOptions{.queue_depth = 100U});
  if (split) {
    graph.partition("counter").add(counter);
    graph.partition("sink").add(sink);
  } else {
    graph.partition("pipeline").add(counter).add(sink);
  }
  if (!drain(graph) || evidence->received.size() != 100U || evidence->tags.size() != 100U)
    return false;
  auto current_tag = evidence->tags.begin();
  for (std::size_t index = 0U; index < 100U; ++index, ++current_tag) {
    if (evidence->received[index] != index || evidence->origins[index] != evidence->tags[0] ||
        evidence->reasons[index] != (index == 0U ? WorkActivationReason::kRunStartSeed
                                                 : WorkActivationReason::kContinuation) ||
        std::find(evidence->tags.begin(), current_tag, *current_tag) != current_tag)
      return false;
  }
  std::cout << "counter: 0..99; one seed, 99 continuations; natural EOS\n";
  return true;
}

bool run_images(bool split) {
  auto evidence = std::make_shared<Evidence>();
  Graph graph{"continuation-images"};
  const auto records = graph.op<EndOfInputRecords>("records");
  const auto reconstruct = graph.op<Reconstruct>("reconstruct", evidence);
  const auto sink = graph.op<ImageSink>("sink", evidence);
  graph.add_flow(records->out, reconstruct->in, ConnectionOptions{.queue_depth = 2U});
  graph.add_flow(reconstruct->images, sink->in, ConnectionOptions{.queue_depth = 1U});
  if (split) {
    graph.partition("records").add(records);
    graph.partition("reconstruct").add(reconstruct);
    graph.partition("sink").add(sink);
  } else {
    graph.partition("pipeline").add(records).add(reconstruct).add(sink);
  }
  if (!drain(graph) || evidence->admitted != std::vector<std::uint32_t>{100U, 1U} ||
      evidence->received.size() != 101U || evidence->origins.size() != 2U ||
      evidence->origins[0] == evidence->origins[1])
    return false;
  std::cout << "images: 100 + 1 ordered owned images; " << evidence->capacity_waits
            << " capacity waits; natural EOS\n";
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--split")) {
    std::cerr << "usage: cooperative_continuation <counter|images> [--split]\n";
    return 1;
  }
  const std::string_view scenario{argv[1]};
  const bool split = argc == 3;
  const bool passed = scenario == "counter"  ? run_counter(split)
                      : scenario == "images" ? run_images(split)
                                             : false;
  if (!passed)
    std::cerr << "cooperative continuation example failed\n";
  return passed ? 0 : 1;
}
