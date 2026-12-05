// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone example and hardware self-test; no camera, IGX or DOCA is required.
//
//   Host producer (120 Hz) --mapped slot--> CUDA OnCondition --> Source --> Transform --> Sink
//                                             ready == 1       copy       x * 3 + 7     verify
//                                                              ready = 0
//   |---------------- application thread ----------------| |---- GPU-resident partition ----|
//
// Protocol (one producer, one slot):
// 1. The application waits for partition.gpu_resident().wait_until_running() before production.
// 2. The host waits for ready == 0, writes sequence + payload, then release-stores ready = 1.
// 3. check_ready acquire-loads ready. The level condition leaves the slot unchanged.
// 4. The source CUDA kernel copies the entire slot into a runtime-pool device tensor, then
//    release-stores ready = 0. Clearing in check_ready would allow the host to overwrite data
//    before the source read it. Downstream operators use the independent device tensor.
// 5. The host acquire-loads ready before reusing the slot. This is backpressure: if the GPU is
//    late, publication waits; frames are never overwritten. 120 Hz is a target, not a deadline.
// 6. Source ComputeCalls ends the device loop after 120 frames. After producer join, session
//    completion and CUDA synchronization, the host inspects sink-written mapped results.
//
// The bound condition signature has no user arguments. This single-instance example initializes
// a device-symbol pointer to the mapped allocation before startup. Multiple concurrent instances
// would need distinct condition bindings/state; this example makes no such claim.
//
// Built-in checks: true GPU-resident selection, exactly one capture-time compute per operator,
// 50 ms initial idle, 120 publications/receipts, sequence order, all transformed values and finite
// completion. Startup/processing have a 10 s watchdog; CTest has a 30 s outer timeout.
// Exit: 0 = PASS, 1 = failure, 77 = unsupported CUDA hardware (never a host-mode PASS).
// Requires the SDK's CUDA conditional-graph + mapped-memory/system-scope-atomic support.
//
// From an SDK build: build the gpu_resident_mapped_input example target, then run it directly.
// From installed SDK sources, in examples/cuda_graph_region/cpp:
//   cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/installed/sdk
//   cmake --build build --target gpu_resident_mapped_input
//   ./build/gpu_resident_mapped_input

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace {
using namespace std::chrono_literals;
using namespace holoscan;
constexpr unsigned kFrames = 120U;
constexpr unsigned kValues = 64U;
constexpr std::array<std::int64_t, 1> kShape{kValues + 1U};
constexpr TensorRepresentation kRepresentation{.memory_kind = MemoryKind::kCudaDevice,
                                               .dtype = DLDataType{kDLUInt, 32U, 1U},
                                               .rank = 1U,
                                               .strides = TensorStridePolicy::kContiguousOnly};

struct SharedSlot {
  alignas(4) unsigned ready{};
  unsigned sequence{};
  unsigned payload[kValues]{};
  // Only the sink writes these fields. The host reads them after the run has quiesced.
  unsigned received{};
  unsigned errors{};
  unsigned checksums[kFrames]{};
};
using SystemAtomic = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;
__device__ SharedSlot* device_slot;

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}
class MappedSlot {
 public:
  MappedSlot() {
    void* allocation{};
    check_cuda(cudaHostAlloc(&allocation, sizeof(SharedSlot), cudaHostAllocMapped));
    host = static_cast<SharedSlot*>(allocation);
    std::construct_at(host);
    const auto mapped = cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0U);
    if (mapped != cudaSuccess) {
      static_cast<void>(cudaFreeHost(host));
      host = nullptr;
      check_cuda(mapped);
    }
  }
  ~MappedSlot() { static_cast<void>(cudaFreeHost(host)); }
  MappedSlot(const MappedSlot&) = delete;
  MappedSlot& operator=(const MappedSlot&) = delete;
  SharedSlot* host{};
  SharedSlot* device{};
  std::array<std::atomic<unsigned>, 3> captures{};
};

__global__ void check_ready(CUDAConditionResult* result) {
  result->ready = SystemAtomic{device_slot->ready}.load(cuda::memory_order_acquire);
  result->error = 0U;
}
__global__ void read_frame(SharedSlot* slot, unsigned* output) {
  output[0] = slot->sequence;
  for (unsigned i = 0; i < kValues; ++i) {
    output[i + 1U] = slot->payload[i];
  }
  SystemAtomic{slot->ready}.store(0U, cuda::memory_order_release);
}
__global__ void process_frame(const unsigned* input, unsigned* output) {
  const unsigned i = threadIdx.x;
  if (i == 0U) {
    output[0] = input[0];
  }
  output[i + 1U] = input[i + 1U] * 3U + 7U;
}
__global__ void verify_frame(const unsigned* input, SharedSlot* slot) {
  const unsigned sequence = input[0];
  const unsigned index = slot->received++;
  if (sequence != index + 1U || index >= kFrames) {
    ++slot->errors;
  }
  unsigned sum{};
  for (unsigned i = 0; i < kValues; ++i) {
    const unsigned value = input[i + 1U];
    if (value != (sequence * 1000U + i) * 3U + 7U) {
      ++slot->errors;
    }
    sum += value;
  }
  if (index < kFrames) {
    slot->checksums[index] = sum;
  }
}

TensorOutputSpec output_spec() {
  return {.representation = kRepresentation,
          .bounds = tensor_bounds(kShape),
          .storage = TensorOutputStorage::kRuntimePool};
}
expected<void, Error> launch_status() {
  return cudaGetLastError() == cudaSuccess ? expected<void, Error>{}
                                           : make_unexpected(Error{ErrorCode::kFailure});
}
class Source final : public Operator<> {
 public:
  explicit Source(std::shared_ptr<MappedSlot> memory) : memory_(std::move(memory)) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output").max_emits_per_compute(1U).produces_tensor(output_spec());
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override {
    auto binding = bind_condition(&check_ready);
    Contract result;
    result.trigger(OnCondition{condition("frame_ready", binding, ConditionOptions{}),
                               ConditionFiring::kLevelTriggered});
    result.complete_after(ComputeCalls{.limit = kFrames});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++memory_->captures[0];
    auto loan = output.allocate_tensor(kShape);
    if (!loan) {
      return make_unexpected(std::move(loan.error()));
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(std::move(writer.error()));
    }
    read_frame<<<1, 1, 0, context.cuda_stream().get()>>>(memory_->device,
                                                         static_cast<unsigned*>(writer->data()));
    if (auto status = launch_status(); !status) {
      return status;
    }
    if (auto status = std::move(*writer).commit(); !status) {
      return status;
    }
    return output.emit(std::move(*loan));
  }
  Output<Tensor> output;

 private:
  std::shared_ptr<MappedSlot> memory_;
};
class Transform final : public Operator<> {
 public:
  explicit Transform(std::shared_ptr<MappedSlot> memory) : memory_(std::move(memory)) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(1U).expects_tensor({.representation = kRepresentation});
    spec.output(output, "output").max_emits_per_compute(1U).produces_tensor(output_spec());
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++memory_->captures[1];
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample.error()));
    }
    auto loan = output.allocate_tensor(kShape);
    if (!loan) {
      return make_unexpected(std::move(loan.error()));
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(std::move(writer.error()));
    }
    process_frame<<<1, kValues, 0, context.cuda_stream().get()>>>(
        static_cast<const unsigned*>(sample->data.data()), static_cast<unsigned*>(writer->data()));
    if (auto status = launch_status(); !status) {
      return status;
    }
    if (auto status = std::move(*writer).commit(); !status) {
      return status;
    }
    return output.emit(std::move(*loan));
  }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  std::shared_ptr<MappedSlot> memory_;
};
class Sink final : public Operator<> {
 public:
  explicit Sink(std::shared_ptr<MappedSlot> memory) : memory_(std::move(memory)) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(1U).expects_tensor({.representation = kRepresentation});
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++memory_->captures[2];
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample.error()));
    }
    verify_frame<<<1, 1, 0, context.cuda_stream().get()>>>(
        static_cast<const unsigned*>(sample->data.data()), memory_->device);
    return launch_status();
  }
  Input<Tensor> input;

 private:
  std::shared_ptr<MappedSlot> memory_;
};

// Demonstrate device-controlled readiness, processing, and finite completion.
int demonstrate() {
  int devices{};
  const auto available = cudaGetDeviceCount(&devices);
  if (available != cudaSuccess || devices == 0) {
    std::cout << "SKIP: no usable CUDA device: " << cudaGetErrorString(available) << "\n";
    return 77;
  }
  check_cuda(available);
  check_cuda(cudaSetDevice(0));
  int mapped{}, driver{};
  check_cuda(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, 0));
  check_cuda(cudaDriverGetVersion(&driver));
  if (mapped == 0) {
    std::cout << "SKIP: CUDA mapped host memory is unavailable\n";
    return 77;
  }
  auto memory = std::make_shared<MappedSlot>();
  check_cuda(cudaMemcpyToSymbol(device_slot, &memory->device, sizeof(memory->device)));
  Graph graph{"mapped-input"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<Source>("source", memory);
  auto transform = graph.op<Transform>("transform", memory);
  auto sink = graph.op<Sink>("sink", memory);
  graph.add_flow(source->output, transform->input, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(transform->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("pipeline").add(source, transform, sink);
  graph.region("capture").add(source).add(transform).add(sink).constrain(
      RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  options.deployment.bind_tensor_output_device({"transform", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  if (!plan.ok()) {
    throw std::runtime_error(std::string{plan.json()});
  }
  // Compile the real application even on devices that cannot execute the persistent graph.
  if (driver < 12030) {
    std::cout << "SKIP: graph compilation passed; GPU-resident execution requires CUDA conditional "
                 "graphs\n";
    return 77;
  }
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  auto startup = std::async(std::launch::async, [status] { return status.wait_until_running(); });
  if (startup.wait_for(10s) != std::future_status::ready) {
    session.request_stop();
    throw std::runtime_error("GPU-resident startup timed out");
  }
  const auto started = startup.get();
  if (!started) {
    session.request_stop();
    session.wait();
    // Capability checks passed: an unexpected host fallback is a test failure.
    throw std::runtime_error("GPU-resident startup failed: " + started.error().message);
  }
  if (!status.is_running()) {
    throw std::runtime_error("Partition did not remain GPU-resident before production");
  }

  std::atomic<unsigned> published{};
  // This user thread models the external device. It performs no CUDA launches or SDK calls.
  std::jthread producer([&](std::stop_token stop) {
    auto next = std::chrono::steady_clock::now() + 50ms;
    const auto period = std::chrono::nanoseconds{1'000'000'000 / 120};
    for (unsigned frame = 1; frame <= kFrames && !stop.stop_requested(); ++frame) {
      std::this_thread::sleep_until(next);
      while (SystemAtomic{memory->host->ready}.load(cuda::memory_order_acquire) != 0U) {
        if (stop.stop_requested()) {
          return;
        }
        std::this_thread::sleep_for(50us);
      }
      if (stop.stop_requested()) {
        return;
      }
      memory->host->sequence = frame;
      for (unsigned i = 0; i < kValues; ++i) {
        memory->host->payload[i] = frame * 1000U + i;
      }
      SystemAtomic{memory->host->ready}.store(1U, cuda::memory_order_release);
      published.fetch_add(1U, std::memory_order_relaxed);
      // Avoid catch-up bursts when the host or GPU falls behind.
      next = std::chrono::steady_clock::now() + period;
    }
  });
  const bool finished = session.wait_for(10s);
  producer.request_stop();
  producer.join();
  if (!finished) {
    session.request_stop();
  }
  session.wait();
  if (!finished || session.termination() != RunTermination::kCompleted) {
    // A failed terminal run may retain a graph whose quiescence could not be proved.
    // Exit this standalone process without reading or freeing memory that GPU work may use.
    std::cerr << "gpu_resident_mapped_input FAIL: completion was not established; "
                 "exiting without device-wide synchronization or buffer cleanup\n";
    std::_Exit(1);
  }
  check_cuda(cudaDeviceSynchronize());
  bool valid = finished && session.termination() == RunTermination::kCompleted &&
               published == kFrames && memory->host->received == kFrames &&
               memory->host->errors == 0U && memory->host->ready == 0U &&
               memory->captures[0] == 1U && memory->captures[1] == 1U && memory->captures[2] == 1U;
  for (unsigned frame = 1; frame <= kFrames; ++frame) {
    unsigned expected_sum{};
    for (unsigned i = 0; i < kValues; ++i) {
      expected_sum += (frame * 1000U + i) * 3U + 7U;
    }
    valid = valid && memory->host->checksums[frame - 1U] == expected_sum;
  }
  std::cout << "gpu_resident_mapped_input " << (valid ? "PASS" : "FAIL")
            << ": published=" << published << ", received=" << memory->host->received
            << ", errors=" << memory->host->errors
            << ", target_rate=120 Hz, capture_calls=" << memory->captures[0] << '/'
            << memory->captures[1] << '/' << memory->captures[2] << '\n';
  return valid ? 0 : 1;
}
}  // namespace

int main() {
  try {
    return demonstrate();
  } catch (const std::exception& error) {
    std::cerr << "gpu_resident_mapped_input FAIL: " << error.what() << '\n';
    return 1;
  }
}
