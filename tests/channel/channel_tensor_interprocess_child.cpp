/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone child process for direct Tensor Channel interprocess tests.
 */

#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>

#include "../../src/core/domain/tensor_access.hpp"
#include "../../src/holomq/buffer_pool/sync/stream_release.hpp"
#include "channel_test_support.hpp"

namespace {

[[nodiscard]] bool read_host_pattern(const void* const ptr, const std::size_t size_bytes,
                                     const std::uint32_t seed) {
  const auto* words = static_cast<const std::uint32_t*>(ptr);
  const std::size_t word_count = size_bytes / sizeof(std::uint32_t);
  for (std::size_t i = 0; i < word_count; ++i) {
    if (words[i] != seed + static_cast<std::uint32_t>(i)) {
      return false;
    }
  }
  return true;
}

using holoscan::channel_test::read_exact;
using holoscan::channel_test::write_exact;

[[nodiscard]] holoscan::channel_test::PipeHandle env_fd(const char* const name) {
  return holoscan::test::subprocess::pipe_from_environment(name);
}

[[nodiscard]] std::uint32_t env_u32(const char* const name, const std::uint32_t fallback) {
  const char* const value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return fallback;
  }
  return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

[[nodiscard]] std::uint64_t env_u64(const char* const name, const std::uint64_t fallback) {
  const char* const value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return fallback;
  }
  return static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10));
}

[[nodiscard]] std::string env_string(const char* const name) {
  const char* const value = std::getenv(name);
  return value == nullptr ? std::string{} : std::string{value};
}

[[nodiscard]] int finish(const holoscan::channel_test::PipeHandle result_fd,
                         const std::uint8_t code) {
  static_cast<void>(write_exact(result_fd, &code, sizeof(code)));
  holoscan::test::subprocess::close_pipe(result_fd);
  return code == 0U ? 0 : 1;
}

[[nodiscard]] bool wait_for_start(const holoscan::channel_test::PipeHandle start_fd,
                                  bool keep_open = false) {
  std::uint8_t start_code = 0U;
  const bool started = read_exact(start_fd, &start_code, sizeof(start_code)) && start_code == 1U;
  if (!keep_open) {
    holoscan::test::subprocess::close_pipe(start_fd);
  }
  return started;
}

// The command pipe holds the slow GPU reader independently of publisher scheduling.
// All consumers register before dropping the final Tensor, just as a native fan-out does.
[[nodiscard]] int run_fanout(holoscan::Tensor tensor, holoscan::channel_test::PipeHandle result_fd,
                             holoscan::channel_test::PipeHandle command_fd, std::size_t bytes,
                             std::uint32_t seed, bool sdk, bool hold) {
  using Lifetime = holomq::cuda::StreamLifetime;
  std::array<cudaStream_t, 2U> streams{};
  std::array<std::shared_ptr<Lifetime>, 2U> owners{};
  std::array<std::shared_ptr<const Lifetime>, 2U> identities{};
  void* results{};
  void* device_results{};
  std::uint32_t* gate{};
  if (cudaMalloc(&device_results, bytes * streams.size()) != cudaSuccess ||
      cudaMallocHost(&results, bytes * streams.size()) != cudaSuccess ||
      cudaHostAlloc(&gate, sizeof(*gate), cudaHostAllocMapped) != cudaSuccess) {
    return finish(result_fd, 30U);
  }
  *gate = 0U;
  void* device_gate{};
  if (cudaHostGetDevicePointer(&device_gate, gate, 0U) != cudaSuccess) {
    return finish(result_fd, 31U);
  }
  // RAII opens the GPU gate before any stream cleanup, including failed handshakes.
  struct Cleanup {
    std::array<cudaStream_t, 2U>& streams;
    std::uint32_t* gate;
    void* results;
    void* device_results;
    ~Cleanup() {
      std::atomic_ref<std::uint32_t>(*gate).store(1U, std::memory_order_release);
      for (auto stream : streams) {
        if (stream != nullptr) {
          static_cast<void>(cudaStreamSynchronize(stream));
          static_cast<void>(cudaStreamDestroy(stream));
        }
      }
      static_cast<void>(cudaFree(device_results));
      static_cast<void>(cudaFreeHost(results));
      static_cast<void>(cudaFreeHost(gate));
    }
  } const cleanup{streams, gate, results, device_results};
  for (std::size_t i = 0U; i < streams.size(); ++i) {
    if (cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) != cudaSuccess) {
      return finish(result_fd, 32U);
    }
    if (sdk) {
      owners[i] = std::make_shared<Lifetime>(streams[i], 0);
      identities[i] = owners[i];
    }
    const holoscan::detail::TensorConsumerScope scope{streams[i], &identities[i]};
    if (!tensor.synchronize_for_consumer_stream(streams[i]) ||
        !holoscan::detail::TensorAccess::register_consumer_stream(
            tensor, streams[i], identities[i])) {
      return finish(result_fd, 33U);
    }
    if (i == 1U && cuStreamWaitValue32(streams[i],
                                       reinterpret_cast<CUdeviceptr>(device_gate),
                                       1U,
                                       CU_STREAM_WAIT_VALUE_EQ) != CUDA_SUCCESS) {
      return finish(result_fd, 34U);
    }
    auto* device_output = static_cast<std::uint8_t*>(device_results) + bytes * i;
    if (cudaMemcpyAsync(device_output, tensor.data(), bytes, cudaMemcpyDefault, streams[i]) !=
            cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(results) + bytes * i,
                        device_output,
                        bytes,
                        cudaMemcpyDeviceToHost,
                        streams[i]) != cudaSuccess) {
      return finish(result_fd, 35U);
    }
    holoscan::detail::TensorAccess::record_consumer_completion(tensor, streams[i]);
  }
  // The parent's check needs the fast reader's whole stream complete, including the consumer
  // completion recorded after its reads, while the slow reader stays gated. Poll the stream rather
  // than synchronize it: on some platforms synchronizing one stream can wait for the gated one. If
  // it cannot complete while the slow reader is gated, report that both readers are pending.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{3};
  cudaError_t fast_status = cudaStreamQuery(streams[0]);
  while (fast_status == cudaErrorNotReady && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::microseconds{100});
    fast_status = cudaStreamQuery(streams[0]);
  }
  if (fast_status == cudaErrorNotReady) {
    static_cast<void>(cudaGetLastError());
  } else if (fast_status != cudaSuccess || !read_host_pattern(results, bytes, seed)) {
    return finish(result_fd, 36U);
  }
  if (!hold) {
    tensor = holoscan::Tensor{};
  }
  constexpr std::uint8_t kFastReaderDone = 3U;
  constexpr std::uint8_t kBothReadersPending = 4U;
  const std::uint8_t fast_report =
      fast_status == cudaSuccess ? kFastReaderDone : kBothReadersPending;
  if (!write_exact(result_fd, &fast_report, sizeof(fast_report))) {
    return 1;
  }
  std::uint8_t command{};
  if (!read_exact(command_fd, &command, sizeof(command)) || command != 2U) {
    return finish(result_fd, 37U);
  }
  holoscan::test::subprocess::close_pipe(command_fd);
  std::atomic_ref<std::uint32_t>(*gate).store(1U, std::memory_order_release);
  for (std::size_t i = 0U; i < streams.size(); ++i) {
    if (sdk) {
      owners[i]->close();
    }
    if (cudaStreamSynchronize(streams[i]) != cudaSuccess ||
        !read_host_pattern(static_cast<std::uint8_t*>(results) + bytes * i, bytes, seed)) {
      return finish(result_fd, 38U);
    }
    if (sdk && !owners[i]->publish_retired()) {
      return finish(result_fd, 39U);
    }
  }
  tensor = holoscan::Tensor{};
  holomq::EndpointStream::drain_retirements();
  return finish(result_fd, 0U);
}

}  // namespace

int main() {
  const holoscan::channel_test::PipeHandle result_fd = env_fd("HOLOSCAN_CHANNEL_TENSOR_RESULT_FD");
  const holoscan::channel_test::PipeHandle start_fd = env_fd("HOLOSCAN_CHANNEL_TENSOR_START_FD");
  const std::string channel_name = env_string("HOLOSCAN_CHANNEL_TENSOR_NAME");
  const std::uint64_t expected_bytes = env_u64("HOLOSCAN_CHANNEL_TENSOR_EXPECTED_BYTES", 0U);
  const std::uint32_t expected_seed = env_u32("HOLOSCAN_CHANNEL_TENSOR_EXPECTED_SEED", 0U);
  const bool fanout = env_u32("HOLOSCAN_CHANNEL_TENSOR_FANOUT", 0U) != 0U;
  const bool device_async = env_u32("HOLOSCAN_CHANNEL_TENSOR_DEVICE_ASYNC", 0U) != 0U;
  if (!holoscan::test::subprocess::valid_pipe(result_fd) ||
      !holoscan::test::subprocess::valid_pipe(start_fd) || channel_name.empty() ||
      expected_bytes == 0U) {
    return 1;
  }

  if (!wait_for_start(start_fd, fanout)) {
    return finish(result_fd, 9U);
  }

  auto runtime = holoscan::ChannelRuntime::create();
  if (!runtime) {
    return finish(result_fd, 10U);
  }

  holoscan::ChannelOptions options{};
  options.queue_policy = holoscan::ChannelQueuePolicy::kBlocking;
  options.max_subscriber_queue_depth = env_u32("HOLOSCAN_CHANNEL_TENSOR_MAX_QUEUE_DEPTH", 8U);
  options.subscriber_queue_depth = options.max_subscriber_queue_depth;
  options.max_subscriber_borrowed_samples = env_u32("HOLOSCAN_CHANNEL_TENSOR_MAX_BORROWED", 0U);
  options.max_borrowed_samples = options.max_subscriber_borrowed_samples;
  options.expected_recipient_count = 1U;
  options.enable_event_wake = env_u32("HOLOSCAN_CHANNEL_TENSOR_EVENT_WAKE", 0U) != 0U;
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;

  auto subscriber = runtime->create_subscriber<holoscan::Tensor>(channel_name, options);
  if (!subscriber) {
    return finish(result_fd, 11U);
  }
  constexpr std::uint8_t kSubscriberReady = 1U;
  if (!write_exact(result_fd, &kSubscriberReady, sizeof(kSubscriberReady))) {
    return 1;
  }

  // BufferHandle import includes a CUDA VMM generation sidecar even when payload bytes live in
  // host shared memory. Initialize CUDA only after the subscriber attaches so service matching is
  // independent of device setup.
  if (cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
    return finish(result_fd, 12U);
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    auto received = subscriber->receive_sample();
    if (!received) {
      if (received.error().code != holoscan::ErrorCode::kNotReady) {
        return finish(result_fd, 13U);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      continue;
    }

    holoscan::Sample<holoscan::Tensor> sample = std::move(received).value();
    if (sample.metadata.payload_kind != holoscan::PayloadKind::kDescriptorBacked ||
        sample.metadata.byte_size != expected_bytes) {
      return finish(result_fd, 14U);
    }
    if (fanout) {
      return run_fanout(std::move(sample.data),
                        result_fd,
                        start_fd,
                        expected_bytes,
                        expected_seed,
                        env_u32("HOLOSCAN_CHANNEL_TENSOR_SDK_STREAMS", 0U) != 0U,
                        env_u32("HOLOSCAN_CHANNEL_TENSOR_HOLD_LEASE", 0U) != 0U);
    }
    if (device_async) {
      if (!sample.data.is_read_only() || sample.data.device().device_type != kDLCUDA ||
          static_cast<std::uint64_t>(sample.data.nbytes()) != expected_bytes) {
        return finish(result_fd, 15U);
      }

      cudaStream_t consumer_stream = nullptr;
      if (cudaStreamCreateWithFlags(&consumer_stream, cudaStreamNonBlocking) != cudaSuccess) {
        return finish(result_fd, 17U);
      }
      void* host_data = nullptr;
      if (cudaMallocHost(&host_data, expected_bytes) != cudaSuccess) {
        static_cast<void>(cudaStreamDestroy(consumer_stream));
        return finish(result_fd, 18U);
      }
      auto synchronized = sample.data.synchronize_for_consumer_stream(consumer_stream);
      if (!synchronized ||
          cudaMemcpyAsync(host_data,
                          sample.data.data(),
                          expected_bytes,
                          cudaMemcpyDeviceToHost,
                          consumer_stream) != cudaSuccess ||
          !sample.data.set_deallocation_stream(consumer_stream)) {
        static_cast<void>(cudaStreamSynchronize(consumer_stream));
        sample.data = holoscan::Tensor{};
        static_cast<void>(cudaFreeHost(host_data));
        static_cast<void>(cudaStreamDestroy(consumer_stream));
        return finish(result_fd, 19U);
      }
      constexpr std::uint8_t kConsumerWaitEnqueued = 2U;
      if (!write_exact(result_fd, &kConsumerWaitEnqueued, sizeof(kConsumerWaitEnqueued))) {
        static_cast<void>(cudaStreamSynchronize(consumer_stream));
        sample.data = holoscan::Tensor{};
        static_cast<void>(cudaFreeHost(host_data));
        static_cast<void>(cudaStreamDestroy(consumer_stream));
        return 1;
      }
      if (cudaStreamSynchronize(consumer_stream) != cudaSuccess ||
          !read_host_pattern(host_data, expected_bytes, expected_seed)) {
        sample.data = holoscan::Tensor{};
        static_cast<void>(cudaFreeHost(host_data));
        static_cast<void>(cudaStreamDestroy(consumer_stream));
        return finish(result_fd, 20U);
      }
      sample.data = holoscan::Tensor{};
      static_cast<void>(cudaFreeHost(host_data));
      static_cast<void>(cudaStreamDestroy(consumer_stream));
      return finish(result_fd, 0U);
    }
    if (!sample.data.is_read_only() ||
        static_cast<std::uint64_t>(sample.data.nbytes()) != expected_bytes ||
        !read_host_pattern(sample.data.data(), expected_bytes, expected_seed)) {
      return finish(result_fd, 15U);
    }
    return finish(result_fd, 0U);
  }

  return finish(result_fd, 16U);
}
