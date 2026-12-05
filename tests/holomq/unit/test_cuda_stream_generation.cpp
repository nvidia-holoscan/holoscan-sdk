/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/sync/cuda_stream_generation.hpp"
#include "cuda/context.hpp"

#include <cuda.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

namespace {

void skip_unless_cuda_available() {
  const CUresult init_result = cuInit(0);
  if (init_result != CUDA_SUCCESS) {
    GTEST_SKIP() << "CUDA driver not available";
  }

  CUdevice device{};
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
    GTEST_SKIP() << "No CUDA device available";
  }
}

[[nodiscard]] holomq::cuda::Context make_cuda_context() {
  CUdevice device{};
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
    return {};
  }
  return holomq::cuda::Context{device};
}

}  // namespace

TEST(CudaStreamGenerationTest, RejectsInvalidInputs) {
  skip_unless_cuda_available();

  holomq::cuda::Context cuda_ctx = make_cuda_context();
  ASSERT_TRUE(static_cast<bool>(cuda_ctx));
  ASSERT_EQ(cuCtxSetCurrent(cuda_ctx.get()), CUDA_SUCCESS);

  CUstream stream{};
  ASSERT_EQ(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);

  EXPECT_FALSE(holomq::stream_write_generation(nullptr, 0x1000U, 1U));
  EXPECT_FALSE(holomq::stream_wait_generation(nullptr, 0x1000U, 1U));
  EXPECT_FALSE(holomq::stream_write_generation(stream, 0U, 1U));
  EXPECT_FALSE(holomq::stream_wait_generation(stream, 0U, 1U));

  ASSERT_EQ(cuStreamDestroy(stream), CUDA_SUCCESS);
}

// Review feedback on MR !5169 (M1): a single sentinel check on UINT64_MAX does not close the
// stream-wedge finding, because CU_STREAM_WAIT_VALUE_GEQ uses a cyclic signed comparison rather
// than a plain >=. With a current device word of 0, a forged value of INT64_MAX is "not yet
// reached" under that comparison and would block the stream for an unbounded time. Both boundary
// values must be rejected before cuStreamWaitValue64 is ever enqueued -- neither check below
// touches a real device word, so a rejection that regressed into actually enqueuing a blocking
// wait would hang this test rather than fail it quickly.
TEST(CudaStreamGenerationTest, RejectsImplausiblyLargeGenerationValues) {
  skip_unless_cuda_available();

  holomq::cuda::Context cuda_ctx = make_cuda_context();
  ASSERT_TRUE(static_cast<bool>(cuda_ctx));
  ASSERT_EQ(cuCtxSetCurrent(cuda_ctx.get()), CUDA_SUCCESS);

  CUstream stream{};
  ASSERT_EQ(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);

  EXPECT_FALSE(
      holomq::stream_wait_generation(stream, 0x1000U, std::numeric_limits<std::uint64_t>::max()));
  EXPECT_FALSE(holomq::stream_wait_generation(
      stream, 0x1000U, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));

  ASSERT_EQ(cuStreamDestroy(stream), CUDA_SUCCESS);
}

TEST(CudaStreamGenerationTest, WriteThenWaitOnDeviceWord) {
  skip_unless_cuda_available();

  holomq::cuda::Context cuda_ctx = make_cuda_context();
  ASSERT_TRUE(static_cast<bool>(cuda_ctx));
  ASSERT_EQ(cuCtxSetCurrent(cuda_ctx.get()), CUDA_SUCCESS);

  CUdeviceptr device_word{};
  ASSERT_EQ(cuMemAlloc(&device_word, sizeof(std::uint64_t)), CUDA_SUCCESS);

  std::uint64_t zero = 0U;
  ASSERT_EQ(cuMemcpyHtoD(device_word, &zero, sizeof(zero)), CUDA_SUCCESS);
  // A pageable HtoD copy may return after staging but before its DMA completes. Ensure the
  // initialization cannot race the nonblocking stream memory operations below.
  ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);

  CUstream write_stream{};
  CUstream wait_stream{};
  ASSERT_EQ(cuStreamCreate(&write_stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamCreate(&wait_stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);

  ASSERT_TRUE(holomq::stream_write_generation(write_stream, device_word, 1U));
  ASSERT_TRUE(holomq::stream_wait_generation(wait_stream, device_word, 1U));

  ASSERT_EQ(cuStreamSynchronize(write_stream), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamSynchronize(wait_stream), CUDA_SUCCESS);

  std::uint64_t observed = 0U;
  ASSERT_EQ(cuMemcpyDtoH(&observed, device_word, sizeof(observed)), CUDA_SUCCESS);
  EXPECT_EQ(observed, 1U);

  ASSERT_EQ(cuStreamDestroy(write_stream), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamDestroy(wait_stream), CUDA_SUCCESS);
  ASSERT_EQ(cuMemFree(device_word), CUDA_SUCCESS);
}
