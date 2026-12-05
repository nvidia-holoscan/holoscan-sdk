/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstddef>
#include <future>
#include <stdexcept>

#include <gtest/gtest.h>

#include <holoscan/schema/tensor_materialization.hpp>

namespace holoscan::schema {
namespace {

// REQ: TENSOR-SCHEMA-002
TEST(SchemaTensorScopes, MaterializationRestoresStateAfterException) {
  EXPECT_FALSE(WithTensorMaterialization::enabled());
  try {
    const WithTensorMaterialization scope;
    EXPECT_TRUE(WithTensorMaterialization::enabled());
    throw std::runtime_error("unwind materialization scope");
  } catch (const std::runtime_error&) {
  }
  EXPECT_FALSE(WithTensorMaterialization::enabled());
}

// REQ: TENSOR-SCHEMA-003
TEST(SchemaTensorScopes, GatherRestoresNestedThresholdsIncludingZero) {
  EXPECT_FALSE(WithTensorGather::enabled());
  EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
  {
    const WithTensorGather outer(4096U);
    EXPECT_TRUE(WithTensorGather::enabled());
    EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 4096U);
    {
      const WithTensorGather metadata_only(0U);
      EXPECT_TRUE(WithTensorGather::enabled());
      EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
      {
        const WithTensorGather defaults;
        EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 1024U);
      }
      EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
    }
    EXPECT_TRUE(WithTensorGather::enabled());
    EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 4096U);
  }
  EXPECT_FALSE(WithTensorGather::enabled());
  EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
}

// REQ: TENSOR-SCHEMA-003
TEST(SchemaTensorScopes, GatherRestoresOuterThresholdAfterException) {
  {
    const WithTensorGather outer(8192U);
    try {
      const WithTensorGather inner(32U);
      EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 32U);
      throw std::runtime_error("unwind gather scope");
    } catch (const std::runtime_error&) {
    }
    EXPECT_TRUE(WithTensorGather::enabled());
    EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 8192U);
  }
  EXPECT_FALSE(WithTensorGather::enabled());
  EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
}

// REQ: TENSOR-SCHEMA-002
// REQ: TENSOR-SCHEMA-003
TEST(SchemaTensorScopes, MaterializationAndGatherRemainIndependent) {
  const WithTensorGather outer(0U);
  {
    const WithTensorMaterialization materialize;
    EXPECT_TRUE(WithTensorMaterialization::enabled());
    EXPECT_TRUE(WithTensorGather::enabled());
    EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
  }
  EXPECT_FALSE(WithTensorMaterialization::enabled());
  EXPECT_TRUE(WithTensorGather::enabled());
  EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 0U);
}

// REQ: TENSOR-SCHEMA-002
// REQ: TENSOR-SCHEMA-003
TEST(SchemaTensorScopes, ConcurrentThreadsObserveIndependentScopeState) {
  const WithTensorMaterialization materialize;
  const WithTensorGather gather(8192U);
  std::promise<std::array<std::size_t, 3>> worker_active;
  auto active = worker_active.get_future();
  std::promise<void> release_worker;
  auto release = release_worker.get_future();

  auto worker = std::async(std::launch::async, [&] {
    const bool initially_disabled = !WithTensorMaterialization::enabled() &&
                                    !WithTensorGather::enabled() &&
                                    WithTensorGather::size_threshold_bytes() == 0U;
    {
      const WithTensorMaterialization worker_materialize;
      const WithTensorGather worker_gather(64U);
      worker_active.set_value({WithTensorMaterialization::enabled(),
                               WithTensorGather::enabled(),
                               WithTensorGather::size_threshold_bytes()});
      release.wait();
    }
    return initially_disabled && !WithTensorMaterialization::enabled() &&
           !WithTensorGather::enabled() && WithTensorGather::size_threshold_bytes() == 0U;
  });

  const auto observed = active.get();
  EXPECT_EQ(observed, (std::array<std::size_t, 3>{1U, 1U, 64U}));
  EXPECT_TRUE(WithTensorMaterialization::enabled());
  EXPECT_TRUE(WithTensorGather::enabled());
  EXPECT_EQ(WithTensorGather::size_threshold_bytes(), 8192U);
  release_worker.set_value();
  EXPECT_TRUE(worker.get());
}

}  // namespace
}  // namespace holoscan::schema
