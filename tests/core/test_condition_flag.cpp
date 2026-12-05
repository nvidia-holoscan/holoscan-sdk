/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <concepts>
#include <cstdint>
#include <thread>

#include <holoscan/core/condition.hpp>

namespace holoscan {
namespace {

static_assert(!std::default_initializable<ConditionFlag>);
static_assert(std::copy_constructible<ConditionFlag>);
static_assert(noexcept(std::declval<const ConditionFlag&>().get()));
static_assert(noexcept(std::declval<ConditionFlag&>().set(true)));

// REQ: OPERATOR-092
TEST(ConditionFlag, CopiesRetainTheSameNativeStateAfterOriginalDestruction) {
  ConditionFlag retained = [] {
    const ConditionFlag original{true};
    return ConditionFlag{original};
  }();
  ConditionFlag copy = retained;
  EXPECT_TRUE(copy.get());
  retained.set(false);
  EXPECT_FALSE(copy.get());
  copy.set(true);
  EXPECT_TRUE(retained.get());
}

// REQ: OPERATOR-092
TEST(ConditionFlag, AcquireReleasePublishesNativeDataBetweenCopies) {
  ConditionFlag flag{false};
  std::uint32_t payload{};
  constexpr std::uint32_t kRounds = 256;
  const std::jthread writer{[copy = flag, &payload]() mutable {
    for (std::uint32_t index = 1; index <= kRounds; ++index) {
      while (copy.get()) {
        std::this_thread::yield();
      }
      payload = index;
      copy.set(true);
    }
  }};
  for (std::uint32_t index = 1; index <= kRounds; ++index) {
    while (!flag.get()) {
      std::this_thread::yield();
    }
    EXPECT_EQ(payload, index);
    flag.set(false);
  }
}

}  // namespace
}  // namespace holoscan
