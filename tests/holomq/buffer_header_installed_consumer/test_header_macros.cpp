/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Load the standard dependencies before the caller introduces its own macros. The SDK include
// chain, rather than a standard library's handling of those macros, is the subject of this test.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#ifdef NOMINMAX
#error "This regression requires no inherited NOMINMAX definition"
#endif
#if defined(HOLOMQ_TEST_NOMINMAX)
#define NOMINMAX 73
#endif

#if defined(HOLOMQ_TEST_WINDOWS_FIRST)
#include <windows.h>
#endif

#if defined(HOLOMQ_TEST_CALLER)
#undef min
#undef max
#define min(left, right) ((left) + (right) + 170)
#define max(left, right) ((left) + (right) + 230)
#endif

#define HOLOMQ_TEST_STRINGIFY_IMPL(value) #value
#define HOLOMQ_TEST_STRINGIFY(value) HOLOMQ_TEST_STRINGIFY_IMPL(value)

#ifdef min
#define HOLOMQ_TEST_EXPECT_MIN
constexpr std::string_view kMinBefore = HOLOMQ_TEST_STRINGIFY(min(2, 3));
#endif
#ifdef max
#define HOLOMQ_TEST_EXPECT_MAX
constexpr std::string_view kMaxBefore = HOLOMQ_TEST_STRINGIFY(max(2, 3));
#endif

// REQ: CXX-HEADER-001
#if defined(HOLOMQ_TEST_DEVICE_FIRST)
#include <holomq/detail/buffer_pool/device/handle_data.hpp>

// Keep the two include orders distinct during include sorting.
#include <holomq/detail/buffer_pool/host/handle_data.hpp>
#elif defined(HOLOMQ_TEST_HOST_FIRST)
#include <holomq/detail/buffer_pool/host/handle_data.hpp>

// Exercise the opposite order rather than relying on the public header's device-first order.
#include <holomq/detail/buffer_pool/device/handle_data.hpp>
#endif
#include <holomq/buffer.hpp>

#if defined(HOLOMQ_TEST_EXPECT_MIN)
#ifndef min
#error "The public buffer include must preserve the caller's min macro"
#endif
static_assert(kMinBefore == HOLOMQ_TEST_STRINGIFY(min(2, 3)));
#elif defined(min)
#error "The public buffer include must preserve an undefined min macro"
#else
static_assert(std::min(2, 3) == 2);
#endif
#if defined(HOLOMQ_TEST_EXPECT_MAX)
#ifndef max
#error "The public buffer include must preserve the caller's max macro"
#endif
static_assert(kMaxBefore == HOLOMQ_TEST_STRINGIFY(max(2, 3)));
#elif defined(max)
#error "The public buffer include must preserve an undefined max macro"
#else
static_assert(std::max(2, 3) == 3);
#endif

#if defined(HOLOMQ_TEST_NOMINMAX)
#if !defined(NOMINMAX) || NOMINMAX != 73
#error "The public buffer include must preserve the caller's NOMINMAX value"
#endif
#elif defined(NOMINMAX)
#error "The public buffer include must preserve an undefined NOMINMAX"
#endif

static_assert(std::is_standard_layout_v<holomq::detail::device::BufferHandleData>);
static_assert(std::is_trivially_copyable_v<holomq::detail::device::BufferHandleData>);
static_assert(std::is_standard_layout_v<holomq::detail::host::BufferHandleData>);
static_assert(std::is_trivially_copyable_v<holomq::detail::host::BufferHandleData>);

int main() {
  return 0;
}
