/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Load the standard dependencies before introducing the consumer's macros. This makes the
// portable regression exercise SDK declarations rather than the standard library itself.
#include <array>
#include <bit>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>

// REQ: CXX-HEADER-001
#define min(left, right) ((left) < (right) ? (left) : (right))
#define max(left, right) ((left) > (right) ? (left) : (right))

#include <holoscan/channel/pod_type.hpp>
#include <holoscan/core/parameter.hpp>
#include <holoscan/core/schema_identity.hpp>

#ifndef min
#error "SDK headers must preserve the consumer's min macro"
#endif
#ifndef max
#error "SDK headers must preserve the consumer's max macro"
#endif

#if min(2, 3) != 2 || max(2, 3) != 3
#error "SDK headers changed the consumer's min/max macro behavior"
#endif
static_assert(holoscan::valid_schema_name("example.Frame"));
static_assert(!holoscan::valid_schema_name("Frame"));

int main() {
  return 0;
}
