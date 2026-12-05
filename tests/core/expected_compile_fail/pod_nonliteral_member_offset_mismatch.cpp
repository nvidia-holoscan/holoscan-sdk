/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include <holoscan/channel/pod_type.hpp>

// A nonconstexpr constructor makes this payload nonliteral while retaining trivial copying.
struct NonliteralOffsetMismatch {
  explicit NonliteralOffsetMismatch(std::uint32_t value) : first(value), second(value) {}
  NonliteralOffsetMismatch() = delete;

  std::uint32_t first;
  std::uint32_t second;
};

static_assert(std::is_standard_layout_v<NonliteralOffsetMismatch>);
static_assert(std::is_trivially_copyable_v<NonliteralOffsetMismatch>);
static_assert(!std::is_default_constructible_v<NonliteralOffsetMismatch>);

template <>
struct holoscan::ChannelTypeIdentity<NonliteralOffsetMismatch> {
  static constexpr std::string_view name = "holoscan.test.NonliteralOffsetMismatch";
  static constexpr std::uint32_t version = 1U;
};

template <>
struct holoscan::ChannelPodLayout<NonliteralOffsetMismatch> {
  // Ordered offsets cover every byte, but the first descriptor selects the second member.
  static constexpr auto fields =
      holoscan::pod_fields(holoscan::pod_field("first", &NonliteralOffsetMismatch::second,
                                               offsetof(NonliteralOffsetMismatch, first)),
                           holoscan::pod_field("second", &NonliteralOffsetMismatch::second,
                                               offsetof(NonliteralOffsetMismatch, second)));
};

// REQ: CHAN-074
int main() {
  // Reject the malformed layout at the admission guard with the focused offset diagnostic.
  (void)holoscan::detail::assert_complete_channel_pod_contract<NonliteralOffsetMismatch>();
}
