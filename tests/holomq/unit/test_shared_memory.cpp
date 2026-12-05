/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/ref_count/shared_memory.hpp"
#include "buffer_pool/ref_count/windows_mapping_layout.hpp"
#include "platform/host_utils.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#include <aclapi.h>
#endif

namespace {

[[nodiscard]] std::string unique_name() {
  static std::atomic<std::uint64_t> sequence{0U};
  // macOS POSIX SHM names have a much smaller limit than Windows object names.
  std::ostringstream name;
  name << "/hqm_" << std::hex << holomq::platform::process_id() << '_'
       << std::chrono::steady_clock::now().time_since_epoch().count() << '_'
       << sequence.fetch_add(1U, std::memory_order_relaxed);
  return name.str();
}

#if defined(_WIN32)
class PrefixView {
 public:
  explicit PrefixView(const std::string& name, DWORD extra_access = 0U) {
    const std::string suffix = name.substr(1U);
    const std::wstring native = L"Local\\holomq." + std::wstring(suffix.begin(), suffix.end());
    handle_ =
        ::OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE | extra_access, FALSE, native.c_str());
    if (handle_ != nullptr) {
      view_ = ::MapViewOfFile(handle_, FILE_MAP_READ | FILE_MAP_WRITE, 0U, 0U, 0U);
    }
  }
  ~PrefixView() {
    if (view_ != nullptr) {
      static_cast<void>(::UnmapViewOfFile(view_));
    }
    if (handle_ != nullptr) {
      static_cast<void>(::CloseHandle(handle_));
    }
  }
  PrefixView(const PrefixView&) = delete;
  PrefixView& operator=(const PrefixView&) = delete;
  [[nodiscard]] HANDLE handle() const noexcept { return handle_; }
  [[nodiscard]] holomq::detail::WindowsMappingHeader* header() noexcept {
    return static_cast<holomq::detail::WindowsMappingHeader*>(view_);
  }

 private:
  HANDLE handle_{nullptr};
  void* view_{nullptr};
};
#endif

}  // namespace

// REQ: MQ-SHM-001
TEST(SharedMemoryTest, SizedCreateOpenAndPayloadRoundTrip) {
  const auto name = unique_name();
  auto creator = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(creator) << creator.error().message();
  std::uint64_t size = 0U;
  ASSERT_TRUE(creator.size_bytes(&size));
  EXPECT_EQ(size, 37U);
  ASSERT_TRUE(creator.map_and_seal(37U)) << creator.error().message();
  std::memcpy(creator.mapped_base(), "native payload", 15U);

  auto peer = holomq::SharedMemory::open(name);
  ASSERT_TRUE(peer) << peer.error().message();
  ASSERT_TRUE(peer.size_bytes(&size));
#if defined(_WIN32)
  EXPECT_EQ(size, 37U);
#else
  holomq::SharedMemory legacy(name, false);
  struct ::stat backing{};
  ASSERT_EQ(::fstat(legacy.fd_get(), &backing), 0);
  EXPECT_EQ(size, static_cast<std::uint64_t>(backing.st_size));
#endif
  ASSERT_TRUE(peer.map_and_seal(37U)) << peer.error().message();
  EXPECT_EQ(std::memcmp(peer.mapped_base(), "native payload", 15U), 0);
  static_cast<std::byte*>(peer.mapped_base())[36U] = std::byte{0x7A};
  EXPECT_EQ(static_cast<const std::byte*>(creator.mapped_base())[36U], std::byte{0x7A});
  EXPECT_EQ(peer.mapped_size(), 37U);
  EXPECT_FALSE(peer.map_and_seal(37U));
}

// REQ: MQ-SHM-001
TEST(SharedMemoryTest, ExclusiveCreateNeverReopensExistingObject) {
  const auto name = unique_name();
  auto first = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(first) << first.error().message();
  ASSERT_TRUE(first.map_and_seal(37U));
  constexpr std::uint32_t marker = 0xABCDEF12U;
  std::memcpy(first.mapped_base(), &marker, sizeof(marker));
  auto second = holomq::SharedMemory::create(name, 4096U);
  EXPECT_FALSE(second);
  EXPECT_EQ(second.error(), std::errc::file_exists);
  auto peer = holomq::SharedMemory::open(name);
  ASSERT_TRUE(peer) << peer.error().message();
  std::uint64_t size = 0U;
  ASSERT_TRUE(peer.size_bytes(&size));
#if defined(_WIN32)
  EXPECT_EQ(size, 37U);
#else
  holomq::SharedMemory legacy(name, false);
  struct ::stat backing{};
  ASSERT_EQ(::fstat(legacy.fd_get(), &backing), 0);
  EXPECT_EQ(size, static_cast<std::uint64_t>(backing.st_size));
#endif
  ASSERT_TRUE(peer.map_and_seal(37U));
  std::uint32_t observed = 0U;
  std::memcpy(&observed, peer.mapped_base(), sizeof(observed));
  EXPECT_EQ(observed, marker);
}

// REQ: MQ-SHM-002
TEST(SharedMemoryTest, MappingCannotUseAllocationPaddingBeyondLogicalSize) {
  auto memory = holomq::SharedMemory::create(unique_name(), 37U);
  ASSERT_TRUE(memory) << memory.error().message();
  EXPECT_FALSE(memory.map_and_seal(38U));
  EXPECT_FALSE(memory.is_mapped());
  EXPECT_FALSE(memory.map_and_seal(0U));
  ASSERT_TRUE(memory.map_and_seal(37U));
  EXPECT_EQ(memory.mapped_size(), 37U);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(memory.mapped_base()) % holomq::platform::page_size(),
            0U);
}

// REQ: MQ-SHM-001
TEST(SharedMemoryTest, FailedCreationLeavesTheNameAvailable) {
  const auto name = unique_name();
  auto invalid = holomq::SharedMemory::create(name, 0U);
  EXPECT_FALSE(invalid);
  auto overflow = holomq::SharedMemory::create(name, (std::numeric_limits<std::size_t>::max)());
  EXPECT_FALSE(overflow);
  auto valid = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(valid) << valid.error().message();
}

// REQ: MQ-SHM-002
TEST(SharedMemoryTest, InvalidSizeOutputRemainsUnchanged) {
  holomq::SharedMemory empty;
  std::uint64_t output = 91U;
  EXPECT_FALSE(empty.size_bytes(&output));
  EXPECT_EQ(output, 91U);
  auto memory = holomq::SharedMemory::create(unique_name(), 37U);
  ASSERT_TRUE(memory);
  EXPECT_FALSE(memory.size_bytes(nullptr));
  EXPECT_TRUE(memory.size_bytes(&output));
  EXPECT_EQ(output, 37U);
}

// REQ: MQ-SHM-003
TEST(SharedMemoryTest, MovesRetainTheMappingAndReleasePreviousOwnership) {
  const auto name = unique_name();
  auto original = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(original);
  ASSERT_TRUE(original.map_and_seal(37U));
  void* const address = original.mapped_base();
  auto moved = std::move(original);
  EXPECT_FALSE(original.is_mapped());
  EXPECT_EQ(moved.mapped_base(), address);
  holomq::SharedMemory assigned;
  assigned = std::move(moved);
  EXPECT_FALSE(moved.is_mapped());
  EXPECT_EQ(assigned.mapped_base(), address);
}

// REQ: MQ-SHM-003
TEST(SharedMemoryTest, ExistingPeerRemainsMappedAfterCreatorLeaves) {
  const auto name = unique_name();
  holomq::SharedMemory peer;
  {
    auto creator = holomq::SharedMemory::create(name, 37U);
    ASSERT_TRUE(creator);
    ASSERT_TRUE(creator.map_and_seal(37U));
    static_cast<std::byte*>(creator.mapped_base())[0U] = std::byte{0x45};
    peer = holomq::SharedMemory::open(name);
    ASSERT_TRUE(peer);
    ASSERT_TRUE(peer.map_and_seal(37U));
  }
  EXPECT_EQ(static_cast<const std::byte*>(peer.mapped_base())[0U], std::byte{0x45});
#if defined(_WIN32)
  // The remaining native mapping handle keeps the name alive, unlike a POSIX unlink.
  auto late_peer = holomq::SharedMemory::open(name);
  ASSERT_TRUE(late_peer) << late_peer.error().message();
  ASSERT_TRUE(late_peer.map_and_seal(37U));
#else
  EXPECT_FALSE(holomq::SharedMemory::open(name));
#endif
}

// REQ: MQ-SHM-003
TEST(SharedMemoryTest, NameDisappearsAfterLastParticipantLeaves) {
  const auto name = unique_name();
  {
    auto creator = holomq::SharedMemory::create(name, 37U);
    ASSERT_TRUE(creator);
    ASSERT_TRUE(creator.map_and_seal(37U));
    auto peer = holomq::SharedMemory::open(name);
    ASSERT_TRUE(peer);
    ASSERT_TRUE(peer.map_and_seal(37U));
  }
  EXPECT_FALSE(holomq::SharedMemory::open(name));
  auto replacement = holomq::SharedMemory::create(name, 17U);
  ASSERT_TRUE(replacement) << replacement.error().message();
}

// REQ: MQ-SHM-004
TEST(SharedMemoryTest, NativeHeaderValidationReturnsLogicalBytesOnly) {
  constexpr std::size_t prefix = 65536U;
  const holomq::detail::WindowsMappingHeader header{holomq::detail::kWindowsMappingMagic,
                                                    holomq::detail::kWindowsMappingVersion,
                                                    0U,
                                                    prefix,
                                                    37U};
  const auto bytes = holomq::detail::windows_mapping_logical_size(header, prefix + 4096U, prefix);
  ASSERT_TRUE(bytes.has_value());
  EXPECT_EQ(bytes.value(), 37U);
}

// REQ: MQ-SHM-004
TEST(SharedMemoryTest, NativeHeaderRejectsMalformedVersionOffsetsAndBounds) {
  constexpr std::size_t prefix = 65536U;
  const holomq::detail::WindowsMappingHeader valid{holomq::detail::kWindowsMappingMagic,
                                                   holomq::detail::kWindowsMappingVersion,
                                                   0U,
                                                   prefix,
                                                   37U};
  const auto accepts = [&](const holomq::detail::WindowsMappingHeader& header) {
    return holomq::detail::windows_mapping_logical_size(header, prefix + 4096U, prefix).has_value();
  };
  auto bad = valid;
  bad.magic ^= 1U;
  EXPECT_FALSE(accepts(bad));
  bad = valid;
  ++bad.version;
  EXPECT_FALSE(accepts(bad));
  bad = valid;
  bad.reserved = 1U;
  EXPECT_FALSE(accepts(bad));
  bad = valid;
  --bad.prefix_bytes;
  EXPECT_FALSE(accepts(bad));
  bad = valid;
  bad.payload_bytes = 0U;
  EXPECT_FALSE(accepts(bad));
  bad.payload_bytes = 4097U;
  EXPECT_FALSE(accepts(bad));
  bad.payload_bytes = (std::numeric_limits<std::uint64_t>::max)();
  EXPECT_FALSE(accepts(bad));
  EXPECT_FALSE(holomq::detail::windows_mapping_logical_size(valid, prefix - 1U, prefix));
  EXPECT_FALSE(holomq::detail::windows_mapping_logical_size(valid, prefix + 4096U, 0U));
}

#if defined(_WIN32)
// REQ: MQ-SHM-004
TEST(SharedMemoryTest, NativePrefixSnapshotIgnoresLaterMutation) {
  const auto name = unique_name();
  auto creator = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(creator);
  auto peer = holomq::SharedMemory::open(name);
  ASSERT_TRUE(peer);
  PrefixView raw(name);
  ASSERT_NE(raw.header(), nullptr);
  raw.header()->payload_bytes = (std::numeric_limits<std::uint64_t>::max)();
  EXPECT_FALSE(holomq::SharedMemory::open(name));
  std::uint64_t size = 0U;
  ASSERT_TRUE(peer.size_bytes(&size));
  EXPECT_EQ(size, 37U);
  ASSERT_TRUE(peer.map_and_seal(37U));
}

// REQ: MQ-SHM-004
TEST(SharedMemoryTest, NativeOpenRejectsChangedAccessBoundary) {
  const auto name = unique_name();
  auto creator = holomq::SharedMemory::create(name, 37U);
  ASSERT_TRUE(creator);
  PrefixView raw(name, WRITE_DAC);
  ASSERT_NE(raw.handle(), nullptr);
  ASSERT_EQ(::SetSecurityInfo(raw.handle(),
                              SE_KERNEL_OBJECT,
                              DACL_SECURITY_INFORMATION,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr),
            static_cast<DWORD>(ERROR_SUCCESS));
  auto rejected = holomq::SharedMemory::open(name);
  EXPECT_FALSE(rejected);
  EXPECT_EQ(rejected.error(), std::errc::permission_denied);
}

// REQ: MQ-SHM-005
TEST(SharedMemoryTest, NativeConstructionAndTeardownDoNotLeakHandles) {
  {
    auto warmup = holomq::SharedMemory::create(unique_name(), 37U);
    ASSERT_TRUE(warmup);
    ASSERT_TRUE(warmup.map_and_seal(37U));
  }
  DWORD before = 0U;
  ASSERT_TRUE(::GetProcessHandleCount(::GetCurrentProcess(), &before));
  for (int iteration = 0; iteration < 100; ++iteration) {
    auto memory = holomq::SharedMemory::create(unique_name(), 37U);
    ASSERT_TRUE(memory);
    ASSERT_TRUE(memory.map_and_seal(37U));
    auto peer = holomq::SharedMemory::open(memory.name());
    ASSERT_TRUE(peer);
    ASSERT_TRUE(peer.map_and_seal(37U));
  }
  DWORD after = 0U;
  ASSERT_TRUE(::GetProcessHandleCount(::GetCurrentProcess(), &after));
  EXPECT_EQ(after, before);
}
#else
// REQ: MQ-SHM-006
TEST(SharedMemoryTest, LegacyPosixDescriptorAndMappingContractIsPreserved) {
  const auto name = unique_name();
  holomq::SharedMemory owner(name, true);
  ASSERT_TRUE(owner);
  struct ::stat info{};
  ASSERT_EQ(::fstat(owner.fd_get(), &info), 0);
  EXPECT_EQ(info.st_size, 0);
  EXPECT_EQ(info.st_mode & 0777U, 0600U);
  ASSERT_TRUE(holomq::platform::truncate_file(owner.fd_get(), 37U));
  ASSERT_TRUE(owner.map(37U));
  EXPECT_GE(owner.fd_get(), 0);
  EXPECT_TRUE(owner.has_unlinker());
  owner.close_fd();
  EXPECT_LT(owner.fd_get(), 0);
  EXPECT_TRUE(owner.is_mapped());
  holomq::SharedMemory peer(name, false);
  ASSERT_TRUE(peer);
  ASSERT_TRUE(peer.map(37U));
  EXPECT_FALSE(peer.has_unlinker());
}
#endif
