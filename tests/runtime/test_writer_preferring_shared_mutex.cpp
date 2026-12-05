/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

#include "runtime/writer_preferring_shared_mutex.hpp"

namespace holoscan {
namespace {

using detail::WriterPreferringSharedMutex;

// Wait until the condition holds, failing after a bounded deadline instead of hanging.
template <typename Condition>
[[nodiscard]] bool eventually(Condition&& condition) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (!condition()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

TEST(WriterPreferringSharedMutex, ReadersShareAndWritersExclude) {
  WriterPreferringSharedMutex mutex;
  mutex.lock_shared();
  EXPECT_TRUE(mutex.try_lock_shared()) << "a reader must not wait for another reader";
  EXPECT_FALSE(mutex.try_lock()) << "a writer must wait for the readers inside";
  mutex.unlock_shared();
  mutex.unlock_shared();

  ASSERT_TRUE(mutex.try_lock());
  EXPECT_FALSE(mutex.try_lock_shared());
  EXPECT_FALSE(mutex.try_lock());
  mutex.unlock();
  EXPECT_TRUE(mutex.try_lock_shared());
  mutex.unlock_shared();
}

TEST(WriterPreferringSharedMutex, ReaderEntersOnlyAfterTheWriterReleases) {
  WriterPreferringSharedMutex mutex;
  std::atomic<bool> reader_started{false};
  std::atomic<bool> writer_released{false};
  std::atomic<bool> reader_saw_release{false};
  mutex.lock();
  std::thread reader([&] {
    reader_started.store(true, std::memory_order_release);
    mutex.lock_shared();
    reader_saw_release.store(writer_released.load(std::memory_order_acquire),
                             std::memory_order_release);
    mutex.unlock_shared();
  });
  EXPECT_TRUE(eventually([&] { return reader_started.load(std::memory_order_acquire); }));
  writer_released.store(true, std::memory_order_release);
  mutex.unlock();
  reader.join();
  EXPECT_TRUE(reader_saw_release.load(std::memory_order_acquire));
}

TEST(WriterPreferringSharedMutex, PendingWriterStopsNewReadersAndWaitsOnlyForReadersInside) {
  WriterPreferringSharedMutex mutex;
  std::atomic<std::uint32_t> next_ticket{1U};
  std::atomic<std::uint32_t> writer_ticket{0U};
  std::atomic<std::uint32_t> late_reader_ticket{0U};

  // A reader already inside, like a store that was in flight when the owner's tick arrived.
  mutex.lock_shared();
  std::thread writer([&] {
    mutex.lock();
    writer_ticket.store(next_ticket.fetch_add(1U));
    mutex.unlock();
  });
  // Once the writer waits, no new reader enters, although only a reader holds the mutex.
  EXPECT_TRUE(eventually([&] {
    if (mutex.try_lock_shared()) {
      mutex.unlock_shared();
      return false;
    }
    return true;
  }));
  EXPECT_EQ(writer_ticket.load(), 0U) << "the writer must wait for the reader inside";

  std::thread late_reader([&] {
    mutex.lock_shared();
    late_reader_ticket.store(next_ticket.fetch_add(1U));
    mutex.unlock_shared();
  });
  mutex.unlock_shared();
  writer.join();
  late_reader.join();
  EXPECT_EQ(writer_ticket.load(), 1U) << "the writer enters once the reader inside leaves";
  EXPECT_EQ(late_reader_ticket.load(), 2U) << "a reader that arrived while the writer waited "
                                              "enters after the writer";
}

TEST(WriterPreferringSharedMutex, ConcurrentReadersAndWritersObserveExclusion) {
  constexpr std::size_t kReaders = 4U;
  constexpr std::size_t kWriters = 2U;
  constexpr std::uint64_t kIterations = 10'000U;
  WriterPreferringSharedMutex mutex;
  // Written only under exclusive ownership; readers must never see them differ.
  std::uint64_t first = 0U;
  std::uint64_t second = 0U;
  std::atomic<std::uint64_t> torn_reads{0U};
  std::vector<std::thread> threads;
  threads.reserve(kReaders + kWriters);
  for (std::size_t writer = 0U; writer < kWriters; ++writer) {
    threads.emplace_back([&] {
      for (std::uint64_t iteration = 0U; iteration < kIterations; ++iteration) {
        const std::unique_lock lock{mutex};
        ++first;
        ++second;
      }
    });
  }
  for (std::size_t reader = 0U; reader < kReaders; ++reader) {
    threads.emplace_back([&] {
      for (std::uint64_t iteration = 0U; iteration < kIterations; ++iteration) {
        const std::shared_lock lock{mutex};
        if (first != second) {
          torn_reads.fetch_add(1U, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(torn_reads.load(), 0U);
  EXPECT_EQ(first, kWriters * kIterations);
  EXPECT_EQ(second, kWriters * kIterations);
}

}  // namespace
}  // namespace holoscan
