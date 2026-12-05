// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define NVTX_NO_IMPL
#include <nvtx3/nvToolsExt.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <dlfcn.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace {

void record(const char* phase, int gil, int callback_result, const char* origin) {
  const char* destination = std::getenv("HOLOSCAN_PROFILING_TEST_FD");
  if (destination == nullptr) {
    return;
  }
  timespec timestamp{};
  if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
    return;
  }
  const auto nanoseconds = static_cast<long long>(timestamp.tv_sec) * 1000000000LL +
                           static_cast<long long>(timestamp.tv_nsec);
  std::array<char, 2048> line{};
  const int size = std::snprintf(line.data(),
                                 line.size(),
                                 "%s %ld %ld %d %d %lld %s\n",
                                 phase,
                                 static_cast<long>(getpid()),
                                 syscall(SYS_gettid),
                                 gil,
                                 callback_result,
                                 nanoseconds,
                                 origin);
  if (size > 0 && static_cast<std::size_t>(size) < line.size()) {
    const auto written = write(std::atoi(destination), line.data(), static_cast<std::size_t>(size));
    if (written != size) {
      _exit(70);
    }
  }
}

}  // namespace

// The exported spelling and calling convention are NVTX's injection protocol.
extern "C" __attribute__((visibility("default"))) int NVTX_API
InitializeInjectionNvtx2(NvtxGetExportTableFunc_t export_table) {
  using GILCheck = int (*)();
  using RunString = int (*)(const char*);
  const auto gil_check = reinterpret_cast<GILCheck>(dlsym(RTLD_DEFAULT, "PyGILState_Check"));
  const int gil = gil_check != nullptr ? gil_check() : -1;
  Dl_info library{};
  const char* origin =
      dladdr(reinterpret_cast<void*>(export_table), &library) != 0 && library.dli_fname != nullptr
          ? library.dli_fname
          : "UNKNOWN";
  record("INIT", gil, 0, origin);
  int callback_result = 0;
  const char* reenter = std::getenv("HOLOSCAN_PROFILING_TEST_REENTER");
  if (gil == 1 && reenter != nullptr && std::strcmp(reenter, "1") == 0) {
    const auto run_string = reinterpret_cast<RunString>(dlsym(RTLD_DEFAULT, "PyRun_SimpleString"));
    callback_result = run_string != nullptr ? run_string("profiling_reentry()") : -1;
  }
  record("RETURN", gil, callback_result, origin);
  // Keep this injector loaded. NVTX fills every unassigned callback with its no-op.
  return 1;
}
