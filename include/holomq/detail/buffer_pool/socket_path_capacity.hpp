/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>

#if !defined(_WIN32)
#include <sys/un.h>
#endif

namespace holomq::detail {

#if defined(_WIN32)
// The Windows SDK defines sockaddr_un::sun_path as UNIX_PATH_MAX (108) bytes in afunix.h.
// Keep native socket imports out of public buffer headers: Windows.h-first consumers may have
// already loaded Winsock 1. The private socket implementation checks this capacity against the SDK.
inline constexpr std::size_t kFdPassSocketPathMax = 108U;
#else
inline constexpr std::size_t kFdPassSocketPathMax = sizeof(::sockaddr_un::sun_path);
#endif

}  // namespace holomq::detail
