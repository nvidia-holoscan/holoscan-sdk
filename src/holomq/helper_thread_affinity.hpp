/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holomq/holomq_export.h>

#if defined(__linux__)
#include <pthread.h>

namespace holomq {

// Apply the process allowance minus kernel-isolated CPUs, falling back to the process set.
// Creator-side placement first moves the helper outside the caller's pin when possible.
HOLOMQ_EXPORT void restore_helper_affinity(pthread_t thread, bool creator = false) noexcept;

}  // namespace holomq
#endif
