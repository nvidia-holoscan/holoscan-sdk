/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(_WIN32)
#include <winsock2.h>

// ADDRESS_FAMILY must be defined before the Windows SDK's AF_UNIX type.
#include <afunix.h>
#else
#include <sys/un.h>
#endif

#include <holomq/buffer_handle.hpp>

static_assert(holomq::detail::device::BufferHandleData::fd_pass_socket_path_max ==
              sizeof(::sockaddr_un::sun_path));
static_assert(holomq::detail::host::BufferHandleData::fd_pass_socket_path_max ==
              sizeof(::sockaddr_un::sun_path));

int main() {
  return 0;
}
