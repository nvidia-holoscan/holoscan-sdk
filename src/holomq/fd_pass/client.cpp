/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fd_pass/client.hpp"

#include <holomq/logger.hpp>
#include "fd_pass/sockaddr.hpp"

#include <array>
#include <cerrno>
#include <cstring>
#include <string>
#include <utility>

#include <sys/socket.h>

namespace holomq::fd_pass {

Client::Client(holomq::ScopedFileDescriptor&& sock) noexcept : socket_(std::move(sock)) {}

Client::Client(Client&& o) noexcept : socket_(std::move(o.socket_)) {}

Client& Client::operator=(Client&& o) noexcept {
  if (this != &o) {
    socket_ = std::move(o.socket_);
  }
  return *this;
}

auto Client::create(const std::string& socket_path) -> std::optional<Client> {
  if (socket_path.empty()) {
    HOLOMQ_LOG_ERROR("fd_pass client create failed: empty path");
    return std::nullopt;
  }
  if (socket_path.size() > endpoint_max_length()) {
    HOLOMQ_LOG_ERROR("fd_pass client create failed: path too long");
    return std::nullopt;
  }
  holomq::ScopedFileDescriptor scoped_fd(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
  if (!scoped_fd) {
    HOLOMQ_LOG_ERROR(
        "fd_pass client create failed: socket failed (errno={}, {})", errno, std::strerror(errno));
    return std::nullopt;
  }

  ::sockaddr_un addr{};
  ::socklen_t len = 0;
  if (!fill_sockaddr_un(socket_path, &addr, &len)) {
    HOLOMQ_LOG_ERROR("fd_pass client create failed: invalid address");
    return std::nullopt;
  }
  if (::connect(scoped_fd.get(), reinterpret_cast<::sockaddr*>(&addr), len) != 0) {
    HOLOMQ_LOG_ERROR("fd_pass client create failed: connect failed");
    return std::nullopt;
  }
  return Client(std::move(scoped_fd));
}

auto Client::send_request(const Request& req) const -> std::optional<holomq::ScopedFileDescriptor> {
  if (::send(socket_.get(), &req, sizeof(req), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(req))) {
    HOLOMQ_LOG_ERROR("fd_pass client send failed");
    return std::nullopt;
  }

  Response resp{};
  std::array<char, CMSG_SPACE(sizeof(int))> cmsg_buf{};
  ::iovec iov{};
  iov.iov_base = &resp;
  iov.iov_len = sizeof(resp);
  ::msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1U;
  msg.msg_control = cmsg_buf.data();
  msg.msg_controllen = cmsg_buf.size();

  const ssize_t nr = ::recvmsg(socket_.get(), &msg, MSG_WAITALL | MSG_CMSG_CLOEXEC);

  // recvmsg installs SCM_RIGHTS descriptors whatever the response contains, so claim every one of
  // them into a guard before any check below can return. A rejected response then cannot leak.
  holomq::ScopedFileDescriptor passed;
  bool malformed = (msg.msg_flags & MSG_CTRUNC) != 0;
  for (::cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
    if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
      continue;
    }
    // Pool fd pass: exactly one int per SCM_RIGHTS control message.
    const std::size_t data_len = cmsg->cmsg_len - CMSG_LEN(0);
    if (data_len != sizeof(int)) {
      malformed = true;
    }
    int* const fds = reinterpret_cast<int*>(CMSG_DATA(cmsg));
    for (std::size_t i = 0; i < data_len / sizeof(int); ++i) {
      holomq::ScopedFileDescriptor claimed(fds[i]);
      if (data_len == sizeof(int) && !passed) {
        passed = std::move(claimed);
      } else {
        malformed = true;  // claimed closes at end of scope; the caller receives none of them
      }
    }
  }

  if (nr != static_cast<ssize_t>(sizeof(Response))) {
    HOLOMQ_LOG_ERROR("fd_pass client receive failed");
    return std::nullopt;
  }
  if (resp.status != static_cast<std::uint32_t>(Status::ok)) {
    HOLOMQ_LOG_ERROR("fd_pass client received error response (status={})", resp.status);
    return std::nullopt;
  }
  if (malformed) {
    HOLOMQ_LOG_ERROR("fd_pass client received invalid SCM_RIGHTS payload");
    return std::nullopt;
  }
  if (!passed) {
    HOLOMQ_LOG_ERROR("fd_pass client received no file descriptor");
    return std::nullopt;
  }
  return passed;
}

}  // namespace holomq::fd_pass
