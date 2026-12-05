/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "subprocess.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace holoscan::test::subprocess {
namespace {

class OwnedNativeHandle {
 public:
  explicit OwnedNativeHandle(const PipeHandle value = kInvalidPipe) noexcept : value_(value) {}
  OwnedNativeHandle(const OwnedNativeHandle&) = delete;
  OwnedNativeHandle& operator=(const OwnedNativeHandle&) = delete;
  OwnedNativeHandle(OwnedNativeHandle&& other) noexcept : value_(other.release()) {}
  ~OwnedNativeHandle() noexcept { close_pipe(value_); }
  [[nodiscard]] PipeHandle get() const noexcept { return value_; }
  [[nodiscard]] PipeHandle release() noexcept { return std::exchange(value_, kInvalidPipe); }

 private:
  PipeHandle value_;
};

#if !defined(_WIN32)
[[nodiscard]] std::vector<std::string> child_environment(const Environment& overrides) {
  std::vector<std::string> result;
  for (char** entry = ::environ; entry != nullptr && *entry != nullptr; ++entry) {
    const std::string_view text{*entry};
    const auto key = text.substr(0U, text.find('='));
    if (std::none_of(overrides.begin(), overrides.end(), [&](const auto& row) {
          return row.first == key;
        })) {
      result.emplace_back(text);
    }
  }
  for (const auto& [key, value] : overrides) {
    result.push_back(key + "=" + value);
  }
  return result;
}
#endif

#if defined(_WIN32)
[[nodiscard]] HANDLE native(const std::uintptr_t handle) noexcept {
  return reinterpret_cast<HANDLE>(handle);
}

[[nodiscard]] std::wstring wide(const std::string& text) {
  if (text.empty()) {
    return {};
  }
  const int count = MultiByteToWideChar(
      CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
  if (count == 0) {
    return {};
  }
  std::wstring result(static_cast<std::size_t>(count), L'\0');
  if (MultiByteToWideChar(CP_UTF8,
                          MB_ERR_INVALID_CHARS,
                          text.data(),
                          static_cast<int>(text.size()),
                          result.data(),
                          count) != count) {
    return {};
  }
  return result;
}

[[nodiscard]] DWORD wait_milliseconds(const Deadline deadline) noexcept {
  if (deadline == Deadline::max()) {
    return INFINITE;
  }
  const auto remaining = deadline - std::chrono::steady_clock::now();
  if (remaining <= Deadline::duration::zero()) {
    return 0U;
  }
  const auto count = std::chrono::ceil<std::chrono::milliseconds>(remaining).count();
  return static_cast<DWORD>((std::min)(count, static_cast<decltype(count)>(INFINITE - 1U)));
}

[[nodiscard]] bool make_pipe(PipeHandle& read, PipeHandle& write, unsigned long& error) {
  static std::atomic<std::uint64_t> ordinal{};
  const auto name = wide("\\\\.\\pipe\\holoscan-test-" + std::to_string(process_id()) + "-" +
                         std::to_string(ordinal.fetch_add(1U, std::memory_order_relaxed)));
  const HANDLE reader =
      CreateNamedPipeW(name.c_str(),
                       PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                       PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                       1U,
                       65536U,
                       65536U,
                       0U,
                       nullptr);
  if (reader == INVALID_HANDLE_VALUE) {
    error = GetLastError();
    return false;
  }
  OwnedNativeHandle read_owner(reinterpret_cast<PipeHandle>(reader));
  const HANDLE writer = CreateFileW(
      name.c_str(), GENERIC_WRITE, 0U, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
  if (writer == INVALID_HANDLE_VALUE) {
    error = GetLastError();
    return false;
  }
  OwnedNativeHandle write_owner(reinterpret_cast<PipeHandle>(writer));
  OwnedNativeHandle connected_event(
      reinterpret_cast<PipeHandle>(CreateEventW(nullptr, TRUE, FALSE, nullptr)));
  if (!valid_pipe(connected_event.get())) {
    error = GetLastError();
    return false;
  }
  OVERLAPPED connection{};
  connection.hEvent = native(connected_event.get());
  if (!ConnectNamedPipe(reader, &connection)) {
    const DWORD connection_error = GetLastError();
    if (connection_error != ERROR_PIPE_CONNECTED) {
      DWORD transferred{};
      if (connection_error != ERROR_IO_PENDING ||
          !GetOverlappedResult(reader, &connection, &transferred, TRUE)) {
        error = connection_error == ERROR_IO_PENDING ? GetLastError() : connection_error;
        return false;
      }
    }
  }
  read = read_owner.release();
  write = write_owner.release();
  return true;
}

[[nodiscard]] bool transfer(const PipeHandle handle, void* buffer, const std::size_t length,
                            const Deadline deadline, const bool writing) noexcept {
  OwnedNativeHandle event(
      reinterpret_cast<PipeHandle>(CreateEventW(nullptr, TRUE, FALSE, nullptr)));
  if (!valid_pipe(event.get())) {
    return false;
  }
  auto* bytes = static_cast<std::uint8_t*>(buffer);
  std::size_t done{};
  while (done < length) {
    OVERLAPPED operation{};
    operation.hEvent = native(event.get());
    if (!ResetEvent(operation.hEvent)) {
      return false;
    }
    const auto chunk =
        static_cast<DWORD>((std::min)(length - done, static_cast<std::size_t>(MAXDWORD)));
    DWORD transferred{};
    const BOOL completed = writing
                               ? WriteFile(native(handle), bytes + done, chunk, nullptr, &operation)
                               : ReadFile(native(handle), bytes + done, chunk, nullptr, &operation);
    if (!completed) {
      if (GetLastError() != ERROR_IO_PENDING) {
        return false;
      }
      if (WaitForSingleObject(operation.hEvent, wait_milliseconds(deadline)) != WAIT_OBJECT_0) {
        // The stack OVERLAPPED must outlive cancellation completion.
        static_cast<void>(CancelIoEx(native(handle), &operation));
        static_cast<void>(GetOverlappedResult(native(handle), &operation, &transferred, TRUE));
        return false;
      }
    }
    if (!GetOverlappedResult(native(handle), &operation, &transferred, FALSE)) {
      return false;
    }
    if (transferred == 0U) {
      return false;
    }
    done += transferred;
  }
  return true;
}
#else
[[nodiscard]] bool make_pipe(PipeHandle& read, PipeHandle& write, unsigned long& error) {
  std::array<int, 2U> ends{};
  if (::pipe(ends.data()) != 0) {
    error = static_cast<unsigned long>(errno);
    return false;
  }
  OwnedNativeHandle read_owner(ends[0]);
  OwnedNativeHandle write_owner(ends[1]);
  // A writable poll does not guarantee room for a complete transfer. Configure only this new
  // owned write description, before inheritance, so a timed write cannot block after polling.
  const int write_flags = ::fcntl(ends[1], F_GETFL);
  // Other subprocesses must not inherit an unrelated owner's handshake ends.
  if (write_flags < 0 || ::fcntl(ends[1], F_SETFL, write_flags | O_NONBLOCK) != 0 ||
      ::fcntl(ends[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(ends[1], F_SETFD, FD_CLOEXEC) != 0) {
    error = static_cast<unsigned long>(errno);
    return false;
  }
  read = read_owner.release();
  write = write_owner.release();
  return true;
}

[[nodiscard]] bool transfer(const PipeHandle handle, void* buffer, const std::size_t length,
                            const Deadline deadline, const bool writing) noexcept {
  auto* bytes = static_cast<std::uint8_t*>(buffer);
  std::size_t done{};
  while (done < length) {
    if (writing || deadline != Deadline::max()) {
      int bounded = -1;
      if (deadline != Deadline::max()) {
        const auto remaining = deadline - std::chrono::steady_clock::now();
        if (remaining <= Deadline::duration::zero()) {
          return false;
        }
        const auto timeout = std::chrono::ceil<std::chrono::milliseconds>(remaining).count();
        bounded = static_cast<int>(
            (std::min)(timeout, static_cast<decltype(timeout)>(std::numeric_limits<int>::max())));
      }
      pollfd descriptor{
          .fd = handle, .events = static_cast<short>(writing ? POLLOUT : POLLIN), .revents = 0};
      const int ready = ::poll(&descriptor, 1U, bounded);
      if (ready < 0 && errno == EINTR) {
        continue;
      }
      if (ready <= 0 || (descriptor.revents & descriptor.events) == 0) {
        return false;
      }
    }
    const ssize_t count = writing ? ::write(handle, bytes + done, length - done)
                                  : ::read(handle, bytes + done, length - done);
    if (count < 0 && (errno == EINTR || (writing && (errno == EAGAIN || errno == EWOULDBLOCK)))) {
      continue;
    }
    if (count <= 0) {
      return false;
    }
    done += static_cast<std::size_t>(count);
  }
  return true;
}
#endif

#if defined(_WIN32)
[[nodiscard]] bool windows_environment(const Environment& selected, std::vector<wchar_t>& block,
                                       unsigned long& error) {
  struct EnvironmentDeleter {
    void operator()(wchar_t* value) const noexcept { FreeEnvironmentStringsW(value); }
  };
  const std::unique_ptr<wchar_t, EnvironmentDeleter> inherited_environment(
      GetEnvironmentStringsW());
  if (!inherited_environment) {
    error = GetLastError();
    return false;
  }
  std::vector<std::wstring> environment;
  for (const wchar_t* entry = inherited_environment.get(); *entry != L'\0';) {
    environment.emplace_back(entry);
    entry += environment.back().size() + 1U;
  }
  for (const auto& [key, value] : selected) {
    const auto key_wide = wide(key);
    const auto value_wide = wide(value);
    if (key.empty() || key.find_first_of("=\0", 0U, 2U) != std::string::npos || key_wide.empty() ||
        (!value.empty() && value_wide.empty()) || value.find('\0') != std::string::npos) {
      error = ERROR_INVALID_PARAMETER;
      return false;
    }
    std::erase_if(environment, [&](const auto& row) {
      const auto separator = row.find(L'=', row.front() == L'=' ? 1U : 0U);
      const auto old_key = row.substr(0U, separator);
      return CompareStringOrdinal(old_key.c_str(), -1, key_wide.c_str(), -1, TRUE) == CSTR_EQUAL;
    });
    environment.push_back(key_wide + L'=' + value_wide);
  }
  std::sort(environment.begin(), environment.end(), [](const auto& left, const auto& right) {
    return CompareStringOrdinal(left.c_str(), -1, right.c_str(), -1, TRUE) == CSTR_LESS_THAN;
  });
  block.clear();
  for (const auto& entry : environment) {
    block.insert(block.end(), entry.begin(), entry.end());
    block.push_back(L'\0');
  }
  if (block.empty()) {
    block.push_back(L'\0');
  }
  block.push_back(L'\0');
  return true;
}
#endif

#if defined(_WIN32)
[[nodiscard]] PipeHandle inherit_handle(const PipeHandle handle,
                                        std::vector<OwnedNativeHandle>& inherited,
                                        std::vector<HANDLE>& handles) {
  HANDLE duplicate{};
  if (!DuplicateHandle(GetCurrentProcess(),
                       native(handle),
                       GetCurrentProcess(),
                       &duplicate,
                       0U,
                       TRUE,
                       DUPLICATE_SAME_ACCESS)) {
    return kInvalidPipe;
  }
  OwnedNativeHandle owner(reinterpret_cast<PipeHandle>(duplicate));
  handles.push_back(duplicate);
  inherited.push_back(std::move(owner));
  return reinterpret_cast<PipeHandle>(duplicate);
}

[[nodiscard]] bool standard_streams(STARTUPINFOEXW& startup,
                                    std::vector<OwnedNativeHandle>& inherited,
                                    std::vector<HANDLE>& handles, unsigned long& error) {
  const std::array<DWORD, 3U> standard_ids{STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
  const std::array<HANDLE*, 3U> standard_fields{&startup.StartupInfo.hStdInput,
                                                &startup.StartupInfo.hStdOutput,
                                                &startup.StartupInfo.hStdError};
  for (std::size_t index = 0U; index < standard_ids.size(); ++index) {
    const HANDLE original = GetStdHandle(standard_ids[index]);
    PipeHandle candidate = reinterpret_cast<PipeHandle>(original);
    if (!valid_pipe(candidate)) {
      const HANDLE null_device = CreateFileW(L"NUL",
                                             GENERIC_READ | GENERIC_WRITE,
                                             FILE_SHARE_READ | FILE_SHARE_WRITE,
                                             nullptr,
                                             OPEN_EXISTING,
                                             0U,
                                             nullptr);
      OwnedNativeHandle null_owner(reinterpret_cast<PipeHandle>(null_device));
      if (null_device == INVALID_HANDLE_VALUE) {
        error = GetLastError();
        return false;
      }
      *standard_fields[index] = native(inherit_handle(null_owner.get(), inherited, handles));
    } else {
      *standard_fields[index] = native(inherit_handle(candidate, inherited, handles));
    }
    if (!valid_pipe(reinterpret_cast<PipeHandle>(*standard_fields[index]))) {
      error = GetLastError();
      return false;
    }
  }

  return true;
}
#endif

}  // namespace

std::uint64_t process_id() noexcept {
#if defined(_WIN32)
  return GetCurrentProcessId();
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

std::optional<std::chrono::microseconds> process_cpu_time() noexcept {
#if defined(_WIN32)
  FILETIME creation{};
  FILETIME exit{};
  FILETIME kernel{};
  FILETIME user{};
  if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
    return std::nullopt;
  }
  const auto ticks = [](const FILETIME& value) {
    return (static_cast<std::uint64_t>(value.dwHighDateTime) << 32U) | value.dwLowDateTime;
  };
  return std::chrono::microseconds{static_cast<std::int64_t>((ticks(kernel) + ticks(user)) / 10U)};
#else
  ::rusage usage{};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) {
    return std::nullopt;
  }
  const auto microseconds = [](const ::timeval& value) {
    return std::chrono::microseconds{static_cast<std::int64_t>(value.tv_sec) * 1000000 +
                                     static_cast<std::int64_t>(value.tv_usec)};
  };
  return microseconds(usage.ru_utime) + microseconds(usage.ru_stime);
#endif
}

bool valid_pipe(const PipeHandle handle) noexcept {
#if defined(_WIN32)
  return handle != 0U && native(handle) != INVALID_HANDLE_VALUE;
#else
  return handle >= 0;
#endif
}

#if defined(_WIN32)
std::optional<std::size_t> process_handle_count() noexcept {
  DWORD count{};
  if (!GetProcessHandleCount(GetCurrentProcess(), &count)) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(count);
}
#endif

PipeHandle pipe_from_environment(const char* const name) noexcept {
  const char* const value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return kInvalidPipe;
  }
  const std::string_view text{value};
  PipeHandle result{kInvalidPipe};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
  return parsed.ec == std::errc() && parsed.ptr == text.data() + text.size() && valid_pipe(result)
             ? result
             : kInvalidPipe;
}

void close_pipe(const PipeHandle handle) noexcept {
  if (valid_pipe(handle)) {
#if defined(_WIN32)
    static_cast<void>(CloseHandle(native(handle)));
#else
    static_cast<void>(::close(handle));
#endif
  }
}

bool read_exact(const PipeHandle handle, void* const buffer, const std::size_t length,
                const Deadline deadline) noexcept {
  return valid_pipe(handle) && transfer(handle, buffer, length, deadline, false);
}

bool write_exact(const PipeHandle handle, const void* const buffer, const std::size_t length,
                 const Deadline deadline) noexcept {
  return valid_pipe(handle) && transfer(handle, const_cast<void*>(buffer), length, deadline, true);
}

ChildProcess::ChildProcess(ChildProcess&& other) noexcept
    : child_(std::exchange(other.child_, kInvalidProcess)),
      result_(std::exchange(other.result_, kInvalidPipe)),
      start_(std::exchange(other.start_, kInvalidPipe)),
      error_(other.error_),
      terminated_by_owner_(other.terminated_by_owner_) {}

ChildProcess& ChildProcess::operator=(ChildProcess&& other) noexcept {
  if (this != &other) {
    cleanup();
    child_ = std::exchange(other.child_, kInvalidProcess);
    result_ = std::exchange(other.result_, kInvalidPipe);
    start_ = std::exchange(other.start_, kInvalidPipe);
    error_ = other.error_;
    terminated_by_owner_ = other.terminated_by_owner_;
  }
  return *this;
}

ChildProcess::~ChildProcess() noexcept {
  cleanup();
}

void ChildProcess::close_result() noexcept {
  close_pipe(std::exchange(result_, kInvalidPipe));
}
void ChildProcess::close_start() noexcept {
  close_pipe(std::exchange(start_, kInvalidPipe));
}

ChildProcess ChildProcess::spawn(const std::string& executable, const Environment& overrides,
                                 const std::string& result_variable,
                                 const std::string& start_variable) {
  ChildProcess result;
  PipeHandle read_result{kInvalidPipe};
  PipeHandle write_result{kInvalidPipe};
  if (!make_pipe(read_result, write_result, result.error_)) {
    return result;
  }
  OwnedNativeHandle result_reader(read_result);
  OwnedNativeHandle result_writer(write_result);
  PipeHandle read_start{kInvalidPipe};
  PipeHandle write_start{kInvalidPipe};
  if (!make_pipe(read_start, write_start, result.error_)) {
    return result;
  }
  OwnedNativeHandle start_reader(read_start);
  OwnedNativeHandle start_writer(write_start);
  Environment selected = overrides;
#if defined(_WIN32)
  std::vector<OwnedNativeHandle> inherited;
  std::vector<HANDLE> handles;
  const auto child_result = inherit_handle(result_writer.get(), inherited, handles);
  const auto child_start = inherit_handle(start_reader.get(), inherited, handles);
  if (!valid_pipe(child_result) || !valid_pipe(child_start)) {
    result.error_ = GetLastError();
    return result;
  }
  selected.emplace_back(result_variable, std::to_string(child_result));
  selected.emplace_back(start_variable, std::to_string(child_start));

  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  if (!standard_streams(startup, inherited, handles, result.error_)) {
    return result;
  }

  SIZE_T attribute_bytes{};
  static_cast<void>(InitializeProcThreadAttributeList(nullptr, 1U, 0U, &attribute_bytes));
  std::vector<std::byte> attributes(attribute_bytes);
  startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
  if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1U, 0U, &attribute_bytes)) {
    result.error_ = GetLastError();
    return result;
  }
  struct AttributeCleanup {
    LPPROC_THREAD_ATTRIBUTE_LIST attributes;
    ~AttributeCleanup() { DeleteProcThreadAttributeList(attributes); }
  } attribute_cleanup{startup.lpAttributeList};
  if (!UpdateProcThreadAttribute(startup.lpAttributeList,
                                 0U,
                                 PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                 handles.data(),
                                 handles.size() * sizeof(HANDLE),
                                 nullptr,
                                 nullptr)) {
    result.error_ = GetLastError();
    return result;
  }

  std::vector<wchar_t> block;
  if (!windows_environment(selected, block, result.error_)) {
    return result;
  }
  const auto application = wide(executable);
  if (application.empty()) {
    result.error_ = ERROR_INVALID_PARAMETER;
    return result;
  }
  auto command_line = L"\"" + application + L"\"";
  PROCESS_INFORMATION process{};
  if (!CreateProcessW(application.c_str(),
                      command_line.data(),
                      nullptr,
                      nullptr,
                      TRUE,
                      EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                      block.data(),
                      nullptr,
                      &startup.StartupInfo,
                      &process)) {
    result.error_ = GetLastError();
    return result;
  }
  OwnedNativeHandle thread(reinterpret_cast<PipeHandle>(process.hThread));
  result.child_ = reinterpret_cast<ProcessHandle>(process.hProcess);
#else
  selected.emplace_back(result_variable, std::to_string(result_reader.get()));
  selected.emplace_back(start_variable, std::to_string(start_writer.get()));
  auto environment = child_environment(selected);
  std::vector<char*> pointers;
  pointers.reserve(environment.size() + 1U);
  for (auto& row : environment) {
    pointers.push_back(row.data());
  }
  pointers.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  int code = posix_spawn_file_actions_init(&actions);
  if (code != 0) {
    result.error_ = static_cast<unsigned long>(code);
    return result;
  }
  struct ActionCleanup {
    posix_spawn_file_actions_t* actions;
    ~ActionCleanup() { static_cast<void>(posix_spawn_file_actions_destroy(actions)); }
  } action_cleanup{&actions};
  code = posix_spawn_file_actions_addclose(&actions, result_reader.get());
  if (code == 0) {
    code = posix_spawn_file_actions_addclose(&actions, start_writer.get());
  }
  // Use distinct destinations: self-dup actions can retain close-on-exec on some hosts.
  if (code == 0) {
    code = posix_spawn_file_actions_adddup2(&actions, result_writer.get(), result_reader.get());
  }
  if (code == 0) {
    code = posix_spawn_file_actions_adddup2(&actions, start_reader.get(), start_writer.get());
  }
  if (code == 0) {
    code = posix_spawn_file_actions_addclose(&actions, result_writer.get());
  }
  if (code == 0) {
    code = posix_spawn_file_actions_addclose(&actions, start_reader.get());
  }
  std::string argument = executable;
  std::array<char*, 2U> arguments{argument.data(), nullptr};
  if (code == 0) {
    code = posix_spawn(
        &result.child_, executable.c_str(), &actions, nullptr, arguments.data(), pointers.data());
  }
  if (code != 0) {
    result.child_ = kInvalidProcess;
    result.error_ = static_cast<unsigned long>(code);
    return result;
  }
#endif
  result.result_ = result_reader.release();
  result.start_ = start_writer.release();
  return result;
}

void ChildProcess::release_process() noexcept {
#if defined(_WIN32)
  static_cast<void>(CloseHandle(native(child_)));
#endif
  child_ = kInvalidProcess;
}

ProcessHandle ChildProcess::poll(ExitStatus* const status) noexcept {
  if (!*this || status == nullptr) {
    return kInvalidProcess;
  }
#if defined(_WIN32)
  const DWORD waited = WaitForSingleObject(native(child_), 0U);
  if (waited == WAIT_TIMEOUT) {
    return 0;
  }
  DWORD exit_code{};
  if (waited != WAIT_OBJECT_0 || !GetExitCodeProcess(native(child_), &exit_code)) {
    error_ = GetLastError();
    return kInvalidProcess;
  }
  *status = ExitStatus{
      .exited = true, .exit_code = exit_code, .terminated_by_owner = terminated_by_owner_};
#else
  int native_status{};
  pid_t waited{};
  do {
    waited = ::waitpid(child_, &native_status, WNOHANG);
  } while (waited < 0 && errno == EINTR);
  if (waited <= 0) {
    if (waited < 0) {
      error_ = static_cast<unsigned long>(errno);
      if (errno == ECHILD) {
        release_process();
      }
    }
    return waited;
  }
  *status = ExitStatus{.exited = WIFEXITED(native_status),
                       .exit_code = WIFEXITED(native_status)
                                        ? static_cast<std::uint32_t>(WEXITSTATUS(native_status))
                                        : 0U,
                       .signal = WIFSIGNALED(native_status) ? WTERMSIG(native_status) : 0,
                       .terminated_by_owner = terminated_by_owner_};
#endif
  const auto child = child_;
  release_process();
  return child;
}

ProcessHandle ChildProcess::wait(ExitStatus* const status, const Deadline deadline) noexcept {
  if (!*this || status == nullptr) {
    return kInvalidProcess;
  }
#if defined(_WIN32)
  if (WaitForSingleObject(native(child_), wait_milliseconds(deadline)) != WAIT_OBJECT_0) {
    return kInvalidProcess;
  }
  return poll(status);
#else
  if (deadline == Deadline::max()) {
    int native_status{};
    pid_t waited{};
    do {
      waited = ::waitpid(child_, &native_status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) {
      error_ = static_cast<unsigned long>(errno);
      if (errno == ECHILD) {
        release_process();
      }
      return kInvalidProcess;
    }
    *status = ExitStatus{.exited = WIFEXITED(native_status),
                         .exit_code = WIFEXITED(native_status)
                                          ? static_cast<std::uint32_t>(WEXITSTATUS(native_status))
                                          : 0U,
                         .signal = WIFSIGNALED(native_status) ? WTERMSIG(native_status) : 0,
                         .terminated_by_owner = terminated_by_owner_};
    release_process();
    return waited;
  }
  while (std::chrono::steady_clock::now() < deadline) {
    const auto waited = poll(status);
    if (waited != 0) {
      return waited;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return kInvalidProcess;
#endif
}

bool ChildProcess::terminate() noexcept {
  if (!*this) {
    return false;
  }
#if defined(_WIN32)
  const bool terminated = TerminateProcess(native(child_), kForcedTerminationExitCode) != FALSE;
  if (!terminated) {
    error_ = GetLastError();
  }
#else
  const bool terminated = ::kill(child_, SIGKILL) == 0;
  if (!terminated) {
    error_ = static_cast<unsigned long>(errno);
  }
#endif
  terminated_by_owner_ = terminated;
  return terminated;
}

void ChildProcess::cleanup() noexcept {
  close_start();
  close_result();
  if (!*this) {
    return;
  }
  ExitStatus status;
  const auto observed = poll(&status);
  if (observed != 0) {
    // ECHILD also relinquishes the PID: never signal a potentially reused identity.
    if (!*this) {
      return;
    }
  }
#if !defined(_WIN32)
  static_cast<void>(::kill(child_, SIGTERM));
#endif
  if (wait(&status, std::chrono::steady_clock::now() + std::chrono::milliseconds{100}) !=
      kInvalidProcess) {
    return;
  }
  static_cast<void>(terminate());
  if (wait(&status, std::chrono::steady_clock::now() + std::chrono::seconds{5}) ==
      kInvalidProcess) {
    std::fprintf(
        stderr, "test subprocess cleanup could not reap owned process; error=%lu\n", error_);
    release_process();
  }
}

}  // namespace holoscan::test::subprocess
