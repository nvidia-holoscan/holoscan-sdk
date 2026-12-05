/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holomq/logger.hpp>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>

#include "transport/iox2/log_bridge.hpp"

namespace holomq {
namespace {

struct LoggerState {
  std::mutex mutex;
  LogHandler handler = nullptr;
  void* user_data = nullptr;
  LogLevel level = LogLevel::Info;
  bool level_initialized = false;
  bool transport_logging_enabled = false;

  static LoggerState& instance() noexcept { return instance_; }

 private:
  static LoggerState instance_;
};

// Keep eager initialization at the former globals' declaration point.
LoggerState LoggerState::instance_;

const char* log_level_name(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::Trace:
      return "TRACE";
    case LogLevel::Debug:
      return "DEBUG";
    case LogLevel::Info:
      return "INFO";
    case LogLevel::Warn:
      return "WARN";
    case LogLevel::Error:
      return "ERROR";
    case LogLevel::Critical:
      return "CRITICAL";
    case LogLevel::Off:
      return "OFF";
  }
  return "UNKNOWN";
}

[[nodiscard]] LogLevel parse_log_level(std::string_view value, LogLevel fallback) noexcept {
  std::string upper;
  upper.reserve(value.size());
  for (const char ch : value) {
    upper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
  }

  if (upper == "TRACE") {
    return LogLevel::Trace;
  }
  if (upper == "DEBUG") {
    return LogLevel::Debug;
  }
  if (upper == "INFO") {
    return LogLevel::Info;
  }
  if (upper == "WARN") {
    return LogLevel::Warn;
  }
  if (upper == "ERROR") {
    return LogLevel::Error;
  }
  if (upper == "CRITICAL") {
    return LogLevel::Critical;
  }
  if (upper == "OFF") {
    return LogLevel::Off;
  }
  return fallback;
}

void initialize_log_level_from_env(LoggerState& state) noexcept {
  if (state.level_initialized) {
    return;
  }
  state.level_initialized = true;

  const char* env = std::getenv("HOLOMQ_LOG_LEVEL");
  if (env == nullptr) {
    return;
  }
  state.level = parse_log_level(env, state.level);
}

void log_to_default_stderr(LogLevel level, const char* file, int line, const char* function,
                           const char* message) noexcept {
  if (message == nullptr) {
    return;
  }

  if (level == LogLevel::Trace || level == LogLevel::Debug) {
    static_cast<void>(std::fprintf(stderr,
                                   "[holomq][%s] %s (%s:%d)\n",
                                   log_level_name(level),
                                   message,
                                   function != nullptr ? function : "",
                                   line));
    static_cast<void>(file);
    return;
  }

  static_cast<void>(file);
  static_cast<void>(line);
  static_cast<void>(function);

  static_cast<void>(std::fprintf(stderr, "[holomq][%s] %s\n", log_level_name(level), message));
}

void dispatch_log(LogLevel level, const char* file, int line, const char* function,
                  const char* message) noexcept {
  if (message == nullptr) {
    return;
  }

  auto& state = LoggerState::instance();
  LogHandler handler = nullptr;
  void* user_data = nullptr;
  LogLevel active_level = LogLevel::Info;
  {
    const std::lock_guard lock(state.mutex);
    initialize_log_level_from_env(state);
    active_level = state.level;
    handler = state.handler;
    user_data = state.user_data;
  }

  if (static_cast<int>(level) < static_cast<int>(active_level)) {
    return;
  }

  if (handler != nullptr) {
    handler(level, file, line, function, message, user_data);
    return;
  }

  log_to_default_stderr(level, file, line, function, message);
}

void apply_log_level_locked(LoggerState& state, LogLevel level) noexcept {
  state.level = level;
  state.level_initialized = true;
#if defined(HOLOMQ_TRANSPORT_IOX2)
  if (state.transport_logging_enabled) {
    sync_iox2_log_level(level);
  }
#endif
}

}  // namespace

void log_dispatch(const char* file, int line, const char* function, LogLevel level,
                  const char* message) noexcept {
  dispatch_log(level, file, line, function, message);
}

void set_log_level(LogLevel level) noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  const char* env = std::getenv("HOLOMQ_LOG_LEVEL");
  if (env != nullptr) {
    level = parse_log_level(env, level);
  }
  apply_log_level_locked(state, level);
}

LogLevel log_level() noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  initialize_log_level_from_env(state);
  return state.level;
}

void set_log_handler(LogHandler handler, void* user_data) noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  state.handler = handler;
  state.user_data = user_data;
}

void reset_log_handler() noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  state.handler = nullptr;
  state.user_data = nullptr;
}

void log_literal(LogLevel level, const char* message) noexcept {
  dispatch_log(level, "holomq", 0, "log_literal", message);
}

void log_literal(LogLevel level, const char* file, int line, const char* function,
                 const char* message) noexcept {
  dispatch_log(level, file, line, function, message);
}

void enable_transport_logging() noexcept {
#if defined(HOLOMQ_TRANSPORT_IOX2)
  auto& state = LoggerState::instance();
  {
    const std::lock_guard lock(state.mutex);
    initialize_log_level_from_env(state);
    state.transport_logging_enabled = true;
    sync_iox2_log_level(state.level);
  }
  static_cast<void>(install_iox2_log_bridge());
#endif
}

void enable_transport_logging(LogLevel min_level) noexcept {
#if defined(HOLOMQ_TRANSPORT_IOX2)
  auto& state = LoggerState::instance();
  {
    const std::lock_guard lock(state.mutex);
    state.transport_logging_enabled = true;
    const char* env = std::getenv("HOLOMQ_LOG_LEVEL");
    if (env != nullptr) {
      min_level = parse_log_level(env, min_level);
    }
    apply_log_level_locked(state, min_level);
  }
  static_cast<void>(install_iox2_log_bridge());
#else
  static_cast<void>(min_level);
#endif
}

void disable_transport_logging() noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  state.transport_logging_enabled = false;
}

#if defined(HOLOMQ_TRANSPORT_IOX2)
bool transport_logging_enabled() noexcept {
  auto& state = LoggerState::instance();
  const std::lock_guard lock(state.mutex);
  return state.transport_logging_enabled;
}
#endif

namespace detail {

void maybe_install_transport_log_bridge() noexcept {
#if defined(HOLOMQ_TRANSPORT_IOX2)
  static_cast<void>(install_iox2_log_bridge());
#endif
}

}  // namespace detail

}  // namespace holomq
