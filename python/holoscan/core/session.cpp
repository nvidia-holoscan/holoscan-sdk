/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "session.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/parameter_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>

#include "../../../src/runtime/runtime_callback_context.hpp"
#include "../../../src/runtime/runtime_gpu_resident_status.hpp"
#include "../../../src/runtime/runtime_profiling.hpp"
#ifdef HOLOSCAN_LOGGER_TEST_ACCESS
#include <holoscan/logger/logger.hpp>
#include "../../../src/logger/logger_fork_test_access.hpp"
#endif
#include "../timeout.hpp"
#include "binding_services.hpp"
#include "callback_ownership.hpp"
#include "channel/process_identity.hpp"
#include "graph.hpp"
#include "lifecycle_authoring.hpp"
#include "module_name.hpp"
#include "native_operator.hpp"
#include "session_completion.hpp"
#include "session_loop_probe.hpp"
#include "session_pydoc.hpp"
#include "session_reaper.hpp"
#include "session_registry.hpp"
#include "time.hpp"

namespace holoscan {
namespace {

using ProcessId = std::uint64_t;
using Reaper = python::detail::RunSessionReaper;
constexpr auto kSignalPollInterval = std::chrono::milliseconds{100};
constexpr auto kExitDrainTimeout = std::chrono::seconds{5};

python::detail::SessionLoopProbe& session_loop_probe() noexcept {
  static constinit python::detail::SessionLoopProbe probe{};
  return probe;
}

#ifdef HOLOSCAN_LOGGER_TEST_ACCESS
bool hold_logger_sink_until_fork_for_test(double seconds, nb::handle held) {
  using namespace logger::detail;
  std::unique_lock lock(logger_sink_mutex_for_test());
  const auto before = logger_prepare_count_for_test();
  static_cast<void>(held.attr("set")());
  bool observed{};
  {
    const nb::gil_scoped_release release;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>{seconds};
    while (logger_prepare_count_for_test() == before &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    observed = logger_prepare_count_for_test() == before + 1;
    // The fork caller owns the GIL while waiting for this same sink. Unlock before reacquiring it.
    lock.unlock();
  }
  if (!observed) {
    throw std::runtime_error("logger fork prepare checkpoint was not observed exactly once");
  }
  return observed;
}

nb::dict logger_fork_snapshot_for_test() {
  const auto state = logger::detail::logger_fork_snapshot_for_test();
  nb::dict result;
  result["initialized"] = state.initialized;
  result["initialized_on_caller"] = state.initialized_on_caller;
  result["prepared"] = state.prepared;
  // The cold snapshot must not initialize the logger it is observing.
  if (state.initialized != 0) {
    result["level"] = static_cast<int>(Logger::level());
    result["pattern"] = Logger::pattern();
    result["level_set_by_user"] = Logger::log_level_set_by_user;
    result["pattern_set_by_user"] = Logger::log_pattern_set_by_user;
  }
  return result;
}
#endif

std::atomic<bool>& retirement_drain_pending() {
  static auto* pending = new std::atomic<bool>{false};
  return *pending;
}

int destroy_retired_pending_call(void*) noexcept {
  // Clear first so a concurrent retirement can enqueue another pending call even if it arrives
  // after destroy_retired() swaps the current queue.
  retirement_drain_pending().store(false, std::memory_order_release);
  Reaper::destroy_retired();
  python::detail::SessionCompletion::destroy_retired();
  return 0;
}

void destroy_retired_fallback() noexcept {
  if (!nb::is_alive() || Py_IsInitialized() == 0) {
    retirement_drain_pending().store(false, std::memory_order_release);
    return;
  }
  const nb::gil_scoped_acquire gil;
  if (!gil.is_valid()) {
    retirement_drain_pending().store(false, std::memory_order_release);
    return;
  }
  // The scheduled main-thread callback remains the preferred path. If it ran while this thread
  // waited for the GIL, it already cleared the flag and drained the queue. Otherwise this fallback
  // owns the same coalesced drain, including when Py_AddPendingCall rejected the handoff.
  if (retirement_drain_pending().exchange(false, std::memory_order_acq_rel)) {
    Reaper::destroy_retired();
    python::detail::SessionCompletion::destroy_retired();
  }
}

void request_interpreter_retirement_drain() noexcept {
  if (Py_IsInitialized() == 0) {
    return;
  }
  bool expected{};
  if (!retirement_drain_pending().compare_exchange_strong(
          expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
    destroy_retired_fallback();
    return;
  }
  static_cast<void>(Py_AddPendingCall(&destroy_retired_pending_call, nullptr));
  destroy_retired_fallback();
}

void drain_session_reaper() noexcept {
  auto& runs = python::detail::ProcessRunRegistry::current();
  runs.close_admission();
  // Close notifier admission while the interpreter is still live. The worker accounts for every
  // callback admitted before this store, so the GIL-released wait below cannot return while a
  // notifier is still trying to acquire the interpreter during finalization.
  Reaper::set_retirement_notifier(nullptr);
  python::detail::SessionCompletion::set_retirement_notifier(nullptr);
  std::vector<std::shared_ptr<Reaper::Node>> retained;
  {
    const nb::gil_scoped_release release;
    retained = runs.stop_and_join();
    python::detail::SessionCompletion::drain_existing();
    // Registered application runs above always finish joining. Optional testing retirements
    // keep their separate bounded best-effort shutdown contract, including stuck fixtures.
    static_cast<void>(Reaper::wait_for_existing_for(kExitDrainTimeout));
  }
  for (const auto& node : retained) {
    node->language_state.reset();
  }
  Reaper::destroy_retired();
  python::detail::SessionCompletion::destroy_retired();
}

// Translate Python seconds/None without changing Core's nanosecond timeout contract.
std::optional<std::chrono::nanoseconds> parse_timeout(nb::handle timeout) {
  if (timeout.is_none()) {
    return std::nullopt;
  }
  return python::detail::seconds_to_timeout(nb::cast<double>(timeout));
}

const char* termination_name(RunTermination termination) noexcept {
  switch (termination) {
    case RunTermination::kRunning:
      return "RUNNING";
    case RunTermination::kCompleted:
      return "COMPLETED";
    case RunTermination::kRequestedCompleted:
      return "REQUESTED_COMPLETED";
    case RunTermination::kStopped:
      return "STOPPED";
    case RunTermination::kFailed:
      return "FAILED";
  }
  return "UNKNOWN";
}

[[noreturn]] void throw_control_error(std::string_view token) {
  throw RuntimeError{Error{ErrorCode::kInvalidArgument, std::string{token}}};
}

[[noreturn]] void throw_control_error(ErrorCode code, std::string_view token) {
  throw RuntimeError{Error{code, std::string{token}}};
}

void require_control_owner(ProcessId owner_pid) {
  if (owner_pid != channel_internal::current_process_identity()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_RUN_SESSION_FORKED_PROCESS"}};
  }
}

// Cached public Python value classes used to distinguish owning patch encodings.
struct PythonPatchTypes {
  nb::object enum_type;
  nb::object timedelta_type;
};

// This recursive conversion keeps Python type precedence and the public patch vocabulary in one
// place; decomposing it would obscure the depth guard and numeric fallback order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
ParamPatchValue python_patch_value(nb::handle value, const PythonPatchTypes& types,
                                   std::uint32_t depth = 0U) {
  if (depth >= 32U) {
    throw_control_error("PYTHON_PARAM_PATCH_NESTING_EXCEEDED");
  }
  if (value.is_none()) {
    return ParamPatchValue::none();
  }
  if (nb::isinstance<nb::bool_>(value)) {
    return ParamValue::from(nb::cast<bool>(value));
  }
  if (nb::isinstance(value, types.enum_type)) {
    return python_patch_value(value.attr("name"), types, depth);
  }
  if (nb::isinstance<nb::int_>(value)) {
    const long long signed_value = PyLong_AsLongLong(value.ptr());
    if (PyErr_Occurred() == nullptr) {
      return detail::ParamPatchValueAccess::from_language_numeric(
          ParamValue::from(static_cast<std::int64_t>(signed_value)));
    }
    PyErr_Clear();
    const unsigned long long unsigned_value = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred() == nullptr) {
      return detail::ParamPatchValueAccess::from_language_numeric(
          ParamValue::from(static_cast<std::uint64_t>(unsigned_value)));
    }
    PyErr_Clear();
    throw_control_error("PYTHON_PARAM_PATCH_INTEGER_OUT_OF_RANGE");
  }
  if (nb::isinstance<nb::float_>(value)) {
    return detail::ParamPatchValueAccess::from_language_numeric(
        ParamValue::from(nb::cast<double>(value)));
  }
  if (nb::isinstance<PyDuration>(value) || nb::isinstance(value, types.timedelta_type)) {
    return ParamValue::from(std::chrono::nanoseconds{python_duration_nanoseconds(value, "value")});
  }
  if (nb::isinstance<nb::str>(value)) {
    auto converted = ParamPatchValue::from_string(nb::cast<std::string>(value));
    if (!converted) {
      throw RuntimeError{converted.error()};
    }
    return std::move(*converted);
  }
  if (nb::isinstance<nb::dict>(value)) {
    std::vector<ParamPatchAssignment> assignments;
    const nb::dict mapping = nb::cast<nb::dict>(value);
    assignments.reserve(mapping.size());
    for (const auto& [key, child] : mapping) {
      if (!nb::isinstance<nb::str>(key)) {
        throw_control_error("PYTHON_PARAM_PATCH_OBJECT_KEY_INVALID");
      }
      assignments.push_back(
          ParamPatchAssignment{.name = nb::cast<std::string>(key),
                               .value = python_patch_value(child, types, depth + 1U)});
    }
    auto converted = ParamPatchValue::from_object(std::move(assignments));
    if (!converted) {
      throw RuntimeError{converted.error()};
    }
    return std::move(*converted);
  }
  if (nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value)) {
    std::vector<ParamPatchValue> elements;
    const nb::iterable sequence = nb::cast<nb::iterable>(value);
    for (const nb::handle child : sequence) {
      elements.push_back(python_patch_value(child, types, depth + 1U));
    }
    auto converted = ParamPatchValue::from_sequence(std::move(elements));
    if (!converted) {
      throw RuntimeError{converted.error()};
    }
    return std::move(*converted);
  }
  throw_control_error("PYTHON_PARAM_PATCH_VALUE_UNSUPPORTED");
}

nb::object python_scalar_value(const ParamValue& value) {
  switch (value.kind()) {
    case ParamScalarKind::kBool:
      return nb::cast(value.as<bool>().value());
    case ParamScalarKind::kSignedInteger:
      switch (value.bit_width()) {
        case 8U:
          return nb::cast(value.as<std::int8_t>().value());
        case 16U:
          return nb::cast(value.as<std::int16_t>().value());
        case 32U:
          return nb::cast(value.as<std::int32_t>().value());
        case 64U:
          return nb::cast(value.as<std::int64_t>().value());
        default:
          break;
      }
      break;
    case ParamScalarKind::kUnsignedInteger:
      switch (value.bit_width()) {
        case 8U:
          return nb::cast(value.as<std::uint8_t>().value());
        case 16U:
          return nb::cast(value.as<std::uint16_t>().value());
        case 32U:
          return nb::cast(value.as<std::uint32_t>().value());
        case 64U:
          return nb::cast(value.as<std::uint64_t>().value());
        default:
          break;
      }
      break;
    case ParamScalarKind::kFloatingPoint:
      if (value.bit_width() == 32U) {
        return nb::cast(value.as<float>().value());
      }
      if (value.bit_width() == 64U) {
        return nb::cast(value.as<double>().value());
      }
      break;
    case ParamScalarKind::kDurationNanoseconds:
      return nb::cast(PyDuration{value.as<std::chrono::nanoseconds>().value().count()});
    case ParamScalarKind::kNone:
      break;
  }
  throw_control_error(ErrorCode::kNotSupported, "PYTHON_PARAM_READ_VALUE_UNSUPPORTED");
}

// Couples one resolved runtime address with the schema field used for value conversion.
struct ResolvedParamPath {
  ParamAddress address{};
  const ParamFieldCatalogRecord* field{};
};

ResolvedParamPath resolve_param_path(const ParameterCatalogView& catalog, std::string_view path) {
  std::optional<ResolvedParamPath> resolved;
  for (std::size_t split = path.find('/'); split != std::string_view::npos;
       split = path.find('/', split + 1U)) {
    auto operator_path = OperatorPath::parse(path.substr(0U, split));
    auto param_path = ParamPath::parse(path.substr(split + 1U));
    if (!operator_path || !param_path) {
      continue;
    }
    auto address = catalog.resolve(*operator_path, *param_path);
    if (!address) {
      continue;
    }
    auto field = catalog.field(*address);
    if (!field) {
      continue;
    }
    if (resolved) {
      throw_control_error("PYTHON_PARAM_PATH_AMBIGUOUS");
    }
    resolved = ResolvedParamPath{.address = *address, .field = field->get()};
  }
  if (!resolved) {
    throw RuntimeError{Error{ErrorCode::kNotFound, "PYTHON_PARAM_PATH_NOT_FOUND"}};
  }
  return *resolved;
}

// Owns one path/value update request until it can be converted against an admitted schema.
class PyParamPatch {
 public:
  PyParamPatch(std::string path, nb::object value,
               std::optional<ParamGeneration> expected_generation)
      : path_(std::move(path)),
        value_(std::move(value)),
        expected_generation_(expected_generation) {}

  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] const nb::object& value() const noexcept { return value_; }
  [[nodiscard]] std::optional<ParamGeneration> expected_generation() const noexcept {
    return expected_generation_;
  }

 private:
  std::string path_;
  nb::object value_;
  std::optional<ParamGeneration> expected_generation_;
};

// Owns the scalar projection and generation metadata returned by one parameter read.
class PyParamReadResult {
 public:
  explicit PyParamReadResult(ParamReadResult result)
      : result_(result), value_(python_scalar_value(result.value)) {}

  [[nodiscard]] const nb::object& value() const noexcept { return value_; }
  [[nodiscard]] ParamGeneration generation() const noexcept { return result_.generation; }
  [[nodiscard]] ParamUpdateSequence update_sequence() const noexcept {
    return result_.update_sequence;
  }
  [[nodiscard]] ParamUpdateState state() const noexcept { return result_.state; }

 private:
  ParamReadResult result_;
  nb::object value_;
};

// Process-bound nonblocking cursor over attributed parameter-update events.
class PyParamEventCursor {
 public:
  PyParamEventCursor(ParamEventCursor cursor, ProcessId owner_pid)
      : cursor_(std::make_unique<ParamEventCursor>(std::move(cursor))), owner_pid_(owner_pid) {}
  PyParamEventCursor(const PyParamEventCursor&) = delete;
  PyParamEventCursor& operator=(const PyParamEventCursor&) = delete;
  PyParamEventCursor(PyParamEventCursor&&) noexcept = default;
  PyParamEventCursor& operator=(PyParamEventCursor&&) noexcept = default;

  ~PyParamEventCursor() noexcept {
    if (owner_pid_ != channel_internal::current_process_identity()) {
      // NOLINTNEXTLINE(bugprone-unused-return-value)
      static_cast<void>(cursor_.release());
    }
  }

  [[nodiscard]] std::vector<ParamEvent> drain(std::size_t maximum) {
    require_control_owner(owner_pid_);
    std::vector<ParamEvent> events(maximum);
    expected<std::size_t, Error> count = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      count = cursor_->drain(events);
    }
    if (!count) {
      throw RuntimeError{count.error()};
    }
    events.resize(*count);
    return events;
  }

 private:
  std::unique_ptr<ParamEventCursor> cursor_;
  ProcessId owner_pid_{};
};

// Process-bound facade over an admitted run-scoped parameter-control capability.
class PyParamControl {
 public:
  PyParamControl(ParamControlHandle handle, ProcessId owner_pid)
      : handle_(std::move(handle)), owner_pid_(owner_pid) {}

  [[nodiscard]] PyParamReadResult read(std::string_view path, ParamReadView view) const {
    require_control_owner(owner_pid_);
    const ResolvedParamPath resolved = resolve_param_path(handle_.catalog(), path);
    expected<ParamReadResult, Error> result = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.read(resolved.address, view);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PyParamReadResult{*result};
  }

  [[nodiscard]] ParamBatchUpdateResult submit(nb::handle patches) {
    require_control_owner(owner_pid_);
    std::vector<PyParamPatch> requested;
    if (nb::isinstance<PyParamPatch>(patches)) {
      requested.push_back(nb::cast<const PyParamPatch&>(patches));
    } else {
      if (nb::isinstance<nb::str>(patches) || nb::isinstance<nb::bytes>(patches)) {
        throw_control_error("PYTHON_PARAM_PATCH_ITERABLE_REQUIRED");
      }
      for (const nb::handle patch : nb::cast<nb::iterable>(patches)) {
        if (!nb::isinstance<PyParamPatch>(patch)) {
          throw_control_error("PYTHON_PARAM_PATCH_REQUIRED");
        }
        requested.push_back(nb::cast<const PyParamPatch&>(patch));
      }
    }
    std::vector<ParamPatch> converted;
    converted.reserve(requested.size());
    const PythonPatchTypes types{
        .enum_type = nb::module_::import_("enum").attr("Enum"),
        .timedelta_type = nb::module_::import_("datetime").attr("timedelta")};
    for (const PyParamPatch& patch : requested) {
      const ResolvedParamPath resolved = resolve_param_path(handle_.catalog(), patch.path());
      converted.push_back(ParamPatch{.target = resolved.address,
                                     .value = python_patch_value(patch.value(), types),
                                     .expected_generation = patch.expected_generation()});
    }
    const nb::gil_scoped_release release;
    return handle_.submit(converted);
  }

  [[nodiscard]] ParamUpdateResult await_applied(
      ParamUpdateSequence sequence, std::optional<std::chrono::nanoseconds> timeout) const {
    require_control_owner(owner_pid_);
    if (timeout && *timeout == std::chrono::nanoseconds::zero()) {
      expected<ParamUpdateResult, Error> result = make_unexpected(Error{ErrorCode::kTimeout});
      {
        const nb::gil_scoped_release release;
        result = handle_.await(sequence, *timeout);
      }
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return *result;
    }
    const auto started = std::chrono::steady_clock::now();
    for (;;) {
      std::chrono::nanoseconds slice = kSignalPollInterval;
      if (timeout) {
        const auto elapsed = std::chrono::steady_clock::now() - started;
        if (elapsed >= *timeout) {
          throw RuntimeError{Error{ErrorCode::kTimeout}};
        }
        slice = std::min(slice, *timeout - elapsed);
      }
      expected<ParamUpdateResult, Error> result = make_unexpected(Error{ErrorCode::kTimeout});
      {
        const nb::gil_scoped_release release;
        result = handle_.await(sequence, slice);
      }
      if (result) {
        return *result;
      }
      if (result.error().code != ErrorCode::kTimeout) {
        throw RuntimeError{result.error()};
      }
      if (PyErr_CheckSignals() != 0) {
        throw nb::python_error();
      }
    }
  }

  [[nodiscard]] PyParamEventCursor events() const {
    require_control_owner(owner_pid_);
    expected<ParamEventCursor, Error> cursor = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      cursor = handle_.open_event_cursor();
    }
    if (!cursor) {
      throw RuntimeError{cursor.error()};
    }
    return PyParamEventCursor{std::move(*cursor), owner_pid_};
  }

 private:
  ParamControlHandle handle_;
  ProcessId owner_pid_{};
};

std::string lifecycle_operator_path(nb::handle value) {
  return python_operator_path(value, "LIFECYCLE_CONTROL_OPERATOR_REQUIRED");
}

std::chrono::nanoseconds restart_drain_timeout(double seconds) {
  const long double nanoseconds = static_cast<long double>(seconds) * 1'000'000'000.0L;
  // Check before the integral conversion, including the rounded upper boundary of a double.
  if (!std::isfinite(seconds) || seconds < 0.0 ||
      nanoseconds >= static_cast<long double>(std::chrono::nanoseconds::max().count()) ||
      (seconds > 0.0 && nanoseconds < 1.0L)) {
    throw nb::value_error(
        "drain_timeout must be finite nonnegative seconds representable in "
        "nanoseconds");
  }
  return std::chrono::nanoseconds{static_cast<std::chrono::nanoseconds::rep>(nanoseconds)};
}

// Owns Python-authored restart targets and source-stage restrictions until control minting.
class PyLifecycleAccessPolicy {
 public:
  PyLifecycleAccessPolicy(const nb::iterable& targets, const nb::iterable& from_stages) {
    for (const nb::handle target : targets) {
      if (nb::isinstance<PyLifecycleOperatorRef>(target))
        references_.push_back(nb::cast<const PyLifecycleOperatorRef&>(target).value());
      else
        targets_.push_back(lifecycle_operator_path(target));
    }
    for (const nb::handle stage : from_stages) {
      stages_.push_back(nb::cast<LifecycleStage>(stage));
    }
  }

  [[nodiscard]] const std::vector<OperatorRef>& references() const noexcept { return references_; }
  [[nodiscard]] const std::vector<std::string>& targets() const noexcept { return targets_; }
  [[nodiscard]] const std::vector<LifecycleStage>& stages() const noexcept { return stages_; }

 private:
  std::vector<std::string> targets_;
  std::vector<OperatorRef> references_;
  std::vector<LifecycleStage> stages_;
};

// Process-bound facade over an admitted run-scoped lifecycle-control capability.
class PyLifecycleControl {
 public:
  struct Target {
    std::string path;
    OperatorRef run{};
  };

  PyLifecycleControl(LifecycleControlHandle handle, std::vector<Target> targets,
                     ProcessId owner_pid)
      : handle_(std::move(handle)), targets_(std::move(targets)), owner_pid_(owner_pid) {}

  [[nodiscard]] LifecycleRestartReceipt request_restart(nb::handle target,
                                                        LifecycleRestartOptions options) const {
    require_control_owner(owner_pid_);
    const OperatorRef run = resolve_target(target);
    expected<LifecycleRestartReceipt, Error> result = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.request_restart(run, options);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] LifecycleRestartReceipt request_restart_with_admission(
      nb::handle target, LifecycleRestartAdmissionOptions options) const {
    require_control_owner(owner_pid_);
    if (options.admission == LifecycleRestartAdmission::kDrainThenRestart &&
        options.drain_timeout <= std::chrono::nanoseconds::zero()) {
      throw nb::value_error("drain_timeout must be positive for DRAIN_THEN_RESTART");
    }
    const OperatorRef run = resolve_target(target);
    expected<LifecycleRestartReceipt, Error> result = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.request_restart_with_admission(run, options);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] LifecycleRestartAdmissionView inspect_restart(
      LifecycleRestartReceipt receipt) const {
    require_control_owner(owner_pid_);
    expected<LifecycleRestartAdmissionView, Error> result =
        make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.inspect_restart(receipt);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  void withdraw_restart(LifecycleRestartReceipt receipt) const {
    require_control_owner(owner_pid_);
    expected<void, Error> result;
    {
      const nb::gil_scoped_release release;
      result = handle_.withdraw_restart(receipt);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
  }

  [[nodiscard]] PyLifecycleControl copy() const {
    require_control_owner(owner_pid_);
    return *this;
  }

  [[nodiscard]] PyLifecycleControl restrict(const PyLifecycleAccessPolicy& policy) const {
    require_control_owner(owner_pid_);
    std::vector<OperatorRef> run_targets = policy.references();
    std::vector<Target> targets;
    for (const auto& path : policy.targets()) {
      const auto found = std::find_if(
          targets_.begin(), targets_.end(), [&](const auto& item) { return item.path == path; });
      if (found == targets_.end()) {
        throw RuntimeError{Error{ErrorCode::kLifecycleRestartUnauthorized}};
      }
      run_targets.push_back(found->run);
    }
    for (const auto& target : targets_) {
      if (std::find(run_targets.begin(), run_targets.end(), target.run) != run_targets.end()) {
        targets.push_back(target);
      }
    }
    expected<LifecycleControlHandle, Error> result = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.restrict(LifecycleAccessPolicy{.allowed_targets = run_targets,
                                                      .allowed_from_stages = policy.stages()});
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PyLifecycleControl{std::move(*result), std::move(targets), owner_pid_};
  }

  [[nodiscard]] LifecycleRestartReceiptView inspect(LifecycleRestartReceipt receipt) const {
    require_control_owner(owner_pid_);
    expected<LifecycleRestartReceiptView, Error> result =
        make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      result = handle_.inspect(receipt);
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] LifecycleRestartReceiptView await_terminal(
      LifecycleRestartReceipt receipt, std::optional<std::chrono::nanoseconds> timeout) const {
    require_control_owner(owner_pid_);
    if (timeout && *timeout == std::chrono::nanoseconds::zero()) {
      expected<LifecycleRestartReceiptView, Error> result =
          make_unexpected(Error{ErrorCode::kTimeout});
      {
        const nb::gil_scoped_release release;
        result = handle_.await(receipt, *timeout);
      }
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return *result;
    }
    const auto started = std::chrono::steady_clock::now();
    for (;;) {
      std::chrono::nanoseconds slice = kSignalPollInterval;
      if (timeout) {
        const auto elapsed = std::chrono::steady_clock::now() - started;
        if (elapsed >= *timeout) {
          throw RuntimeError{Error{ErrorCode::kTimeout}};
        }
        slice = std::min(slice, *timeout - elapsed);
      }
      expected<LifecycleRestartReceiptView, Error> result =
          make_unexpected(Error{ErrorCode::kTimeout});
      {
        const nb::gil_scoped_release release;
        result = handle_.await(receipt, slice);
      }
      if (result) {
        return *result;
      }
      if (result.error().code != ErrorCode::kTimeout) {
        throw RuntimeError{result.error()};
      }
      if (PyErr_CheckSignals() != 0) {
        throw nb::python_error();
      }
    }
  }

 private:
  [[nodiscard]] OperatorRef resolve_target(nb::handle target) const {
    const bool run_ref = nb::isinstance<PyLifecycleOperatorRef>(target);
    const OperatorRef requested =
        run_ref ? nb::cast<const PyLifecycleOperatorRef&>(target).value() : OperatorRef{};
    const std::string path = run_ref ? std::string{} : lifecycle_operator_path(target);
    const auto found = std::find_if(targets_.begin(), targets_.end(), [&](const auto& item) {
      return run_ref ? item.run == requested : item.path == path;
    });
    if (found == targets_.end()) {
      throw RuntimeError{Error{ErrorCode::kLifecycleRestartUnauthorized}};
    }
    return found->run;
  }

  LifecycleControlHandle handle_;
  std::vector<Target> targets_;
  ProcessId owner_pid_{};
};

class PyGPUResidentStatus {
 public:
  PyGPUResidentStatus(GPUResidentStatus status, ProcessId owner_pid)
      : status_(std::move(status)), owner_pid_(owner_pid) {}
  [[nodiscard]] bool is_running() const {
    require_control_owner(owner_pid_);
    return status_.is_running();
  }
  void wait_until_running() const {
    require_control_owner(owner_pid_);
    for (;;) {
      expected<void, Error> result;
      {
        const nb::gil_scoped_release release;
        result = detail::GPUResidentStatusAccess::wait_for(status_, kSignalPollInterval);
      }
      if (PyErr_CheckSignals() != 0) {
        throw nb::python_error();
      }
      if (result) {
        return;
      }
      if (result.error().code != ErrorCode::kTimeout) {
        throw RuntimeError{result.error()};
      }
    }
  }

 private:
  GPUResidentStatus status_;
  ProcessId owner_pid_{};
};

class PyRunPartition {
 public:
  PyRunPartition(RunPartitionView partition, ProcessId owner_pid)
      : partition_(std::move(partition)), owner_pid_(owner_pid) {}
  [[nodiscard]] std::uint32_t id() const {
    require_control_owner(owner_pid_);
    return partition_.id().value;
  }
  [[nodiscard]] PyGPUResidentStatus gpu_resident() const {
    require_control_owner(owner_pid_);
    return PyGPUResidentStatus{partition_.gpu_resident(), owner_pid_};
  }

 private:
  RunPartitionView partition_;
  ProcessId owner_pid_{};
};

// Retains both the native session and its plan while exposing bounded waits and control handles;
// representative: test_failed_session_exposes_structured_diagnostics_and_bounded_summary.
class PyRunSession {
 public:
  explicit PyRunSession(std::shared_ptr<Reaper::Node> node,
                        std::unique_ptr<Reaper::SharedNode> retirement) noexcept
      : node_{std::move(node)},
        retirement_{std::move(retirement)},
        owner_pid_{channel_internal::current_process_identity()} {}

  PyRunSession(PyRunSession&&) noexcept = default;
  PyRunSession(const PyRunSession&) = delete;
  PyRunSession& operator=(const PyRunSession&) = delete;
  PyRunSession& operator=(PyRunSession&&) = delete;

  ~PyRunSession() noexcept {
    if (!node_) {
      return;
    }
    if (!in_owner_process()) {
      // A fork child has no copy of the Runtime worker thread. Let the operating system reclaim
      // the inherited process-private state instead of attempting an impossible join.
      node_.reset();
      return;
    }
    if (!node_->session.wait_admission() || !nb::is_alive() || python_exit_has_started()) {
      defer_cleanup();
      return;
    }

    const python::detail::PreservePythonError preserve;
    if (node_->joined.load(std::memory_order_acquire)) {
      release_python_callbacks();
      node_.reset();
      return;
    }
    const auto loop = session_loop_probe().probe();
    if (node_->session.is_running()) {
      static_cast<void>(PyErr_WarnEx(
          PyExc_ResourceWarning, "unclosed running holoscan.RunSession; cleanup requested", 1));
      PyErr_Clear();
    }
    if (loop != python::detail::RunningLoopState::kAbsent) {
      defer_cleanup();
      return;
    }

    node_->session.request_stop();
    try {
      const nb::gil_scoped_release release;
      node_->join();
    } catch (...) {
      defer_cleanup();
      return;
    }
    release_python_callbacks();
    node_.reset();
  }

  [[nodiscard]] bool is_running() const {
    require_owner_process();
    return session().is_running();
  }

  [[nodiscard]] RunTermination termination() const {
    require_owner_process();
    return session().termination();
  }

  void request_stop() {
    require_owner_process();
    session().request_stop();
  }

  [[nodiscard]] bool wait(std::optional<std::chrono::nanoseconds> timeout) {
    require_wait_admission();
    if (timeout && *timeout <= std::chrono::nanoseconds::zero()) {
      const nb::gil_scoped_release release;
      return session().wait_for(std::chrono::nanoseconds::zero());
    }

    const auto started = std::chrono::steady_clock::now();
    for (;;) {
      std::chrono::nanoseconds slice = kSignalPollInterval;
      if (timeout) {
        const auto elapsed = std::chrono::steady_clock::now() - started;
        if (elapsed >= *timeout) {
          return false;
        }
        slice = std::min(slice, *timeout - elapsed);
      }
      bool terminal{};
      {
        const nb::gil_scoped_release release;
        terminal = session().wait_for(slice);
      }
      if (terminal) {
        break;
      }
      if (PyErr_CheckSignals() != 0) {
        throw nb::python_error();
      }
    }

    if (!timeout) {
      {
        const nb::gil_scoped_release release;
        node_->join();
      }
      release_python_callbacks();
    }
    return true;
  }

  void close() {
    require_wait_admission();
    session().request_stop();
    {
      const nb::gil_scoped_release release;
      node_->join();
    }
    release_python_callbacks();
  }

  [[nodiscard]] bool joined() const {
    require_owner_process();
    return node_->joined.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::shared_ptr<python::detail::SessionCompletion> async_completion() {
    require_wait_admission();
    if (!completion_) {
      completion_ = python::detail::SessionCompletion::create(node_);
    }
    return completion_;
  }

  void check_wait_admission() const { require_wait_admission(); }

  void enter_context() {
    require_wait_admission();
    if (owning_context_) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "PYTHON_SESSION_CONTEXT_ALREADY_OWNED"}};
    }
    owning_context_ = true;
  }

  void leave_context() noexcept { owning_context_ = false; }

  [[nodiscard]] std::vector<Diagnostic> diagnostics() const {
    require_owner_process();
    const auto values = session().diagnostics();
    return {values.begin(), values.end()};
  }

  [[nodiscard]] std::vector<OperatorCompletionProgressRecord> operator_completion_progress() const {
    require_owner_process();
    const auto values = session().operator_completion_progress();
    return {values.begin(), values.end()};
  }
  [[nodiscard]] PyRunPartition partition(const std::string& name) const {
    require_owner_process();
    return PyRunPartition{session().partition(name), owner_pid_};
  }

  [[nodiscard]] PyRunPartition partition(std::uint32_t id) const {
    require_owner_process();
    return PyRunPartition{session().partition(ExecutionPartitionId{id}), owner_pid_};
  }

  [[nodiscard]] PyParamControl parameter_control(const ParamAccessPolicy& policy) {
    require_owner_process();
    expected<ParamControlHandle, Error> handle = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      handle = session().parameter_control(policy);
    }
    if (!handle) {
      throw RuntimeError{handle.error()};
    }
    return PyParamControl{std::move(*handle), owner_pid_};
  }

  [[nodiscard]] PyLifecycleControl lifecycle_control(const PyLifecycleAccessPolicy& policy) {
    require_owner_process();
    std::vector<OperatorRef> run_targets;
    std::vector<PyLifecycleControl::Target> targets;
    run_targets.reserve(policy.targets().size());
    targets.reserve(policy.targets().size());
    for (const std::string& path : policy.targets()) {
      const auto records = node_->plan.operator_parameters();
      const auto record = std::find_if(records.begin(), records.end(), [&](const auto& item) {
        return item.operator_path == path;
      });
      if (record == records.end()) {
        throw RuntimeError{Error{ErrorCode::kNotFound, "LIFECYCLE_OPERATOR_PATH_NOT_FOUND"}};
      }
      expected<OperatorRef, Error> run = make_unexpected(Error{ErrorCode::kFailure});
      {
        const nb::gil_scoped_release release;
        run = session().operator_ref(record->owner);
      }
      if (!run) {
        throw RuntimeError{run.error()};
      }
      run_targets.push_back(*run);
      targets.push_back(PyLifecycleControl::Target{.path = path, .run = *run});
    }
    for (const auto reference : policy.references()) {
      run_targets.push_back(reference);
      targets.push_back(PyLifecycleControl::Target{.path = {}, .run = reference});
    }
    expected<LifecycleControlHandle, Error> handle = make_unexpected(Error{ErrorCode::kFailure});
    {
      const nb::gil_scoped_release release;
      handle = session().lifecycle_control(LifecycleAccessPolicy{
          .allowed_targets = run_targets, .allowed_from_stages = policy.stages()});
    }
    if (!handle) {
      throw RuntimeError{handle.error()};
    }
    return PyLifecycleControl{std::move(*handle), std::move(targets), owner_pid_};
  }

  [[nodiscard]] std::string summary() const {
    require_owner_process();
    return format_diagnostics(session().diagnostics(), node_->plan.graph());
  }

  [[nodiscard]] std::string repr() const {
    std::ostringstream output;
    output << "<holoscan.RunSession " << termination_name(termination()) << '>';
    return output.str();
  }

 private:
  [[nodiscard]] RunSession& session() noexcept { return node_->session; }
  [[nodiscard]] const RunSession& session() const noexcept { return node_->session; }

  [[nodiscard]] bool in_owner_process() const noexcept {
    return owner_pid_ == channel_internal::current_process_identity();
  }

  void defer_cleanup() noexcept {
    Reaper::instance().enqueue(std::move(retirement_));
    node_.reset();
  }

  // A joined session never calls back into Python, so its callbacks no longer need this root.
  void release_python_callbacks() noexcept { node_->language_state.reset(); }

  void require_owner_process() const {
    if (!in_owner_process()) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_RUN_SESSION_FORKED_PROCESS"}};
    }
  }

  void require_wait_admission() const {
    require_owner_process();
    auto admitted = session().wait_admission();
    if (!admitted) {
      throw RuntimeError{admitted.error()};
    }
  }

  std::shared_ptr<Reaper::Node> node_;
  std::unique_ptr<Reaper::SharedNode> retirement_;
  std::shared_ptr<python::detail::SessionCompletion> completion_;
  ProcessId owner_pid_{};
  bool owning_context_{};
};

PyRunSession start_session(const ExecutionPlan& plan, RunBindings* bindings = nullptr) {
  python::detail::ProcessRunRegistry::Admission admission{
      python::detail::ProcessRunRegistry::current()};
  // Successful fallback joins are handed back to an interpreter-owned thread so hosted Python
  // state is reclaimed during normal execution rather than retained until the atexit drain.
  Reaper::destroy_retired();
  python::detail::SessionCompletion::destroy_retired();
  plan.require_no_errors();
  // Prepare the actual logger and Core profiler inside Python's fork serialization, before
  // moving bindings or creating a worker. Tool reentry rejects without waiting on NVTX.
  if (auto prepared = holoscan::detail::prepare_python_runtime_start(); !prepared) {
    throw RuntimeError{prepared.error()};
  }
  // A running session may call Python constructor callbacks at any time, so it owns them as a GC
  // root until it is joined, independently of the Plan object.
  std::shared_ptr<PythonCallbackOwners> callbacks;
  if (const nb::handle front = nb::find(&plan); front.is_valid()) {
    if (const PythonCallbackOwners* owners = python_callback_owners(front, false)) {
      callbacks = std::make_shared<PythonCallbackOwners>();
      callbacks->adopt_all(*owners);
    }
  }
  static_cast<void>(Reaper::instance());
  auto retirement = std::make_unique<Reaper::SharedNode>();
  // Seal the language-visible set while holding the GIL. A concurrent Python start sees the
  // moved-from set; it never races native unique ownership after this thread releases the GIL.
  std::optional<RunBindings> captured;
  if (bindings != nullptr) {
    captured.emplace(std::move(*bindings));
  }
  auto node = [&] {
    const nb::gil_scoped_release release;
    auto session =
        captured ? holoscan::run_async(plan, std::move(*captured)) : holoscan::run_async(plan);
    return python::detail::own_python_run(std::move(session), plan);
  }();
  // Construct the RAII language owner before fallible registry storage, so failed registration
  // still stops/joins with the GIL released rather than unwinding the strict native owner here.
  node->language_state = std::move(callbacks);
  retirement->node = node;
  PyRunSession result{node, std::move(retirement)};
  admission.retain(node);
  return result;
}

PyRunSession run_session(const ExecutionPlan& plan, RunBindings* bindings = nullptr) {
  PyRunSession session = start_session(plan, bindings);
  (void)session.wait(std::nullopt);
  return session;
}

}  // namespace

python::LifecyclePolicyData python::read_lifecycle_policy(nb::handle value) {
  const auto& policy = nb::cast<const PyLifecycleAccessPolicy&>(value);
  return {policy.targets(), policy.references(), policy.stages()};
}
OperatorRef python::read_operator_ref(nb::handle value) {
  return nb::cast<const PyLifecycleOperatorRef&>(value).value();
}
nb::object python::wrap_operator_ref(OperatorRef value) {
  return nb::cast(PyLifecycleOperatorRef{value});
}
nb::object python::wrap_lifecycle_control(LifecycleControlHandle handle,
                                          const std::vector<OperatorRef>& references) {
  std::vector<PyLifecycleControl::Target> targets;
  targets.reserve(references.size());
  for (const auto reference : references)
    targets.push_back({.path = {}, .run = reference});
  return nb::cast(PyLifecycleControl{
      std::move(handle), std::move(targets), channel_internal::current_process_identity()});
}

#ifdef HOLOSCAN_PYTHON_SESSION_TEST_ACCESS
#if defined(_WIN32)
#define HOLOSCAN_PYTHON_TEST_EXPORT __declspec(dllexport)
#else
#define HOLOSCAN_PYTHON_TEST_EXPORT __attribute__((visibility("default")))
#endif

namespace {
const auto kSessionTestOwnerProcess = channel_internal::current_process_identity();
}  // namespace

// These two scalar test seams belong to the actual loaded Core module. They are never
// Python attributes, and production configurations without tests do not compile them.
extern "C" HOLOSCAN_PYTHON_TEST_EXPORT int
holoscan_python_test_mark_native_entry_closed_v1() noexcept {
  if (channel_internal::current_process_identity() != kSessionTestOwnerProcess)
    return -1;
  mark_python_exit_started();
  return 1;
}

extern "C" HOLOSCAN_PYTHON_TEST_EXPORT int holoscan_python_test_wait_existing_retirements_v1(
    std::int64_t timeout_ns) noexcept {
  if (channel_internal::current_process_identity() != kSessionTestOwnerProcess || timeout_ns < 0)
    return -1;
  // ctypes.PyDLL enters with the GIL. Release it for the real cleanup notifier, then restore
  // the same Python thread state before returning. Do not drain roots here: tests must observe
  // the production pending-call/fallback path actually releasing them.
  PyThreadState* thread_state = PyEval_SaveThread();
  const bool retired = Reaper::wait_for_existing_for(std::chrono::nanoseconds{timeout_ns});
  PyEval_RestoreThread(thread_state);
  return retired ? 1 : 0;
}
#undef HOLOSCAN_PYTHON_TEST_EXPORT
#endif

void init_session(nb::module_& module) {
  session_loop_probe().install(nb::borrow<nb::dict>(module.attr("__dict__")),
                               nb::module_::import_("asyncio").attr("get_running_loop"));
  python::bind_class_in_module<OperatorCompletionProgressRecord>(
      module,
      "holoscan.execution",
      "OperatorCompletionProgressRecord",
      "Experimental completion progress; fields may change between releases. "
      "Resolve operator_id against inspect_resolved_defaults(plan).operators using "
      "each row's operator_id and path; IDs belong to that plan generation.")
      .def_prop_ro("operator_id",
                   [](const OperatorCompletionProgressRecord& v) { return v.owner.id; })
      .def_prop_ro(
          "plan_generation",
          [](const OperatorCompletionProgressRecord& v) { return v.owner.plan_generation; })
      .def_prop_ro("run_generation",
                   [](const OperatorCompletionProgressRecord& v) { return v.owner.run_generation; })
      .def_ro("kind", &OperatorCompletionProgressRecord::kind)
      .def_ro("configured_limit", &OperatorCompletionProgressRecord::configured_limit)
      .def_ro("successful_compute_calls",
              &OperatorCompletionProgressRecord::successful_compute_calls)
      .def_ro("limit_reached", &OperatorCompletionProgressRecord::limit_reached);
  static const bool exit_hook_registered = [] {
    Reaper::set_retirement_notifier(&request_interpreter_retirement_drain);
    python::detail::SessionCompletion::set_retirement_notifier(
        &request_interpreter_retirement_drain);
    const nb::object register_at_exit = nb::module_::import_("atexit").attr("register");
    // Hooks run in reverse order. Full application joins and completion drain must finish while
    // Runtime callbacks and retained-thread-state finalizers can still enter Python.
    static_cast<void>(register_at_exit(nb::cpp_function([] { mark_python_exit_started(); })));
    static_cast<void>(register_at_exit(nb::cpp_function([] { drain_session_reaper(); })));
    return true;
  }();
  static_cast<void>(exit_hook_registered);

#ifdef HOLOSCAN_LOGGER_TEST_ACCESS
  module.def("_test_running_gpu_resident_status", [] {
    auto state = std::make_shared<detail::GPUResidentRunState>(
        std::vector<detail::GPUResidentRunState::Entry>{
            {ExecutionPartitionId{1U}, detail::GPUResidentRunState::Phase::kRunning}});
    return PyGPUResidentStatus{
        detail::GPUResidentStatusAccess::make(std::move(state), ExecutionPartitionId{1U}),
        channel_internal::current_process_identity()};
  });
  module.def("_test_starting_gpu_resident_status", [] {
    auto state = std::make_shared<detail::GPUResidentRunState>(
        std::vector<detail::GPUResidentRunState::Entry>{
            {ExecutionPartitionId{1U}, detail::GPUResidentRunState::Phase::kStarting}});
    return PyGPUResidentStatus{
        detail::GPUResidentStatusAccess::make(std::move(state), ExecutionPartitionId{1U}),
        channel_internal::current_process_identity()};
  });
#endif
#ifdef HOLOSCAN_LOGGER_TEST_ACCESS
  module.def("_test_logger_fork_snapshot", &logger_fork_snapshot_for_test);
  module.def("_test_hold_logger_sink_until_fork",
             &hold_logger_sink_until_fork_for_test,
             nb::arg("seconds"),
             nb::arg("held"));
  module.def("_test_emit_logger",
             [](const std::string& message) { HOLOSCAN_LOG_INFO("{}", message); });
  module.def("_test_configure_logger", [](const std::string& pattern) {
    Logger::set_level(LogLevel::INFO);
    Logger::set_pattern(pattern);
  });
#endif

  nb::class_<python::detail::SessionCompletion>(module, "_RunSessionCompletion")
      .def("fileno", &python::detail::SessionCompletion::fileno)
      .def_prop_ro("completed", &python::detail::SessionCompletion::completed)
      .def("result", &python::detail::SessionCompletion::result);

  python::bind_enum_in_module<RunTermination>(module, "holoscan", "RunTermination")
      .value("RUNNING", RunTermination::kRunning)
      .value("COMPLETED", RunTermination::kCompleted)
      .value("REQUESTED_COMPLETED", RunTermination::kRequestedCompleted)
      .value("STOPPED", RunTermination::kStopped)
      .value("FAILED", RunTermination::kFailed);

  nb::enum_<ParamPermission>(module, "ParamPermission", nb::is_arithmetic(), nb::is_flag())
      .value("NONE", ParamPermission::kNone)
      .value("READ", ParamPermission::kRead)
      .value("UPDATE", ParamPermission::kUpdate)
      .value("AWAIT", ParamPermission::kAwait)
      .value("CAPTURE", ParamPermission::kCapture)
      .value("OBSERVE", ParamPermission::kObserve);
  nb::enum_<ParamReadView>(module, "ParamReadView")
      .value("PUBLISHED", ParamReadView::kPublished)
      .value("LATEST_ACCEPTED", ParamReadView::kLatestAccepted)
      .value("PENDING", ParamReadView::kPending);
  nb::enum_<ParamUpdateState>(module, "ParamUpdateState")
      .value("SUBMITTED", ParamUpdateState::kSubmitted)
      .value("REJECTED", ParamUpdateState::kRejected)
      .value("ACCEPTED", ParamUpdateState::kAccepted)
      .value("QUIESCING", ParamUpdateState::kQuiescing)
      .value("RESTARTING", ParamUpdateState::kRestarting)
      .value("ACCEPTED_NO_CHANGE", ParamUpdateState::kAcceptedNoChange)
      .value("PUBLISHED", ParamUpdateState::kPublished)
      .value("OBSERVED", ParamUpdateState::kObserved)
      .value("SUPERSEDED", ParamUpdateState::kSuperseded)
      .value("CANCELED", ParamUpdateState::kCanceled)
      .value("ROLLED_BACK", ParamUpdateState::kRolledBack)
      .value("FAILED_STOPPED", ParamUpdateState::kFailedStopped);
  nb::enum_<ParamUpdateStatus>(module, "ParamUpdateStatus")
      .value("ACCEPTED", ParamUpdateStatus::kAccepted)
      .value("ACCEPTED_NO_CHANGE", ParamUpdateStatus::kAcceptedNoChange)
      .value("SUBMITTED", ParamUpdateStatus::kSubmitted)
      .value("REJECTED", ParamUpdateStatus::kRejected)
      .value("DEFERRED", ParamUpdateStatus::kDeferred)
      .value("UPDATES_DISABLED", ParamUpdateStatus::kUpdatesDisabled)
      .value("OUT_OF_BOUNDS", ParamUpdateStatus::kOutOfBounds)
      .value("VALIDATION_FAILED", ParamUpdateStatus::kValidationFailed)
      .value("TYPE_MISMATCH", ParamUpdateStatus::kTypeMismatch)
      .value("UNKNOWN_PARAMETER", ParamUpdateStatus::kUnknownParameter)
      .value("STALE_OPERATOR_REF", ParamUpdateStatus::kStaleOperatorRef)
      .value("EXPECTED_GENERATION_MISMATCH", ParamUpdateStatus::kExpectedGenerationMismatch)
      .value("REQUIRES_LIFECYCLE_BARRIER", ParamUpdateStatus::kRequiresLifecycleBarrier)
      .value("REQUIRES_RECOMPILE", ParamUpdateStatus::kRequiresRecompile)
      .value("UNSUPPORTED_ATOMIC_SCOPE", ParamUpdateStatus::kUnsupportedAtomicScope)
      .value("PAST_EFFECTIVE_TIME", ParamUpdateStatus::kPastEffectiveTime)
      .value("UNSUPPORTED_CLOCK", ParamUpdateStatus::kUnsupportedClock)
      .value("QUEUE_FULL", ParamUpdateStatus::kQueueFull)
      .value("INVALID_CALLING_CONTEXT", ParamUpdateStatus::kInvalidCallingContext)
      .value("UNSUPPORTED_IN_PROFILE", ParamUpdateStatus::kUnsupportedInProfile)
      .value("CLOSED", ParamUpdateStatus::kClosed);
  nb::enum_<ParamEventKind>(module, "ParamEventKind")
      .value("TRANSITION", ParamEventKind::kTransition)
      .value("GAP", ParamEventKind::kGap);
  nb::enum_<LifecycleTransactionState>(module, "LifecycleTransactionState")
      .value("REJECTED", LifecycleTransactionState::kRejected)
      .value("ACCEPTED_NO_CHANGE", LifecycleTransactionState::kAcceptedNoChange)
      .value("QUEUED", LifecycleTransactionState::kQueued)
      .value("QUIESCING", LifecycleTransactionState::kQuiescing)
      .value("RESTARTING", LifecycleTransactionState::kRestarting)
      .value("PUBLISHED", LifecycleTransactionState::kPublished)
      .value("SUPERSEDED", LifecycleTransactionState::kSuperseded)
      .value("CANCELED", LifecycleTransactionState::kCanceled)
      .value("ROLLED_BACK", LifecycleTransactionState::kRolledBack)
      .value("FAILED_STOPPED", LifecycleTransactionState::kFailedStopped)
      .value("WAITING_FOR_DRAIN", LifecycleTransactionState::kWaitingForDrain)
      .value("WITHDRAWN", LifecycleTransactionState::kWithdrawn)
      .value("DRAIN_EXPIRED", LifecycleTransactionState::kDrainExpired);

  python::bind_class_in_module<ParamAccessPolicy>(module, "holoscan.params", "ParamAccessPolicy")
      .def(
          "__init__",
          [](ParamAccessPolicy* self,
             ParamPermission permissions,
             bool include_internal,
             bool include_sensitive,
             std::uint32_t max_event_cursors) {
            new (self) ParamAccessPolicy{.origin = ParamControlOrigin::kLocalApplication,
                                         .permissions = permissions,
                                         .allowed_scope = ParamScopeFilter::run(),
                                         .include_internal = include_internal,
                                         .include_sensitive = include_sensitive,
                                         .max_event_cursors = max_event_cursors};
          },
          nb::kw_only(),
          nb::arg("permissions") = ParamPermission::kNone,
          nb::arg("include_internal") = false,
          nb::arg("include_sensitive") = false,
          nb::arg("max_event_cursors") = 0U)
      .def_rw("permissions", &ParamAccessPolicy::permissions)
      .def_rw("include_internal", &ParamAccessPolicy::include_internal)
      .def_rw("include_sensitive", &ParamAccessPolicy::include_sensitive)
      .def_rw("max_event_cursors", &ParamAccessPolicy::max_event_cursors);
  python::bind_class_in_module<PyParamPatch>(module, "holoscan.params", "ParamPatch")
      .def(nb::init<std::string, nb::object, std::optional<ParamGeneration>>(),
           nb::arg("path"),
           nb::arg("value").none(),
           nb::kw_only(),
           nb::arg("expected_generation").none() = nb::none())
      .def_prop_ro("path", &PyParamPatch::path)
      .def_prop_ro("value", &PyParamPatch::value)
      .def_prop_ro("expected_generation", &PyParamPatch::expected_generation);
  python::bind_class_in_module<PyParamReadResult>(module, "holoscan.params", "ParamReadResult")
      .def_prop_ro("value", &PyParamReadResult::value)
      .def_prop_ro("generation", &PyParamReadResult::generation)
      .def_prop_ro("update_sequence", &PyParamReadResult::update_sequence)
      .def_prop_ro("state", &PyParamReadResult::state);
  python::bind_class_in_module<ParamBatchUpdateResult>(
      module, "holoscan.params", "ParamBatchUpdateResult")
      .def_ro("status", &ParamBatchUpdateResult::status)
      .def_ro("committed", &ParamBatchUpdateResult::committed)
      .def_ro("patch_count", &ParamBatchUpdateResult::patch_count)
      .def_prop_ro("failed_patch",
                   [](const ParamBatchUpdateResult& result) -> nb::object {
                     return result.failed_patch == ParamBatchUpdateResult::kNoFailedPatch
                                ? nb::none()
                                : nb::cast(result.failed_patch);
                   })
      .def_ro("update_sequence", &ParamBatchUpdateResult::update_sequence)
      .def_ro("target_generation", &ParamBatchUpdateResult::target_generation);
  python::bind_class_in_module<ParamUpdateResult>(module, "holoscan.params", "ParamUpdateResult")
      .def_ro("status", &ParamUpdateResult::status)
      .def_ro("state", &ParamUpdateResult::state)
      .def_ro("update_sequence", &ParamUpdateResult::update_sequence)
      .def_ro("target_generation", &ParamUpdateResult::target_generation)
      .def_ro("lifecycle_transaction_id", &ParamUpdateResult::lifecycle_transaction_id)
      .def_ro("coalesced_into_transaction", &ParamUpdateResult::coalesced_into_transaction);
  python::bind_class_in_module<ParamEvent>(module, "holoscan.params", "ParamEvent")
      .def_ro("kind", &ParamEvent::kind)
      .def_ro("event_sequence", &ParamEvent::event_sequence)
      .def_ro("first_missing_sequence", &ParamEvent::first_missing_sequence)
      .def_ro("last_missing_sequence", &ParamEvent::last_missing_sequence)
      .def_prop_ro(
          "operator_instance",
          [](const ParamEvent& event) { return PyLifecycleOperatorRef{event.operator_instance}; })
      .def_ro("field", &ParamEvent::field)
      .def_ro("update_sequence", &ParamEvent::update_sequence)
      .def_ro("prior_generation", &ParamEvent::prior_generation)
      .def_ro("target_generation", &ParamEvent::target_generation)
      .def_ro("state", &ParamEvent::state)
      .def_ro("status", &ParamEvent::status)
      .def_ro("actor_id", &ParamEvent::actor_id)
      .def_ro("reason_id", &ParamEvent::reason_id);
  python::bind_class_in_module<PyParamEventCursor>(module, "holoscan.params", "ParamEventCursor")
      .def("drain", &PyParamEventCursor::drain, nb::arg("maximum") = 64U);
  python::bind_class_in_module<PyParamControl>(module, "holoscan.params", "ParamControlHandle")
      .def("read",
           &PyParamControl::read,
           nb::arg("path"),
           nb::arg("view") = ParamReadView::kPublished)
      .def("submit", &PyParamControl::submit, nb::arg("patches"))
      .def(
          "await_applied",
          [](const PyParamControl& control, ParamUpdateSequence sequence, nb::handle timeout) {
            return control.await_applied(sequence, parse_timeout(timeout));
          },
          nb::arg("update_sequence"),
          nb::arg("timeout").none() = nb::none())
      .def("events", &PyParamControl::events);

  python::bind_class_in_module<PyLifecycleAccessPolicy>(
      module, "holoscan.lifecycle", "LifecycleAccessPolicy")
      .def(nb::init<nb::iterable, nb::iterable>(), nb::arg("targets"), nb::arg("from_stages"));
  python::bind_class_in_module<LifecycleRestartOptions>(
      module, "holoscan.lifecycle", "LifecycleRestartOptions")
      .def(
          "__init__",
          [](LifecycleRestartOptions* self, LifecycleStage from_stage, ReasonId reason_id) {
            new (self) LifecycleRestartOptions{.from_stage = from_stage,
                                               .reason = LifecycleRestartReason{reason_id}};
          },
          nb::kw_only(),
          nb::arg("from_stage") = LifecycleStage::kConfigure,
          nb::arg("reason_id") = 0U)
      .def_rw("from_stage", &LifecycleRestartOptions::from_stage)
      .def_prop_rw(
          "reason_id",
          [](const LifecycleRestartOptions& options) { return options.reason.stable_id; },
          [](LifecycleRestartOptions& options, ReasonId value) {
            options.reason.stable_id = value;
          });
  nb::enum_<LifecycleRestartAdmission>(module, "LifecycleRestartAdmission")
      .value("REJECT_IF_BUSY", LifecycleRestartAdmission::kRejectIfBusy)
      .value("DRAIN_THEN_RESTART", LifecycleRestartAdmission::kDrainThenRestart);
  module.attr("LifecycleRestartAdmission").attr("__module__") = "holoscan.lifecycle";
  python::bind_class_in_module<LifecycleRestartAdmissionOptions>(
      module,
      "holoscan.lifecycle",
      "LifecycleRestartAdmissionOptions",
      "Select restart admission and a finite drain_timeout in seconds.")
      .def(
          "__init__",
          [](LifecycleRestartAdmissionOptions* self,
             LifecycleRestartOptions restart,
             LifecycleRestartAdmission admission,
             double drain_timeout) {
            const auto timeout = restart_drain_timeout(drain_timeout);
            if (admission == LifecycleRestartAdmission::kDrainThenRestart &&
                timeout <= std::chrono::nanoseconds::zero()) {
              throw nb::value_error("drain_timeout must be positive for DRAIN_THEN_RESTART");
            }
            if (admission == LifecycleRestartAdmission::kRejectIfBusy &&
                timeout != std::chrono::nanoseconds::zero()) {
              throw nb::value_error("drain_timeout must be zero for REJECT_IF_BUSY");
            }
            new (self) LifecycleRestartAdmissionOptions{
                .restart = restart, .admission = admission, .drain_timeout = timeout};
          },
          nb::kw_only(),
          nb::arg("restart") = LifecycleRestartOptions{},
          nb::arg("admission") = LifecycleRestartAdmission::kRejectIfBusy,
          nb::arg("drain_timeout") = 0.0)
      .def_rw("restart", &LifecycleRestartAdmissionOptions::restart)
      .def_rw("admission", &LifecycleRestartAdmissionOptions::admission)
      .def_prop_rw(
          "drain_timeout",
          [](const LifecycleRestartAdmissionOptions& options) {
            return std::chrono::duration<double>{options.drain_timeout}.count();
          },
          [](LifecycleRestartAdmissionOptions& options, double seconds) {
            options.drain_timeout = restart_drain_timeout(seconds);
          },
          "Drain seconds: positive for DRAIN_THEN_RESTART, zero for REJECT_IF_BUSY. "
          "Mutated options are validated again when submitted.");
  python::bind_class_in_module<LifecycleRestartReceipt>(
      module, "holoscan.lifecycle", "LifecycleRestartReceipt")
      .def_ro("receipt_id", &LifecycleRestartReceipt::receipt_id)
      .def_ro("acceptance_sequence", &LifecycleRestartReceipt::acceptance_sequence)
      .def_prop_ro("target",
                   [](const LifecycleRestartReceipt& receipt) {
                     return PyLifecycleOperatorRef{receipt.target};
                   })
      .def_ro("requested_stage", &LifecycleRestartReceipt::requested_stage);
  python::bind_class_in_module<LifecycleRestartReceiptView>(
      module, "holoscan.lifecycle", "LifecycleRestartReceiptView")
      .def_ro("receipt", &LifecycleRestartReceiptView::receipt)
      .def_ro("state", &LifecycleRestartReceiptView::state)
      .def_ro("transaction_id", &LifecycleRestartReceiptView::transaction_id)
      .def_ro("coalesced_into_transaction",
              &LifecycleRestartReceiptView::coalesced_into_transaction)
      .def_ro("related_transaction_id", &LifecycleRestartReceiptView::related_transaction_id)
      .def_ro("fence_id", &LifecycleRestartReceiptView::fence_id)
      .def_ro("effective_stage", &LifecycleRestartReceiptView::effective_stage)
      .def_ro("candidate_generation", &LifecycleRestartReceiptView::candidate_generation);
  python::bind_class_in_module<LifecycleRestartAdmissionView>(
      module, "holoscan.lifecycle", "LifecycleRestartAdmissionView")
      .def_ro("receipt_view", &LifecycleRestartAdmissionView::receipt_view)
      .def_prop_ro(
          "effective_deadline_ns",
          [](const LifecycleRestartAdmissionView& view) -> std::optional<std::int64_t> {
            if (!view.effective_deadline) {
              return std::nullopt;
            }
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       view.effective_deadline->time_since_epoch())
                .count();
          },
          "Opaque same-process steady-clock coordinate in nanoseconds, or None. "
          "Not a wall-clock timestamp; no Python clock epoch is implied.");
  python::bind_class_in_module<PyLifecycleControl>(
      module, "holoscan.lifecycle", "LifecycleControlHandle")
      .def("__copy__", &PyLifecycleControl::copy)
      .def("restrict",
           &PyLifecycleControl::restrict,
           nb::arg("policy"),
           "Mint a restricted handle with fresh withdrawal authority.")
      .def("request_restart",
           &PyLifecycleControl::request_restart,
           nb::arg("target"),
           nb::arg("options") = LifecycleRestartOptions{})
      .def("inspect", &PyLifecycleControl::inspect, nb::arg("receipt"))
      .def("request_restart_with_admission",
           &PyLifecycleControl::request_restart_with_admission,
           nb::arg("target"),
           nb::arg("options"))
      .def("inspect_restart", &PyLifecycleControl::inspect_restart, nb::arg("receipt"))
      .def("withdraw_restart",
           &PyLifecycleControl::withdraw_restart,
           nb::arg("receipt"),
           "Withdraw this handle authority's contribution before restart entry. "
           "Copies share authority; independently minted or restricted handles do not.")
      .def(
          "await_terminal",
          [](const PyLifecycleControl& control,
             LifecycleRestartReceipt receipt,
             nb::handle timeout) {
            return control.await_terminal(receipt, parse_timeout(timeout));
          },
          nb::arg("receipt"),
          nb::arg("timeout").none() = nb::none());

  python::bind_class_in_module<PyGPUResidentStatus>(module, "holoscan", "GPUResidentStatus")
      .def_prop_ro("is_running", &PyGPUResidentStatus::is_running)
      .def("wait_until_running", &PyGPUResidentStatus::wait_until_running);
  python::bind_class_in_module<PyRunPartition>(module, "holoscan", "RunPartition")
      .def_prop_ro("id", &PyRunPartition::id)
      .def("gpu_resident", &PyRunPartition::gpu_resident);

  python::bind_class_in_module<PyRunSession>(
      module, "holoscan", "RunSession", doc::session::kRunSession, nb::dynamic_attr())
      .def_prop_ro("_joined", &PyRunSession::joined)
      .def("_async_completion", &PyRunSession::async_completion)
      .def("_check_wait_admission", &PyRunSession::check_wait_admission)
      .def("_enter_context", &PyRunSession::enter_context)
      .def("_leave_context", &PyRunSession::leave_context)
      .def_prop_ro("is_running", &PyRunSession::is_running)
      .def_prop_ro("is_joined", &PyRunSession::joined, doc::session::kIsJoined)
      .def_prop_ro("termination", &PyRunSession::termination)
      .def_prop_ro("diagnostics", &PyRunSession::diagnostics)
      .def_prop_ro("operator_completion_progress", &PyRunSession::operator_completion_progress)
      .def("summary", &PyRunSession::summary, doc::session::kSummary)
      .def("request_stop", &PyRunSession::request_stop)
      .def("partition",
           nb::overload_cast<const std::string&>(&PyRunSession::partition, nb::const_),
           nb::arg("name"))
      .def("partition",
           nb::overload_cast<std::uint32_t>(&PyRunSession::partition, nb::const_),
           nb::arg("id"))
      .def("parameter_control", &PyRunSession::parameter_control, nb::arg("policy"))
      .def("lifecycle_control", &PyRunSession::lifecycle_control, nb::arg("policy"))
      .def(
          "wait",
          [](PyRunSession& session, nb::handle timeout) {
            return session.wait(parse_timeout(timeout));
          },
          nb::arg("timeout").none() = nb::none(),
          doc::session::kWait,
          nb::sig("def wait(self, timeout: float | None = None) -> bool"))
      .def(
          "wait_async",
          [](PyRunSession& session, nb::handle timeout) {
            session.check_wait_admission();
            const auto duration = parse_timeout(timeout);
            nb::object seconds =
                duration ? nb::cast(std::chrono::duration<double>(*duration).count()) : nb::none();
            return nb::module_::import_("holoscan._session_async")
                .attr("wait_async")(nb::cast(&session, nb::rv_policy::reference), seconds);
          },
          nb::arg("timeout").none() = nb::none(),
          doc::session::kWaitAsync,
          nb::sig("def wait_async(self, timeout: float | None = None) -> "
                  "typing.Coroutine[typing.Any, typing.Any, bool]"))
      .def(
          "__aenter__",
          [](PyRunSession& session) {
            return nb::module_::import_("holoscan._session_async")
                .attr("enter")(nb::cast(&session, nb::rv_policy::reference));
          },
          nb::sig("def __aenter__(self) -> typing.Coroutine[typing.Any, typing.Any, typing.Self]"))
      .def(
          "__aexit__",
          [](PyRunSession& session,
             const nb::object& type,
             const nb::object& value,
             const nb::object& traceback) {
            return nb::module_::import_("holoscan._session_async")
                .attr("exit_context")(
                    nb::cast(&session, nb::rv_policy::reference), type, value, traceback);
          },
          nb::arg("exc_type").none(),
          nb::arg("exc_value").none(),
          nb::arg("traceback").none(),
          nb::sig("def __aexit__(self, exc_type: type[BaseException] | None, "
                  "exc_value: BaseException | None, traceback: types.TracebackType | None) -> "
                  "typing.Coroutine[typing.Any, typing.Any, bool]"))
      .def(
          "__enter__",
          [](PyRunSession& session) -> PyRunSession& {
            session.enter_context();
            return session;
          },
          nb::rv_policy::reference_internal,
          nb::sig("def __enter__(self) -> typing.Self"))
      .def(
          "__exit__",
          [](PyRunSession& session, const nb::object&, const nb::object&, const nb::object&) {
            try {
              session.close();
            } catch (...) {
              session.leave_context();
              throw;
            }
            session.leave_context();
            return false;
          },
          nb::arg("exc_type").none(),
          nb::arg("exc_value").none(),
          nb::arg("traceback").none(),
          nb::sig(
              "def __exit__(self, exc_type: type[BaseException] | None, "
              "exc_value: BaseException | None, traceback: types.TracebackType | None) -> bool"))
      .def("__repr__", &PyRunSession::repr);

  python::bind_functions_in_module(module, "holoscan", [&] {
    module.def("run",
               &run_session,
               nb::arg("plan"),
               nb::kw_only(),
               nb::arg("bindings").none() = nb::none(),
               doc::session::kRun);
    module.def("run_async",
               &start_session,
               nb::arg("plan"),
               nb::kw_only(),
               nb::arg("bindings").none() = nb::none(),
               doc::session::kRunAsync);
  });
  module.attr("RunTermination").attr("__module__") = "holoscan";
  for (const char* name : {"ParamPermission",
                           "ParamReadView",
                           "ParamUpdateState",
                           "ParamUpdateStatus",
                           "ParamEventKind"}) {
    module.attr(name).attr("__module__") = "holoscan.params";
  }
  module.attr("LifecycleTransactionState").attr("__module__") = "holoscan.lifecycle";
}

}  // namespace holoscan
