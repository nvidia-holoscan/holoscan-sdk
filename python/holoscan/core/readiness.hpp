/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <functional>
#include <utility>

#include <nanobind/nanobind.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <holoscan/core/foreign_operator.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/source_selector.hpp>

namespace holoscan {

// Check before touching an inherited callback borrow or native sender capability.
void require_notification_sender_owner(std::uint64_t owner_pid);

// Retains only native authority, never a Python owner or a runtime/session front.
class PyNotificationSender {
 public:
  PyNotificationSender(NotificationSender sender, std::uint64_t owner_pid)
      : sender_(std::move(sender)), owner_pid_(owner_pid) {}

  void post() const;

 private:
  NotificationSender sender_;
  std::uint64_t owner_pid_;
};

// Copied into Graph factory state; contains no instance or live source reference.
struct NativeSourceDefinition {
  std::string attribute_name;
  std::string name;
  ReadinessSourceKind kind;
};

template <typename Source>
struct NativeSourceState {
  Source source;
  bool declared{};
};

// One Python class descriptor or its view of an exact instance's stable native declaration.
template <typename Source>
class PyReadinessSource {
 public:
  explicit PyReadinessSource(std::string name) : name_(std::move(name)) {}
  PyReadinessSource(std::string name, std::shared_ptr<NativeSourceState<Source>> state)
      : name_(std::move(name)), state_(std::move(state)) {}
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] bool bound() const noexcept { return state_ != nullptr; }
  [[nodiscard]] Source& native() const {
    if (!state_ || !state_->declared) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "SOURCE_NOT_DECLARED"}};
    }
    return state_->source;
  }

 private:
  std::string name_;
  std::shared_ptr<NativeSourceState<Source>> state_;
  friend class NativeReadinessDeclarations;
};

// Kept by one hosted instance. Bound views retain only their native state, never Python objects.
class NativeReadinessDeclarations {
 public:
  explicit NativeReadinessDeclarations(const std::vector<NativeSourceDefinition>& definitions);

  template <typename Source>
  [[nodiscard]] PyReadinessSource<Source> view(const std::string& name) const {
    const auto found = sources_.find(name);
    if (found == sources_.end()) {
      throw RuntimeError{Error{ErrorCode::kNotFound, "SOURCE_DESCRIPTOR_CHANGED"}};
    }
    const auto* state = std::get_if<std::shared_ptr<NativeSourceState<Source>>>(&found->second);
    if (!state) {
      throw RuntimeError{Error{ErrorCode::kIncompatible, "SOURCE_DESCRIPTOR_KIND_CHANGED"}};
    }
    return PyReadinessSource<Source>{name, *state};
  }

  template <typename Source>
  void declare(ForeignOperatorSpec& spec, const PyReadinessSource<Source>& source,
               std::uint32_t capacity, ClockKey clock, std::uint32_t sender_capacity = 1U) {
    auto local = view<Source>(source.name());
    if (!source.state_ || source.state_ != local.state_) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "SOURCE_OWNER_MISMATCH"}};
    }
    if (source.state_->declared) {
      throw RuntimeError{Error{ErrorCode::kDuplicateName, "SOURCE_ALREADY_DECLARED"}};
    }
    expected<void, Error> result;
    if constexpr (std::same_as<Source, ReadableSource>) {
      result =
          spec.readable_source(source.state_->source, source.name(), capacity, std::move(clock));
    } else if constexpr (std::same_as<Source, NotificationSource>) {
      result = spec.notification_source(
          source.state_->source, source.name(), capacity, std::move(clock), sender_capacity);
    } else {
      result =
          spec.doorbell_source(source.state_->source, source.name(), capacity, std::move(clock));
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    source.state_->declared = true;
  }

  template <typename Visitor>
  void declare_grouped_readable(const PyReadinessSource<ReadableSource>& source,
                                Visitor&& visitor) {
    const auto local = view<ReadableSource>(source.name());
    if (!source.state_ || source.state_ != local.state_)
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "SOURCE_OWNER_MISMATCH"}};
    if (source.state_->declared)
      throw RuntimeError{Error{ErrorCode::kDuplicateName, "SOURCE_ALREADY_DECLARED"}};
    // Essential commits the native source, recipe, and association atomically. A failed visitor
    // leaves this instance's authoring handle available for a corrected declaration.
    std::forward<Visitor>(visitor)(source.state_->source, source.name());
    source.state_->declared = true;
  }

 private:
  using SourceState = std::variant<std::shared_ptr<NativeSourceState<ReadableSource>>,
                                   std::shared_ptr<NativeSourceState<NotificationSource>>,
                                   std::shared_ptr<NativeSourceState<DoorbellSource>>>;
  std::map<std::string, SourceState, std::less<>> sources_;
};

// Python's erased selector carries the same opaque native selection, including its exact kind.
struct PySourceSelector {
  std::shared_ptr<const detail::SourceSelection> selection;
};

[[nodiscard]] std::optional<NativeSourceDefinition> native_source_definition(
    nanobind::handle value, std::string attribute_name);

// Checked access to the immutable instance declaration inventory created by the hosted factory.
[[nodiscard]] const NativeReadinessDeclarations& python_operator_readiness(
    nanobind::handle instance);

void init_readiness(nanobind::module_& module);
}  // namespace holoscan
