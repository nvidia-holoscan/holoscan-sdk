/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <holoscan/core/condition.hpp>
#include <holoscan/core/condition_selector.hpp>
#include <memory>
#include <string>
#include <utility>
#include "condition_internal.hpp"
#include "run_bindings_internal.hpp"
namespace holoscan {
std::string_view ConditionBinding::name() const noexcept {
  return descriptor_ ? std::string_view{descriptor_->name} : std::string_view{};
}
ConditionOptions ConditionBinding::options() const noexcept {
  return descriptor_ ? descriptor_->options : ConditionOptions{};
}
ConditionBinding detail::ConditionBindingAccess::member(
    std::string_view name, ConditionOptions options,
    std::shared_ptr<const ConditionEvaluatorStorage> evaluator) {
  return ConditionBinding{std::make_shared<const ConditionDescriptor>(
      ConditionDescriptor{std::string{name}, options, std::move(evaluator)})};
}
ConditionBinding condition_flag(std::string_view name, ConditionOptions options) {
  return detail::ConditionBindingAccess::member(name, options, {});
}
ConditionBinding detail::ConditionBindingAccess::cuda(std::string_view name,
                                                      ConditionOptions options,
                                                      CUDAConditionKernel kernel) {
  return ConditionBinding{std::make_shared<const ConditionDescriptor>(
      ConditionDescriptor{std::string{name}, options, {}, kernel})};
}
ConditionBinding condition(std::string_view name, CUDAConditionBinding binding,
                           ConditionOptions options) {
  if (binding.kernel == nullptr) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "CUDA_CONDITION_KERNEL_REQUIRED"}};
  }
  return detail::ConditionBindingAccess::cuda(name, options, binding.kernel);
}

ConditionSelector detail::ConditionBindingAccess::select(const authoring::OpaqueOperatorRef& op,
                                                         std::string_view name) {
  return ConditionSelector{
      SourceSelectionHandleAccess::select(op, name, ReadinessSourceKind::kCondition)};
}
namespace {
class NativeFlagAttachment final : public detail::RunReadinessAttachment {
 public:
  explicit NativeFlagAttachment(const ConditionFlag& flag) : flag_(flag) {}
  expected<bool, Error> observe() const noexcept override { return flag_.get(); }
  int wait_descriptor() const noexcept override { return -1; }

 private:
  ConditionFlag flag_;
};
}  // namespace
expected<void, Error> bind_condition_flag(RunBindings& bindings, ConditionSelector selected,
                                          const ConditionFlag& flag) {
  if (!selected.selection_) {
    return make_unexpected(Error{ErrorCode::kIncompatible, "CONDITION_FLAG_BINDING_REQUIRED"});
  }
  const auto& condition = selected.selection_->condition;
  if (!condition.has_value() || !condition->external_flag) {
    return make_unexpected(Error{ErrorCode::kIncompatible, "CONDITION_FLAG_BINDING_REQUIRED"});
  }
  return detail::RunBindingsAccess::stage(bindings,
                                          std::move(selected.selection_),
                                          std::make_shared<NativeFlagAttachment>(flag),
                                          ReadinessBindingFamily::kCondition);
}
}  // namespace holoscan
