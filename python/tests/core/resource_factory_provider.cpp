/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <holoscan/core/hosted_parameter_snapshot.hpp>
#include <holoscan/python/resource_binding.hpp>

namespace holoscan::python::test {
struct FactoryCounts {
  std::atomic_int creates{};
  std::atomic_int releases{};
  std::atomic_int destroys{};
  std::atomic_bool fail_release{};
};
FactoryCounts& counts() {
  static constinit FactoryCounts value;
  return value;
}
class FactoryResource final : public NativeResource {
 public:
  explicit FactoryResource(std::int64_t value, std::vector<std::int64_t> levels = {})
      : value_(value), levels_(std::move(levels)) {
    ++counts().creates;
  }
  ~FactoryResource() override { ++counts().destroys; }
  [[nodiscard]] std::int64_t value() const noexcept { return value_; }
  [[nodiscard]] bool closed() const noexcept { return closed_; }
  [[nodiscard]] const std::vector<std::int64_t>& levels() const noexcept { return levels_; }
  expected<std::int64_t, Error> read() const noexcept {
    if (closed_)
      return make_unexpected(Error{ErrorCode::kClosed, "FACTORY_OWNER_CLOSED"});
    return value_;
  }
  expected<void, Error> release() noexcept {
    if (!in_use())
      return make_unexpected(Error{ErrorCode::kFailure, "FACTORY_RELEASE_WITHOUT_LEASE"});
    ++counts().releases;
    if (counts().fail_release.load())
      return make_unexpected(Error{ErrorCode::kFailure, "FACTORY_RELEASE_FAILED"});
    closed_ = true;
    return {};
  }
  expected<void, Error> validate_run_use() const noexcept override {
    return closed_ ? expected<void, Error>{make_unexpected(Error{ErrorCode::kNotReady})}
                   : expected<void, Error>{};
  }

 private:
  std::int64_t value_;
  std::vector<std::int64_t> levels_;
  bool closed_{};
};

namespace {
expected<std::int64_t, Error> decode_factory_value(const HostedParameterSnapshot& snapshot,
                                                   const ParamFieldDescriptor& field) {
  ParamScalarValue value;
  if (!snapshot.read_scalar(field, value) || value.kind != ParamScalarKind::kSignedInteger ||
      value.bit_width != 64)
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_VALUE_SHAPE"});
  const auto decoded = std::bit_cast<std::int64_t>(value.raw_bits);
  if (decoded < -1000 || decoded > 1000)
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_VALUE_RANGE"});
  return decoded;
}

expected<void, Error> append_factory_levels(const HostedParameterSnapshot& snapshot,
                                            const ParamFieldDescriptor& field,
                                            std::vector<std::int64_t>& levels) {
  // This fixture's levels field is optional. Present empty is valid only with this shape.
  // An empty span alone cannot distinguish an authored empty sequence from a wrong shape.
  const auto shape = field.type_shape;
  if (shape.type != ParamLogicalType::kSequence ||
      shape.element_or_rep_type != ParamLogicalType::kSignedInteger ||
      shape.element_or_rep_bit_width != 64 || !shape.has_stable_shape)
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_LEVELS_SHAPE"});
  for (const auto value : snapshot.read_scalar_sequence(field)) {
    std::int64_t item{};
    if (!value.try_as(item))
      return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_LEVELS_VALUE"});
    levels.push_back(item);
  }
  return {};
}
}  // namespace

template <typename Context>
expected<std::shared_ptr<FactoryResource>, Error> create(Context& context) {
  // The dependent probe preserves an executable preimplementation red when the helper is absent.
  if constexpr (requires { resource_factory_params(context); }) {
    auto snapshot = resource_factory_params(context);
    if (!snapshot)
      return make_unexpected(snapshot.error());
    if (*snapshot == nullptr)
      return std::make_shared<FactoryResource>(42);
    const auto* schema = (*snapshot)->schema();
    if (schema == nullptr)
      return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_VALUE_MISSING"});
    bool found_value{};
    std::int64_t decoded{};
    std::vector<std::int64_t> levels;
    for (const auto& field : schema->fields) {
      if (field.canonical_name == "value") {
        auto value = decode_factory_value(**snapshot, field);
        if (!value)
          return make_unexpected(std::move(value.error()));
        decoded = *value;
        found_value = true;
      } else if (field.canonical_name == "levels") {
        auto appended = append_factory_levels(**snapshot, field, levels);
        if (!appended)
          return make_unexpected(std::move(appended.error()));
      }
    }
    if (!found_value)
      return make_unexpected(Error{ErrorCode::kInvalidArgument, "FACTORY_VALUE_MISSING"});
    return std::make_shared<FactoryResource>(decoded, std::move(levels));
  } else {
    return make_unexpected(Error{ErrorCode::kNotSupported, "FACTORY_PARAMS_HELPER_ABSENT"});
  }
}
expected<void, Error> release(FactoryResource& owner) noexcept {
  return owner.release();
}
}  // namespace holoscan::python::test

namespace holoscan {
template <>
struct ResourceTraits<python::test::FactoryResource> {
  static constexpr std::string_view name = "holoscan.test.python_factory_resource.v1";
};
}  // namespace holoscan
namespace holoscan::python::test {
template <typename T>
bool register_factory(nanobind::handle type, nanobind::handle module) {
  const ResourceFactory<T> recipe{&create<LifecycleContext>, &release, LifecycleStage::kConfigure};
  if constexpr (requires { register_resource_type<T>(type, recipe, module); }) {
    register_resource_type<T>(type, recipe, module);
    return true;
  } else {
    register_resource_type<T>(type);
    return false;
  }
}
expected<std::shared_ptr<FactoryResource>, Error> alternate_create(LifecycleContext& context) {
  return create(context);
}
expected<void, Error> alternate_release(FactoryResource& owner) noexcept {
  return release(owner);
}
NB_MODULE(holoscan_resource_factory_provider, module) {
  namespace nb = nanobind;
  auto type = nb::class_<FactoryResource>(module, "FactoryResource", nb::is_weak_referenceable())
                  .def_prop_ro("value", &FactoryResource::value)
                  .def_prop_ro("closed", &FactoryResource::closed)
                  .def_prop_ro("levels", &FactoryResource::levels)
                  .def("read",
                       [](const FactoryResource& self) {
                         auto result = self.read();
                         if (!result)
                           throw RuntimeError{result.error()};
                         return *result;
                       })
                  .def_prop_ro("in_use", [](const FactoryResource& self) { return self.in_use(); });
  module.attr("factory_registration_available") = register_factory<FactoryResource>(type, module);
  module.def("fail_release", [](bool value) { counts().fail_release.store(value); });
  module.def("reregister_recipe", [](nanobind::handle supplier, int variant) {
    const ResourceFactory<FactoryResource> recipe{
        variant == 1 ? &alternate_create : &create<LifecycleContext>,
        variant == 2 ? &alternate_release : &release,
        variant == 3 ? LifecycleStage::kArm : LifecycleStage::kConfigure};
    register_resource_type<FactoryResource>(nanobind::type<FactoryResource>(), recipe, supplier);
  });
  module.def("counts", [] {
    return nb::make_tuple(
        counts().creates.load(), counts().releases.load(), counts().destroys.load());
  });
}
}  // namespace holoscan::python::test
