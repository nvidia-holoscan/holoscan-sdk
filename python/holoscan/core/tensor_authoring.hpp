/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/tensor_contract.hpp>

namespace holoscan {

namespace nb = nanobind;

// Owns shape and stride arrays that the corresponding C++ TensorBounds exposes as borrowed views.
class PyTensorBounds {
 public:
  PyTensorBounds(nb::handle max_rank, nb::handle max_shape, nb::handle max_byte_span,
                 nb::handle max_abs_byte_strides);

  [[nodiscard]] TensorBounds value() const noexcept;
  [[nodiscard]] const std::optional<std::uint32_t>& max_rank() const noexcept;
  void set_max_rank(nb::handle value);
  [[nodiscard]] nb::object max_shape() const;
  void set_max_shape(nb::handle value);
  [[nodiscard]] const std::optional<std::uint64_t>& max_byte_span() const noexcept;
  void set_max_byte_span(nb::handle value);
  [[nodiscard]] nb::object max_abs_byte_strides() const;
  void set_max_abs_byte_strides(nb::handle value);

 private:
  std::optional<std::uint32_t> max_rank_;
  std::optional<std::uint64_t> max_byte_span_;
  std::optional<std::vector<std::int64_t>> max_shape_;
  std::optional<std::vector<std::uint64_t>> max_abs_byte_strides_;
};

// Owns the nested values backing one Python-authored C++ Tensor boundary contract.
class PyTensorBoundaryContract {
 public:
  PyTensorBoundaryContract(TensorRepresentation representation, PyTensorBounds bounds,
                           std::optional<TensorTransferPolicy> transfer,
                           std::optional<MemoryConversionPolicy> memory_conversion);

  [[nodiscard]] TensorBoundaryContract value() const noexcept;
  [[nodiscard]] TensorRepresentation* representation() noexcept;
  void set_representation(TensorRepresentation value);
  [[nodiscard]] PyTensorBounds* bounds() noexcept;
  void set_bounds(PyTensorBounds value);
  [[nodiscard]] TensorTransferPolicy* transfer() noexcept;
  void set_transfer(std::optional<TensorTransferPolicy> value);
  [[nodiscard]] const std::optional<MemoryConversionPolicy>& memory_conversion() const noexcept;
  void set_memory_conversion(std::optional<MemoryConversionPolicy> value);

 private:
  TensorRepresentation representation_;
  PyTensorBounds bounds_;
  std::optional<TensorTransferPolicy> transfer_;
  std::optional<MemoryConversionPolicy> memory_conversion_;
};

// Owns the dtype list and bounds that one C++ Tensor alternative borrows.
class PyTensorAlternative {
 public:
  PyTensorAlternative(nb::handle memory_kind, nb::handle dtype, nb::handle rank, nb::handle strides,
                      nb::handle ranks, nb::handle dtypes, nb::handle bounds,
                      nb::handle axis_layout);

  [[nodiscard]] TensorAlternative value() const;
  [[nodiscard]] const TensorRepresentation& representation() const noexcept;
  [[nodiscard]] nb::object ranks() const;
  [[nodiscard]] nb::object dtypes() const;
  [[nodiscard]] const PyTensorBounds* bounds() const noexcept;

 private:
  TensorRepresentation representation_;
  TensorRankSet ranks_;
  std::vector<DLDataType> dtypes_;
  std::optional<PyTensorBounds> bounds_;
};

// Owns Python-authored alternatives and the C++ views a spec borrows from them. The views are
// rebuilt on each conversion, so a copied owner never exposes another owner's storage.
class PyTensorAlternatives {
 public:
  explicit PyTensorAlternatives(nb::handle alternatives);

  [[nodiscard]] std::span<const TensorAlternative> views() const noexcept;
  [[nodiscard]] const std::vector<PyTensorAlternative>& alternatives() const noexcept;

 private:
  std::vector<PyTensorAlternative> alternatives_;
  mutable std::vector<TensorAlternative> views_;
};

// Owns the optional nested values backing a Python-authored C++ Tensor input declaration.
class PyTensorInputSpec {
 public:
  PyTensorInputSpec(nb::handle memory_kind, nb::handle dtype, nb::handle rank, nb::handle strides,
                    nb::handle bounds, nb::handle memory_conversion, nb::handle alternatives,
                    nb::handle ranks, nb::handle dtypes, nb::handle axis_layout);

  [[nodiscard]] TensorInputSpec value() const;
  [[nodiscard]] const TensorRepresentation& representation() const noexcept;
  [[nodiscard]] nb::object ranks() const;
  [[nodiscard]] nb::object dtypes() const;
  [[nodiscard]] const PyTensorBounds* bounds() const noexcept;
  [[nodiscard]] const std::optional<MemoryConversionPolicy>& memory_conversion() const noexcept;
  [[nodiscard]] const std::vector<PyTensorAlternative>& alternatives() const noexcept;

 private:
  TensorRepresentation representation_;
  std::optional<PyTensorBounds> bounds_;
  std::optional<MemoryConversionPolicy> memory_conversion_;
  PyTensorAlternatives alternatives_;
  PyTensorAlternative sets_;
};

// Owns the optional nested values backing a Python-authored C++ Tensor output declaration.
class PyTensorOutputSpec {
 public:
  PyTensorOutputSpec(nb::handle storage, nb::handle memory_kind, nb::handle dtype, nb::handle rank,
                     nb::handle strides, nb::handle bounds, nb::handle transfer,
                     nb::handle alternatives, nb::handle ranks, nb::handle dtypes,
                     nb::handle axis_layout);

  [[nodiscard]] static PyTensorOutputSpec bounded_shape(nb::handle shape, nb::handle dtype,
                                                        MemoryKind memory_kind);
  [[nodiscard]] nb::object max_shape() const;
  [[nodiscard]] TensorOutputSpec value() const;
  [[nodiscard]] TensorOutputStorage storage() const noexcept;
  [[nodiscard]] const TensorRepresentation& representation() const noexcept;
  [[nodiscard]] nb::object ranks() const;
  [[nodiscard]] nb::object dtypes() const;
  [[nodiscard]] const PyTensorBounds* bounds() const noexcept;
  [[nodiscard]] const TensorTransferPolicy* transfer() const noexcept;
  [[nodiscard]] const std::vector<PyTensorAlternative>& alternatives() const noexcept;

 private:
  TensorRepresentation representation_;
  std::optional<PyTensorBounds> bounds_;
  TensorOutputStorage storage_{TensorOutputStorage::kPassThrough};
  std::optional<TensorShape> max_shape_;
  std::optional<TensorTransferPolicy> transfer_;
  PyTensorAlternatives alternatives_;
  PyTensorAlternative sets_;
};

[[nodiscard]] DLDataType python_tensor_dtype(nb::handle value, std::string_view field = "dtype");

/// Scalar element types with a NumPy-style name such as "uint8", in their documented order.
[[nodiscard]] std::span<const std::pair<std::string_view, DLDataType>>
named_tensor_dtypes() noexcept;

/// Return the element type a NumPy-style name spells, or nullopt for an unknown name.
[[nodiscard]] std::optional<DLDataType> named_tensor_dtype(std::string_view name) noexcept;

/// Return the NumPy-style name of an element type, or nullopt when it has none.
[[nodiscard]] std::optional<std::string_view> tensor_dtype_name(DLDataType dtype) noexcept;

void init_tensor_authoring(nb::module_& module);

}  // namespace holoscan
