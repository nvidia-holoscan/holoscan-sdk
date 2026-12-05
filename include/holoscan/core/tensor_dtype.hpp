/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dlpack/dlpack.h>

namespace holoscan::dtype {

/// Scalar uint8 element type.
inline constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};

/// Scalar uint16 element type.
inline constexpr DLDataType kUInt16{kDLUInt, 16U, 1U};

/// Scalar uint32 element type.
inline constexpr DLDataType kUInt32{kDLUInt, 32U, 1U};

/// Scalar uint64 element type.
inline constexpr DLDataType kUInt64{kDLUInt, 64U, 1U};

/// Scalar int8 element type.
inline constexpr DLDataType kInt8{kDLInt, 8U, 1U};

/// Scalar int16 element type.
inline constexpr DLDataType kInt16{kDLInt, 16U, 1U};

/// Scalar int32 element type.
inline constexpr DLDataType kInt32{kDLInt, 32U, 1U};

/// Scalar int64 element type.
inline constexpr DLDataType kInt64{kDLInt, 64U, 1U};

/// Scalar float16 element type.
inline constexpr DLDataType kFloat16{kDLFloat, 16U, 1U};

/// Scalar float32 element type.
inline constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};

/// Scalar float64 element type.
inline constexpr DLDataType kFloat64{kDLFloat, 64U, 1U};

/// Scalar bfloat16 element type.
inline constexpr DLDataType kBFloat16{kDLBfloat, 16U, 1U};

/// Scalar bool element type.
inline constexpr DLDataType kBool{kDLBool, 8U, 1U};

/// Scalar complex64 element type.
inline constexpr DLDataType kComplex64{kDLComplex, 64U, 1U};

/// Scalar complex128 element type.
inline constexpr DLDataType kComplex128{kDLComplex, 128U, 1U};

}  // namespace holoscan::dtype
