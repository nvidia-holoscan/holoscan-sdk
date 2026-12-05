/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: CXX-HEADER-001
#ifdef NOMINMAX
#error "This regression requires the ordinary Windows min/max macros"
#endif
#include <windows.h>

#ifndef min
#error "The actual Windows SDK must provide min for this include-order regression"
#endif
#ifndef max
#error "The actual Windows SDK must provide max for this include-order regression"
#endif

#include <holoscan/holoscan.hpp>
#include <holoscan/params/config.hpp>
#include <holoscan/schema/prepared_schema_runtime.hpp>
#include <holoscan/schema/sdk_schemas.hpp>
#include <holoscan/sensor_io/image_descriptor_scratch.hpp>
#include <holoscan/sensor_io/sensor_io.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#ifndef min
#error "SDK headers must preserve the consumer's Windows min macro"
#endif
#ifndef max
#error "SDK headers must preserve the consumer's Windows max macro"
#endif

#if min(2, 3) != 2 || max(2, 3) != 3
#error "SDK headers changed the consumer's min/max macro behavior"
#endif
