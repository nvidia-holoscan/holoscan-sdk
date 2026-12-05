/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/// @file
/// @brief Generated identities and traits for the sensor schemas this library owns.
///
/// Image, Imu, and AcquisitionHealth remain in the `holoscan::schema` FlatBuffers namespace because
/// that namespace is part of their wire family name. Their generated traits live with
/// `holoscan::sensor_io`, so Core stays independent of sensor-domain schemas while both SDK
/// components use the same installed schema-generation path.
///
/// AcquisitionHealth sits alongside the two payloads despite not being one: nothing downstream
/// processes it and a graph that drops every record still produces correct output. It belongs here
/// because it is still a port type, and a port type is usable in an authored plan only once its
/// traits and registration are reachable from the same place the payload ones are.

#include <holoscan/sensor_io/schemas/acquisition_health_schema_traits.hpp>
#include <holoscan/sensor_io/schemas/image_schema_traits.hpp>
#include <holoscan/sensor_io/schemas/imu_schema_traits.hpp>
