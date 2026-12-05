/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/// @file
/// @brief Bridge between the in-process health accumulator and its wire form.
///
/// This header is separate from \c diagnostics.hpp because including it costs something that
/// including that one does not. The generated FlatBuffers code it pulls in comes from a codegen
/// target, so a translation unit that includes this must link \c holoscan::sensor_io, whereas
/// \c diagnostics.hpp is header-only and depends on nothing. Merging the two would make every
/// consumer of an unrelated sensor_io header acquire a flatc dependency to get something most of
/// them never publish.
///
/// The split follows the shape of the problem. \ref holoscan::sensor_io::HealthMonitor is a
/// counter: it runs per sample, on the hot path, and wants no allocation and no serialization.
/// Publishing is a separate decision that happens rarely, because \ref
/// holoscan::sensor_io::HealthMonitor::changed is false in steady state, and only then is anyone
/// willing to pay for a buffer.

// The generated traits header rather than the bare generated type. A port carries a schema only
// once the runtime can find its identity, its serialized bound, and its package evidence, and
// those live in the traits specializations that codegen emits beside the type. Including only
// acquisition_health_generated.h yields a type that compiles in isolation and is rejected the
// moment it appears on a port, which is a failure worth not shipping.
#include <holoscan/sensor_io/schemas/acquisition_health_schema_traits.hpp>

#include <holoscan/sensor_io/diagnostics.hpp>

namespace holoscan::sensor_io {

/// @brief Convert an accumulated health record into the owning type that can be emitted.
/// @param health Cumulative health, ordinarily the result of \ref HealthMonitor::publish.
/// @return Owning object-API value ready to emit on a port typed with the generated schema.
/// @note This allocates, unlike everything else in the accumulation path, which is why it is called
/// when publishing rather than when recording.
[[nodiscard]] inline schema::AcquisitionHealthT to_schema(const AcquisitionHealth& health) {
  schema::AcquisitionHealthT out;
  out.frame_id = health.frame_id;
  out.capture_timestamp_ns = health.capture_time.timestamp_ns;
  out.capture_clock_id = health.capture_time.clock_id.value;
  out.epoch = health.epoch;
  out.published = health.published;
  out.lost = health.lost;
  out.degraded = health.degraded;
  out.invalid = health.invalid;
  out.regressions = health.regressions;
  out.dropped = health.dropped;
  out.timeouts = health.timeouts;
  return out;
}

/// @brief Recover an accumulated health record from its wire form.
/// @param wire Decoded health table, from a live port or a recording being replayed.
/// @return The same counts in the in-process form, so a consumer can use \ref
/// AcquisitionHealth::nominal and \ref AcquisitionHealth::delivery_ratio rather than reimplementing
/// them against the generated type.
[[nodiscard]] inline AcquisitionHealth from_schema(const schema::AcquisitionHealthT& wire) {
  return AcquisitionHealth{
      .frame_id = wire.frame_id,
      .capture_time = TimePoint{.timestamp_ns = wire.capture_timestamp_ns,
                                .clock_id = ClockId{wire.capture_clock_id}},
      .epoch = wire.epoch,
      .published = wire.published,
      .lost = wire.lost,
      .degraded = wire.degraded,
      .invalid = wire.invalid,
      .regressions = wire.regressions,
      .dropped = wire.dropped,
      .timeouts = wire.timeouts,
  };
}

}  // namespace holoscan::sensor_io
