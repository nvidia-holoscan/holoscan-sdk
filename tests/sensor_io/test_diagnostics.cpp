/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/// @file
/// @brief Verify acquisition health accumulation and its round trip through the wire form.

#include <gtest/gtest.h>

#include <cstdint>

#include <flatbuffers/flatbuffers.h>

#include <holoscan/sensor_io/diagnostics.hpp>
#include <holoscan/sensor_io/diagnostics_schema.hpp>
#include <holoscan/sensor_io/sequence_tracker.hpp>

namespace holoscan::sensor_io {
namespace {

constexpr ClockId kClock{4};

TimePoint at(std::int64_t ns) noexcept {
  return TimePoint{.timestamp_ns = ns, .clock_id = kClock};
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, AFreshMonitorIsNominalAndWantsToReportOnce) {
  const HealthMonitor monitor;

  EXPECT_TRUE(monitor.health().nominal());
  EXPECT_EQ(monitor.health().published, 0U);
  EXPECT_EQ(monitor.health().epoch, 0U);
  EXPECT_DOUBLE_EQ(monitor.health().delivery_ratio(), 1.0);

  // A consumer cannot tell a healthy source from an absent one until it has heard from it, so the
  // first report is owed even though nothing has gone wrong.
  EXPECT_TRUE(monitor.changed());
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, GivesTheDroppedSampleCountSomewhereToGo) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  // The device produced 1, 2, 3, 4, 5 and the operator saw 1 and 5. SampleMetadata can only say the
  // arriving sample is degraded; the fact that three were lost has nowhere to live without this.
  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  monitor.record(tracker.observe(5U), SampleFlags::kDegraded, 5U, at(5000));

  EXPECT_EQ(monitor.health().lost, 3U);
  EXPECT_EQ(monitor.health().published, 2U);
  EXPECT_EQ(monitor.health().degraded, 1U);
  EXPECT_FALSE(monitor.health().nominal());
  EXPECT_DOUBLE_EQ(monitor.health().delivery_ratio(), 0.4);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, CarriesTheHandleNeededToMatchARecordToItsSample) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(7U), SampleFlags::kNone, 77U, at(9000));

  // The record travels on a different edge than the payload, so without this pair it could only be
  // attributed to a sample by assuming the two ports stayed in lockstep.
  EXPECT_EQ(monitor.health().frame_id, 77U);
  EXPECT_EQ(monitor.health().capture_time.timestamp_ns, 9000);
  EXPECT_EQ(monitor.health().capture_time.clock_id, kClock);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, CountsAnInvalidSampleSeparatelyFromADegradedOne) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kInvalid, 1U, at(1000));
  monitor.record(tracker.observe(2U), SampleFlags::kDegraded, 2U, at(2000));
  monitor.record(tracker.observe(3U), SampleFlags::kInvalid | SampleFlags::kDegraded, 3U, at(3000));

  EXPECT_EQ(monitor.health().invalid, 2U);
  EXPECT_EQ(monitor.health().degraded, 2U);
  EXPECT_EQ(monitor.health().published, 3U);
  EXPECT_EQ(monitor.health().lost, 0U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, DoesNotChargeACounterRegressionAsLostSamples) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(9U), SampleFlags::kNone, 9U, at(9000));
  monitor.record(tracker.observe(2U), SampleFlags::kNone, 2U, at(10000));

  // A device that restarted its counter did not lose seven samples, and reporting that it did is
  // the kind of false alarm that gets a diagnostics channel switched off.
  EXPECT_EQ(monitor.health().regressions, 1U);
  EXPECT_EQ(monitor.health().lost, 0U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, CountsADroppedSampleWithoutChargingItAsLost) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  (void)monitor.publish();

  // Sample 2 reached the operator and was discarded, so the device and link did nothing wrong. A
  // monitor that saw it as a gap behind sample 3 could not tell a pipeline that cannot keep up from
  // a link that loses frames.
  monitor.record_drop(tracker.observe(2U));
  EXPECT_TRUE(monitor.changed());
  monitor.record(tracker.observe(3U), SampleFlags::kNone, 3U, at(3000));

  EXPECT_EQ(monitor.health().dropped, 1U);
  EXPECT_EQ(monitor.health().lost, 0U);
  EXPECT_EQ(monitor.health().published, 2U);
  EXPECT_FALSE(monitor.health().nominal());
  EXPECT_DOUBLE_EQ(monitor.health().delivery_ratio(), 2.0 / 3.0);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, LeavesTheHandleOnTheLastPublishedSampleWhenOneIsDropped) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kNone, 11U, at(1000));
  monitor.record_drop(tracker.observe(2U));

  // A consumer can only match a record to a sample it could have received.
  EXPECT_EQ(monitor.health().frame_id, 11U);
  EXPECT_EQ(monitor.health().capture_time.timestamp_ns, 1000);
  EXPECT_EQ(monitor.health().published, 1U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, ChargesDeviceLossRevealedByADroppedSampleAsLost) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  // The device produced 1 through 5. Samples 2 and 3 never arrived; 4 arrived and was dropped.
  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  monitor.record_drop(tracker.observe(4U));
  monitor.record(tracker.observe(5U), SampleFlags::kNone, 5U, at(5000));

  EXPECT_EQ(monitor.health().lost, 2U);
  EXPECT_EQ(monitor.health().dropped, 1U);
  EXPECT_EQ(monitor.health().published, 2U);
  EXPECT_DOUBLE_EQ(monitor.health().delivery_ratio(), 0.4);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, ChargesARegressionRevealedByADroppedSampleAsARegression) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(9U), SampleFlags::kNone, 9U, at(9000));
  monitor.record_drop(tracker.observe(2U));

  EXPECT_EQ(monitor.health().regressions, 1U);
  EXPECT_EQ(monitor.health().lost, 0U);
  EXPECT_EQ(monitor.health().dropped, 1U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, ReportsAStallThatLeavesTheDeviceCounterContiguous) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  (void)monitor.publish();

  // Each expiry of the operator's own frame timeout counts once, and the first one is reportable
  // immediately rather than only after the device resumes.
  monitor.record_timeout();
  EXPECT_TRUE(monitor.changed());
  EXPECT_EQ(monitor.publish().timeouts, 1U);
  monitor.record_timeout();
  monitor.record_timeout();

  // The device resumes with the next counter value, so without the timeout count this epoch would
  // read as nominal.
  monitor.record(tracker.observe(2U), SampleFlags::kNone, 2U, at(2000));

  EXPECT_EQ(monitor.health().timeouts, 3U);
  EXPECT_EQ(monitor.health().lost, 0U);
  EXPECT_EQ(monitor.health().published, 2U);
  EXPECT_FALSE(monitor.health().nominal());
  EXPECT_DOUBLE_EQ(monitor.health().delivery_ratio(), 1.0);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, LeavesTheHandleOnTheLastRecordedSampleDuringAStall) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(4U), SampleFlags::kNone, 44U, at(4000));
  monitor.record_timeout();

  EXPECT_EQ(monitor.health().frame_id, 44U);
  EXPECT_EQ(monitor.health().capture_time.timestamp_ns, 4000);
  EXPECT_EQ(monitor.health().published, 1U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, StaysSilentWhileNothingIsWrong) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  ASSERT_TRUE(monitor.changed());
  const AcquisitionHealth first = monitor.publish();
  EXPECT_EQ(first.published, 1U);

  // Steady state costs zero messages, which is what makes leaving the port connected in production
  // reasonable rather than a doubling of the graph's message rate.
  for (std::uint64_t sequence = 2U; sequence <= 100U; ++sequence) {
    monitor.record(tracker.observe(sequence), SampleFlags::kNone, sequence, at(1000));
    EXPECT_FALSE(monitor.changed());
  }

  monitor.record(tracker.observe(102U), SampleFlags::kDegraded, 102U, at(2000));
  EXPECT_TRUE(monitor.changed());
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, ReportsCumulativeTotalsSoOneLostRecordDoesNotCorruptThem) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(1000));
  const AcquisitionHealth first = monitor.publish();

  // Simulate a diagnostics record that a consumer never received: the anomaly is published, and the
  // publication is then thrown away instead of delivered.
  monitor.record(tracker.observe(4U), SampleFlags::kDegraded, 4U, at(4000));
  ASSERT_TRUE(monitor.changed());
  const AcquisitionHealth dropped_in_transit = monitor.publish();
  EXPECT_EQ(dropped_in_transit.lost, 2U);

  monitor.record(tracker.observe(7U), SampleFlags::kDegraded, 7U, at(7000));
  const AcquisitionHealth received = monitor.publish();

  // The consumer saw only the first and last records, and still recovers the true total. A stream
  // of per-sample deltas would have left it permanently short by the two it missed.
  EXPECT_EQ(first.lost, 0U);
  EXPECT_EQ(received.lost, 4U);
  EXPECT_EQ(received.degraded, 2U);
  EXPECT_EQ(received.published, 3U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, MakesAnIntentionalCounterResetDistinguishableFromCorruption) {
  SequenceTracker tracker;
  HealthMonitor monitor;

  monitor.record(tracker.observe(1U), SampleFlags::kDegraded, 1U, at(1000));
  monitor.record_drop(tracker.observe(2U));
  monitor.record_timeout();
  const AcquisitionHealth before = monitor.publish();
  ASSERT_EQ(before.epoch, 0U);
  ASSERT_EQ(before.degraded, 1U);
  ASSERT_EQ(before.dropped, 1U);
  ASSERT_EQ(before.timeouts, 1U);

  tracker.reset();
  monitor.restart();
  monitor.record(tracker.observe(1U), SampleFlags::kNone, 1U, at(5000));

  // Counters going down would otherwise be indistinguishable from a corrupt producer, and the
  // restart is unconditionally reported so no consumer can miss the transition.
  EXPECT_TRUE(monitor.changed());
  const AcquisitionHealth after = monitor.publish();
  EXPECT_EQ(after.epoch, 1U);
  EXPECT_EQ(after.degraded, 0U);
  EXPECT_EQ(after.dropped, 0U);
  EXPECT_EQ(after.timeouts, 0U);
  EXPECT_EQ(after.published, 1U);
  EXPECT_TRUE(after.nominal());
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, SurvivesTheRoundTripThroughItsWireForm) {
  // Every counter is distinct and nonzero, so a conversion that dropped a field or swapped two of
  // them fails here rather than round-tripping as zero or as its neighbour.
  const AcquisitionHealth original{.frame_id = 9U,
                                   .capture_time = at(9000),
                                   .epoch = 3U,
                                   .published = 5U,
                                   .lost = 6U,
                                   .degraded = 7U,
                                   .invalid = 8U,
                                   .regressions = 2U,
                                   .dropped = 4U,
                                   .timeouts = 11U};
  const AcquisitionHealth recovered = from_schema(to_schema(original));

  // Compared field by field rather than with operator== so that a field added to the record and
  // forgotten in the conversion fails here rather than silently round-tripping as zero.
  EXPECT_EQ(recovered.frame_id, original.frame_id);
  EXPECT_EQ(recovered.capture_time, original.capture_time);
  EXPECT_EQ(recovered.epoch, original.epoch);
  EXPECT_EQ(recovered.published, original.published);
  EXPECT_EQ(recovered.lost, original.lost);
  EXPECT_EQ(recovered.degraded, original.degraded);
  EXPECT_EQ(recovered.invalid, original.invalid);
  EXPECT_EQ(recovered.regressions, original.regressions);
  EXPECT_EQ(recovered.dropped, original.dropped);
  EXPECT_EQ(recovered.timeouts, original.timeouts);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, CarriesTheClockDomainAndNegativeCoordinatesThroughTheWire) {
  // The coordinate is signed and the domain is what makes it mean anything, so a conversion that
  // quietly dropped either would still pass a test built only from positive same-clock values.
  const AcquisitionHealth original{
      .frame_id = 7U,
      .capture_time = TimePoint{.timestamp_ns = -1500, .clock_id = ClockId{42U}},
      .epoch = 3U};

  const AcquisitionHealth recovered = from_schema(to_schema(original));
  EXPECT_EQ(recovered.capture_time.timestamp_ns, -1500);
  EXPECT_EQ(recovered.capture_time.clock_id, ClockId{42U});
  EXPECT_EQ(recovered.epoch, 3U);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, SurvivesSerializationIntoAVerifiedBuffer) {
  // The native round trip above never encodes, so it cannot catch a field the schema stores
  // under the wrong type or id. This one goes through the bytes a remote reader would see.
  const AcquisitionHealth original{
      .frame_id = 9U,
      .capture_time = TimePoint{.timestamp_ns = -9000, .clock_id = ClockId{42U}},
      .epoch = 3U,
      .published = 5U,
      .lost = 6U,
      .degraded = 7U,
      .invalid = 8U,
      .regressions = 2U,
      .dropped = 4U,
      .timeouts = 11U};
  const auto wire = to_schema(original);
  flatbuffers::FlatBufferBuilder builder;
  schema::FinishAcquisitionHealthBuffer(builder, schema::AcquisitionHealth::Pack(builder, &wire));

  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(schema::VerifyAcquisitionHealthBuffer(verifier));
  schema::AcquisitionHealthT decoded;
  schema::GetAcquisitionHealth(builder.GetBufferPointer())->UnPackTo(&decoded);
  const AcquisitionHealth recovered = from_schema(decoded);

  EXPECT_EQ(recovered.frame_id, original.frame_id);
  EXPECT_EQ(recovered.capture_time, original.capture_time);
  EXPECT_EQ(recovered.epoch, original.epoch);
  EXPECT_EQ(recovered.published, original.published);
  EXPECT_EQ(recovered.lost, original.lost);
  EXPECT_EQ(recovered.degraded, original.degraded);
  EXPECT_EQ(recovered.invalid, original.invalid);
  EXPECT_EQ(recovered.regressions, original.regressions);
  EXPECT_EQ(recovered.dropped, original.dropped);
  EXPECT_EQ(recovered.timeouts, original.timeouts);
}

// REQ: SENSOR-IO-013
TEST(SensorIoDiagnostics, ReportsAbsentCaptureTimeAsAbsentRatherThanAsDomainZero) {
  const AcquisitionHealth original{.frame_id = 1U};
  ASSERT_FALSE(original.capture_time.valid());

  const AcquisitionHealth recovered = from_schema(to_schema(original));
  EXPECT_FALSE(recovered.capture_time.valid());
}

}  // namespace
}  // namespace holoscan::sensor_io
