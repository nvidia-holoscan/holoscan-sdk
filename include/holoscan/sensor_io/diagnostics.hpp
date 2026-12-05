/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include <holoscan/core/sample.hpp>
#include <holoscan/sensor_io/sequence_tracker.hpp>
#include <holoscan/time/time_point.hpp>

namespace holoscan::sensor_io {

/// @brief What one acquisition source can say about its own health, whatever it is acquiring.
///
/// \c SampleMetadata can say a sample is degraded. It cannot say how much was lost to degrade it,
/// because the fixed record has no counter and no room for one. A source that detects a gap of two
/// hundred frames and a source that detects a gap of one publish the identical flag, so a consumer
/// deciding whether to reset a tracker or a recording being audited after the fact cannot tell an
/// interruption from a hiccup. This record is where that count, and the small number of other
/// counts in the same position, are allowed to exist.
///
/// Every field here is sensor-agnostic on purpose. Lost samples, degraded samples, invalid samples,
/// counter regressions, dropped samples, and stalls are properties of acquiring from a device, not
/// properties of cameras, and a monitor that understands this record understands every source in
/// the graph without knowing what any of them is attached to. Anything true only of one vendor's
/// receiver belongs in a vendor schema that includes the wire form of this record, not here;
/// \c acquisition_health.fbs shows that composition.
///
/// This is the in-process accumulation type and it deliberately has no wire form of its own. The
/// matching FlatBuffers table lives in \c acquisition_health.fbs and is reachable through
/// \c diagnostics_schema.hpp, which is a separate header because the generated code needs a build
/// dependency this one does not have. An operator that only tracks health includes this and links
/// nothing.
///
/// **The counters are cumulative within an epoch, and that is a deliberate cost.** Per-sample
/// deltas would be smaller, but a diagnostics stream is itself droppable: it is a second port, it
/// may be unsubscribed, and a queue serving it may overflow before the one carrying pixels does. A
/// stream of deltas is only correct if every record arrives, so one lost record corrupts the total
/// for the remainder of the run and nothing detects it. A cumulative counter makes any single
/// record sufficient on its own, so a consumer that missed the last hundred records still recovers
/// the true totals from the next one it sees.
///
/// \c epoch distinguishes the one case cumulative counters cannot express by themselves. Counters
/// that decrease normally mean corruption, but a source that stops and restarts legitimately resets
/// them, and a consumer that cannot tell those apart must either alarm on every restart or trust a
/// corrupt stream. An incremented epoch says the reset was intentional.
///
/// \c frame_id and \c capture_time exist so a record can be matched back to the sample it
/// describes. They are not diagnostics; they are the correlation handle. A payload port and a
/// diagnostics port are separate edges with separate queues, so arrival order carries no
/// relationship between them, and a record without a handle can only be attributed to a sample by
/// guessing.
struct AcquisitionHealth {
  std::uint64_t frame_id{};  ///< Identity of the sample this record describes, or zero when absent.
  TimePoint capture_time{};  ///< Capture coordinate of that sample; absent when its clock is zero.
  std::uint64_t epoch{};     ///< Counts stream restarts, so a counter reset is distinguishable.
  std::uint64_t published{};    ///< Samples this source published during the current epoch.
  std::uint64_t lost{};         ///< Missing samples inferred from observed forward sequence gaps.
  std::uint64_t degraded{};     ///< Published samples carrying degraded evidence.
  std::uint64_t invalid{};      ///< Published samples not valid for ordinary processing.
  std::uint64_t regressions{};  ///< Times the device counter repeated or moved backwards.
  std::uint64_t dropped{};  ///< Samples this source received during this epoch but did not publish.
  std::uint64_t timeouts{};  ///< Times this epoch the source's wait for a sample expired empty.

  /// @brief Return whether anything went wrong during the current epoch.
  [[nodiscard]] constexpr bool nominal() const noexcept {
    return lost == 0U && degraded == 0U && invalid == 0U && regressions == 0U && dropped == 0U &&
           timeouts == 0U;
  }

  /// @brief Return published / (published + lost + dropped), in the range [0, 1].
  /// @note Samples inferred lost before arrival and samples dropped after it both count as produced
  /// and not delivered. Timeouts do not enter the ratio, because a stall produces no sample to
  /// count. Returns one when the denominator is zero, before any sample has been published,
  /// inferred lost, or dropped.
  /// @note This is a publication fraction, not a measure of device loss: a sample that reached the
  /// operator and was then dropped lowers it while \c lost stays zero.
  /// @note Loss is inferred only between two observed counters, so samples the device produced
  /// before the first observation of an epoch or after the last one are invisible here, and the
  /// ratio is not a complete account of what the device produced.
  [[nodiscard]] constexpr double delivery_ratio() const noexcept {
    const std::uint64_t produced = published + lost + dropped;
    if (produced == 0U) {
      return 1.0;
    }
    return static_cast<double>(published) / static_cast<double>(produced);
  }
};

static_assert(std::is_trivially_copyable_v<AcquisitionHealth>,
              "AcquisitionHealth must stay recordable and device-copyable without serialization");

/// @brief Accumulate one source's health so the dropped-sample count has somewhere to go.
///
/// The operator already computes everything this needs. It has a \ref SequenceObservation because
/// it asked \ref SequenceTracker what the device counter implied, and it has the flags because it
/// chose them before publishing. This object turns that per-sample work, which is otherwise
/// discarded once the flags are set, into counts that outlive the sample.
///
/// \ref changed exists so that keeping diagnostics on does not mean doubling the message rate. A
/// source that is behaving publishes nothing after its first record, because there is nothing a
/// monitor could learn from being told again. A source that loses a frame publishes immediately.
/// Steady-state cost is therefore zero messages rather than one per sample, which is what makes it
/// reasonable to leave the port connected in production rather than only in tests.
///
/// The object is not thread-safe and allocates nothing.
class HealthMonitor {
 public:
  /// @brief Record one sample this source is publishing.
  /// @param observation What \ref SequenceTracker reported about the device counter for this
  /// sample.
  /// @param flags Validity and degradation flags the operator chose for this sample.
  /// @param frame_id Identity of this sample, or zero when the source has none.
  /// @param capture_time Capture coordinate of this sample; pass a default when it has none.
  /// @note Call this once per published sample, after the flags are decided and the payload has
  /// been emitted successfully. A sample whose emit fails goes to \ref record_drop instead; calling
  /// this first would already count it as published, so moving it to \c dropped would count it
  /// twice. Never call both methods for the same sample. This method publishes nothing itself.
  void record(const SequenceObservation& observation, SampleFlags flags, std::uint64_t frame_id,
              TimePoint capture_time) noexcept {
    ++health_.published;
    health_.frame_id = frame_id;
    health_.capture_time = capture_time;

    // A regression means the counter restarted or wrapped, so the difference from the previous
    // value is not a count of anything. Attributing it to loss would report a spurious gap of
    // device-counter width, which is the failure that makes people switch diagnostics off.
    if (observation.regressed) {
      ++health_.regressions;
      anomalous_ = true;
    } else if (observation.gap != 0U) {
      health_.lost += observation.gap;
      anomalous_ = true;
    }

    if ((flags & SampleFlags::kInvalid) != SampleFlags::kNone) {
      ++health_.invalid;
      anomalous_ = true;
    }
    if ((flags & SampleFlags::kDegraded) != SampleFlags::kNone) {
      ++health_.degraded;
      anomalous_ = true;
    }
  }

  /// @brief Record one sample this source received from the device and then chose not to publish.
  /// @param observation What \ref SequenceTracker reported about the device counter for the dropped
  /// sample.
  /// @note Call this exactly once for each sample that reached the operator and was then discarded
  /// instead of published: a full output queue, an exhausted tensor pool, an unusable timestamp, or
  /// a failed emit. Each call adds one to \c dropped. Do not call \ref record for the same sample.
  ///
  /// The dropped sample's counter must go through \ref SequenceTracker before this call. That is
  /// what keeps the drop out of \c lost: the tracker advances past it, so the next published sample
  /// shows no gap for it. A gap or regression that this observation itself reveals happened before
  /// the drop, on the device side, so it is charged to \c lost or \c regressions exactly as
  /// \ref record would charge it.
  ///
  /// This leaves \c published, \c degraded, \c invalid, and the correlation handle unchanged,
  /// because a consumer can match a record only to a sample that was published. A sample whose
  /// device counter cannot be read cannot be told apart from one the device never delivered. Do not
  /// call this for such a sample: the next published sample's gap charges it to \c lost, and
  /// calling this too would count it twice.
  void record_drop(const SequenceObservation& observation) noexcept {
    ++health_.dropped;
    anomalous_ = true;

    if (observation.regressed) {
      ++health_.regressions;
    } else {
      health_.lost += observation.gap;
    }
  }

  /// @brief Record one expiry of this source's wait for its next sample with nothing arriving.
  /// @note Call this exactly once each time the operator's own frame timeout expires with no sample
  /// from the device, such as an Argus capture timeout. Each call adds one to \c timeouts, so a
  /// stall covering three consecutive expiries counts three. An operator that polls in shorter
  /// slices calls this once per expired frame timeout, not once per poll. The monitor measures no
  /// time and imposes no threshold; the operator's timeout defines what counts as a stall.
  ///
  /// This is the only evidence of a stall the record can carry. A device that stops producing and
  /// then resumes keeps a contiguous counter, so \c lost stays zero and \ref record alone would
  /// report the stream as nominal.
  ///
  /// This leaves every other field unchanged, including the correlation handle, which still names
  /// the last recorded sample. It makes \ref changed return \c true, so an operator that publishes
  /// whenever \ref changed is set reports the stall while it is happening rather than after the
  /// next sample arrives.
  void record_timeout() noexcept {
    ++health_.timeouts;
    anomalous_ = true;
  }

  /// @brief Return whether a monitor would learn anything from a record published now.
  /// @return \c true when this epoch has not yet been reported, or when a loss, regression, invalid
  /// or degraded sample, drop, or timeout has been recorded since the last report.
  /// @note The first sample of every epoch reports \c true even when nothing is wrong, because a
  /// consumer cannot distinguish a healthy source from an absent one without hearing from it once.
  [[nodiscard]] bool changed() const noexcept { return anomalous_ || !reported_; }

  /// @brief Return the current cumulative health without affecting \ref changed.
  [[nodiscard]] const AcquisitionHealth& health() const noexcept { return health_; }

  /// @brief Take the record to publish and mark this source as reported.
  /// @return Cumulative health as of the most recently recorded sample.
  /// @note Call this only when publishing the result. \ref changed returns \c false afterwards
  /// until the next anomaly, so a caller that takes a report and then discards it silences the
  /// source.
  [[nodiscard]] AcquisitionHealth publish() noexcept {
    reported_ = true;
    anomalous_ = false;
    return health_;
  }

  /// @brief Begin a new epoch after the stream restarted, preserving the epoch counter.
  /// @note This clears the counts rather than carrying them across the restart, because a count
  /// that spans a restart cannot be compared against a delivery expectation on either side of it.
  /// The incremented epoch is what tells a consumer the decrease was intentional, and the next
  /// published record is unconditional so no consumer misses the transition.
  void restart() noexcept {
    const std::uint64_t next_epoch = health_.epoch + 1U;
    health_ = AcquisitionHealth{.epoch = next_epoch};
    reported_ = false;
    anomalous_ = false;
  }

 private:
  AcquisitionHealth health_{};
  bool reported_{};
  bool anomalous_{};
};

}  // namespace holoscan::sensor_io
