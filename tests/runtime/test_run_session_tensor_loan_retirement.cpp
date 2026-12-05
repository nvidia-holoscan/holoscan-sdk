/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace holoscan {
namespace {
using namespace std::chrono_literals;
constexpr DLDataType kLoanViewDtype{kDLUInt, 8U, 1U};
constexpr std::array<std::int64_t, 1U> kLoanViewShape{16};

struct LoanViewRetirementProbe {
  std::size_t capacity{};
  std::size_t recovered{};
  bool abandon{};
  bool live_authority_preserved{};
};

// No sample is published. Every canceled slot stays owned by its writer's Tensor view until
// the source drops that view and probes the same finite backing through normal allocation.
class LoanViewRetirementSource final : public Operator<> {
 public:
  explicit LoanViewRetirementSource(std::shared_ptr<LoanViewRetirementProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation =
                TensorRepresentation{.memory_kind = MemoryKind::kHost, .dtype = kLoanViewDtype},
            .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U},
            .storage = TensorOutputStorage::kRuntimePool});
  }
  Contract contract() const override { return Contract{}.trigger(OnClock{.period = 1ms}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (done_) {
      return {};
    }
    done_ = true;
    const TensorLoanRequest request{.shape = kLoanViewShape, .dtype = kLoanViewDtype};
    {
      auto loan = output.allocate_tensor(request);
      if (!loan)
        return make_unexpected(loan.error());
      auto writer = loan->write_host();
      if (!writer)
        return make_unexpected(writer.error());
      Tensor view = writer->tensor();
      auto committed = std::move(*writer).commit();
      if (!committed)
        return committed;
      view = Tensor{};
      auto unavailable = output.allocate_tensor(request);
      if (unavailable || unavailable.error().code != ErrorCode::kResourceExhausted) {
        return make_unexpected(Error{ErrorCode::kFailure, "live loan credit was lost"});
      }
      // A deferred view release must not retire an unpublished loan that is still live.
      auto canceled = std::move(*loan).cancel();
      if (!canceled)
        return canceled;
      probe_->live_authority_preserved = true;
    }
    std::vector<Tensor> retained;
    std::vector<Tensor> recovered_views;
    std::vector<const void*> addresses;
    retained.reserve(probe_->capacity);
    recovered_views.reserve(probe_->capacity);
    addresses.reserve(probe_->capacity);
    for (std::size_t index = 0U; index < probe_->capacity; ++index) {
      auto loan = output.allocate_tensor(request);
      if (!loan)
        return make_unexpected(loan.error());
      auto writer = loan->write_host();
      if (!writer)
        return make_unexpected(writer.error());
      std::memset(writer->data(), static_cast<int>(index + 1U), 16U);
      addresses.push_back(writer->data());
      retained.push_back(writer->tensor());
      auto committed = std::move(*writer).commit();
      if (!committed)
        return committed;
      if (!probe_->abandon) {
        auto canceled = std::move(*loan).cancel();
        if (!canceled)
          return canceled;
      }
    }
    auto unavailable = output.allocate_tensor(request);
    if (unavailable || unavailable.error().code != ErrorCode::kResourceExhausted) {
      return make_unexpected(Error{ErrorCode::kFailure, "retained backing became reusable early"});
    }
    for (std::size_t index = 0U; index < retained.size(); ++index) {
      if (*static_cast<const std::uint8_t*>(retained[index].data()) != index + 1U) {
        return make_unexpected(Error{ErrorCode::kFailure, "retained payload changed"});
      }
      retained[index] = Tensor{};
      auto replacement = output.allocate_tensor(request);
      if (!replacement) {
        return make_unexpected(Error{replacement.error().code,
                                     "final writer view did not return the canceled backing"});
      }
      auto writer = replacement->write_host();
      if (!writer)
        return make_unexpected(writer.error());
      if (writer->data() != addresses[index]) {
        return make_unexpected(Error{ErrorCode::kFailure, "a different backing slot was reused"});
      }
      // Keep recovered slots unavailable while checking each remaining original address.
      recovered_views.push_back(writer->tensor());
      auto committed = std::move(*writer).commit();
      if (!committed)
        return committed;
      auto canceled = std::move(*replacement).cancel();
      if (!canceled)
        return canceled;
      ++probe_->recovered;
    }
    recovered_views.clear();
    context.request_completion();
    return {};
  }
  Output<Tensor> output;

 private:
  std::shared_ptr<LoanViewRetirementProbe> probe_;
  bool done_{};
};

class LoanViewRetirementSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(1U)
        .expects_tensor(
            TensorInputSpec{.representation = TensorRepresentation{.memory_kind = MemoryKind::kHost,
                                                                   .dtype = kLoanViewDtype}});
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext&) override {
    return make_unexpected(Error{ErrorCode::kFailure, "canceled allocation was published"});
  }
  Input<Tensor> input;
};

void expect_loan_view_retirement(bool abandon) {
  auto probe = std::make_shared<LoanViewRetirementProbe>();
  probe->abandon = abandon;
  Graph graph{abandon ? "abandoned-loan-retained-view" : "canceled-loan-retained-view"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<LoanViewRetirementSource>("source", probe);
  auto sink = graph.op<LoanViewRetirementSink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("all").include_all();
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_allocations().size(), 1U);
  const auto& pool = plan.tensor_allocations().front();
  ASSERT_EQ(pool.max_outstanding_loans, 1U);
  ASSERT_GT(pool.slot_count, 0U);
  ASSERT_LE(pool.slot_count, 64U);
  probe->capacity = pool.slot_count;
  // Key setup: fill every physical slot with a surviving Tensor view, consuming all loan
  // authorities through explicit cancel or destruction while leaving every payload valid.
  auto session = run_async(plan);
  const bool completed = session.wait_for(5s);
  if (!completed)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  // Key assertion: released views restore every exact address without publication or teardown;
  // a view release while unpublished authority remains live cannot invalidate that loan.
  EXPECT_TRUE(probe->live_authority_preserved);
  EXPECT_EQ(probe->recovered, probe->capacity);
}

// REQ: OPERATOR-042
// REQ: TENSOR-STORAGE-011
// REQ: TENSOR-STORAGE-013
TEST(RunSessionTest, CanceledLoanWriterViewsReleaseFiniteBacking) {
  expect_loan_view_retirement(false);
}

// REQ: OPERATOR-042
// REQ: TENSOR-STORAGE-011
// REQ: TENSOR-STORAGE-013
TEST(RunSessionTest, AbandonedLoanWriterViewsReleaseFiniteBacking) {
  expect_loan_view_retirement(true);
}
}  // namespace
}  // namespace holoscan
