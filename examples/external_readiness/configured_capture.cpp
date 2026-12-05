/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include "capture_resource.hpp"
#include "demo_options.hpp"
#include "demo_resources.hpp"

namespace {
using namespace holoscan;
using readiness_demo::capture::CaptureSession;
using readiness_demo::capture::Configuration;
constexpr Configuration kExpectedConfiguration{};
class Capture final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(capture_, "capture", BindingSupply::kExternalOrOperatorDefault);
    binding_.declare(spec, ready_, "ready", capture_);
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &Capture::configure)
        .stage(LifecycleStage::kArm, &Capture::arm)
        .stage(LifecycleStage::kStart, &Capture::start_stream)
        .stage(LifecycleStage::kStop, &Capture::stop_stream)
        .stage(LifecycleStage::kRelease, &Capture::release);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto frame = owner_->dequeue();
    if (!frame)
      return make_unexpected(frame.error());
    if (frame->configuration != kExpectedConfiguration || frame->sequence != sequence_++)
      return make_unexpected(Error{ErrorCode::kProtocolError});
    for (unsigned pixel = 0; pixel < frame->pixels.size(); ++pixel)
      if (frame->pixels[pixel] != frame->sequence * 16U + pixel)
        return make_unexpected(Error{ErrorCode::kProtocolError});
    std::cout << "frame sequence=" << frame->sequence << " epoch=" << frame->stream_epoch
              << " capture_ns=" << frame->capture_time_ns << " geometry=8x2 stride=8 format=1\n";
    if (sequence_ == 3U)
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    auto selected = context.resource(capture_);
    if (!selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = *selected;
    if (!owner_) {
      try {
        owner_ = std::make_shared<CaptureSession>();
        auto lease = owner_->try_acquire_use();
        if (!lease)
          return LifecycleStatus::kFatalFailure;
        default_lease_.emplace(std::move(*lease));
      } catch (...) {
        return LifecycleStatus::kFatalFailure;
      }
    }
    // An incompatible override is an error. Never open a fallback or renegotiate its format.
    return owner_->configuration == kExpectedConfiguration ? LifecycleStatus::kOk
                                                           : LifecycleStatus::kFatalFailure;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto origin = context.binding_origin(ReadableSourceRef{ready_});
    if (!origin)
      return LifecycleStatus::kFatalFailure;
    return *origin == BindingOrigin::kExternal
               ? LifecycleStatus::kOk
               : binding_.bind(context, essential::borrow_fd(owner_->fd()));
  }
  LifecycleStatus start_stream(LifecycleContext&) noexcept {
    if (owner_->start())
      return LifecycleStatus::kOk;
    owner_->stop();  // Undo a partially started stream owned by this attempt.
    return LifecycleStatus::kFatalFailure;
  }
  LifecycleStatus stop_stream(LifecycleContext&) noexcept {
    owner_->stop();
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release(LifecycleContext&) noexcept {
    default_lease_.reset();
    owner_.reset();
    return LifecycleStatus::kOk;
  }
  ResourceSlot<CaptureSession> capture_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<CaptureSession> owner_;
  std::optional<ResourceLease> default_lease_;
  unsigned sequence_{};
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = readiness_demo::parse_options(argc, argv);
    Graph graph{"configured-capture"};
    const auto op = graph.op<Capture>("capture");
    graph.partition("worker").add(op);
    const auto plan = compile(graph, options.compile_options());
    readiness_demo::print_placement(plan, options);
    for (const bool external : {false, true}) {
      auto owner = external ? std::make_shared<CaptureSession>() : nullptr;
      for (unsigned iteration = 1; iteration <= 2U; ++iteration) {
        RunBindings bindings;
        if (external) {
          auto bound = essential::bind_resource_fd(
              bindings, select_resource<CaptureSession>(op, "capture"), owner);
          if (!bound)
            throw RuntimeError{bound.error()};
        }
        auto session = run_async(plan, std::move(bindings));
        // Detect a stalled demo; the following wait() joins cleanup.
        readiness_demo::require(session.wait_for(std::chrono::seconds(5)), "capture timed out");
        session.wait();
        if (session.termination() != RunTermination::kRequestedCompleted)
          std::cerr << format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
        readiness_demo::require(session.termination() == RunTermination::kRequestedCompleted,
                                "capture failed; inspect session diagnostics");
        if (owner) {
          readiness_demo::require(!owner->streaming && !owner->in_use() &&
                                      owner->starts == iteration && owner->stops == iteration &&
                                      owner->dequeues == iteration * 3U,
                                  "capture cleanup, stream ownership or frames changed");
        }
      }
      std::cout << "configured_capture: selection=" << (external ? "external" : "default")
                << " runs=2 frames=6 joined=1 synthetic=1\n";
      if (owner)
        owner->close();
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
