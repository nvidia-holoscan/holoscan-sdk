/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "device.hpp"

// Each extension includes this header in its own translation unit. Internal linkage and hidden
// module visibility keep the declaration entry points and their template callsites independent.
namespace {
struct DeclarationCounts {
  unsigned setup{};
  unsigned contract{};
};
DeclarationCounts& declaration_counts() {
  static constinit DeclarationCounts value;
  return value;
}

void declare_device(holoscan::OperatorSpec& spec,
                    holoscan::ResourceSlot<installed_two_dso::Device>& slot,
                    holoscan::ReadableSource& source,
                    holoscan::essential::FDReadinessBinding& binding,
                    const installed_two_dso::Recipe& recipe, installed_two_dso::Mode mode) {
  using namespace holoscan;
  ++declaration_counts().setup;
  spec.resource(slot,
                "device",
                BindingSupply::kExternalOrOperatorDefault,
                ResourceFactory<installed_two_dso::Device>{
                    recipe.create, recipe.release, LifecycleStage::kConfigure});
  if (mode == installed_two_dso::Mode::kGroupedFD)
    binding.declare(spec, source, "ready", slot);
}

holoscan::Contract declare_contract(holoscan::ResourceSlot<installed_two_dso::Device>& slot,
                                    holoscan::ReadableSource& source,
                                    const installed_two_dso::Recipe& recipe,
                                    installed_two_dso::Mode mode) {
  using namespace holoscan;
  using namespace std::chrono_literals;
  ++declaration_counts().contract;
  if (mode == installed_two_dso::Mode::kGroupedFD)
    return Contract{}.trigger(OnReadable{source});
  return Contract{}.trigger(
      OnCondition{condition("ready",
                            slot,
                            recipe.ready,
                            ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                  ConditionFiring::kLevelTriggered});
}

installed_two_dso::Declarations local_declarations() {
  return {&declare_device,
          &declare_contract,
          +[]() noexcept { return declaration_counts().setup; },
          +[]() noexcept { return declaration_counts().contract; }};
}
}  // namespace
