# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Negative inference contracts shared by pyright and ty."""

from holoscan_constructor_handle_provider import TestSensor
from holoscan_test_handle_operators import HandleReceiver, PassThroughHandleReceiver
from holoscan_test_operators import CounterSource, ParameterProbe

import holoscan as hs

graph = hs.Graph("typing-negative")

source = CounterSource(graph, "source")
_ = source.missing  # typing-error: operator-port
CounterSource(graph, "bad-limit", limit="four")  # typing-error: counter-limit
ParameterProbe(graph, "bad-mode", mode="unknown")  # typing-error: enum-name
ParameterProbe(graph, "bad-levels", levels=["high"])  # typing-error: sequence-element
ParameterProbe(graph, "bad-sensor", sensor={"channels": "three"})  # typing-error: nested-field
HandleReceiver(graph, "bad-channel", data_channel=TestSensor())  # typing-error: handle-type
PassThroughHandleReceiver(graph, "bad", data_channel=TestSensor())  # typing-error: handle-keyword


class _ResourceOwner:
    """Type-only stand-in for one registered native resource."""


class _OtherOwner:
    """A distinct native provider type must not widen the selected resource parameter."""


# REQ: PY-API-049
def mismatched_resource_owner(
    bindings: hs.RunBindings,
    resource: hs.ResourceSelector[_ResourceOwner],
    wrong: _OtherOwner,
) -> None:
    hs.bind_resource(bindings, resource, wrong)  # typing-error: resource-owner
    hs.readiness.bind_resource_fd(bindings, resource, wrong)  # typing-error: resource-fd-owner


class _DerivedOwner(_ResourceOwner):
    """A subclass still has a distinct exact native descriptor identity."""


# REQ: PY-API-049
def invariant_resource_identity(
    slot: hs.ResourceSlot[_ResourceOwner],
    derived_slot: hs.ResourceSlot[_DerivedOwner],
    selected: hs.ResourceSelector[_ResourceOwner],
    derived_selected: hs.ResourceSelector[_DerivedOwner],
) -> None:
    _wide_slot: hs.ResourceSlot[_ResourceOwner] = derived_slot  # typing-error: slot-widening
    _narrow_slot: hs.ResourceSlot[_DerivedOwner] = slot  # typing-error: slot-narrowing
    _wide: hs.ResourceSelector[_ResourceOwner] = derived_selected  # typing-error: selector-widening
    _narrow: hs.ResourceSelector[_DerivedOwner] = selected  # typing-error: selector-narrowing
