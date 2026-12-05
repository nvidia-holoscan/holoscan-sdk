# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import enum
from collections.abc import Callable
from typing import Protocol, TypeVar, overload

_ResourceT = TypeVar("_ResourceT")

import holoscan
import holoscan.lifecycle

__all__ = [
    "CallbackEmitter",
    "CallbackNotificationBinding",
    "CallbackRegistration",
    "FDConsumptionPolicy",
    "FDHangupPolicy",
    "FDReadinessBinding",
    "FDReadinessOptions",
    "HasFileno",
    "bind_fd",
    "bind_resource_fd",
]

class HasFileno(Protocol):
    def fileno(self) -> int: ...

class CallbackEmitter:
    def post(self) -> None: ...
    def fail(self, error: Exception) -> None: ...

class CallbackRegistration: ...

class CallbackNotificationBinding:
    def __init__(self) -> None: ...
    def declare(self, spec: holoscan.OperatorSpec, source: holoscan.NotificationSource) -> None: ...
    def bind(
        self,
        context: holoscan.lifecycle.LifecycleContext,
        installer: Callable[[CallbackEmitter], CallbackRegistration],
    ) -> None: ...

class FDHangupPolicy(enum.Enum):
    READABLE = 0
    FAIL = 1

class FDConsumptionPolicy(enum.Enum):
    NONBLOCKING_DESCRIPTOR = 0
    NONBLOCKING_OPERATIONS = 1

class FDReadinessOptions:
    def __init__(
        self,
        *,
        hangup: FDHangupPolicy = FDHangupPolicy.READABLE,
        consumption: FDConsumptionPolicy = FDConsumptionPolicy.NONBLOCKING_DESCRIPTOR,
    ) -> None: ...
    hangup: FDHangupPolicy
    consumption: FDConsumptionPolicy

class FDReadinessBinding:
    def __init__(self, options: FDReadinessOptions = ...) -> None: ...
    @overload
    def declare(
        self,
        spec: holoscan.OperatorSpec,
        source: holoscan.ReadableSource,
        *,
        supply: holoscan.BindingSupply = holoscan.BindingSupply.EXTERNAL_REQUIRED,
    ) -> None: ...
    @overload
    def declare(
        self,
        spec: holoscan.OperatorSpec,
        source: holoscan.ReadableSource,
        *,
        resource: holoscan.ResourceSlot[_ResourceT],
    ) -> None: ...
    def bind(
        self, context: holoscan.lifecycle.LifecycleContext, *, fd: int | HasFileno
    ) -> None: ...

def bind_fd(
    bindings: holoscan.RunBindings, source: holoscan.SourceSelector, *, fd: int | HasFileno
) -> None: ...
def bind_resource_fd(
    bindings: holoscan.RunBindings,
    resource: holoscan.ResourceSelector[_ResourceT],
    owner: _ResourceT,
) -> None: ...
