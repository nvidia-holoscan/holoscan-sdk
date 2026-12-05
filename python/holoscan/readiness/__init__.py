# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Essential readiness bindings bundled with Holoscan Core."""

from typing import Protocol as _Protocol

from ._readiness import (
    CallbackEmitter,
    CallbackNotificationBinding,
    CallbackRegistration,
    FDConsumptionPolicy,
    FDHangupPolicy,
    FDReadinessBinding,
    FDReadinessOptions,
    bind_fd,
    bind_resource_fd,
)


class HasFileno(_Protocol):
    """An owner providing a descriptor for immediate native capture."""

    def fileno(self) -> int:
        """Return the caller-owned descriptor; the SDK never closes this original."""
        ...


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
