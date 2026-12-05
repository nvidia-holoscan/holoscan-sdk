# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from holoscan import DoorbellSource, OperatorSpec
from holoscan.lifecycle import LifecycleContext

class RDMACompletionResource:
    """Native provider capability; obtain it from a registered provider factory."""

class RDMACompletionBinding:
    def __init__(self, *, acknowledgement_batch_size: int) -> None: ...
    def declare(self, spec: OperatorSpec, source: DoorbellSource) -> None: ...
    def bind(self, context: LifecycleContext, resource: RDMACompletionResource) -> None: ...

__all__: list[str] = ["RDMACompletionBinding", "RDMACompletionResource"]
