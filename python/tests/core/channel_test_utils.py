# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Narrow helpers shared by standalone Channel client tests."""

import uuid

import holoscan as hs


def unique_channel(prefix):
    """Return a backend-safe name unique to this test process."""
    return f"{prefix}-{uuid.uuid4().hex}"


def tensor_u8_boundary(*, shape=(2, 4), copy_if_needed=True, memory_kind=hs.tensor.MemoryKind.HOST):
    """Build a bounded uint8 Channel contract with optional staging.

    Representative: test_catalog_tensor_loan_copy_receive_and_contract_view.
    """
    arguments = dict(
        representation=hs.tensor.TensorRepresentation(
            memory_kind=memory_kind,
            dtype=hs.tensor.DLDataType(hs.tensor.DLDataTypeCode.DLUINT, 8, 1),
            rank=len(shape),
            strides=hs.tensor.TensorStridePolicy.CONTIGUOUS_ONLY,
        ),
        bounds=hs.tensor.TensorBounds(max_shape=shape),
    )
    if copy_if_needed:
        arguments["transfer"] = hs.tensor.TensorTransferPolicy(
            foreign_emit_policy=hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
        )
    return hs.tensor.TensorBoundaryContract(**arguments)
