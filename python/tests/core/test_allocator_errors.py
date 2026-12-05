# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real native allocator errors retain their typed Python identity and recoverable state."""

import holoscan_test_support as support
import pytest

import holoscan as hs


@pytest.fixture(params=["system", "device", "host"])
def allocator_probe(request):
    """Own one finite native allocator; used by both error-category regression cases."""
    if request.param != "system" and not support._allocator_has_cuda_device():
        pytest.skip("requires a CUDA device for device or pinned-host memory")
    probe = support._AllocatorErrorProbe(request.param)
    yield probe
    probe.deinitialize()


# REQ: MEM-BLOCK-002
# REQ: MEM-BLOCK-007
# REQ: MEM-CUDA-MR-004
# REQ: PY-API-001
# REQ: MEM-BLOCK-016
# REQ: MEM-CUDA-MR-009
def test_allocator_capacity_errors_preserve_accounting_and_recover(allocator_probe):
    # Key setup: One live allocation occupies the full capacity of the same native allocator.
    probe = allocator_probe
    probe.initialize()
    for _ in range(3):
        probe.check_available()
        probe.acquire()
        assert probe.allocation_count == 1
        for operation in (probe.check_available, probe.acquire):
            with pytest.raises(hs.errors.ResourceExhaustedError) as caught:
                operation()
            # Key assertion: Both native paths reach the shared translator without losing the code.
            assert caught.value.code == hs.errors.ErrorCode.RESOURCE_EXHAUSTED
            assert probe.allocation_count == 1
        probe.release()
        assert probe.allocation_count == 0
        probe.check_available()


# REQ: MEM-BLOCK-005
# REQ: MEM-CUDA-MR-004
# REQ: PY-API-001
# REQ: MEM-BLOCK-016
# REQ: MEM-CUDA-MR-009
def test_allocator_noncapacity_errors_keep_their_categories(allocator_probe):
    # Key setup: Distinguish uninitialized state and unsupported storage from capacity pressure.
    probe = allocator_probe
    for operation in (probe.check_available, probe.acquire):
        with pytest.raises(hs.errors.FailureError) as caught:
            operation()
        assert caught.value.code == hs.errors.ErrorCode.FAILURE
    probe.initialize()
    for operation in (probe.check_available, probe.acquire):
        with pytest.raises(hs.errors.InvalidArgumentError) as caught:
            operation(wrong_storage=True)
        # Key assertion: Invalid requests leave the same allocator available for successful reuse.
        assert caught.value.code == hs.errors.ErrorCode.INVALID_ARGUMENT
        assert probe.allocation_count == 0
    probe.acquire()
    probe.release()
    probe.check_available()
