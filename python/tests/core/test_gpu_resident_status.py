# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-bound GPU-resident status remains inactive for ordinary CPU execution."""

import gc
import os
import signal
import threading

import holoscan_test_support  # noqa: F401 - registers the native test operators
import pytest

import holoscan as hs


def ordinary_plan():
    """Compile a named partition using the registered native CPU source and sink."""
    graph = hs.Graph("gpu-status-cpu-fallback")
    source = graph.op("holoscan.test.CounterSource", "source", limit=1_000)
    sink = graph.op("holoscan.test.Sink", "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=4)
    graph.partition("camera-pipeline").add(source).add(sink)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    plan.require_no_errors()
    return plan


# REQ: RUNTIME-109
def test_cpu_partition_status_is_inactive_and_retained_after_session_cleanup():
    with hs.run_async(ordinary_plan()) as session:
        partition = session.partition("camera-pipeline")
        assert partition.id > 0
        status = partition.gpu_resident()
        assert isinstance(status, hs.GPUResidentStatus)
        assert isinstance(status.is_running, bool)
        assert not status.is_running
        with pytest.raises(AttributeError):
            status.is_running = True
        with pytest.raises(hs.HoloscanError) as rejected:
            status.wait_until_running()
        assert rejected.value.code is hs.errors.ErrorCode.NOT_SUPPORTED

    del session
    gc.collect()
    assert not status.is_running
    with pytest.raises(hs.HoloscanError) as rejected:
        partition.gpu_resident().wait_until_running()
    assert rejected.value.code is hs.errors.ErrorCode.NOT_SUPPORTED


# REQ: RUNTIME-109
def test_partition_status_lookup_rejects_unknown_authored_name():
    with hs.run_async(ordinary_plan()) as session:
        with pytest.raises(hs.HoloscanError) as rejected:
            session.partition("unknown-partition")
        assert rejected.value.code is hs.errors.ErrorCode.INVALID_ARGUMENT
        assert not session.partition("camera-pipeline").gpu_resident().is_running


# REQ: RUNTIME-109
def test_partition_status_lookup_accepts_numeric_id_and_rejects_unknown_ids():
    with hs.run_async(ordinary_plan()) as session:
        named = session.partition("camera-pipeline")
        numeric = session.partition(named.id)
        assert numeric.id == named.id
        assert session.partition(id=named.id).id == named.id
        assert not numeric.gpu_resident().is_running
        for invalid in (0, 2**32 - 1):
            with pytest.raises(hs.HoloscanError) as rejected:
                session.partition(invalid)
            assert rejected.value.code is hs.errors.ErrorCode.INVALID_ARGUMENT
        with pytest.raises(TypeError):
            session.partition(-1)


# REQ: RUNTIME-109
def test_pending_gpu_status_wait_handles_keyboard_interrupt():
    """A stalled startup remains interruptible without leaving a waiting helper thread."""
    status = hs._core._test_starting_gpu_resident_status()
    timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            status.wait_until_running()
    finally:
        timer.cancel()
        timer.join()


# REQ: RUNTIME-109
def test_running_gpu_status_wait_succeeds():
    """Exercise the Python success path with a controlled native status view."""
    status = hs._core._test_running_gpu_resident_status()
    assert status.is_running is True
    assert status.wait_until_running() is None
    assert status.is_running is True
