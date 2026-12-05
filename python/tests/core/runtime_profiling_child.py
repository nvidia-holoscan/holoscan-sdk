# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-process child for the private NVTX admission regression."""

import json
import os
import select
import signal
import sys
import threading
import time
import warnings
from pathlib import Path

import holoscan as hs

MODE = sys.argv[1]
if MODE.startswith("harness_") or (
    MODE == "reentry" and os.environ.get("HOLOSCAN_RUNTIME_PROFILING_TEST_HARNESS") == "1"
):
    from holoscan.testing import ControlledClockRun, OperatorTestHarness, sample_at

EVENTS_READ, EVENTS_WRITE = os.pipe()
os.environ["HOLOSCAN_PROFILING_TEST_FD"] = str(EVENTS_WRITE)
STARTER = threading.get_native_id()
COMPUTES = []


class Tick(hs.Operator):
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

    def compute(self, context):
        pass


class Brief(hs.Operator):
    calls = 0

    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

    def compute(self, context):
        COMPUTES.append(time.monotonic_ns())
        type(self).calls += 1
        if type(self).calls == 3:
            context.request_stop()


def plan(name, operator):
    graph = hs.Graph(name, default_clock=hs.RealtimeClock)
    graph.op(operator, "op")
    return hs.compile(graph)


def check_initialization(returned):
    assert select.select([EVENTS_READ], [], [], 5)[0], "no Runtime NVTX initialization"
    data = os.read(EVENTS_READ, 8192).decode()
    rows = []
    for line in data.splitlines():
        phase, pid, tid, gil, callback, stamp, origin = line.split(" ", 6)
        rows.append(
            dict(
                phase=phase,
                pid=int(pid),
                tid=int(tid),
                gil=int(gil),
                callback=int(callback),
                stamp=int(stamp),
                origin=origin,
            )
        )
    print("profiling_records=" + json.dumps(rows), flush=True)
    assert [row["phase"] for row in rows] == ["INIT", "RETURN"], rows
    core = Path(os.environ["HOLOSCAN_RUNTIME_PROFILING_CORE"]).resolve(strict=True)
    for row in rows:
        assert row["pid"] == os.getpid(), rows
        assert row["tid"] == STARTER, rows
        assert row["gil"] == 1, rows
        assert row["callback"] == 0, rows
        assert Path(row["origin"]).resolve(strict=True) == core, rows
    assert rows[0]["stamp"] <= rows[1]["stamp"] <= returned, rows
    if COMPUTES:
        assert rows[1]["stamp"] <= min(COMPUTES), rows
    assert not select.select([EVENTS_READ], [], [], 0)[0], "unexpected additional initializer"
    print("profiling_checked=True", flush=True)


def application(mode):
    compiled = plan("application", Brief)
    session = hs.run(compiled) if mode == "run" else hs.run_async(compiled)
    returned = time.monotonic_ns()
    assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.STOPPED
    assert Brief.calls == 3
    check_initialization(returned)


def make_harness():
    class Echo(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        out = hs.Output("out", hs.payload.uint32)

        def compute(self, context):
            COMPUTES.append(time.monotonic_ns())
            self.out.emit(self.inp.receive_data())

    class ClockEcho(Echo):
        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnClock(period=hs.time.ms(1)))
                .input(self.inp, hs.LatestWithin(max_age=hs.time.ms(100)))
                .on_missing(self.inp, hs.Skip())
            )

    harness = OperatorTestHarness(ClockEcho if MODE == "harness_clock" else Echo)
    if MODE == "harness_clock":
        harness.push_samples("in", [sample_at(7, capture_timestamp_ns=0)])
    else:
        harness.push("in", 7)
    return harness


def harness_run(mode):
    with make_harness() as harness:
        if mode == "harness_run_async":
            running = harness.run_async()
            returned = time.monotonic_ns()
            result = running.finish()
        elif mode == "harness_clock":
            result = harness.run_controlled_clock(ControlledClockRun(tick_ns=1_000_000))
            returned = time.monotonic_ns()
        else:
            result = harness.run()
            returned = time.monotonic_ns()
        assert result.ok
        assert result.value("out") == 7
    assert COMPUTES
    check_initialization(returned)


def fork_after_admission():
    warnings.simplefilter("ignore", DeprecationWarning)
    parent = hs.run_async(plan("parent", Tick))
    returned = time.monotonic_ns()
    child_plan = plan("child", Brief)
    child = os.fork()
    if child == 0:
        signal.alarm(20)
        try:
            _ = parent.is_joined
        except hs.errors.InvalidArgumentError as error:
            token = error.token
        else:
            raise AssertionError("inherited is_joined getter was admitted")
        assert token == "PYTHON_RUN_SESSION_FORKED_PROCESS"
        print("inherited_joined_rejected=True", flush=True)
        del parent
        session = hs.run(child_plan)
        print(f"child_ran={session.termination is hs.RunTermination.STOPPED}", flush=True)
        del session
        sys.exit(0)
    _, status = os.waitpid(child, 0)
    print(f"child_exit={os.waitstatus_to_exitcode(status)}", flush=True)
    print(f"parent_running={parent.is_running}", flush=True)
    parent.request_stop()
    print(f"parent_stopped={parent.wait(timeout=5)}", flush=True)
    check_initialization(returned)


REENTRANT_PLAN = None
REENTRANT_BINDINGS = None
REENTRANT_HARNESS = None
REJECTIONS = []


def profiling_reentry():
    def reject(operation, label):
        try:
            operation()
        except hs.errors.NotReadyError as error:
            token = error.token
        else:
            raise AssertionError("profiler admitted a nested native run")
        assert token == "RUNTIME_PROFILING_INITIALIZATION_IN_PROGRESS"
        REJECTIONS.append(label)

    reject(lambda: hs.run_async(REENTRANT_PLAN, bindings=REENTRANT_BINDINGS), "application")
    if REENTRANT_HARNESS is not None:
        reject(REENTRANT_HARNESS.run, "harness_run")
        reject(REENTRANT_HARNESS.run_async, "harness_run_async")
        reject(
            lambda: REENTRANT_HARNESS.run_controlled_clock(ControlledClockRun(tick_ns=1)),
            "harness_clock",
        )

    # join releases the GIL while Core's single initialization claim remains active.
    failures = []

    def concurrent_start():
        try:
            reject(lambda: hs.run_async(REENTRANT_PLAN), "concurrent")
        except BaseException as error:
            failures.append(error)

    contender = threading.Thread(target=concurrent_start, daemon=True)
    contender.start()
    contender.join(timeout=5)
    assert not contender.is_alive(), "concurrent start waited on profiler initialization"
    assert not failures, failures


def reentry():
    global REENTRANT_PLAN, REENTRANT_BINDINGS, REENTRANT_HARNESS
    REENTRANT_PLAN = plan("reentrant", Brief)
    REENTRANT_BINDINGS = hs.RunBindings()
    if os.environ.get("HOLOSCAN_RUNTIME_PROFILING_TEST_HARNESS") == "1":
        REENTRANT_HARNESS = make_harness()
    os.environ["HOLOSCAN_PROFILING_TEST_REENTER"] = "1"
    parent = hs.run_async(plan("outer", Tick))
    returned = time.monotonic_ns()
    try:
        expected = ["application"]
        if REENTRANT_HARNESS is not None:
            expected.extend(["harness_run", "harness_run_async", "harness_clock"])
        expected.append("concurrent")
        assert expected == REJECTIONS, REJECTIONS
        check_initialization(returned)
        # The rejected starts did not consume the binding set or the staged Harness input.
        session = hs.run_async(REENTRANT_PLAN, bindings=REENTRANT_BINDINGS)
        assert session.wait(timeout=5)
        assert session.termination is hs.RunTermination.STOPPED
        if REENTRANT_HARNESS is not None:
            assert REENTRANT_HARNESS.run().value("out") == 7
            REENTRANT_HARNESS.close()
    finally:
        parent.request_stop()
        assert parent.wait(timeout=5)


if MODE in ("run", "run_async"):
    application(MODE)
elif MODE in ("harness_run", "harness_run_async", "harness_clock"):
    harness_run(MODE)
elif MODE == "fork":
    fork_after_admission()
elif MODE == "reentry":
    reentry()
else:
    raise AssertionError(f"unknown probe mode: {MODE}")
