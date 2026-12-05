# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-process logger initialization and actual console-mutex fork regression."""

import os
import signal
import sys
import threading
import warnings

import holoscan as hs
from holoscan._core import (
    _test_configure_logger,
    _test_emit_logger,
    _test_hold_logger_sink_until_fork,
    _test_logger_fork_snapshot,
)

MODE = sys.argv[1]
COMPUTES = []
if MODE.startswith("harness_"):
    from holoscan.testing import ControlledClockRun, OperatorTestHarness, sample_at


class Tick(hs.Operator):
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

    def compute(self, context):
        pass


class Brief(Tick):
    calls = 0

    def compute(self, context):
        COMPUTES.append(_test_logger_fork_snapshot())
        type(self).calls += 1
        if type(self).calls == 3:
            context.request_stop()


def plan(name, operator):
    graph = hs.Graph(name, default_clock=hs.RealtimeClock)
    graph.op(operator, "op")
    return hs.compile(graph)


def check_warmup():
    state = _test_logger_fork_snapshot()
    assert state["initialized"] == 1, state
    assert state["initialized_on_caller"], state
    assert state["prepared"], state
    for observed in COMPUTES:
        assert observed["initialized"] == 1, observed
        assert observed["prepared"], observed
        assert not observed["initialized_on_caller"], observed


def application(mode):
    compiled = plan("logging", Brief)
    if mode == "configured":
        os.environ.pop("HOLOSCAN_LOG_LEVEL", None)
        os.environ.pop("HOLOSCAN_LOG_FORMAT", None)
        _test_configure_logger("logger-test %v")
        before = _test_logger_fork_snapshot()
        assert before["level"] == 2, before
        assert before["pattern"] == "logger-test %v", before
    else:
        assert _test_logger_fork_snapshot()["initialized"] == 0
    session = hs.run_async(compiled) if mode == "run_async" else hs.run(compiled)
    assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.STOPPED
    assert Brief.calls == 3
    check_warmup()
    if mode == "configured":
        after = _test_logger_fork_snapshot()
        for key in ("level", "pattern", "level_set_by_user", "pattern_set_by_user"):
            assert after[key] == before[key], (key, before, after)


def harness(mode):
    class Echo(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        out = hs.Output("out", hs.payload.uint32)

        def compute(self, context):
            COMPUTES.append(_test_logger_fork_snapshot())
            self.out.emit(self.inp.receive_data())

    class ClockEcho(Echo):
        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnClock(period=hs.time.ms(1)))
                .input(self.inp, hs.LatestWithin(max_age=hs.time.ms(100)))
                .on_missing(self.inp, hs.Skip())
            )

    with OperatorTestHarness(ClockEcho if mode == "harness_clock" else Echo) as fixture:
        if mode == "harness_clock":
            fixture.push_samples("in", [sample_at(7, capture_timestamp_ns=0)])
        else:
            fixture.push("in", 7)
        assert _test_logger_fork_snapshot()["initialized"] == 0
        if mode == "harness_run_async":
            result = fixture.run_async().finish()
        elif mode == "harness_clock":
            result = fixture.run_controlled_clock(ControlledClockRun(tick_ns=1_000_000))
        else:
            result = fixture.run()
        assert result.ok
        assert result.value("out") == 7
    assert COMPUTES
    check_warmup()


def held_sink():
    warnings.simplefilter("ignore", DeprecationWarning)
    parent = hs.run_async(plan("logging_parent", Tick))
    child_plan = plan("logging_child", Brief)
    check_warmup()
    held = threading.Event()
    outcomes = []

    def hold_sink():
        try:
            outcomes.append(_test_hold_logger_sink_until_fork(10, held))
        except BaseException as error:
            outcomes.append(error)

    holder = threading.Thread(target=hold_sink)
    holder.start()
    assert held.wait(5)
    child = os.fork()
    if child == 0:
        signal.alarm(20)
        try:
            _ = parent.is_joined
        except hs.errors.InvalidArgumentError as error:
            token = error.token
        else:
            raise AssertionError("inherited run admitted in fork child")
        assert token == "PYTHON_RUN_SESSION_FORKED_PROCESS"
        del parent
        _test_emit_logger("logger_child_alive")
        session = hs.run(child_plan)
        assert session.termination is hs.RunTermination.STOPPED
        del session
        sys.exit(0)
    holder.join(timeout=15)
    assert not holder.is_alive()
    assert outcomes == [True], outcomes
    print("sink_released_after_prepare=True", flush=True)
    _, status = os.waitpid(child, 0)
    code = os.waitstatus_to_exitcode(status)
    print(f"child_exit={code}", flush=True)
    assert code == 0
    _test_emit_logger("logger_parent_alive")
    assert parent.is_running
    parent.request_stop()
    assert parent.wait(timeout=5)


if MODE.startswith("harness_"):
    harness(MODE)
elif MODE == "held_sink":
    held_sink()
else:
    application(MODE)
print("logging_checked=True", flush=True)
