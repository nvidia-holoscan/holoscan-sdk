# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-finalization admission is distinct from ordinary reusable-session cleanup."""

import os
import signal
import subprocess
import sys
import textwrap


# REQ: PY-API-051
def test_exit_handler_drains_live_runs_and_closes_existing_and_fresh_plan_admission():
    script = textwrap.dedent(
        """
        import atexit
        import threading

        def after_holoscan_exit():
            assert released.is_set(), "live run escaped the Holoscan exit fence"
            rejected = []
            for candidate in (plan, make_plan("fresh-after-exit")):
                try:
                    unexpected = hs.run_async(candidate)
                except hs.HoloscanError as error:
                    rejected.append(error.token)
                else:
                    unexpected.request_stop()
                    unexpected.wait()
                    raise AssertionError("run admission reopened after interpreter boundary")
            assert len(rejected) == 2
            print("EXIT_FENCE_DRAINED_AND_CLOSED", flush=True)

        # atexit runs in reverse order: Holoscan's subsequently registered hook must run first.
        atexit.register(after_holoscan_exit)
        import holoscan as hs
        started = threading.Event()
        released = threading.Event()

        class Probe(hs.Operator):
            def setup(self, spec):
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                started.set()

            def release(self, context):
                released.set()

        def make_plan(name):
            graph = hs.Graph(name)
            graph.op(Probe, "probe")
            graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
            plan = hs.compile(graph)
            assert plan.ok
            return plan

        plan = make_plan("live-at-interpreter-exit")
        session = hs.run_async(plan)
        assert started.wait(5)
        print("RUN_STARTED", flush=True)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "RUN_STARTED" in result.stdout
    assert "EXIT_FENCE_DRAINED_AND_CLOSED" in result.stdout, result.stderr
    assert "Exception ignored in atexit callback" not in result.stderr


# REQ: PY-API-051
def test_fork_child_discards_and_finalizes_without_joining_parent_runs():
    script = textwrap.dedent(
        """
        import atexit
        import gc
        import os
        import threading
        import holoscan as hs

        started = threading.Event()
        released = threading.Event()
        class Probe(hs.Operator):
            def setup(self, spec):
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")
            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))
            def compute(self, context):
                started.set()
            def release(self, context):
                released.set()

        graph = hs.Graph("fork-parent-run")
        graph.op(Probe, "probe")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        session = hs.run_async(plan)
        assert started.wait(5)
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(reader)
            try:
                del session
                gc.collect()
                atexit._run_exitfuncs()
                assert not released.is_set(), "child released inherited parent run"
                os.write(writer, b"CHILD_SAFE")
                os._exit(0)
            except BaseException as error:
                os.write(writer, repr(error).encode())
                os._exit(2)
        os.close(writer)
        try:
            evidence = os.read(reader, 4096)
            _, status = os.waitpid(child, 0)
            assert status == 0, evidence
            assert evidence == b"CHILD_SAFE", evidence
            assert session.is_running
        finally:
            session.request_stop()
            session.wait()
            os.close(reader)
        assert released.is_set()
        print("FORK_PARENT_PRESERVED", flush=True)
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    assert process.returncode == 0, stderr
    assert "FORK_PARENT_PRESERVED" in stdout, stderr
