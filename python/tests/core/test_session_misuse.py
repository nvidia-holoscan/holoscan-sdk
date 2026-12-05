# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RunSession lifetime and misuse checks."""

import contextlib
import gc
import os
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time

import holoscan_test_support
import pytest

import holoscan as hs

STRUCTURED_FAILURE_SOURCE = "holoscan.test.StructuredFailureSource"


def running_plan(name):
    """Compile the long-running graph used by every RunSession misuse test."""
    graph = hs.Graph(name)
    source = graph.op("holoscan.test.CounterSource", "source", limit=1_000)
    sink = graph.op("holoscan.test.Sink", "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=4)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    return hs.compile(graph)


# REQ: PY-API-045
def test_session_without_with_cleans_up_and_double_stop_is_safe():
    # Key setup: Exercise destructor cleanup, bounded wait, and repeated stop on running sessions.
    #
    #   source --uint32--> sink
    holoscan_test_support._reset_pipeline_observation()
    bare_session = hs.run_async(running_plan("bare-session"))
    assert holoscan_test_support._wait_for_pipeline_observation(1, 5.0)
    del bare_session
    gc.collect()

    holoscan_test_support._reset_pipeline_observation()
    session = hs.run_async(running_plan("double-stop"))
    assert holoscan_test_support._wait_for_pipeline_observation(1, 5.0)
    progressed = threading.Event()

    def make_progress():
        time.sleep(0.01)
        progressed.set()

    worker = threading.Thread(target=make_progress)
    worker.start()
    assert session.wait(timeout=0.1) is False
    assert progressed.is_set()
    worker.join()
    session.request_stop()
    session.request_stop()

    # Key assertion: Repeated stop converges on one clean stopped terminal state.
    assert session.wait(timeout=5.0)
    assert session.termination is hs.RunTermination.STOPPED


# REQ: PY-API-045
def test_wait_rejects_invalid_timeout_values():
    # Key setup: Call bounded wait with negative and non-finite timeouts on a running session.
    #
    #   source --uint32--> sink
    session = hs.run_async(running_plan("invalid-timeout"))
    try:
        # Key assertion: Both invalid timeout shapes are rejected before waiting.
        with pytest.raises(ValueError, match="finite nonnegative"):
            session.wait(timeout=-1.0)
        with pytest.raises(ValueError, match="finite nonnegative"):
            session.wait(timeout=float("nan"))
    finally:
        session.request_stop()
        session.wait()


# REQ: PY-API-045
def test_context_manager_cleans_up_without_suppressing_exceptions():
    # Key setup: Raise an application exception inside an asynchronous session context.
    #
    #   source --uint32--> sink
    with (
        pytest.raises(RuntimeError, match="application failure"),
        hs.run_async(running_plan("context-exception")) as session,
    ):
        raise RuntimeError("application failure")

    # Key assertion: Cleanup stops the session without suppressing the application exception.
    assert session.termination is hs.RunTermination.STOPPED


# REQ: PY-API-045
def test_failed_session_exposes_structured_diagnostics_and_bounded_summary():
    # Key setup: Run a source whose compute callback raises one nested Core failure.
    #
    #   source
    graph = hs.Graph("structured-runtime-failure")
    graph.op(STRUCTURED_FAILURE_SOURCE, "source")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    session = hs.run(plan)

    # Key assertion: Runtime evidence remains typed while the report uses Core's bounded formatter.
    assert session.termination is hs.RunTermination.FAILED
    diagnostic = next(
        row for row in session.diagnostics if row.token == "RUNTIME_OPERATOR_CALLBACK_FAILED"
    )
    assert diagnostic.detail.operation is hs.diagnostics.DiagnosticOperation.COMPUTE
    assert diagnostic.detail.role is hs.diagnostics.DiagnosticFailureRole.PRIMARY
    assert diagnostic.detail.operator_path == "source"
    assert diagnostic.detail.error.code is hs.errors.ErrorCode.INVALID_ARGUMENT
    assert diagnostic.detail.error.message == "primary runtime failure"
    assert len(diagnostic.detail.causes) == 1
    assert diagnostic.detail.causes[0].code is hs.errors.ErrorCode.NOT_FOUND
    assert diagnostic.detail.causes[0].message == "nested runtime cause"
    assert "diagnostic_index=0" in session.summary()
    assert "RUNTIME_OPERATOR_CALLBACK_FAILED" in session.summary()


# REQ: PY-API-045
def test_blocking_run_processes_python_interrupts():
    # Key setup: Interrupt a subprocess while its main thread waits in hs.run().
    script = textwrap.dedent(
        """
        import holoscan_test_support
        import holoscan as hs

        graph = hs.Graph("interruptible-run")
        source = graph.op(
            "holoscan.test.CounterSource", "source", limit=1_000_000
        )
        sink = graph.op("holoscan.test.Sink", "sink")
        graph.add_flow(source.out, sink["in"], queue_depth=4)
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        try:
            print("READY", flush=True)
            hs.run(plan)
        except KeyboardInterrupt:
            print("INTERRUPTED", flush=True)
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "READY"
    os.kill(process.pid, signal.SIGINT)
    stdout, stderr = process.communicate(timeout=10)

    # Key assertion: Polling reacquires the GIL and turns SIGINT into KeyboardInterrupt.
    assert process.returncode == 0, stderr
    assert "INTERRUPTED" in stdout


# REQ: PY-API-051
def test_interpreter_exit_stops_sessions_python_still_owns():
    # Key setup: Exit the interpreter while a still-referenced session runs a hosted callback every
    # millisecond. The script's own atexit hook is registered before holoscan is imported, so it
    # runs after holoscan's exit hooks: it reports the session's state, then runs one more graph
    # whose hosted callbacks start only after the exit drain.
    script = textwrap.dedent(
        """
        import atexit
        import time

        def report():
            print(f"stopped={not SESSION.is_running}", flush=True)
            late_plan = hs.compile(late_graph)
            assert late_plan.ok
            try:
                hs.run(late_plan)
            except hs.HoloscanError as error:
                assert error.token == "PYTHON_RUN_ADMISSION_CLOSED", error
                print("late_admission_closed", flush=True)
            else:
                raise AssertionError("late application run was admitted")

        atexit.register(report)

        import holoscan as hs

        class Tick(hs.Operator):
            calls = 0

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                type(self).calls += 1

        graph = hs.Graph("running-at-exit", default_clock=hs.RealtimeClock)
        graph.op(Tick, "tick")
        late_graph = hs.Graph("started-after-exit-drain", default_clock=hs.RealtimeClock)
        late_graph.op(Tick, "tick")
        SESSION = hs.run_async(hs.compile(graph))
        while Tick.calls < 20:
            time.sleep(0.001)
        print("running", flush=True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    # Key assertion: The exit drain stops and joins the running session before finalization, and a
    # later run admission fails before any new Runtime callback can enter Python.
    assert completed.returncode == 0, completed.stderr
    assert "terminate called" not in completed.stderr
    assert "running" in completed.stdout
    assert "stopped=True" in completed.stdout
    assert "late_admission_closed" in completed.stdout
    assert "Exception ignored in atexit callback" not in completed.stderr


# REQ: PY-API-051
@pytest.mark.parametrize("mode", ["blocking", "asynchronous"])
def test_interpreter_exit_rejects_late_operator_reconstruction(mode):
    # Key setup: Compile a hosted graph on the main thread after the SDK exit hooks, then run it
    # synchronously or return from the hook with its asynchronous session still referenced.
    script = textwrap.dedent(
        """
        import atexit
        import threading

        main_thread = threading.get_native_id()
        phase = "initial"
        constructors = []

        def late_run():
            global phase
            phase = "late"
            graph = hs.Graph("late-reconstruction", default_clock=hs.RealtimeClock)
            graph.op(Tick, "tick")
            plan = hs.compile(graph)
            assert plan.ok
            assert any(tid == main_thread for tid in constructors)
            before = len(constructors)
            try:
                (hs.run if MODE == "blocking" else hs.run_async)(plan)
            except hs.HoloscanError as error:
                assert error.token == "PYTHON_RUN_ADMISSION_CLOSED", error
            else:
                raise AssertionError("late application run was admitted")
            assert constructors[before:] == []
            print("late_reconstruction_rejected", flush=True)

        atexit.register(late_run)
        import holoscan as hs

        class Tick(hs.Operator):
            def __init__(self):
                thread = threading.get_native_id()
                constructors.append(thread)
                if phase == "late" and thread != main_thread:
                    print("LATE_WORKER_CONSTRUCTOR", flush=True)

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                context.request_stop()

        """
    ).replace("MODE", repr(mode))
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    # Key assertion: Main-thread reconstruction works, but a late Runtime constructor never runs.
    # Both entry points reject at the closed process admission boundary, before a worker exists.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "LATE_WORKER_CONSTRUCTOR" not in completed.stdout
    assert "late_reconstruction_rejected" in completed.stdout, completed.stdout + completed.stderr
    assert "Exception ignored in atexit callback" not in completed.stderr


# REQ: PY-API-042
@pytest.mark.parametrize("mode", ["reconstruction", "callback"])
def test_direct_late_native_entry_guard_precedes_gil_acquisition(mode):
    # Deliberately mark only the native-entry boundary, leaving process run admission open.
    # The private irreversible mark is confined to this subprocess; ordinary exit ordering is
    # covered separately with real TLS finalizers and full application joins.
    script = textwrap.dedent(
        """
        import threading
        import holoscan as hs
        from native_session_test_support import mark_native_entry_closed

        entered = threading.Event()
        release = threading.Event()
        constructors = []
        computes = []

        class Probe(hs.Operator):
            def __init__(self):
                constructors.append(threading.get_native_id())

            def setup(self, spec):
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def arm(self, context):
                entered.set()
                assert release.wait(10)

            def compute(self, context):
                computes.append(True)
                context.request_stop()

        def plan(name):
            graph = hs.Graph(name, default_clock=hs.RealtimeClock)
            graph.op(Probe, "probe")
            compiled = hs.compile(graph)
            assert compiled.ok
            return compiled

        original = plan("before-mark")
        if MODE == "callback":
            session = hs.run_async(original)
            assert entered.wait(5)
        mark_native_entry_closed()
        try:
            # Main and Python-created threads may still author/reconstruct compile probes.
            plan("main-after-mark")
            authored = []
            def author():
                authored.append(plan("python-thread-after-mark").ok)
            thread = threading.Thread(target=author)
            thread.start()
            thread.join(5)
            assert not thread.is_alive()
            assert authored == [True]
            before = len(constructors)
            if MODE == "reconstruction":
                session = hs.run_async(original)
            release.set()
            assert session.wait(timeout=10)
            assert session.termination is hs.RunTermination.FAILED
            assert "PYTHON_INTERPRETER_UNAVAILABLE" in session.summary(), session.summary()
            assert constructors[before:] == []
            assert computes == []
            print("DIRECT_NATIVE_ENTRY_REJECTED", flush=True)
        finally:
            release.set()
            if "session" in globals():
                session.request_stop()
                session.wait()
        """
    ).replace("MODE", repr(mode))
    # This source-tree-only helper is never installed in the production package/wheel.
    script = f"import sys\nsys.path.insert(0, {os.path.dirname(__file__)!r})\n" + script
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "DIRECT_NATIVE_ENTRY_REJECTED" in completed.stdout, completed.stdout + completed.stderr
    assert "terminate called" not in completed.stderr


def drain_seconds(stdout):
    """Return the exit drain duration printed by the subprocess scripts below."""
    lines = [line for line in stdout.splitlines() if line.startswith("drain=")]
    assert len(lines) == 1, stdout
    return float(lines[0].removeprefix("drain="))


# REQ: PY-API-051
# REQ: PY-OP-016
# REQ: PY-API-046
def test_interpreter_exit_fully_joins_owned_and_abandoned_sessions_past_five_seconds():
    # The parent controls release independently of Python finalization. Both admitted callbacks
    # remain blocked beyond the old shared five-second deadline; only the harness has a watchdog.
    script = textwrap.dedent(
        """
        import atexit
        import gc
        import os
        import sys
        import threading
        import weakref

        gate, ready = map(int, sys.argv[1:])
        released = []
        tls_released = []
        instances = []

        def finish():
            gc.collect()
            assert sorted(released) == ["abandoned", "owned"], released
            assert sorted(tls_released) == ["abandoned", "owned"], tls_released
            assert all(instance() is None for instance in instances)
            assert not SESSION.is_running
            print("FULL_JOIN_AND_ROOT_RELEASE", flush=True)

        atexit.register(finish)
        import holoscan as hs

        entered = threading.Event()
        abandoned = threading.Event()
        local = threading.local()
        HOLDER = []

        class ThreadRoot:
            def __init__(self, name):
                self.name = name
            def __del__(self):
                tls_released.append(self.name)

        class Outlast(hs.Operator):
            name = "abandoned"

            def setup(self, spec):
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                instances.append(weakref.ref(self))
                local.root = ThreadRoot(self.name)
                entered.set()
                assert os.read(gate, 1) == b"G"
                assert context.stop_requested

            def release(self, context):
                released.append(self.name)

        class Abandon(Outlast):
            name = "owned"

            def compute(self, context):
                assert entered.wait(10)
                HOLDER.clear()  # Runtime callback destruction transfers this run to the reaper.
                abandoned.set()
                super().compute(context)

        def plan(name, operator):
            graph = hs.Graph(name, default_clock=hs.RealtimeClock)
            graph.op(operator, "op")
            return hs.compile(graph)

        HOLDER.append(hs.run_async(plan("abandoned-at-exit", Outlast)))
        SESSION = hs.run_async(plan("owned-at-exit", Abandon))
        assert abandoned.wait(10)
        atexit.register(lambda: os.write(ready, b"D"))
        """
    )
    gate_read, gate_write = os.pipe()
    ready_read, ready_write = os.pipe()
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(gate_read), str(ready_write)],
        pass_fds=(gate_read, ready_write),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    os.close(gate_read)
    os.close(ready_write)
    try:
        assert select.select([ready_read], [], [], 20)[0], "exit hook was not reached"
        assert os.read(ready_read, 1) == b"D"
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=5.5)
        # Wait for the native report while both compute callbacks remain held. The extra bound
        # is a harness watchdog; scheduling delay cannot turn an early gate release into a pass.
        assert process.stderr is not None
        prefix = bytearray()
        report_deadline = time.monotonic() + 10
        expected_graphs = ("graph=abandoned-at-exit", "graph=owned-at-exit")
        while not all(label in prefix.decode() for label in expected_graphs):
            remaining = report_deadline - time.monotonic()
            if remaining <= 0 or not select.select([process.stderr], [], [], remaining)[0]:
                break
            chunk = os.read(process.stderr.fileno(), 65536)
            if not chunk:
                break
            prefix.extend(chunk)
        os.write(gate_write, b"GG")
        stdout, stderr = process.communicate(timeout=20)
        stderr = prefix.decode() + stderr
        assert process.returncode == 0, stdout + stderr
        assert "FULL_JOIN_AND_ROOT_RELEASE" in stdout, stdout + stderr
        progress = [
            line for line in stderr.splitlines() if "PYTHON_RUN_SESSION_EXIT_PROGRESS" in line
        ]
        assert progress, "missing native progress while full joins remained held: " + stderr
        for graph_label in expected_graphs:
            rows = [line for line in progress if graph_label in line]
            assert rows, progress
            assert all(
                "join pending; no active tracked lifecycle/provider stage" in row for row in rows
            )
        assert len({int(line.split("run=", 1)[1].split()[0]) for line in progress}) == 2
        assert "Exception ignored in atexit callback" not in stderr
        assert "terminate called" not in stderr
    finally:
        with contextlib.suppress(BrokenPipeError):
            os.write(gate_write, b"GG")
        if process.poll() is None:
            try:
                process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
        os.close(gate_write)
        os.close(ready_read)


# REQ: PY-API-051
def test_interpreter_exit_drain_lets_a_callback_release_its_own_session():
    # Key setup: A hosted callback blocks until the exit drain starts, gives the drain time to begin
    # waiting for its session, then drops the last reference to that session. A second session
    # ticks every millisecond, so its callbacks need the GIL while the first one is released.
    script = textwrap.dedent(
        """
        import atexit
        import threading
        import time

        marks = {}

        def finish():
            print(f"drain={time.monotonic() - marks['start']:.2f}", flush=True)
            print(f"released={released.is_set()}", flush=True)
            print(f"other_stopped={not OTHER.is_running}", flush=True)

        atexit.register(finish)

        import holoscan as hs

        drain_started = threading.Event()
        released = threading.Event()
        HOLDER = []

        class ReleaseOwnSession(hs.Operator):
            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                if released.is_set():
                    return
                drain_started.wait(20)
                time.sleep(0.5)  # the drain is now waiting for this session
                HOLDER.clear()
                released.set()

        class Tick(hs.Operator):
            calls = 0

            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                type(self).calls += 1

        def plan(name, operator):
            graph = hs.Graph(name, default_clock=hs.RealtimeClock)
            graph.op(operator, "op")
            return hs.compile(graph)

        HOLDER.append(hs.run_async(plan("released-in-callback", ReleaseOwnSession)))
        OTHER = hs.run_async(plan("ticking", Tick))
        while Tick.calls < 20:
            time.sleep(0.001)

        def start():
            marks["start"] = time.monotonic()
            drain_started.set()

        atexit.register(start)
        print("ready", flush=True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    # Key assertion: The callback releases its session without waiting for the drain, and both
    # sessions stop and fully join without a registry-lock/GIL deadlock. The assertion is a
    # harness responsiveness bound, not a product shutdown deadline.
    assert completed.returncode == 0, completed.stderr
    assert "terminate called" not in completed.stderr
    assert "ready" in completed.stdout
    assert "released=True" in completed.stdout
    assert "other_stopped=True" in completed.stdout
    assert drain_seconds(completed.stdout) < 3.0, completed.stdout


# REQ: PY-API-051
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_fork_with_a_live_session_leaves_the_child_usable():
    # The native registry test deterministically holds its actual mutex across fork. This public
    # integration test destroys an inherited front, runs a child-owned session, and exits normally
    # through holoscan's drain while the parent's live session remains usable.
    script = textwrap.dedent(
        """
        import os
        import signal
        import sys
        import threading
        import warnings

        import holoscan as hs

        warnings.simplefilter("ignore", DeprecationWarning)  # fork() with threads running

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
                type(self).calls += 1
                if type(self).calls == 3:
                    context.request_stop()

        def plan(name, operator):
            graph = hs.Graph(name, default_clock=hs.RealtimeClock)
            graph.op(operator, "op")
            return hs.compile(graph)

        PARENT = hs.run_async(plan("parent", Tick))
        child_plan = plan("child", Brief)
        child = os.fork()
        if child == 0:
            signal.alarm(20)
            try:
                PARENT.is_joined
            except hs.errors.InvalidArgumentError as error:
                assert error.token == "PYTHON_RUN_SESSION_FORKED_PROCESS"
                print("inherited_joined_rejected=True", flush=True)
            else:
                raise AssertionError("inherited is_joined getter was admitted")
            del PARENT  # inherited: released without touching the registry
            session = hs.run(child_plan)
            print(f"child_ran={session.termination is hs.RunTermination.STOPPED}", flush=True)
            del session
            sys.exit(0)
        _, status = os.waitpid(child, 0)
        print(f"child_exit={os.waitstatus_to_exitcode(status)}", flush=True)
        print(f"parent_running={PARENT.is_running}", flush=True)
        PARENT.request_stop()
        print(f"parent_stopped={PARENT.wait(timeout=5)}", flush=True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    # Key assertion: The child creates, destroys, and drains sessions normally, and the parent's
    # session is unaffected.
    assert completed.returncode == 0, completed.stderr
    assert "inherited_joined_rejected=True" in completed.stdout, completed.stderr
    assert "child_ran=True" in completed.stdout, completed.stderr
    assert "child_exit=0" in completed.stdout, completed.stdout
    assert "parent_running=True" in completed.stdout
    assert "parent_stopped=True" in completed.stdout
