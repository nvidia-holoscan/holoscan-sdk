# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native FD capture, hosted lifecycle and Python owner lifetime contracts."""

import fcntl
import gc
import os
import socket
import subprocess
import sys
import weakref

import pytest

import holoscan as hs
from holoscan import readiness


@pytest.mark.parametrize(
    ("current", "retired"),
    [
        ("FDHangupPolicy", "FdHangupPolicy"),
        ("FDReadinessOptions", "FdReadinessOptions"),
        ("FDReadinessBinding", "FdReadinessBinding"),
    ],
)
# REQ: PY-API-018
def test_public_fd_acronyms_have_one_canonical_spelling(current, retired):
    assert hasattr(readiness, current)
    assert current in readiness.__all__
    assert not hasattr(readiness, retired)
    assert retired not in readiness.__all__


# REQ: PY-API-018
def test_fd_options_accept_explicit_hangup_keyword():
    options = readiness.FDReadinessOptions(hangup=readiness.FDHangupPolicy.FAIL)
    assert options.hangup is readiness.FDHangupPolicy.FAIL
    assert readiness.FDReadinessOptions().hangup is readiness.FDHangupPolicy.READABLE
    assert (
        readiness.FDReadinessOptions().consumption
        is readiness.FDConsumptionPolicy.NONBLOCKING_DESCRIPTOR
    )


# REQ: OPERATOR-089
def test_default_capture_rejects_blocking_descriptor_without_changing_flags():
    read, write = os.pipe2(os.O_CLOEXEC)
    try:
        _plan, source, _reader = reader_plan(read)
        flags = fcntl.fcntl(read, fcntl.F_GETFL)
        with (
            hs.RunBindings() as bindings,
            pytest.raises(hs.HoloscanError, match="FD_NONBLOCK_REQUIRED"),
        ):
            readiness.bind_fd(bindings, source, fd=read)
        assert fcntl.fcntl(read, fcntl.F_GETFL) == flags
    finally:
        os.close(read)
        os.close(write)


# REQ: OPERATOR-089
def test_advanced_consumption_uses_nonblocking_socket_operations_in_compute():
    left, right = socket.socketpair()
    with left, right:
        flags = fcntl.fcntl(left.fileno(), fcntl.F_GETFL)
        assert not flags & os.O_NONBLOCK
        records = []

        class Reader(hs.Operator):
            ready = hs.ReadableSource("ready")

            def __init__(self):
                self.binding = readiness.FDReadinessBinding(
                    readiness.FDReadinessOptions(
                        consumption=readiness.FDConsumptionPolicy.NONBLOCKING_OPERATIONS
                    )
                )

            def setup(self, spec):
                spec.readable_source(self.ready)
                self.binding.declare(spec, self.ready)

            def contract(self):
                return hs.Contract().trigger(hs.OnReadable(self.ready))

            def compute(self, ctx):
                records.append(left.recv(1, socket.MSG_DONTWAIT))
                with pytest.raises(BlockingIOError):
                    left.recv(1, socket.MSG_DONTWAIT)
                ctx.request_completion()

        graph = hs.Graph("advanced-fd")
        op = graph.op(Reader, "reader")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        with hs.RunBindings() as bindings:
            readiness.bind_fd(
                bindings, hs.select_source(op, "ready", source_type=hs.ReadableSource), fd=left
            )
            right.send(b"a", socket.MSG_DONTWAIT)
            with hs.run_async(plan, bindings=bindings) as session:
                assert session.wait(timeout=5)
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert records == [b"a"]
        assert fcntl.fcntl(left.fileno(), fcntl.F_GETFL) == flags


# REQ: OPERATOR-089
def test_caught_blocking_capture_error_poisons_arm_before_start():
    read, write = os.pipe2(os.O_CLOEXEC)
    starts = []
    caught = []
    try:

        class Reader(hs.Operator):
            ready = hs.ReadableSource("ready")

            def __init__(self):
                self.binding = readiness.FDReadinessBinding()

            def setup(self, spec):
                spec.readable_source(self.ready)
                self.binding.declare(spec, self.ready, supply=hs.BindingSupply.OPERATOR)
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

            def arm(self, ctx):
                try:
                    self.binding.bind(ctx, fd=read)
                except hs.HoloscanError as error:
                    caught.append(str(error))

            def start(self):
                starts.append(True)

            def contract(self):
                return hs.Contract().trigger(hs.OnReadable(self.ready))

            def compute(self, ctx):
                ctx.request_completion()

        graph = hs.Graph("poisoned-blocking-arm")
        graph.op(Reader, "reader")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        os.write(write, b"a")
        with hs.run_async(plan) as session:
            assert session.wait(timeout=5)
        assert session.termination is hs.RunTermination.FAILED
        assert starts == []
        assert len(caught) == 1
        assert "FD_NONBLOCK_REQUIRED" in caught[0]
    finally:
        os.close(read)
        os.close(write)


class Handle:
    def __init__(self, fd):
        self.fd = fd
        self.calls = 0

    def fileno(self):
        self.calls += 1
        return self.fd


def reader_plan(fd):
    class Reader(hs.Operator):
        ready = hs.ReadableSource("ready")
        origins = []
        records = []

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            type(self).origins.append(ctx.binding_origin(self.ready))

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            type(self).records.append(os.read(fd, 1))
            ctx.request_completion()

    graph = hs.Graph("external-fd")
    op = graph.op(Reader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan, hs.select_source(op, "ready", source_type=hs.ReadableSource), Reader


# REQ: OPERATOR-077
# REQ: OPERATOR-089
def test_external_fd_retains_direct_owner_until_join_and_calls_fileno_once():
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        plan, source, reader = reader_plan(read)
        for _ in range(2):
            owner = Handle(read)
            owner_ref = weakref.ref(owner)
            flags = fcntl.fcntl(read, fcntl.F_GETFL)
            with hs.RunBindings() as bindings:
                readiness.bind_fd(bindings, source, fd=owner)
                assert owner.calls == 1
                del owner
                gc.collect()
                assert owner_ref() is not None
                with hs.run_async(plan, bindings=bindings) as session:
                    bindings.close()  # Transferred state belongs to the run.
                    assert owner_ref() is not None
                    assert os.write(write, b"x") == 1
                    assert session.wait(timeout=5)
                    session.wait()
                assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
            gc.collect()
            assert owner_ref() is None
            assert fcntl.fcntl(read, fcntl.F_GETFL) == flags
        assert reader.records == [b"x", b"x"]
        assert reader.origins == [hs.BindingOrigin.EXTERNAL, hs.BindingOrigin.EXTERNAL]
    finally:
        os.close(read)
        os.close(write)


# REQ: OPERATOR-094
def test_fd_is_captured_before_original_descriptor_reuse():
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    other_read, other_write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    compute_read = os.dup(read)
    try:
        plan, source, reader = reader_plan(compute_read)
        bindings = hs.RunBindings()
        readiness.bind_fd(bindings, source, fd=read)
        os.dup2(other_read, read)
        with hs.run_async(plan, bindings=bindings) as session:
            assert os.write(write, b"a") == 1
            assert session.wait(timeout=5)
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert reader.records == [b"a"]
        with pytest.raises(BlockingIOError):
            os.read(read, 1)
    finally:
        for fd in (read, write, other_read, other_write, compute_read):
            os.close(fd)


# REQ: OPERATOR-094
@pytest.mark.parametrize("value", [True, False, -1, 1.5, None, object(), 2**100])
def test_invalid_fd_input_does_not_consume_the_staging_set(value):
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        _, source, _ = reader_plan(read)
        with hs.RunBindings() as bindings:
            with pytest.raises((TypeError, hs.HoloscanError)):
                readiness.bind_fd(bindings, source, fd=value)
            readiness.bind_fd(bindings, source, fd=read)
    finally:
        os.close(read)
        os.close(write)


# REQ: OPERATOR-094
def test_failed_fileno_and_duplicate_staging_do_not_retain_owners():
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        _, source, _ = reader_plan(read)
        with hs.RunBindings() as bindings:
            for fd in (True, 1.5, -1):
                owner = Handle(fd)
                reference = weakref.ref(owner)
                with pytest.raises((TypeError, hs.HoloscanError)):
                    readiness.bind_fd(bindings, source, fd=owner)
                assert owner.calls == 1
                del owner
                assert reference() is None
            readiness.bind_fd(bindings, source, fd=read)
            owner = Handle(read)
            reference = weakref.ref(owner)
            with pytest.raises(hs.HoloscanError, match="BINDING_DUPLICATE_SOURCE"):
                readiness.bind_fd(bindings, source, fd=owner)
            del owner
            assert reference() is None
        with pytest.raises(hs.errors.ClosedError):
            readiness.bind_fd(bindings, source, fd=read)
    finally:
        os.close(read)
        os.close(write)


# REQ: OPERATOR-089
def test_operator_arm_capture_and_expired_borrowed_views():
    saved = []
    records = []

    class PipeReader(hs.Operator):
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()
            self.read = self.write = None

        def setup(self, spec):
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready, supply=hs.BindingSupply.OPERATOR)
            for stage, name in (
                (hs.lifecycle.LifecycleStage.CONFIGURE, "configure"),
                (hs.lifecycle.LifecycleStage.ARM, "arm"),
                (hs.lifecycle.LifecycleStage.RELEASE, "release"),
            ):
                spec.lifecycle().stage(stage, name)
            saved.append((spec, self.ready))

        def configure(self, ctx):
            assert ctx.binding_origin(self.ready) is hs.BindingOrigin.OPERATOR
            self.read, self.write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

        def arm(self, ctx):
            self.binding.bind(ctx, fd=self.read)
            saved.append((ctx, self.binding))

        def start(self):
            assert os.write(self.write, b"abc") == 3

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            records.append(os.read(self.read, 1))
            if len(records) == 3:
                ctx.request_completion()

        def release(self, context):
            for fd in (self.read, self.write):
                if fd is not None:
                    os.close(fd)

    graph = hs.Graph("operator-fd")
    graph.op(PipeReader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert records == [b"a", b"b", b"c"]
    spec, source = saved[0]
    with pytest.raises(hs.errors.NotReadyError, match="OPERATOR_SPEC_EXPIRED"):
        readiness.FDReadinessBinding().declare(spec, source)
    ctx, binding = saved[-1]
    with pytest.raises(hs.errors.NotReadyError, match="LIFECYCLE_CONTEXT_EXPIRED"):
        binding.bind(ctx, fd=0)


# REQ: OPERATOR-089
def test_caught_python_conversion_failure_still_poison_arm_transaction():
    starts = []

    class BadArm(hs.Operator):
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready, supply=hs.BindingSupply.OPERATOR)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def arm(self, ctx):
            with pytest.raises(TypeError):
                self.binding.bind(ctx, fd=True)

        def start(self):
            starts.append(True)

        def compute(self, context):
            raise AssertionError("A failed attachment reached compute")

    graph = hs.Graph("failed-fd-conversion")
    graph.op(BadArm, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.FAILED
    assert starts == []


# REQ: OPERATOR-094
def test_fileno_attribute_is_resolved_once_and_closed_staging_releases_owner():
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    class Descriptor:
        lookups = 0
        calls = 0

        @property
        def fileno(self):
            self.lookups += 1

            def value():
                self.calls += 1
                return read

            return value

    try:
        _, source, _ = reader_plan(read)
        owner = Descriptor()
        reference = weakref.ref(owner)
        with hs.RunBindings() as bindings:
            readiness.bind_fd(bindings, source, fd=owner)
            assert (owner.lookups, owner.calls) == (1, 1)
            del owner
            assert reference() is not None
        assert reference() is None
        bindings.close()
        assert fcntl.fcntl(read, fcntl.F_GETFD) >= 0
    finally:
        os.close(read)
        os.close(write)


# REQ: PY-API-052
@pytest.mark.parametrize("first", ["attribute", "direct"])
def test_bundled_module_identity_and_lazy_core_import(first):
    script = f"""
import importlib, sys
import holoscan
assert 'holoscan.readiness._readiness' not in sys.modules
first = (holoscan.readiness if {first!r} == 'attribute' else
         importlib.import_module('holoscan.readiness'))
canonical = importlib.import_module('holoscan.readiness')
assert first is canonical is holoscan.readiness
assert canonical.__name__ == 'holoscan.readiness'
native = importlib.import_module('holoscan.readiness._readiness')
assert canonical.bind_fd is native.bind_fd
assert 'holoscan_readiness' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


# REQ: OPERATOR-089
@pytest.mark.parametrize("wrong_stage", [False, True])
@pytest.mark.parametrize("throws", [False, True])
def test_inactive_fd_admission_precedes_python_fileno(wrong_stage, throws):
    errors = []
    computes = []

    class CountedHandle:
        calls = 0

        def fileno(self):
            self.calls += 1
            if throws:
                raise RuntimeError("inactive fileno must not execute")
            return -1

    owner = CountedHandle()

    class Clocked(hs.Operator):
        unused = hs.ReadableSource("unused")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.readable_source(self.unused, capacity=1)
            self.binding.declare(spec, self.unused, supply=hs.BindingSupply.OPERATOR)
            stage = (
                hs.lifecycle.LifecycleStage.CONFIGURE
                if wrong_stage
                else hs.lifecycle.LifecycleStage.ARM
            )
            spec.lifecycle().stage(stage, "attach")

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def attach(self, ctx):
            try:
                self.binding.bind(ctx, fd=owner)
            except Exception as error:
                errors.append(error)

        def compute(self, ctx):
            computes.append(True)
            ctx.request_completion()

    graph = hs.Graph("inactive-python-fd")
    graph.op(Clocked, "clocked")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert owner.calls == 0
    if wrong_stage:
        assert len(errors) == 1, errors
        assert isinstance(errors[0], hs.HoloscanError), errors
        assert session.termination is hs.RunTermination.FAILED
        assert computes == []
    else:
        assert errors == []
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert computes == [True]


# REQ: OPERATOR-089
@pytest.mark.parametrize(
    "mode", ["same-thread", "attribute", "foreign-thread", "conversion-error", "duplicate"]
)
def test_operator_fd_conversion_reenters_context_without_holding_borrow(mode):
    # Bound deadlocks in the child: a foreign thread may hold the GIL while the
    # lifecycle callback waits for it, preventing an in-process timeout from running.
    script = r"""
import os
import sys
import threading

import holoscan as hs
from holoscan import readiness

mode = sys.argv[1]
lookups = []
calls = []
starts = []
records = []
foreign_results = []
caught = []
conversion_error = ValueError("fd conversion initiating failure")


class Descriptor:
    def __init__(self, context, source, fd, binding):
        self.context, self.source, self.fd, self.binding = context, source, fd, binding

    def query(self):
        assert self.context.stop_requested is False
        assert self.context.binding_origin(self.source) is hs.BindingOrigin.OPERATOR

    @property
    def fileno(self):
        lookups.append(True)
        if mode == "attribute":
            self.query()
        return self.value

    def value(self):
        calls.append(True)
        print("FILENO_ENTERED", flush=True)
        if mode in ("same-thread", "conversion-error"):
            self.query()
        elif mode == "foreign-thread":
            def query():
                print("FOREIGN_ENTERED", flush=True)
                try:
                    self.context.binding_origin(self.source)
                except Exception as error:
                    foreign_results.append((type(error), getattr(error, "code", None)))
                else:
                    foreign_results.append((None, None))

            worker = threading.Thread(target=query, daemon=True)
            worker.start()
            worker.join()
            assert foreign_results == [(
                hs.errors.LifecycleInvalidCallingContextError,
                hs.errors.ErrorCode.LIFECYCLE_INVALID_CALLING_CONTEXT,
            )]
        elif mode == "duplicate":
            self.binding.bind(self.context, fd=self.fd)
        if mode == "conversion-error":
            raise conversion_error
        return self.fd


class Reader(hs.Operator):
    ready = hs.ReadableSource("ready")

    def __init__(self):
        self.binding = readiness.FDReadinessBinding()
        self.read = self.write = None

    def setup(self, spec):
        spec.readable_source(self.ready, capacity=1)
        self.binding.declare(spec, self.ready, supply=hs.BindingSupply.OPERATOR)
        for stage, method in (
            (hs.lifecycle.LifecycleStage.CONFIGURE, "configure"),
            (hs.lifecycle.LifecycleStage.ARM, "arm"),
            (hs.lifecycle.LifecycleStage.RELEASE, "release"),
        ):
            spec.lifecycle().stage(stage, method)

    def configure(self, context):
        self.read, self.write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    def arm(self, context):
        descriptor = Descriptor(context, self.ready, self.read, self.binding)
        try:
            self.binding.bind(context, fd=descriptor)
        except ValueError as error:
            assert mode == "conversion-error" and error is conversion_error
            error.__traceback__ = None
            try:
                self.binding.bind(context, fd=self.read)
            except hs.errors.InvalidArgumentError as failure:
                assert failure.code is hs.errors.ErrorCode.INVALID_ARGUMENT
            else:
                raise AssertionError("conversion failure did not poison Arm")
            caught.append(mode)
        except hs.errors.DuplicateNameError as error:
            assert mode == "duplicate"
            assert error.code is hs.errors.ErrorCode.DUPLICATE_NAME
            caught.append(mode)
        else:
            assert mode not in ("conversion-error", "duplicate")
        print("BIND_RETURNED", flush=True)

    def start(self):
        starts.append(True)
        assert os.write(self.write, b"x") == 1

    def contract(self):
        return hs.Contract().trigger(hs.OnReadable(self.ready))

    def compute(self, context):
        records.append(os.read(self.read, 1))
        context.request_completion()

    def release(self, context):
        for fd in (self.read, self.write):
            if fd is not None:
                os.close(fd)


graph = hs.Graph("fd-reentry")
graph.op(Reader, "reader")
graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
plan = hs.compile(graph)
assert plan.ok, plan.summary()
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
    session.wait()
assert session.is_joined
assert lookups == [True] and calls == [True]
if mode in ("conversion-error", "duplicate"):
    assert caught == [mode]
    assert starts == [] and records == []
    assert session.termination is hs.RunTermination.FAILED
    assert session.diagnostics
else:
    assert caught == [] and starts == [True] and records == [b"x"]
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    assert session.diagnostics == []
print("REENTRY_COMPLETE", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, mode], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REENTRY_COMPLETE" in result.stdout
