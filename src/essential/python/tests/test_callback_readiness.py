# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed native registrations used by Python-authored consumers."""

import asyncio
import gc
import os
import signal
import threading
import time
import weakref

import _callback_test_support as support
import pytest

import holoscan as hs
from holoscan import readiness


def callback_plan(install, records, *, views=None):
    class Consumer(hs.Operator):
        ready = hs.NotificationSource("ready")

        def __init__(self):
            self.binding = readiness.CallbackNotificationBinding()

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=2, sender_reference_capacity=4)
            self.binding.declare(spec, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, ctx):
            assert ctx.binding_origin(self.ready) is hs.BindingOrigin.OPERATOR
            if views is not None:
                views.append((ctx, self.ready))
            self.binding.bind(ctx, install)

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def compute(self, ctx):
            records.append(threading.get_ident())
            ctx.request_completion()

    graph = hs.Graph("python-managed-callback")
    graph.op(Consumer, "consumer")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan


# REQ: OPERATOR-081
@pytest.mark.parametrize("wrong_stage", [False, True])
def test_inactive_callback_does_not_install_or_retain_python_callable(wrong_stage):
    calls = []
    references = []
    errors = []
    computes = []

    class Installer:
        def __call__(self, _emitter):
            calls.append(True)
            raise AssertionError("inactive installer must not execute")

    class Clocked(hs.Operator):
        unused = hs.NotificationSource("unused")

        def __init__(self):
            self.binding = readiness.CallbackNotificationBinding()

        def setup(self, spec):
            spec.notification_source(self.unused, capacity=1, sender_reference_capacity=1)
            self.binding.declare(spec, self.unused)
            spec.lifecycle().stage(
                hs.lifecycle.LifecycleStage.CONFIGURE
                if wrong_stage
                else hs.lifecycle.LifecycleStage.ARM,
                "attach",
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def attach(self, ctx):
            installer = Installer()
            references.append(weakref.ref(installer))
            try:
                self.binding.bind(ctx, installer)
            except Exception as error:
                errors.append((isinstance(error, hs.HoloscanError), str(error)))
            del installer
            assert references[-1]() is None

        def compute(self, ctx):
            computes.append(True)
            ctx.request_completion()

    graph = hs.Graph("inactive-python-callback")
    graph.op(Clocked, "clocked")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert calls == []
    assert len(references) == 1
    assert references[0]() is None
    if wrong_stage:
        assert len(errors) == 1, errors
        assert errors[0][0], errors
        assert session.termination is hs.RunTermination.FAILED
        assert computes == []
    else:
        assert errors == []
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert computes == [True]


# REQ: OPERATOR-081
def test_foreign_python_callback_posts_to_python_consumer_and_drains():
    records = []
    callback_threads = []
    emitters = []
    support._reset_callback_counts()

    def callback(emitter):
        callback_threads.append(threading.get_ident())
        emitter.post()

    def install(emitter):
        emitters.append(emitter)
        return support._native_callback_registration(emitter, callback)

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert len(records) == 1
    assert len(callback_threads) == 1
    assert records != callback_threads
    assert support._callback_counts() == (1, 1)
    with pytest.raises(hs.errors.ClosedError):
        emitters[0].post()


# REQ: OPERATOR-081
def test_fatal_python_callback_needs_no_event_and_keeps_no_traceback():
    class Marker:
        pass

    class VendorError(Exception):
        pass

    marker_refs = []
    records = []
    support._reset_callback_counts()

    def callback(emitter):
        marker = Marker()
        marker_refs.append(weakref.ref(marker))
        try:
            raise VendorError("camera disconnected")
        except VendorError as error:
            emitter.fail(error)
        with pytest.raises(hs.errors.ClosedError):
            emitter.fail(VendorError("replacement"))

    def install(emitter):
        return support._native_callback_registration(emitter, callback)

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.FAILED
    assert not records
    report = session.summary()
    assert "VendorError: camera disconnected" in report
    assert "replacement" not in report
    assert support._callback_counts() == (1, 1)
    gc.collect()
    assert len(marker_refs) == 1
    assert marker_refs[0]() is None


# REQ: OPERATOR-081
@pytest.mark.parametrize(
    ("error_type", "expected_message"),
    [
        (ValueError, "ValueError: " + "💥" * 124),
        (type("💥" * 60, (Exception,), {}), "💥" * 31 + ": " + "💥" * 96),
    ],
    ids=["unicode-message", "unicode-type-and-message"],
)
def test_unicode_callback_failure_preserves_bounded_text_and_first_cause(
    error_type, expected_message
):
    records = []
    emitters = []
    support._reset_callback_counts()

    def callback(emitter):
        emitter.fail(error_type("💥" * 200))
        with pytest.raises(hs.errors.ClosedError):
            emitter.fail(ValueError("replacement"))

    def install(emitter):
        emitters.append(emitter)
        return support._native_callback_registration(emitter, callback)

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.FAILED
    assert not records
    assert support._callback_counts() == (1, 1)
    report = session.summary()
    # Summary wrapping is presentation; exact structured bytes are checked below.
    assert expected_message in " ".join(report.split())
    assert "replacement" not in report
    causes = [
        row.detail.error
        for row in session.diagnostics
        if row.detail is not None and row.detail.error.message
    ]
    assert len(causes) == 1
    assert causes[0].code is hs.errors.ErrorCode.FAILURE
    assert causes[0].message == expected_message
    assert len(causes[0].message.encode("utf-8")) <= 511
    with pytest.raises(hs.errors.ClosedError):
        emitters[0].post()


# REQ: OPERATOR-081
def test_python_teardown_closure_is_not_a_native_registration():
    records = []
    plan = callback_plan(lambda _emitter: lambda: None, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.FAILED
    assert not records
    assert "CALLBACK_NATIVE_REGISTRATION_REQUIRED" in session.summary()
    with pytest.raises(TypeError):
        readiness.CallbackRegistration(lambda: None)


# REQ: OPERATOR-081
def test_discarded_native_registration_releases_gil_for_entered_callback():
    records = []
    returned = threading.Event()
    support._reset_callback_counts()

    def install(emitter):
        # The native worker is already entered and needs the GIL. Discarding this unconsumed
        # registration must release it while disconnect/drain waits for that worker.
        temporary = support._native_callback_registration(emitter, lambda _: returned.set())
        del temporary
        assert returned.is_set()
        return support._native_callback_registration(emitter, lambda _: emitter.post())

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert support._callback_counts() == (2, 2)


# REQ: OPERATOR-081
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_fork_child_does_not_drain_inherited_native_registration():
    unused = []
    records = []
    support._reset_callback_counts()

    def install(emitter):
        unused.append(support._native_callback_registration(emitter, lambda _: None))
        return support._native_callback_registration(emitter, lambda _: emitter.post())

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert support._callback_counts() == (1, 1)
    child = os.fork()
    if child == 0:
        unused.clear()
        gc.collect()
        os._exit(0 if support._callback_counts() == (1, 1) else 3)
    deadline = time.monotonic() + 5
    status = None
    while time.monotonic() < deadline:
        finished, result = os.waitpid(child, os.WNOHANG)
        if finished:
            status = result
            break
        time.sleep(0.001)
    if status is None:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
    unused.clear()
    gc.collect()
    assert support._callback_counts() == (2, 2)
    assert status == 0, "child must abandon inherited registration without native teardown"


# REQ: OPERATOR-081
def test_cancelled_async_owner_keeps_loop_live_until_native_callback_drains():
    async def scenario():
        entered = asyncio.Event()
        release = threading.Event()
        observed_release = []
        sessions = []
        loop = asyncio.get_running_loop()
        support._reset_callback_counts()

        def callback(_emitter):
            loop.call_soon_threadsafe(entered.set)
            observed_release.append(release.wait(5))

        def install(emitter):
            return support._native_callback_registration(emitter, callback)

        plan = callback_plan(install, [])

        async def owner():
            async with hs.run_async(plan) as session:
                sessions.append(session)
                await asyncio.Future()

        task = asyncio.create_task(owner())
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        loop.call_soon(task.cancel)
        loop.call_later(0.01, release.set)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert observed_release == [True]
        assert support._callback_counts() == (1, 1)
        assert await sessions[0].wait_async(timeout=0)
        assert sessions[0].termination is hs.RunTermination.STOPPED

    asyncio.run(scenario())


# REQ: OPERATOR-081
@pytest.mark.parametrize("installer_raises", [False, True], ids=["emitter", "installer"])
@pytest.mark.parametrize(
    ("error_type", "message", "expected", "code"),
    [
        (
            ValueError,
            "device path: \udcff",
            r"ValueError: device path: \udcff",
            hs.errors.ErrorCode.FAILURE,
        ),
        (
            ValueError,
            "device path: camera",
            "ValueError: device path: camera",
            hs.errors.ErrorCode.FAILURE,
        ),
        (
            ValueError,
            "💥" * 124 + "\ud800",
            "ValueError: " + "💥" * 124 + r"\ud",
            hs.errors.ErrorCode.FAILURE,
        ),
        (
            hs.errors.NotReadyError,
            "path \udfff",
            r"NotReadyError: path \udfff",
            hs.errors.ErrorCode.NOT_READY,
        ),
    ],
    ids=["surrogate", "ascii", "byte-bound", "sdk-code"],
)
def test_all_python_exception_text_reaches_native_failure(
    installer_raises, error_type, message, expected, code
):
    records = []
    emitters = []
    installed = threading.Event()

    def make_error():
        error = error_type(message)
        if code is hs.errors.ErrorCode.NOT_READY:
            # Native SDK translation adds this enum to the exception instance.
            error.code = code
        return error

    def install(emitter):
        if installer_raises:
            raise make_error()
        emitters.append(emitter)
        installed.set()
        return support._native_callback_registration(emitter, lambda _: None)

    plan = callback_plan(install, records)
    with hs.run_async(plan) as session:
        if not installer_raises:
            assert installed.wait(5)
            emitters[0].fail(make_error())
        assert session.wait(timeout=5), "fatal reporting must terminate without explicit stop"
        session.wait()
    assert session.termination is hs.RunTermination.FAILED
    assert not records
    causes = [
        row.detail.error
        for row in session.diagnostics
        if row.detail is not None and row.detail.error.message
    ]
    assert len(causes) == 1
    assert causes[0].code is code
    assert causes[0].message == expected
    assert len(causes[0].message.encode("utf-8")) <= 511


# REQ: OPERATOR-089
def test_callback_binding_origin_is_operator_and_retained_context_expires():
    views = []
    records = []
    support._reset_callback_counts()

    def install(emitter):
        return support._native_callback_registration(emitter, lambda _: emitter.post())

    plan = callback_plan(install, records, views=views)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert not session.diagnostics
    assert len(records) == 1
    assert support._callback_counts() == (1, 1)
    assert len(views) == 1
    context, source = views[0]
    with pytest.raises(hs.errors.NotReadyError, match="PYTHON_LIFECYCLE_CONTEXT_EXPIRED"):
        context.binding_origin(source)
