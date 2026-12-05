# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation, cleanup, and reusable Plan contracts for asyncio sessions."""

import asyncio
import contextlib
import gc
import os
import subprocess
import sys
import textwrap
import threading
import time
import warnings
import weakref

import holoscan_test_support as support
import pytest
from native_session_test_support import wait_for_existing_retirements

import holoscan as hs
from holoscan import _session_async

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="RunSession asyncio completion is supported on Linux"
)


async def loop_checkpoint():
    """A scheduled loop turn, without a timing-based synchronization assumption."""
    loop = asyncio.get_running_loop()
    checkpoint = loop.create_future()
    loop.call_soon(checkpoint.set_result, None)
    await checkpoint


def lifecycle_plan(loop, *, block_stop=False, fail=False, owner_references=None):
    started = loop.create_future()
    stopping = loop.create_future()
    release_stop = threading.Event()
    released = threading.Event()
    instances = []
    if not block_stop:
        release_stop.set()

    class Probe(hs.Operator):
        def setup(self, spec):
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def configure(self, context):
            self.nonce = object()
            instances.append(self.nonce)
            self.first = True

        def compute(self, context):
            if self.first:
                self.first = False
                loop.call_soon_threadsafe(started.set_result, None)
            if fail:
                raise ValueError("task056-inspectable-run-failure")

        def stop(self):
            loop.call_soon_threadsafe(stopping.set_result, None)
            assert release_stop.wait(10), "test did not release the stop checkpoint"

        def release(self, context):
            released.set()

    if owner_references is not None:
        owner_references.append(weakref.ref(Probe))

    graph = hs.Graph("async-session-contract")
    graph.op(Probe, "probe")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan, started, stopping, release_stop, released, instances


# REQ: PY-API-041
def test_async_wait_timeout_and_cancellation_leave_the_run_active():
    async def scenario():
        plan, started, _, _, released, _ = lifecycle_plan(asyncio.get_running_loop())
        with hs.run_async(plan) as session:
            await asyncio.wait_for(started, 5)
            assert await session.wait_async(timeout=0) is False
            waiter = asyncio.create_task(session.wait_async())
            await loop_checkpoint()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert session.is_running
            assert not released.is_set()
            assert await session.wait_async(timeout=0.001) is False
            assert session.is_running
            session.request_stop()
            assert await asyncio.wait_for(session.wait_async(), 5) is True
            assert released.is_set()
            assert session.termination == hs.RunTermination.STOPPED

    assert hasattr(hs.RunSession, "wait_async"), "missing native async completion API"
    asyncio.run(scenario())


# REQ: PY-API-041
def test_cancelled_owning_exit_remains_responsive_and_finishes_cleanup():
    async def scenario():
        plan, started, stopping, release_stop, released, _ = lifecycle_plan(
            asyncio.get_running_loop(), block_stop=True
        )
        sessions = []

        async def owner():
            async with hs.run_async(plan) as session:
                sessions.append(session)
                await asyncio.Future()

        task = asyncio.create_task(owner())
        try:
            await asyncio.wait_for(started, 5)
            task.cancel()
            await asyncio.wait_for(stopping, 5)
            task.cancel()
            await loop_checkpoint()
            assert not task.done()
            assert not released.is_set()
            release_stop.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert released.is_set()
            assert sessions[0].termination == hs.RunTermination.STOPPED
        finally:
            release_stop.set()
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)

    assert hasattr(hs.RunSession, "wait_async"), "missing native async completion API"
    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-043
def test_async_failed_run_is_inspectable_after_join_and_context_exit():
    async def scenario():
        plan, _, _, _, released, _ = lifecycle_plan(asyncio.get_running_loop(), fail=True)
        async with hs.run_async(plan) as session:
            assert await asyncio.wait_for(session.wait_async(), 5) is True
            assert released.is_set()
            assert session.termination == hs.RunTermination.FAILED
            assert session.is_joined is True
            assert session.diagnostics
        assert session.termination == hs.RunTermination.FAILED

    assert hasattr(hs.RunSession, "wait_async"), "missing native async completion API"
    asyncio.run(scenario())


# REQ: PY-API-050
def test_normal_sync_and_async_context_exit_preserve_plan_reuse():
    async def scenario():
        materialized = []

        class Finite(hs.Operator):
            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

            def compute(self, context):
                materialized.append(self)
                context.request_completion()

        graph = hs.Graph("reusable-after-context-exit")
        graph.op(Finite, "finite")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        assert plan.ok
        for _ in range(2):
            with hs.run_async(plan) as session:
                assert session.wait()
            async with hs.run_async(plan) as session:
                assert await asyncio.wait_for(session.wait_async(), 5)
        assert len(materialized) == 4
        assert len({id(instance) for instance in materialized}) == 4

    assert hasattr(hs.RunSession, "wait_async"), "missing native async completion API"
    asyncio.run(scenario())


# REQ: PY-API-041
def test_concurrent_waiters_have_independent_cancellation():
    async def scenario():
        plan, started, _, _, _, _ = lifecycle_plan(asyncio.get_running_loop())
        async with hs.run_async(plan) as session:
            await asyncio.wait_for(started, 5)
            first = asyncio.create_task(session.wait_async())
            second = asyncio.create_task(session.wait_async())
            await loop_checkpoint()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not second.done()
            assert session.is_running
            session.request_stop()
            assert await asyncio.wait_for(second, 5) is True

    asyncio.run(scenario())


# REQ: PY-API-041
def test_async_timeout_validation_precedes_wait_registration():
    async def scenario():
        plan, started, _, _, _, _ = lifecycle_plan(asyncio.get_running_loop())
        with hs.run_async(plan) as session:
            await asyncio.wait_for(started, 5)
            for timeout in (-1, float("nan"), float("inf"), 1e100):
                with pytest.raises(ValueError, match="timeout must be a finite nonnegative number"):
                    session.wait_async(timeout=timeout)
            assert session.is_running
            session.request_stop()
            assert await asyncio.wait_for(session.wait_async(), 5)

    asyncio.run(scenario())


# REQ: PY-API-041
def test_body_exception_survives_cancellation_during_owning_cleanup():
    async def scenario():
        plan, started, stopping, release_stop, released, _ = lifecycle_plan(
            asyncio.get_running_loop(), block_stop=True
        )

        async def owner():
            async with hs.run_async(plan):
                await started
                raise ValueError("body failure retained through cleanup")

        task = asyncio.create_task(owner())
        try:
            await asyncio.wait_for(stopping, 5)
            task.cancel()
            await loop_checkpoint()
            assert not task.done()
            assert not released.is_set()
        finally:
            release_stop.set()
        with pytest.raises(ValueError, match="body failure retained"):
            await asyncio.wait_for(task, 5)
        assert released.is_set()

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_closed_loop_replacement_reuses_native_completion_and_releases_old_future():
    class Idle(hs.Operator):
        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, context):
            pass

    graph = hs.Graph("session-loop-replacement")
    graph.op(Idle, "idle")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    with hs.run_async(plan) as session:
        with pytest.raises(hs.errors.InvalidArgumentError, match="CONTEXT_ALREADY_OWNED"), session:
            raise AssertionError("overlapping sync owner entered")

        async def first_loop():
            assert await session.wait_async(timeout=0) is False
            with pytest.raises(hs.errors.InvalidArgumentError, match="CONTEXT_ALREADY_OWNED"):
                async with session:
                    raise AssertionError("overlapping async owner entered")
            assert session._async_state.native is not None
            return session._async_state.native, weakref.ref(session._async_state.future)

        native, old_future = asyncio.run(first_loop())
        descriptor = native.fileno()
        assert session._async_state.loop.is_closed()

        async def second_loop():
            assert await session.wait_async(timeout=0) is False
            assert session._async_state.native is native
            assert native.fileno() == descriptor
            gc.collect()
            assert old_future() is None
            session.request_stop()
            assert await asyncio.wait_for(session.wait_async(), 5) is True

        asyncio.run(second_loop())


# REQ: PY-API-041
# REQ: PY-API-044
def test_open_stopped_loop_still_owns_async_session_state():
    class Idle(hs.Operator):
        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, context):
            pass

    graph = hs.Graph("session-open-loop-identity", default_clock=hs.RealtimeClock)
    graph.op(Idle, "idle")
    plan = hs.compile(graph)
    first = asyncio.new_event_loop()
    second = asyncio.new_event_loop()
    try:
        with hs.run_async(plan) as session:
            assert first.run_until_complete(session.wait_async(timeout=0)) is False
            assert not first.is_running()
            assert not first.is_closed()
            with pytest.raises(hs.errors.InvalidArgumentError) as caught:
                second.run_until_complete(session.wait_async(timeout=0))
            assert caught.value.code == hs.errors.ErrorCode.INVALID_ARGUMENT
            assert caught.value.token == "PYTHON_SESSION_EVENT_LOOP_OWNED"
    finally:
        first.close()
        second.close()


# REQ: PY-API-040
# REQ: PY-API-041
# REQ: PY-API-043
def test_async_true_requires_physical_join_after_terminal_publication():
    async def scenario():
        loop = asyncio.get_running_loop()
        owner_references = []
        plan, started, _, _, released, _ = lifecycle_plan(loop, owner_references=owner_references)
        plan, gate = support._with_session_join_gate(plan)
        join_selected = loop.create_future()

        def observe_join_owner():
            selected = gate.wait_for_join_owner()
            loop.call_soon_threadsafe(join_selected.set_result, selected)

        observer = threading.Thread(target=observe_join_owner)
        with hs.run_async(plan) as session:
            try:
                # The original front was replaced above; the copied front may also disappear.
                # Only the session's independently adopted standard roots remain authoritative.
                del plan
                gc.collect()
                assert owner_references[0]() is not None
                await asyncio.wait_for(started, 5)
                pending = asyncio.create_task(session.wait_async())
                observer.start()
                session.request_stop()
                assert await asyncio.wait_for(join_selected, 5)
                # The native gate is reached only after terminal notification, before joining.
                # A terminal-only implementation would incorrectly return True at this point.
                assert session.termination == hs.RunTermination.STOPPED
                assert released.is_set()
                assert session.wait(timeout=0) is True
                assert session.is_joined is False
                with pytest.raises(AttributeError):
                    session.is_joined = True
                assert owner_references[0]() is not None
                assert await session.wait_async(timeout=0) is False
                assert await session.wait_async(timeout=0.001) is False
                assert not pending.done()
            finally:
                gate.release_join_owner()
            assert await asyncio.wait_for(pending, 5) is True
            assert session.is_joined is True
        observer.join(5)
        assert not observer.is_alive()
        deadline = loop.time() + 5
        while owner_references[0]() is not None and loop.time() < deadline:
            gc.collect()
            await loop_checkpoint()
        assert owner_references[0]() is None, "joined session retained hosted callback roots"

    asyncio.run(scenario())


# REQ: PY-API-041
def test_passive_wait_on_active_run_does_not_delay_another_runs_cleanup():
    async def scenario():
        loop = asyncio.get_running_loop()
        active_plan, active_started, _, _, _, _ = lifecycle_plan(loop)
        finite_plan, _, _, _, finite_released, _ = lifecycle_plan(loop, fail=True)
        async with hs.run_async(active_plan) as active:
            await asyncio.wait_for(active_started, 5)
            pending = asyncio.create_task(active.wait_async())
            await loop_checkpoint()
            async with hs.run_async(finite_plan) as finite:
                assert await asyncio.wait_for(finite.wait_async(), 5) is True
                assert finite_released.is_set()
                assert finite.termination == hs.RunTermination.FAILED
                assert active.is_running
                assert not pending.done()
            active.request_stop()
            assert await asyncio.wait_for(pending, 5) is True

    asyncio.run(scenario())


# REQ: PY-API-041
def test_loop_wide_cancellation_does_not_abandon_owning_cleanup():
    async def scenario():
        plan, started, stopping, release_stop, released, _ = lifecycle_plan(
            asyncio.get_running_loop(), block_stop=True
        )
        sessions = []

        async def owner():
            async with hs.run_async(plan) as session:
                sessions.append(session)
                await asyncio.Future()

        task = asyncio.create_task(owner())
        try:
            await asyncio.wait_for(started, 5)
            task.cancel()
            await asyncio.wait_for(stopping, 5)
            # asyncio.run's shutdown cancels every remaining task, including SDK-created tasks.
            pending = asyncio.all_tasks() - {asyncio.current_task()}
            for pending_task in pending:
                pending_task.cancel()
            others = pending - {task}
            if others:
                await asyncio.gather(*others, return_exceptions=True)
            await loop_checkpoint()
            await loop_checkpoint()
            assert not released.is_set()
            assert not task.done(), (
                "owning context returned before physical cleanup after loop-wide cancellation"
            )
        finally:
            release_stop.set()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            if sessions:
                assert await asyncio.wait_for(sessions[0].wait_async(), 5)
        assert released.is_set()

    asyncio.run(scenario())


# REQ: PY-API-040
# REQ: PY-API-041
# REQ: PY-API-043
# REQ: PY-API-044
def test_zero_waits_alone_attach_completion_and_progress_physical_join():
    async def scenario():
        loop = asyncio.get_running_loop()
        owners = []
        plan, started, _, _, released, _ = lifecycle_plan(loop, owner_references=owners)
        plan, gate = support._with_session_join_gate(plan)
        selected = loop.create_future()

        def observe():
            reached = gate.wait_for_join_owner()
            loop.call_soon_threadsafe(selected.set_result, reached)

        observer = threading.Thread(target=observe)
        try:
            with hs.run_async(plan) as session:
                try:
                    del plan
                    gc.collect()
                    assert owners[0]() is not None
                    await asyncio.wait_for(started, 5)
                    # No nonzero async waiter or synchronous join exists before the checkpoint.
                    assert await session.wait_async(timeout=0) is False
                    observer.start()
                    session.request_stop()
                    assert await asyncio.wait_for(asyncio.shield(selected), 5)
                    assert released.is_set()
                    assert session.wait(timeout=0) is True
                    assert session.is_joined is False
                    assert owners[0]() is not None
                    assert await session.wait_async(timeout=0) is False
                finally:
                    gate.release_join_owner()
                deadline = loop.time() + 5
                while not await session.wait_async(timeout=0):
                    assert loop.time() < deadline, "zero waits did not observe physical join"
                    await loop_checkpoint()
                assert session.is_joined is True
        finally:
            gate.release_join_owner()
            if observer.ident is not None:
                observer.join(5)
                assert not observer.is_alive()
        gc.collect()
        assert owners[0]() is None

    asyncio.run(scenario())


class RecordedCompletion:
    """A helper-protocol fixture; native stored-error behavior has separate C++ coverage."""

    def __init__(self):
        self.descriptor = os.eventfd(0, os.EFD_CLOEXEC | os.EFD_NONBLOCK)
        self.completed = False
        self.failure = None

    def fileno(self):
        return self.descriptor

    def result(self):
        assert self.completed
        if self.failure is not None:
            raise self.failure


class RecordedSession:
    def __init__(self, native):
        self.native = native
        self._async_state = None
        self._joined = False
        self.completion_requests = 0
        self.owned = False
        self.stopped = False

    def _async_completion(self):
        self.completion_requests += 1
        return self.native

    def _check_wait_admission(self):
        pass

    def _enter_context(self):
        self.owned = True

    def _leave_context(self):
        self.owned = False

    def request_stop(self):
        self.stopped = True


@pytest.fixture
def recorded_session():
    native = RecordedCompletion()
    try:
        yield RecordedSession(native)
    finally:
        os.close(native.descriptor)


# REQ: PY-API-041
@pytest.mark.parametrize("timeout", [None, 0, 1e-30, 1])
@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("error_type", [ValueError, TimeoutError])
# REQ: PY-API-044
def test_existing_completion_failure_precedes_join_and_deadline_fast_paths(
    recorded_session, timeout, joined, error_type
):
    async def scenario():
        native = recorded_session.native
        native.completed = True
        native.failure = error_type("stored completion error")
        state = _session_async._state(recorded_session)
        state.attach(recorded_session)
        recorded_session._joined = joined
        with pytest.raises(error_type, match="stored completion error") as caught:
            await _session_async.wait_async(recorded_session, timeout)
        assert caught.value is native.failure

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_completed_timeout_error_after_wait_begins_is_not_elapsed_timeout(recorded_session):
    async def scenario():
        state = _session_async._state(recorded_session)
        state.attach(recorded_session)

        def complete():
            recorded_session.native.failure = TimeoutError("native completion timed out")
            recorded_session.native.completed = True
            state.ready()

        asyncio.get_running_loop().call_soon(complete)
        with pytest.raises(TimeoutError, match="native completion timed out"):
            await _session_async.wait_async(recorded_session, 5)

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_owning_exit_preserves_existing_completion_failure_when_joined(recorded_session):
    async def scenario():
        await _session_async.enter(recorded_session)
        recorded_session.native.completed = True
        recorded_session.native.failure = ValueError("stored exit failure")
        recorded_session._async_state.ready()
        recorded_session._joined = True
        with pytest.raises(ValueError, match="stored exit failure"):
            await _session_async.exit_context(recorded_session, None, None, None)
        assert recorded_session.stopped
        assert not recorded_session.owned

    asyncio.run(scenario())


# REQ: PY-API-041
@pytest.mark.parametrize("joined", [False, True])
# REQ: PY-API-044
def test_closed_loop_replacement_preserves_native_failure(recorded_session, joined):
    async def first():
        state = _session_async._state(recorded_session)
        state.attach(recorded_session)

    asyncio.run(first())
    native = recorded_session.native
    native.completed = True
    native.failure = ValueError("failure retained across loop close")
    recorded_session._joined = joined

    async def second():
        with pytest.raises(ValueError, match="failure retained across loop close"):
            await _session_async.wait_async(recorded_session, 0)
        assert recorded_session._async_state.native is native
        assert recorded_session.completion_requests == 1

    asyncio.run(second())


# REQ: PY-API-041
@pytest.mark.parametrize("operation", ["create_future", "add_reader", "registered_reader"])
@pytest.mark.parametrize(
    ("error_type", "sdk_type", "code", "token"),
    [
        (
            ValueError,
            hs.errors.FailureError,
            hs.errors.ErrorCode.FAILURE,
            "PYTHON_SESSION_ASYNC_ATTACH_FAILED",
        ),
        (
            MemoryError,
            hs.errors.ResourceExhaustedError,
            hs.errors.ErrorCode.RESOURCE_EXHAUSTED,
            "PYTHON_SESSION_ASYNC_ATTACH_FAILED",
        ),
        (
            NotImplementedError,
            hs.errors.NotSupportedError,
            hs.errors.ErrorCode.NOT_SUPPORTED,
            "PYTHON_SESSION_ASYNC_UNSUPPORTED",
        ),
    ],
)
# REQ: PY-API-044
def test_failed_async_attachment_is_typed_and_retryable(
    recorded_session, monkeypatch, operation, error_type, sdk_type, code, token
):
    async def scenario():
        loop = asyncio.get_running_loop()
        state = _session_async._state(recorded_session)
        original_add = loop.add_reader
        original_remove = loop.remove_reader
        removed = []
        original = error_type("injected loop attachment failure")

        def remove(descriptor):
            removed.append(descriptor)
            return original_remove(descriptor)

        def fail(*args):
            if operation == "registered_reader":
                original_add(*args)
            raise original

        with monkeypatch.context() as patch:
            patch.setattr(loop, "remove_reader", remove)
            patch.setattr(
                loop, "create_future" if operation == "create_future" else "add_reader", fail
            )
            with pytest.raises(sdk_type) as caught:
                state.attach(recorded_session)
        assert caught.value.__cause__ is original
        assert caught.value.code == code
        assert caught.value.token == token
        assert state.future is None
        assert not state.reader
        if operation == "registered_reader":
            assert removed == [recorded_session.native.fileno()]
        recorded_session.native.completed = True
        assert await _session_async.wait_async(recorded_session, 0) is True
        assert state.native is recorded_session.native
        assert recorded_session.completion_requests == 1

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_failed_attachment_can_rebind_after_old_loop_closes(recorded_session, monkeypatch):
    async def first():
        loop = asyncio.get_running_loop()
        state = _session_async._state(recorded_session)

        def unsupported(*_args):
            raise NotImplementedError("no reader support")

        with monkeypatch.context() as patch:
            patch.setattr(loop, "add_reader", unsupported)
            with pytest.raises(hs.errors.NotSupportedError):
                state.attach(recorded_session)
        assert state.future is None

    asyncio.run(first())
    recorded_session.native.completed = True

    async def second():
        assert await _session_async.wait_async(recorded_session, 0) is True
        assert recorded_session.completion_requests == 1

    asyncio.run(second())


# REQ: PY-API-041
@pytest.mark.parametrize("error_type", [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
# REQ: PY-API-044
def test_attachment_interrupt_rolls_back_reader_without_relabeling(
    recorded_session, monkeypatch, error_type
):
    async def scenario():
        loop = asyncio.get_running_loop()
        state = _session_async._state(recorded_session)
        original_add = loop.add_reader
        original_remove = loop.remove_reader
        removed = []
        interruption = error_type("injected attachment interrupt")

        def interrupt(*args):
            original_add(*args)
            raise interruption

        def remove(descriptor):
            removed.append(descriptor)
            return original_remove(descriptor)

        with monkeypatch.context() as patch:
            patch.setattr(loop, "add_reader", interrupt)
            patch.setattr(loop, "remove_reader", remove)
            with pytest.raises(error_type) as caught:
                state.attach(recorded_session)
        assert caught.value is interruption
        assert state.future is None
        assert not state.reader
        assert removed == [recorded_session.native.fileno()]
        recorded_session.native.completed = True
        assert await _session_async.wait_async(recorded_session, 0) is True

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_already_joined_without_completion_does_not_create_observer(recorded_session):
    recorded_session._joined = True

    async def scenario():
        assert await _session_async.wait_async(recorded_session, 0) is True
        assert recorded_session.completion_requests == 0

    asyncio.run(scenario())


# REQ: PY-API-041
# REQ: PY-API-044
def test_native_error_published_before_reader_callback_is_observed(recorded_session):
    async def scenario():
        state = _session_async._state(recorded_session)
        state.attach(recorded_session)
        # No loop turn delivers the registered reader before this second zero wait.
        recorded_session.native.completed = True
        recorded_session.native.failure = ValueError("published before reader callback")
        recorded_session._joined = True
        with pytest.raises(ValueError, match="published before reader callback"):
            await _session_async.wait_async(recorded_session, 0)

    asyncio.run(scenario())


# REQ: PY-API-041
@pytest.mark.parametrize("primary_type", [ValueError, asyncio.CancelledError])
@pytest.mark.parametrize("cleanup_type", [ValueError, KeyboardInterrupt, SystemExit])
# REQ: PY-API-044
def test_failed_reader_rollback_retains_cleanup_obligation_and_original_error(
    recorded_session, monkeypatch, primary_type, cleanup_type
):
    async def scenario():
        loop = asyncio.get_running_loop()
        state = _session_async._state(recorded_session)
        original_add = loop.add_reader
        original_remove = loop.remove_reader
        primary = primary_type("primary attachment failure")
        cleanup = cleanup_type("secondary rollback failure")
        removals = []

        def fail_add(*args):
            original_add(*args)
            raise primary

        def fail_remove(_descriptor):
            raise cleanup

        with monkeypatch.context() as patch:
            patch.setattr(loop, "add_reader", fail_add)
            patch.setattr(loop, "remove_reader", fail_remove)
            expected_type = (
                hs.errors.FailureError if isinstance(primary, Exception) else primary_type
            )
            with pytest.raises(expected_type) as caught:
                state.attach(recorded_session)
        if isinstance(primary, Exception):
            assert isinstance(caught.value, hs.errors.FailureError)
            assert caught.value.__cause__ is primary
        else:
            assert caught.value is primary
        assert state.reader
        assert state.future is None

        def remove(descriptor):
            removals.append(descriptor)
            return original_remove(descriptor)

        recorded_session.native.completed = True
        with monkeypatch.context() as patch:
            patch.setattr(loop, "remove_reader", remove)
            assert await _session_async.wait_async(recorded_session, 0) is True
        assert removals == [recorded_session.native.fileno()]
        assert not state.reader
        assert recorded_session.completion_requests == 1

    asyncio.run(scenario())


# REQ: PY-API-041
@pytest.mark.parametrize("rebind", [False, True])
@pytest.mark.parametrize(
    ("error_type", "translated_type"),
    [
        (ValueError, hs.errors.FailureError),
        (MemoryError, hs.errors.ResourceExhaustedError),
        (hs.errors.NotReadyError, hs.errors.NotReadyError),
        (asyncio.CancelledError, asyncio.CancelledError),
    ],
)
# REQ: PY-API-044
def test_native_acquisition_failure_retries_cached_result_after_join(
    recorded_session, monkeypatch, rebind, error_type, translated_type
):
    acquire = recorded_session._async_completion
    original = error_type("injected native completion acquisition failure")

    def fail_after_native_cache():
        # Model conversion/allocation failing after the native owner has cached its one record.
        acquire()
        raise original

    async def first():
        with monkeypatch.context() as patch:
            patch.setattr(recorded_session, "_async_completion", fail_after_native_cache)
            with pytest.raises(translated_type) as caught:
                await _session_async.wait_async(recorded_session, 0)
        if isinstance(original, (hs.errors.HoloscanError, asyncio.CancelledError)):
            assert caught.value is original
        else:
            assert caught.value.__cause__ is original
            assert caught.value.token == "PYTHON_SESSION_ASYNC_ATTACH_FAILED"
            expected_code = (
                hs.errors.ErrorCode.RESOURCE_EXHAUSTED
                if isinstance(original, MemoryError)
                else hs.errors.ErrorCode.FAILURE
            )
            assert caught.value.code == expected_code
        assert recorded_session._async_state.native is None
        assert recorded_session._async_state.future is None
        recorded_session._joined = True
        recorded_session.native.completed = True
        recorded_session.native.failure = ValueError("cached native error after wrapper failure")

    async def retry():
        with pytest.raises(ValueError, match="cached native error after wrapper failure"):
            await _session_async.wait_async(recorded_session, 0)
        assert recorded_session._async_state.native is recorded_session.native
        assert recorded_session.completion_requests == 2

    async def same_loop():
        await first()
        await retry()

    if rebind:
        asyncio.run(first())
        asyncio.run(retry())
    else:
        asyncio.run(same_loop())


def outside_loop_destructor_probe():
    """Create a session without any loop or async-completion observation."""
    started = threading.Event()
    stopping = threading.Event()
    release_stop = threading.Event()
    released = threading.Event()
    stop_timed_out = threading.Event()

    class Probe(hs.Operator):
        def setup(self, spec):
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, context):
            started.set()

        def configure(self, context):
            self.configured = True

        def stop(self):
            stopping.set()
            if not release_stop.wait(5):
                stop_timed_out.set()  # Failure watchdog, never the successful ordering signal.

        def release(self, context):
            assert self.configured
            released.set()

    graph = hs.Graph("created-outside-asyncio", default_clock=hs.RealtimeClock)
    graph.op(Probe, "probe")
    plan = hs.compile(graph)
    assert plan.ok
    session = hs.run_async(plan)
    return [session], weakref.ref(Probe), started, stopping, release_stop, released, stop_timed_out


# REQ: PY-API-045
# REQ: PY-API-041
@pytest.mark.parametrize(
    ("pending_error", "warning_error"), [(False, False), (True, False), (True, True)]
)
def test_never_awaited_outside_session_destruction_yields_running_loop_and_preserves_error(
    pending_error, warning_error
):
    holder, owner, started, stopping, release_stop, released, stop_timed_out = (
        outside_loop_destructor_probe()
    )

    async def scenario():
        loop = asyncio.get_running_loop()
        # This callback can release Stop only after destruction has returned to the event loop.
        loop.call_soon(release_stop.set)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error" if warning_error else "always", ResourceWarning)
            if pending_error:
                assert support._destroy_session_with_pending_error(holder.pop)
            else:
                holder.clear()
        assert not stop_timed_out.is_set(), "destruction blocked the event loop until the watchdog"
        assert not release_stop.is_set()
        assert not released.is_set()
        assert owner() is not None, "deferred cleanup lost the hosted callback root"
        if not warning_error:
            assert any(item.category is ResourceWarning for item in caught)
        await loop_checkpoint()
        deadline = loop.time() + 5

        def wait_for_retirement():
            # Executor queueing consumes the same budget; only a duration crosses into C++.
            return wait_for_existing_retirements(max(0.0, deadline - time.monotonic()))

        async with asyncio.timeout_at(deadline):
            retired = await asyncio.to_thread(wait_for_retirement)
        assert loop.time() < deadline, "native retirement exceeded the cleanup deadline"
        assert retired, "native retirement did not settle"
        gc.collect()
        assert owner() is None, "joined retirement retained the callback root"
        assert stopping.is_set()
        assert released.is_set()
        assert not stop_timed_out.is_set()

    try:
        assert started.wait(5)
        asyncio.run(scenario())
    finally:
        release_stop.set()
        for session in holder:
            session.request_stop()
            session.wait()
        holder.clear()


# REQ: PY-API-045
def test_loop_probe_cache_ownership_and_reentrant_invalidation():
    def ephemeral_factory():
        return lambda: object()

    def reentrant_factory(owner):
        def probe():
            del owner["_session_loop_probe_owner"]
            del owner["_session_loop_probe_callable"]
            return object()

        return probe

    checks = support._exercise_loop_probe_cache(
        asyncio.get_running_loop, ephemeral_factory, reentrant_factory
    )
    assert checks
    assert all(checks.values()), checks


@pytest.mark.parametrize("error", [RuntimeError, ValueError, MemoryError, KeyboardInterrupt])
# REQ: PY-API-045
def test_loop_probe_preserves_pending_error_across_secondary_failure(error):
    def failed_probe():
        raise error("secondary probe failure")

    state, preserved = support._probe_loop_with_pending_error(failed_probe)
    assert preserved
    # The original public callable uses RuntimeError exclusively for no running loop.
    assert state == (0 if error is RuntimeError else 2)


@pytest.mark.parametrize(
    "invalidation", ["remove_owner", "replace_owner", "remove_callable", "replace_public_callable"]
)
# REQ: PY-API-045
def test_actual_loop_probe_capsule_invalidation_is_safe_in_subprocess(invalidation):
    script = textwrap.dedent(
        """
        import asyncio
        import gc
        import sys
        import threading
        import warnings
        import holoscan as hs
        from holoscan import _core

        assert "holoscan._session_async" not in sys.modules

        started = threading.Event()
        release_stop = threading.Event()
        stop_timeout = threading.Event()
        released = threading.Event()
        replacement_calls = []

        class Probe(hs.Operator):
            def contract(self):
                return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))
            def compute(self, context):
                started.set()
            def stop(self):
                if not release_stop.wait(5):
                    stop_timeout.set()
                released.set()

        graph = hs.Graph("loop-probe-invalidation")
        graph.op(Probe, "probe")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        holder = [hs.run_async(plan)]
        try:
            assert started.wait(5)
            assert _core._session_loop_probe_callable is asyncio.get_running_loop
            if sys.argv[1] == "remove_owner":
                del _core._session_loop_probe_owner
            elif sys.argv[1] == "replace_owner":
                _core._session_loop_probe_owner = None
            elif sys.argv[1] == "remove_callable":
                # asyncio retains the original callable, so deleting this attribute alone does
                # not invalidate the weak reference. The captured original must still work.
                del _core._session_loop_probe_callable
            else:
                def replacement():
                    replacement_calls.append(True)
                    raise AssertionError("destruction looked up a replacement public callable")
                asyncio.get_running_loop = replacement
            gc.collect()

            def destroy():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ResourceWarning)
                    holder.clear()
                assert replacement_calls == [], "destruction called a replacement detector"
                assert not stop_timeout.is_set(), "destructor blocked before controller release"
                assert not released.is_set()
                assert any(item.category is ResourceWarning for item in caught)
                release_stop.set()

            if sys.argv[1] in ("remove_callable", "replace_public_callable"):
                async def active_loop():
                    destroy()
                asyncio.run(active_loop())
            else:
                # With no running loop, only absent detector state can explain deferral.
                destroy()
            assert released.wait(5)
            assert replacement_calls == []
            assert "holoscan._session_async" not in sys.modules
            print("CLEANUP_DEFERRED", flush=True)
        finally:
            release_stop.set()
            if holder:
                holder[0].close()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, invalidation], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CLEANUP_DEFERRED" in result.stdout
