# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private event-loop adaptation of the native, fully joined session completion record."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Protocol, cast

from . import errors

if TYPE_CHECKING:
    from types import TracebackType


class _NativeCompletion(Protocol):
    @property
    def completed(self) -> bool: ...
    def fileno(self) -> int: ...
    def result(self) -> None: ...


class _Session(Protocol):
    _async_state: _Completion | None

    @property
    def _joined(self) -> bool: ...
    def _async_completion(self) -> _NativeCompletion: ...
    def _check_wait_admission(self) -> None: ...
    def _enter_context(self) -> None: ...
    def _leave_context(self) -> None: ...
    def request_stop(self) -> None: ...


class _ErrorFields(Protocol):
    code: errors.ErrorCode
    token: str


def _error(
    error_type: type[errors.HoloscanError], code: errors.ErrorCode, token: str, message: str
) -> errors.HoloscanError:
    error = error_type(message)
    fields = cast("_ErrorFields", error)
    fields.code = code
    fields.token = token
    return error


class _Completion:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        native: _NativeCompletion | None = None,
        acquisition_attempted: bool = False,
    ) -> None:
        self.loop = loop
        self.native = native
        self.future: asyncio.Future[bool] | None = None
        self.reader = False
        self.acquisition_attempted = acquisition_attempted

    def observe(self, session: _Session) -> asyncio.Future[bool] | None:
        # Joined without an existing completion needs no new terminal observer. An existing
        # record still owns its result, including a failure published after the joined flag.
        if self.native is None and not self.acquisition_attempted and session._joined:
            return None
        return self.attach(session)

    def attach(self, session: _Session) -> asyncio.Future[bool]:
        if self.future is not None:
            # A caller can make another zero wait before the loop dispatches its ready reader.
            # Resolve an already-published native result at this explicit observation boundary.
            self.ready()
            return self.future
        reader_attempted = False
        acquiring_native = self.native is None
        try:
            if self.native is None:
                # Conversion to a Python wrapper can fail after C++ has cached the record. Keep
                # this obligation even across loop replacement and a later successful join.
                self.acquisition_attempted = True
                self.native = session._async_completion()
                acquiring_native = False
            if self.reader:
                # A prior failed rollback must settle before publishing a new loop-owned Future.
                self.loop.remove_reader(self.native.fileno())
                self.reader = False
            future = self.loop.create_future()
            if not self.native.completed:
                reader_attempted = True
                self.reader = True
                self.loop.add_reader(self.native.fileno(), self.ready)
        except BaseException as error:
            # A loop implementation may register the reader and then raise. Publish no Future
            # until attachment succeeds, and keep the native record available for another try.
            if reader_attempted and self.native is not None and not self.loop.is_closed():
                # Preserve the original failure/interruption if removal also raises. Retain the
                # registration obligation for the next explicit attempt; never retry in a loop.
                with contextlib.suppress(BaseException):
                    self.loop.remove_reader(self.native.fileno())
                    self.reader = False
            if not isinstance(error, Exception) or isinstance(error, errors.HoloscanError):
                raise
            if not acquiring_native and isinstance(error, (AttributeError, NotImplementedError)):
                raise _error(
                    errors.NotSupportedError,
                    errors.ErrorCode.NOT_SUPPORTED,
                    "PYTHON_SESSION_ASYNC_UNSUPPORTED",
                    "Holoscan async sessions require a Linux loop with add_reader",
                ) from error
            exhausted = isinstance(error, MemoryError)
            raise _error(
                errors.ResourceExhaustedError if exhausted else errors.FailureError,
                errors.ErrorCode.RESOURCE_EXHAUSTED if exhausted else errors.ErrorCode.FAILURE,
                "PYTHON_SESSION_ASYNC_ATTACH_FAILED",
                "could not attach the RunSession completion to its event loop",
            ) from error
        self.future = future
        # Completion may precede reader registration. This checks one native completion flag;
        # subsequent progress comes only from descriptor readiness, never periodic status polling.
        if self.native.completed:
            self.ready()
        return future

    def ready(self) -> None:
        if self.future is None or self.native is None or not self.native.completed:
            return
        if self.reader:
            self.loop.remove_reader(self.native.fileno())
            self.reader = False
        if not self.future.done():
            try:
                self.native.result()
            except Exception as error:
                self.future.set_exception(error)
                # The completion is shared, including when every passive waiter was cancelled.
                # Retrieving here avoids an unobserved-future warning; later await still raises.
                self.future.exception()
            else:
                self.future.set_result(True)


def _state(session: _Session) -> _Completion:
    session._check_wait_admission()
    loop = asyncio.get_running_loop()
    state = getattr(session, "_async_state", None)
    if state is None:
        state = _Completion(loop)
        session._async_state = state
    elif state.loop is not loop:
        if not state.loop.is_closed():
            raise _error(
                errors.InvalidArgumentError,
                errors.ErrorCode.INVALID_ARGUMENT,
                "PYTHON_SESSION_EVENT_LOOP_OWNED",
                "a RunSession's asynchronous operations still belong to another open event loop",
            )
        # The closed loop owns its old reader and Future. Drop our references without calling
        # it; only the native record and descriptor survive replacement.
        state = _Completion(loop, state.native, state.acquisition_attempted)
        session._async_state = state
    return state


async def wait_async(session: _Session, timeout: float | None) -> bool:
    loop = asyncio.get_running_loop()
    deadline = None if timeout is None else loop.time() + timeout
    state = _state(session)
    future = state.observe(session)
    if future is None:
        return True
    if future.done():
        return future.result()
    if deadline is None:
        return await asyncio.shield(future)
    remaining = deadline - loop.time()
    if remaining <= 0:
        return False
    try:
        return await asyncio.wait_for(asyncio.shield(future), remaining)
    except TimeoutError:
        if future.done():
            return future.result()
        return False


async def enter(session: _Session) -> _Session:
    state = _state(session)
    session._enter_context()
    try:
        completion = state.observe(session)
        if completion is not None and completion.done():
            completion.result()
    except BaseException:
        session._leave_context()
        raise
    return session


async def exit_context(
    session: _Session,
    _exc_type: type[BaseException] | None,
    exc_value: BaseException | None,
    _traceback: TracebackType | None,
) -> bool:
    session.request_stop()
    cancelled: asyncio.CancelledError | None = None
    try:
        state = _state(session)
        completion = state.observe(session)
        if completion is not None:
            # Runner shutdown cancels every Task. Shield the native completion Future directly:
            # a separate cleanup Task could itself be cancelled before Stop/Release/join finishes.
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError as error:
                    if cancelled is None:
                        cancelled = error
            completion.result()
    finally:
        session._leave_context()
    if exc_value is None and cancelled is not None:
        raise cancelled
    return False
