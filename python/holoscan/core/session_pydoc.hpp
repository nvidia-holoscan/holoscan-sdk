/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace holoscan::doc::session {

inline constexpr const char* kRunSession = R"doc(
The sole owner of one asynchronous run attempt.

Use this object as a synchronous or asynchronous context manager. Exiting requests cooperative stop
and completes cleanup and joining; asynchronous exit yields its event loop, including during
cancellation. One owning context may be active at a time. Async operations belong to one open event
loop; after it closes, another loop may observe the same native completion.
Run failures remain inspectable through termination and diagnostics, without automatic exceptions.

Implicit destruction on a running event loop delegates cleanup and retains callback owners until
joining finishes, even when the session was created outside asyncio and never awaited. An unclosed
running session emits ResourceWarning where safe. Explicit synchronous close and context exit still
block the calling thread; prefer an asynchronous context on an event loop.

Ordinary cleanup preserves the Plan for later runs with fresh Operators. Interpreter shutdown closes
admission on both existing and fresh Plans, settles admitted starts, and stops and joins process-owned
runs. Fork children cannot operate on inherited sessions. Process signals remain caller-managed.
Native shutdown progress is reported after five seconds and at that cadence while cleanup continues;
the interval is not a cleanup deadline. An idle lifecycle/provider report does not describe compute.
)doc";

inline constexpr const char* kRun = R"doc(
Run a Plan to terminal completion and return its inspectable RunSession.

The call releases the GIL while waiting. Process signals remain caller-managed; no SDK signal handler
is installed.
)doc";

inline constexpr const char* kRunAsync = R"doc(
Start a Plan and return its RunSession without waiting.

Process signals remain caller-managed; no SDK signal handler is installed. Prefer ``with
run_async(plan) as session`` so scope exit always requests stop and waits.
)doc";

inline constexpr const char* kWait = R"doc(
Wait for terminal state and return True, or return False when the timeout expires.

``timeout`` is None for an unbounded wait or a nonnegative number of seconds. An unbounded successful
wait also joins the session worker. A bounded successful wait reports frozen terminal state while
the session retains strict ownership until a later unbounded wait or cleanup. This operation does
not request stop.
)doc";

inline constexpr const char* kWaitAsync = R"doc(
Wait passively for full native cleanup and joining, yielding the event loop.

``timeout`` is None or a finite, nonnegative number of seconds. True always means joining has
completed; False means the deadline expired. Cancellation and timeout affect only this waiter and
never stop the run or cancel other waiters. A failed run returns True after joining and remains
inspectable through termination and diagnostics. A native completion error is raised, including on
later waits after joining. Zero-timeout waits attach completion observation before reporting False.
This requires a Linux event loop with add_reader. A different loop may take over only after the
previous loop closes; an open but stopped loop still owns its asynchronous state.
)doc";

inline constexpr const char* kIsJoined = R"doc(
Observe whether native cleanup and joining have completed, without waiting or starting a join.

This read-only property validates process ownership and samples the join flag. It does not reclaim
Python callback roots or retrieve a stored completion error. Joined does not imply a successful run;
inspect termination and diagnostics separately. A finite wait may report terminal state while this
property is still False.
)doc";

inline constexpr const char* kSummary = R"doc(
Return the bounded human-readable report for this session's runtime diagnostics.

Errors render before warnings while preserving publication order within each severity. Use the
structured ``diagnostics`` values, rather than parsing this text, for program logic.
)doc";

}  // namespace holoscan::doc::session
