<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qualifying Linux thread placement

Run these commands from the SDK checkout root. Build `threading_test` through
`./run launch <build-directory> --run-cmd "cmake --build . --target threading_test"`
first. Use the same configured build directory for testing and coverage collection.

The ordinary CTest run intentionally skips privileged scheduling cases unless
explicitly enabled. To qualify FIFO readback, reset-on-fork, Deadline readback, and all three
policy snapshot-restoration cases
in the SDK development container:

```bash
./run launch <build-directory> --user=0:0 --run-cmd \
  'HOLOSCAN_RUN_RT_THREAD_TESTS=1 HOLOSCAN_RUN_DEADLINE_THREAD_TESTS=1 ctest --output-on-failure -V -R "^THREADING[.](LinuxThreadController[.](AppliesFifoReadback|RealtimeSetsResetOnFork|AppliesDeadline)$|Policies/RealtimeSnapshotRestore[.])"'
```

The SDK development container supplies `CAP_SYS_NICE`; `--user=0:0` makes it
effective for these test processes. A host/container policy may still deny
scheduling, in which case the test reports its skip reason. Verify the output
contains six passes before claiming privileged coverage. FIFO may pass under
an ordinary user through `RLIMIT_RTPRIO` even when Deadline cannot. Complete snapshot restoration
requires `CAP_SYS_NICE` for all three policies: clearing `SCHED_RESET_ON_FORK` is privileged even
when entering FIFO/Round Robin through the resource limit succeeds.

Each selected CTest entry runs in its own process, snapshots its scheduling
state, and restores it before exit. Keep this qualification inside the SDK
container; there is no need to change scheduling on an interactive host thread.
The restoration tests also change affinity between capture and restore. Deadline restoration
expands the captured mask before requesting the policy, as kernel admission requires.
The non-Linux rejection case remains a platform skip on Linux.

For coverage, reset counters once, run the complete configured suite as the
ordinary SDK user, then run these six cases against the same binaries without
resetting counters again. Generate the report afterward and record the full
suite results and privileged supplement separately. A supplement does not turn
an ordinary-user skip into a full-suite pass or establish another platform's
behavior. See [DEVELOP.md](../../DEVELOP.md) for coverage build configuration.
