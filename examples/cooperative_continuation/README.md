<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Cooperative continuation

The C++ and Python programs implement the same two finite pipelines using public Core
APIs. Each supports `--split` to place every operator in its own partition in one
process. All images use host memory; a CUDA device is not needed to run them.

| Mode | Behavior | Checked result |
| --- | --- | --- |
| `counter` | One startup seed, then 99 requested continuation turns | Exactly 100 distinct activations and values `0..99` |
| `images` | Two input records request 100 images and one image; output depth is one | First job finishes before the next input is admitted; all 101 owned Tensor images arrive in order |

The counter uses a finite 100-slot scalar queue so capacity cannot add callbacks. The
image example keeps one owning pending Tensor across any blocked publication and
registers its capacity-wait token. The observed wait count may be zero: natural
scheduling does not force backpressure. Deterministic capacity tests in
`tests/runtime/test_run_session_capacity.cpp` and
`python/tests/core/test_native_continuation_capacity.py` separately force rejection
and verify wake behavior.

Neither program uses a wake topic, timer trigger, helper retry worker, callback-count
completion limit, or whole-run completion request. The finite source explicitly seals
EOS; input jobs and downstream outputs drain before successful run completion. The
five-second wait bounds the example's success path, and timeout cleanup stops and joins
a failed session.

These examples exercise continuation and natural EOS. For restart after accepted work
drains, see `docs/cooperative_continuation.mdx`. The additive
`request_restart_with_admission()` API takes `LifecycleRestartAdmissionOptions` with
`restart`, `admission`, and `drain_timeout` (seconds in Python). The default is
`REJECT_IF_BUSY`; `DRAIN_THEN_RESTART` requires a positive finite timeout and a supported
local direct route. `inspect_restart()` exposes `receipt_view` and the opaque
`effective_deadline_ns`; `withdraw_restart()` withdraws the caller's own contribution
before restart entry. Exact duplicate requests have separate receipts and share the
first deadline. Lifecycle restart does not reseed or reopen committed source EOS.

Queued drain allows accepted jobs and their continuations to finish while new upstream
jobs wait. It does not freeze all Parameters: independently admissible `NextCompute`
updates remain available, and plain restart uses the published Parameters at lifecycle
callback entry. Updates requiring an overlapping lifecycle transaction reject.

Queued drain rejects RuntimePool or TensorSchema allocations owned inside its affected
or immediate-upstream boundary before any cut or receipt. The owning pass-through
host Tensor route used here remains supported; unrelated pools do not affect admission.

## Python

From the SDK source root, with the SDK Python package and NumPy available:

```bash
python3 examples/cooperative_continuation/python/cooperative_continuation.py counter
python3 examples/cooperative_continuation/python/cooperative_continuation.py counter --split
python3 examples/cooperative_continuation/python/cooperative_continuation.py images
python3 examples/cooperative_continuation/python/cooperative_continuation.py images --split
```

## C++

Build the `cooperative_continuation` example target with the SDK's example build.
Run the resulting executable from its build directory:

```bash
./cooperative_continuation counter
./cooperative_continuation counter --split
./cooperative_continuation images
./cooperative_continuation images --split
```

The image values are 8×8 `uint32` pixels: `0..99` for the first job and `1000` for
the next job. Every pixel is verified. The C++ Tensor's memory reference owns its
pixel vector; Python Tensor ownership retains its NumPy allocation. No callback-scoped
input view or execution context is kept for a later turn.
