<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# External readiness

These finite Linux demonstrations use installed Core and Essential APIs. They require C++20,
CMake 4.0, the SDK's normal runtime prerequisites and, for Python, CPython 3.12 or newer with the
SDK Python packages. No camera, RDMA NIC or GPU execution is needed.

Choose the example that matches how your external work becomes observable:

| Application input | Start with |
| --- | --- |
| An existing readable file descriptor | `fd_wait_modes` or the FD mode in `readiness_demo.py` |
| A vendor callback that announces work | `callback_notifications` |
| Native status or a backlog that must be sampled | `condition_modes` |
| A resource configured by the application before the run | `configured_capture` |
| An asyncio application that owns run cancellation and cleanup | `async_readiness.py` |

The [External readiness guide](https://docs.nvidia.com/holoscan/sdk-user-guide/building-operators/external-readiness) explains the observation and
ownership contracts. These Standard-root examples use the automatic default clock; applications
that require an explicit or named clock can select one through the existing clock APIs.

- `fd_wait_modes`: a native typed resource owns a nonblocking pipe preloaded with eight records.
  Compute reads one ordered record per activation; observation never consumes payload.
- `condition_modes`: native status and a three-item backlog with explicit rising and level firing.
  Native checkpoints confirm held true and observed false; no timed sleep is used for assertions.
- `readiness_demo.py`: Python-authored FD and Condition consumers using the same native resources.
  The separately compiled `readiness_demo_native` extension uses the installed resource and
  Condition provider headers. Runtime never calls a Python polling evaluator.
- `rdma_admission` (optional component): a complete admission probe with an absent native
  channel/CQ pair. It checks joined failure with `RDMA_BACKEND_NOT_BUILT` when verbs headers were unavailable at SDK build time,
  or `kInvalidArgument` when verbs is compiled. It exercises no real completion events.
- `callback_notifications` and `callback_notifications.py`: two finite events from a native
  vendor-style producer thread. The installed callback provider header creates a typed native
  registration; teardown disconnects, drains and verifies that old posting authority is closed.
- `configured_capture` and `configured_capture.py`: a native configured idle capture with three
  synthetic host frames. Run both the operator default and external override twice through one Plan;
  check sequence, pixels, format/geometry/stride, timestamp/stream epoch and joined cleanup. The same
  backend supports the SDK's negative admission and restart tests. No Camera device is opened.
- `async_readiness.py`: an owning async context, finite catalog output with `channel.aio`, passive
  waiter cancellation and cancellation during cleanup. A heartbeat proves the event loop remains
  responsive until cleanup joins. The same Plan runs again with fresh Operators and bindings.

See [External readiness](https://docs.nvidia.com/holoscan/sdk-user-guide/building-operators/external-readiness)
and [Configuring applications](https://docs.nvidia.com/holoscan/sdk-user-guide/configuration/configuring-applications).

## Build against an installed SDK

From the SDK source root, set `HSDK_PREFIX` to your installed SDK prefix:

```bash
cmake -S examples/external_readiness -B build-readiness-demo \
  -DCMAKE_PREFIX_PATH="$HSDK_PREFIX"
cmake --build build-readiness-demo -j 4
ctest --test-dir build-readiness-demo --output-on-failure
```

The same CMake project is installed at
`$HSDK_PREFIX/lib/holoscan/examples/external_readiness`. Use that directory with `-S` to verify the
installed example sources without an SDK source checkout. Replace `lib` with the SDK's configured
library directory when different. The shared sources and `../cmake/HoloscanExampleInstall.cmake`
are owned once by `holoscan-core-examples`; install that component together with
`holoscan-essential` and `holoscan-essential-examples`. The optional RDMA executable belongs to
`holoscan-rdma-readiness-examples` and requires `holoscan-rdma-readiness`. These example components
are opt-in additions to the existing Core, Essential and RDMA package groups:
`cpack -D HOLOSCAN_CPACK_INCLUDE_EXAMPLES=ON`. They create no additional package group.

Choose a fresh build directory for each SDK configuration. The standalone project automatically
builds Python examples only when the selected SDK prefix contains both the Core and readiness
Python facades and native extensions. The installed umbrella project still enables other Core
Python examples when only Core Python is installed, while skipping readiness Python examples.
These automatic choices are recomputed on each configure and are not cached. An explicit
`-DHOLOSCAN_BUILD_PYTHON_EXAMPLES=ON` diagnoses a missing selected payload; `OFF` skips Python and
nanobind discovery for the standalone readiness project. Remove a prior cache override with
`-UHOLOSCAN_BUILD_PYTHON_EXAMPLES` to restore automatic selection. Host-installed packages do not
substitute for files missing from the selected SDK prefix.

To add Python, install nanobind 3.0.1 in your selected Python environment and configure its native
provider with the same interpreter used for the SDK packages:

```bash
python3 -m pip install nanobind==3.0.1
cmake -S "$HSDK_PREFIX/lib/holoscan/examples/external_readiness" -B build-readiness-python \
  -DCMAKE_PREFIX_PATH="$HSDK_PREFIX" -DHOLOSCAN_BUILD_PYTHON_EXAMPLES=ON \
  -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build-readiness-python -j 4
ctest --test-dir build-readiness-python --output-on-failure
```

The installed example first searches for a compatible CMake package, then queries the selected
Python interpreter for nanobind's CMake directory when no candidate package was found. An
incompatible candidate found by normal CMake search fails configuration. An explicit
`nanobind_DIR` selects that directory alone; an absent or incompatible package there fails
configuration instead of falling back to a different installation. Use
`-Dnanobind_DIR="$(python3 -m nanobind --cmake_dir)"` to select an external package explicitly.
The example does not download dependencies or install nanobind into the SDK.

The optional RDMA probe is included when the selected SDK exports its RDMA readiness component.
RDMA Python bindings are not required by these examples. Installing a component does not change
backend availability in an already installed SDK. Real event handling additionally needs a module-owned nonblocking channel/CQ, producer setup
and hardware qualification; compute owns CQE retrieval, while Runtime owns completion notifications.

CTest sets the native example module and installed SDK package paths. When running Python files
directly, include `build-readiness-python/python` and the SDK's Python package directory in
`PYTHONPATH`. The native module is also installed beside the Python scripts in an SDK that builds
these examples. It is example code, not a new public SDK module. The helper requires the matching
SDK and Python binding build; a separately obtained wheel is not automatically compatible.
Debian packages intentionally omit the SDK Python runtime, even when the opt-in examples include
Python scripts and this helper. Their native examples run independently. A complete matching
source install or archive payload supplies the Python prerequisites used above.

With individually selected native install components, install
`holoscan-essential-python_libs` for FD/callback bindings and
`holoscan-rdma-readiness-python_libs` for RDMA bindings, together with their native libraries
and Core Python dependencies. Use explicit imports such as
`from holoscan import readiness, rdma_readiness` so type checkers see the selected subpackages.
The native Core root stub does not declare optional adapter attributes; the full Core wheel
bundles both adapters and declares those attributes in its root stub. Plain Core import and
`dir(holoscan)` discover available adapters without loading their native extensions.

## Select observation mode

```bash
./build-readiness-demo/fd_wait_modes
./build-readiness-demo/fd_wait_modes --wait-mode=sleeping
./build-readiness-demo/fd_wait_modes --wait-mode=busy
./build-readiness-demo/condition_modes --wait-mode=sleeping
./build-readiness-demo/condition_modes --wait-mode=busy
```

The omitted option leaves the SDK's sleeping default untouched. Explicit choices change only
`ThreadPlacement::wake_mode`. The C++ executables also accept `--cpu=N`: select a CPU allowed by the
process affinity/cpuset and your deployment. Busy polling uses a dedicated Runtime partition lane,
but the SDK does not reserve that physical CPU from other host processes. Compilation rejects an
unavailable required placement and prints its Plan diagnostics; inspect requested and accepted
placement rather than assuming an affinity or scheduling request was honored.

Each executable prints the accepted lane/mode. The FD example checks a stable compute thread and
all eight ordered records, then releases its exclusive resource lease after joining. Its
`observer=partition-owner` label describes the SDK's native lowering contract; it is not a second
instrumented FD-observer thread measurement. The Condition example directly checks native
evaluation and compute thread identity on every activation.

Expected Condition invariants in both languages and both modes:

| Source and firing | Activations | Remaining work |
| --- | --- | --- |
| Status, rising | 2 across initial true, held true, observed false, new true | None |
| Status, level | 2 while true, then bounded completion | None |
| Backlog, rising | 1, then controller stop after observing held true | 2 |
| Backlog, level | 3, then bounded completion | 0 |

Evaluation counts can vary with busy polling and scheduling. Assertions use observed phases and
activation counts, not an assumed evaluation count or a latency threshold. The status semaphores
belong to this native example resource; `ConditionFlag` keeps its public `get()`/`set()` API.

## Capture streaming ownership

An external capture is configured and idle before attachment. `bind_resource_fd` derives its FD
from that exact native owner and stages both as one transaction. Configure validates the selected
format; it creates a default only when no override exists. Arm binds the default FD, and the
operator controls Start/Stop while holding exclusive native use. Managed close or reconfiguration
must acquire the same lease; raw external mutation cannot be made safe by reference counting.

The synthetic resource uses 8x2 bytes, stride 8, format identifier 1 and a configured FPS rational
30/1. It writes a finite burst; the FPS value is metadata, not a claim of real-time pacing. Stop
returns any queued synthetic frames, so a restarted stream cannot expose the previous epoch.
Expected summaries for both C++ and Python are:

```text
configured_capture: selection=default runs=2 frames=6 joined=1 synthetic=1
configured_capture: selection=external runs=2 frames=6 joined=1 synthetic=1
```

The separate Camera module still owns V4L2 negotiation, real buffers, Tensor publication, capture
quality and device-error policy. This example does not implement or qualify that downstream port.

## Bounded reads and finite CQE work

`PipeBurst.consume()` makes one read attempt. `EAGAIN`, `EWOULDBLOCK` or `EINTR` returns no
record (`None` in Python), without advancing the count or emitting output. A zero-byte read before
the finite burst completes raises an explicit EOF/truncation error. The example-private
`pipe_burst_test` covers an empty pipe followed by the ordered eight-record burst, injected
one-attempt transient errors, partial EOF and a fatal read error. The callback examples retain
their existing exact two-post/two-activation and disconnect/drain checks.

A persistent unread FD may consume a worker continuously even in sleeping placement: each retired
activation permits another level observation. Bounded compute and explicit application progress
or stop remain necessary; sleeping placement is not a throttle for an always-ready descriptor.

The optional `rdma_admission` remains a negative admission probe with zero hardware events.
For a finite CQE algorithm, bound all completion-producing operations from every producer sharing
the CQ, state how many CQEs each can produce, close admission, and prohibit replenishment while
draining. Track pending, queued and processed identities and preserve
`admitted = pending + queued + processed`. Poll at most the remaining admitted bound, with bounded
work per entry; stop at empty but complete only after all admitted work is accounted for.
A pending operation can complete later without reopening admission.

The private native tests distinguish five CQEs from two logical producer IDs under one event from a
real event whose CQ is temporarily empty; they do not run competing producer threads.
CQ size, event count and acknowledgement batch size are not
CQE work bounds. Leaving unread CQEs after an arbitrary per-turn poll limit does not guarantee a
new event or activation. These fake-backend checks do not qualify actual NIC event races or
provider teardown.

## Functional evidence and performance experiments

Every case has finite termination and a CTest timeout. Tests require successful joined cleanup,
ordered records, exclusive-owner release and the exact firing invariants. `async_readiness.py`
uses endpoint queue depth eight and one borrowed sample, releasing each sample before the next.
Passive cancellation preserves the run; owning cancellation stops and joins it.

These verbose examples are not latency benchmarks. A comparison campaign needs a separately
controlled workload with printing disabled, identical record counts, build/library identities,
affinity and scheduling, and the same host/device. Record idle CPU, throughput, context switches
and readiness-to-compute distributions; report variability and competing host work. Do not infer
performance neutrality or physical camera/RDMA qualification from functional success.

### Native RDMA library lifetime

Linux builds with verbs headers compile the completion-event backend automatically. The backend
opens `libibverbs.so.1` only when a native resource is bound. Plain Core and adapter imports do not
load that library. Missing libraries or required symbols produce a typed attach-time unsupported
error; the SDK does not bundle verbs or require it for ordinary Core use. Native builds without
verbs headers retain the typed unavailable backend.

The owning provider must retain its own DSO dependencies through native-owner destruction,
including before first bind and for aliases retained independently of the SDK. The SDK pin
covers only the verbs library it acquires. A borrowed C++ view does not transfer ownership.
For a typed Python resource, the wrapper and each attachment retain the library acquired by the
SDK until after the native owner they hold is released, including rejected attachments. Inherited
SDK loader pins and typed Python resource wrappers reject child attachment; the child does not
retire their inherited native state or unload the inherited library. The provider remains
responsible for process safety of independently borrowed C++ objects. Deterministic verbs fixtures
test loader and event-accounting behavior; they do not establish physical NIC qualification.
