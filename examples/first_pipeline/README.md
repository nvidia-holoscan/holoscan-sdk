# first_pipeline — a finite source, transform, and sink

The [User Guide tutorial](https://docs.nvidia.com/holoscan/sdk-user-guide/getting-started/first-pipeline)
contains checked excerpts of both source files. A 10 ms clock source emits ten
`uint32` values; `DoubleIt` doubles them; the sink prints each value. The application
checks natural completion after joining.

```mermaid
flowchart LR
    source["CounterSource: OnClock + complete_after(10)"] --> doubler["DoubleIt: default OnEach"]
    doubler --> sink["PrintSink: default OnEach"]
```

## Defaults and remaining choices

| Setting | This example |
| --- | --- |
| Input/edge depth | Omitted; no rate/history evidence, so the one-entry fallback applies. |
| Policy | Default `kBlocking`, preserving accepted samples. |
| Output burst | Default one publication per compute call. |
| Transform/sink contract | Omitted; one connected input synthesizes `OnEach` with the same execution/sizing eligibility and `core_synthesized` provenance. |
| Source | Explicit `OnClock` period; configurable `limit`, default ten successful calls. |
| Clock | Compiler-resolved real-time clock for this Standard-profile root, with synthesized origin. |
| Memory pool | No Tensor pool is needed for this scalar pipeline. |

A blocking queue can still refuse a publication with `kBackpressured`.
Cross-lane credit retry is conditional and bounded; same-lane progress cannot
happen while its producer waits. Propagating that error normally fails the run.
The period reduces expected load, not the possibility of a scheduling stall.
Neither larger queues nor a slower source proves lossless pacing.

`complete_after` counts successful callbacks, including successful no-op ticks.
This source emits exactly once per successful call. It closes through EOS and
lets the chain drain before natural `kCompleted` / Python `COMPLETED`.
`request_completion()` instead requests immediate success without a drain
promise. An active unbounded source prevents natural whole-graph completion.

## Build and run

With an installed SDK, from the SDK source root:

```bash
cmake -S examples/first_pipeline/cpp -B build/first-pipeline
cmake --build build/first-pipeline
build/first-pipeline/first_pipeline
python3 examples/first_pipeline/python/first_pipeline.py
```

Point `-Dholoscan_DIR=` at the directory containing `holoscan-config.cmake` when
needed. The SDK development build registers `EXAMPLE_CPP_FIRST_PIPELINE_TEST`
and `EXAMPLE_PYTHON_FIRST_PIPELINE_TEST`; use the top-level SDK tooling there.
No GPU or external Python operator provider is needed.

## Configure source completion

Both programs accept `--limit COUNT`, with a default of 10. For example:

```bash
build/first-pipeline/first_pipeline --limit 3
python3 examples/first_pipeline/python/first_pipeline.py --limit 3
```

The signed `limit` Parameter has these meanings:

| Value | Source behavior |
| --- | --- |
| Positive | Close outputs through EOS after that many successful compute calls, then drain downstream. |
| Zero | Close outputs without invoking compute. |
| Negative | Omit `complete_after` entirely; keep running until explicitly stopped or otherwise terminated. |

C++ reads `params().limit` while building the contract; Python reads `self.limit`.
The application binds the value with `source.set_params(...)` in C++, or the
`limit=` argument to `graph.op(...)` in Python. It is `recompile_required`:
changing it requires a new graph compilation, not rebuilding the C++ binary.
The negative convention belongs to this example, not to `ComputeCalls`, whose
unsigned limit has no unbounded sentinel.

Both source files include a commented `run_async` / `request_stop` / `wait`
alternative for an external UI/control loop. Explicit stop does not promise
EOS or downstream drain. The default application path below checks natural
completion; a manually stopped run has a different terminal result.

## Output and checks

Both programs first print the resolved-defaults report, then run.

With the default limit, both programs print `tick 2`, `tick 4`, …, `tick 20`, followed by:

```text
termination=completed
```

They check the exact natural-completion state. Tests verify every value in order.
The sink prints directly, so neither program needs a shared collection,
progress mutex, observation thread, or stop handshake. C++ uses `run_and_wait()`
with cooperative SIGINT/SIGTERM handling to inspect the outcome; Python's
caller-managed `hs.run()` returns its terminal session and checks Python signals.
A C++ blocking `run()` return code alone cannot distinguish natural from
requested completion. Process-signal handling remains the application's choice.

Compile diagnostics include accepted-plan warnings through `log_diagnostics()`
or Python's `plan.summary()`. Compilation supplies this Standard root's real-time
clock. Explicit clocks take precedence; declaring a clock without selecting it
reports `TEMPORAL_CLOCK_UNDECLARED`. Reusable children and other profiles
retain explicit clock configuration.

## One explicit override

Replace the source-to-transform connection with:

```cpp
graph.add_flow(source->out, doubler->in,
               holoscan::ConnectionOptions{.queue_depth = 4U});
```

Python's spelling is `graph.add_flow(source.out, doubler.samples, queue_depth=4)`.
The explicit depth is exact authority, not a floor automatic sizing may enlarge.
Tests configure the shipped source Parameter to cover zero and finite limits,
negative limits with explicit stop, and explicit-depth cases.

## Next examples

- [First operator](../first_operator/README.md): contract omission and multi-input intent.
- [Running and stopping](../running_and_stopping/README.md): natural completion,
  requested completion, explicit stop, failure, and signal ownership.
- [Tensors 101](../tensors_101/README.md): finite bounds and compiler-managed pools.
