# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose, compile, and naturally complete a finite Python pipeline."""

import argparse

import holoscan as hs


# [docs:begin operators]
class CounterSource(hs.Operator):
    """Publish one value on each successful callback, then close through EOS."""

    limit = hs.Param(10, recompile_required=True)
    out = hs.Output(hs.payload.uint32)

    def start(self):
        self.next_value = 0

    def contract(self):
        result = hs.Contract().trigger(hs.OnClock(period=hs.time.ms(10)))
        if self.limit >= 0:
            result.complete_after(self.limit)
        return result

    def compute(self, context):
        self.next_value += 1
        self.out.emit(self.next_value)


class DoubleIt(hs.Operator):
    """Double every accepted input sample."""

    samples = hs.Input(hs.payload.uint32)
    out = hs.Output(hs.payload.uint32)

    def compute(self, context):
        self.out.emit(self.samples.receive_data() * 2)


class PrintSink(hs.Operator):
    """Print each value accepted by the sink."""

    samples = hs.Input(hs.payload.uint32)

    def compute(self, context):
        print(f"tick {self.samples.receive_data()}")


# [docs:end operators]


# [docs:begin compose]
def main(limit: int = 10) -> None:
    """Compose the graph and wait for source EOS and downstream drain."""
    graph = hs.Graph("first-pipeline")
    source = graph.op(CounterSource, "source", limit=limit)
    doubler = graph.op(DoubleIt, "doubler")
    sink = graph.op(PrintSink, "sink")
    graph.add_flow(source.out, doubler.samples)
    graph.add_flow(doubler.out, sink.samples)

    plan = hs.compile(graph)
    if plan.diagnostics:
        print(plan.summary())
    if not plan:
        raise SystemExit(1)

    print(hs.inspect_resolved_defaults(plan).format(), end="")

    # For manual control, for example with a negative limit, replace hs.run(plan) with:
    # with hs.run_async(plan) as session:
    #     ...  # Wait for an application event in your UI/control loop.
    #     session.request_stop()
    #     session.wait()
    # Explicit stop does not promise EOS or downstream drain.
    session = hs.run(plan)
    if session.termination is not hs.RunTermination.COMPLETED or session.diagnostics:
        raise RuntimeError(f"unexpected run result: {session!r}, {session.diagnostics!r}")
    print("termination=completed")


# [docs:end compose]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="successful source calls before EOS (negative means unbounded)",
    )
    main(parser.parse_args().limit)
