# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite counter and input-driven owned images, with natural EOS completion."""

import argparse

import numpy as np

import holoscan as hs


def run_counter(split):
    """Verify exactly one startup seed and 99 continuation activations."""
    received = []
    turns = []

    class Counter(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=1)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.RUN_START_SEED:
                self.next_value = 0
            turns.append((context.tag(), context.origin_tag(), context.activation_reason()))
            # The 100-slot route holds the entire finite stream, so this example
            # measures the exact turn count independently of capacity retries.
            self.out.emit(self.next_value)
            self.next_value += 1
            if self.next_value < 100:
                context.request_continuation()
            else:
                context.request_source_end_of_stream()

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("continuation-counter")
    source = graph.op(Counter, "counter")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=100)
    place_and_drain(graph, [source, sink], split)
    assert received == list(range(100))
    assert len(turns) == 100
    assert len({tag for tag, _, _ in turns}) == 100
    assert all(origin == turns[0][0] for _, origin, _ in turns)
    assert [reason for _, _, reason in turns] == [hs.WorkActivationReason.RUN_START_SEED] + [
        hs.WorkActivationReason.CONTINUATION
    ] * 99
    print("counter: 0..99; one seed, 99 continuations; natural EOS")


def run_images(split):
    """Turn two finite input records into 100 + 1 ordered, owned host images."""
    admitted = []
    received = []
    origins = []
    blocked_attempts = []

    class EndOfInputRecords(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=2)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            # Each count is a real application end-of-input record: reconstruct
            # this many images from a finished acquisition. It is not runtime EOS.
            self.out.emit(100)
            self.out.emit(1)
            context.request_source_end_of_stream()

    class Reconstruct(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        images = hs.Output("images", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=2)
            spec.output(self.images, max_emits_per_compute=1).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="pass_through",
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype="uint32",
                    rank=2,
                    bounds=hs.tensor.TensorBounds(max_shape=(8, 8)),
                )
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.INPUT:
                self.count = self.inp.receive_data()
                assert self.count in (1, 100)
                # This also checks that the second input cannot replace a live job.
                assert not admitted or self.index == 100
                self.job = len(admitted)
                admitted.append(self.count)
                self.index = 0
                self.pending = None
                origins.append(context.origin_tag())
            else:
                assert context.activation_reason() is hs.WorkActivationReason.CONTINUATION
                assert context.origin_tag() == origins[self.job]
            if self.pending is None:
                # DLPack ownership keeps the NumPy allocation alive after this expression.
                self.pending = hs.Tensor.as_tensor(
                    np.full((8, 8), self.job * 1000 + self.index, dtype=np.uint32)
                )
            attempt = self.images.try_emit(self.pending)
            if attempt.blocked:
                wait_token = attempt.wait_token
                assert wait_token is not None, "blocked publication has no wait token"
                blocked_attempts.append((self.job, self.index))
                context.request_continuation_when_writable(wait_token)
                return  # Keep the same owned Tensor and index for the next turn.
            assert attempt.accepted
            self.pending = None
            self.index += 1
            if self.index < self.count:
                context.request_continuation()
            # No action completes this job. Upstream EOS still drains the queued job.

    class ImageSink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            image = np.from_dlpack(self.inp.receive_data())
            expected = len(received) if len(received) < 100 else 1000
            assert image.shape == (8, 8)
            assert image.dtype == np.uint32
            assert np.all(image == expected)
            received.append(expected)

    graph = hs.Graph("continuation-images")
    records = graph.op(EndOfInputRecords, "records")
    reconstruct = graph.op(Reconstruct, "reconstruct")
    sink = graph.op(ImageSink, "sink")
    graph.add_flow(records.out, reconstruct["in"], queue_depth=2)
    graph.add_flow(reconstruct.images, sink["in"], queue_depth=1)
    place_and_drain(graph, [records, reconstruct, sink], split)
    assert admitted == [100, 1]
    assert origins[0] != origins[1]
    assert received == list(range(100)) + [1000]
    print(
        f"images: 100 + 1 ordered owned images; {len(blocked_attempts)} capacity waits; natural EOS"
    )


def place_and_drain(graph, operators, split):
    """Run one process with one or several partitions and a bounded completion wait."""
    if split:
        for index, operator in enumerate(operators):
            graph.partition(f"partition-{index}").add(operator)
    else:
        partition = graph.partition("pipeline")
        for operator in operators:
            partition.add(operator)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW
        ),
    )
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        if not session.wait(timeout=5):
            raise TimeoutError("finite continuation pipeline did not drain")
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("counter", "images"))
    parser.add_argument("--split", action="store_true", help="use a partition per operator")
    args = parser.parse_args()
    (run_counter if args.scenario == "counter" else run_images)(args.split)


if __name__ == "__main__":
    main()
