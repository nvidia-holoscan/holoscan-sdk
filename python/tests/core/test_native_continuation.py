# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cooperative work uses fresh callbacks and copied activation identities."""

import json

import pytest

import holoscan as hs


def compile_graph(graph):
    """Compile explicit local partitions without a GIL-domain warning."""
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW
        ),
    )
    assert plan.ok, plan.summary()
    return plan


def settle(plan):
    """Join a finite test run and stop it on a failed progress assertion."""
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5), "cooperative work did not settle"
    return session


# REQ: CONTRACT-035
def test_continuation_public_values_and_fluent_contract():
    contract = hs.Contract()
    assert contract.allow_continuation() is contract
    assert contract.seed_on_run_start() is contract
    assert hs.Tag.__module__ == "holoscan"
    assert hs.WorkActivationReason.__module__ == "holoscan"
    assert {"Tag", "WorkActivationReason"} <= set(hs.__all__)
    assert [(reason.name, reason.value) for reason in hs.WorkActivationReason] == [
        ("INPUT", 0),
        ("NOTIFICATION", 1),
        ("RUN_START_SEED", 2),
        ("CONTINUATION", 3),
    ]
    with pytest.raises(TypeError):
        hs.Tag()


# REQ: RUNTIME-113
@pytest.mark.parametrize("split", [False, True], ids=["single-partition", "split-partitions"])
def test_seed_runs_one_hundred_fresh_turns_per_new_session(split):
    records = {}
    expired = []
    started = []
    completed = []
    owner_count = 2 if split else 1

    class Seeded(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def start(self):
            started.append(self)

        def compute(self, context):
            assert len(started) == owner_count
            turns = records.setdefault(context.operator_path, [])
            turns.append((context.tag(), context.origin_tag(), context.activation_reason()))
            if len(turns) < 100:
                context.request_continuation()
                context.request_continuation()  # Repeating one action coalesces.
            else:
                context.complete_work_item()
                context.complete_work_item()
                expired.append(context)
                completed.append(context.operator_path)
                if len(completed) == owner_count:
                    context.request_completion()

    graph = hs.Graph("python-continuation-seeds")
    first = graph.op(Seeded, "first")
    graph.partition("first").add(first)
    if split:
        second = graph.op(Seeded, "second")
        graph.partition("second").add(second)
    plan = compile_graph(graph)
    document = json.loads(plan.json())
    assert len(document["partitions"]) == owner_count
    assert len({row["process_group"] for row in document["vertex_process_placements"]}) == 1

    for _ in range(2):
        records.clear()
        started.clear()
        completed.clear()
        session = settle(plan)
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert len(records) == owner_count
        for turns in records.values():
            assert len(turns) == 100
            tags, origins, reasons = zip(*turns, strict=True)
            assert len(set(tags)) == 100
            assert all(tag.valid and tag.reserved == 0 for tag in tags)
            assert all(origin == tags[0] for origin in origins)
            assert all(hash(origin) == hash(tags[0]) for origin in origins)
            assert (
                reasons
                == (hs.WorkActivationReason.RUN_START_SEED,)
                + (hs.WorkActivationReason.CONTINUATION,) * 99
            )
            tag = tags[0]
            assert isinstance(tag.sequence, int)
            assert tag.sequence > 0
            assert isinstance(tag.generation, int)
            assert tag.generation > 0
            assert repr(tag) == (
                f"Tag(sequence={tag.sequence}, generation={tag.generation}, reserved=0)"
            )
            for field in ("sequence", "generation", "reserved", "valid"):
                with pytest.raises(AttributeError):
                    setattr(tag, field, 0)
            with pytest.raises(TypeError):
                _ = tag < tags[1]
            with pytest.raises(TypeError):
                int(tag)
            assert tag != object()

    for context in expired:
        for name in (
            "tag",
            "origin_tag",
            "activation_reason",
            "request_continuation",
            "complete_work_item",
        ):
            with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
                getattr(context, name)()


# REQ: RUNTIME-113
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
def test_input_work_retains_owned_scalar_without_reconsuming_input(split):
    turns = []
    receives = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            self.out.emit(7)
            context.complete_work_item()

    class Receiver(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.INPUT:
                self.value = self.inp.receive().data
                receives.append(self.value)
            else:
                assert context.activation_reason() is hs.WorkActivationReason.CONTINUATION
            turns.append((self.value, context.tag(), context.origin_tag()))
            if len(turns) < 100:
                context.request_continuation()
            else:
                context.complete_work_item()
                context.request_completion()

    graph = hs.Graph("python-continuation-input")
    source = graph.op(Source, "source")
    receiver = graph.op(Receiver, "receiver")
    graph.add_flow(source.out, receiver["in"], queue_depth=1)
    if split:
        graph.partition("source").add(source)
        graph.partition("receiver").add(receiver)
    else:
        graph.partition("pipeline").add(source).add(receiver)
    plan = compile_graph(graph)
    assert len(json.loads(plan.json())["partitions"]) == (2 if split else 1)
    session = settle(plan)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert receives == [7]
    assert len(turns) == 100
    assert all(value == 7 and origin == turns[0][1] for value, _, origin in turns)
    assert len({tag for _, tag, _ in turns}) == 100


# REQ: RUNTIME-113
@pytest.mark.parametrize("failure", ["start", "callback", "conflicting-action"])
def test_failed_work_never_commits_a_staged_continuation(failure):
    turns = []
    caught = []

    class Failing(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def start(self):
            if failure == "start":
                raise RuntimeError("startup rejected")

        def compute(self, context):
            turns.append(context.tag())
            context.request_continuation()
            if failure == "callback":
                raise RuntimeError("callback rejected")
            with pytest.raises(hs.errors.InvalidArgumentError):
                context.complete_work_item()
            caught.append("complete")
            with pytest.raises(hs.errors.InvalidArgumentError):
                context.request_continuation()
            caught.append("retry")

    graph = hs.Graph("python-continuation-failure")
    graph.op(Failing, "probe")
    session = settle(compile_graph(graph))
    assert session.termination is hs.RunTermination.FAILED
    assert len(turns) == (0 if failure == "start" else 1)
    assert caught == (["complete", "retry"] if failure == "conflicting-action" else [])


# REQ: RUNTIME-113
def test_ordinary_callback_keeps_tag_but_rejects_cooperative_work_access():
    tags = []
    guarded = []

    class Ordinary(hs.Operator):
        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, context):
            tags.append(context.tag())
            assert context.activation.reason is hs.ActivationReason.NOMINAL
            for name in (
                "origin_tag",
                "activation_reason",
                "request_continuation",
                "complete_work_item",
            ):
                with pytest.raises(hs.errors.InvalidArgumentError):
                    getattr(context, name)()
                guarded.append(name)
            context.request_completion()

    graph = hs.Graph("python-ordinary-work-control")
    ordinary = graph.op(Ordinary, "ordinary")
    graph.partition("ordinary").add(ordinary)
    session = settle(compile_graph(graph))
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert len(tags) == 1
    assert tags[0].valid
    assert guarded == [
        "origin_tag",
        "activation_reason",
        "request_continuation",
        "complete_work_item",
    ]
