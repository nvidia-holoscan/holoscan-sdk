# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python-authored consumers; resource observation is native on the Runtime partition."""

import argparse
import json

import readiness_demo_native as native

import holoscan as hs
from holoscan import execution, readiness


def compile_graph(graph, op, args):
    graph.partition("worker").add(op)
    options = hs.CompileOptions()
    if args.wait_mode != "default" or args.cpu is not None:
        options.deployment.bind_thread_placement(
            "worker",
            execution.ThreadPlacement(
                probe_failure_policy=execution.ProbeFailurePolicy.FAIL_ADMISSION,
                wake_mode=(
                    execution.WakeMode.BUSY_POLL
                    if args.wait_mode == "busy"
                    else execution.WakeMode.SLEEPING_WAITSET
                ),
                affinity=execution.CPUAffinity([args.cpu]) if args.cpu is not None else None,
            ),
        )
    plan = hs.compile(graph, options)
    assert plan.ok, plan.summary()
    for lane in json.loads(plan.json())["execution_lanes"]:
        mode = lane["accepted_placement"]["wake_mode"]
        assert mode == (1 if args.wait_mode == "busy" else 0)
        print(f"requested={args.wait_mode} accepted={mode} owner_lane={lane['execution_lane']}")
    return plan


def fd_demo(args):
    class Reader(hs.Operator):
        pipe = hs.ResourceSlot("pipe", resource_type=native.PipeBurst)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(self.pipe)
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            spec.resource_source(self.pipe, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            self.owner = ctx.resource(self.pipe)
            assert self.owner is not None

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            record = self.owner.consume()
            if record is not None and record == 8:
                ctx.request_completion()

    graph = hs.Graph("python-fd-modes")
    op = graph.op(Reader, "reader")
    plan = compile_graph(graph, op, args)
    owner = native.PipeBurst()
    with hs.RunBindings() as bindings:
        readiness.bind_resource_fd(
            bindings, hs.select_resource(op, "pipe", resource_type=native.PipeBurst), owner
        )
        with hs.run_async(plan, bindings=bindings) as session:
            # Detect a stalled demo; leaving the context joins resource cleanup.
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    assert owner.consumed == 8
    assert not owner.in_use
    print("fd_wait_modes: records=8 ordered=1 observer=partition-owner")


def condition_demo(args, *, backlog, firing):
    rising = firing is hs.ConditionFiring.RISING_EDGE

    class Consumer(hs.Operator):
        work = hs.ResourceSlot("work", resource_type=native.SampledWork)

        def setup(self, spec):
            spec.resource(self.work)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            self.owner = ctx.resource(self.work)

        def contract(self):
            bounds = {"invocation_budget": hs.time.ms(100)}
            if args.wait_mode != "busy":
                bounds["poll_period"] = hs.time.ms(1)
            condition = native.work_condition(self.work, hs.ConditionOptions(**bounds))
            return hs.Contract().trigger(hs.OnCondition(condition, firing=firing))

        def compute(self, ctx):
            count = self.owner.activate()
            if (not backlog and count == 2) or (backlog and not rising and count == 3):
                ctx.request_completion()

    graph = hs.Graph("python-condition-modes")
    op = graph.op(Consumer, "consumer")
    plan = compile_graph(graph, op, args)
    owner = native.SampledWork(backlog)
    with hs.RunBindings() as bindings:
        hs.bind_resource(
            bindings, hs.select_resource(op, "work", resource_type=native.SampledWork), owner
        )
        with hs.run_async(plan, bindings=bindings) as session:
            if rising:
                assert owner.wait_held(), "held-true observation checkpoint timed out"
                assert owner.activations == 1
                if backlog:
                    assert owner.remaining == 2
                    session.request_stop()
                else:
                    owner.set_status(False)
                    assert owner.wait_false(), "false observation checkpoint timed out"
                    owner.set_status(True)
            assert session.wait(5), session.summary()
        expected = (
            hs.RunTermination.STOPPED
            if backlog and rising
            else hs.RunTermination.REQUESTED_COMPLETED
        )
        assert session.termination is expected, session.summary()
    assert owner.activations == ((1 if rising else 3) if backlog else 2)
    assert not owner.in_use
    print(
        f"condition_modes: source={'backlog' if backlog else 'status'} firing={firing.name} "
        f"evaluations={owner.evaluations} activations={owner.activations} "
        f"remaining={owner.remaining if backlog else 0} same_owner=1"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-mode", choices=("default", "sleeping", "busy"), default="default")
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    fd_demo(args)
    for backlog in (False, True):
        for firing in (hs.ConditionFiring.RISING_EDGE, hs.ConditionFiring.LEVEL_TRIGGERED):
            condition_demo(args, backlog=backlog, firing=firing)


if __name__ == "__main__":
    main()
