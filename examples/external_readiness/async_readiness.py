# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own a native FD run while asyncio consumes bounded Channel output and handles cancellation."""

import asyncio
import contextlib
import threading
import uuid

import readiness_demo_native as native

import holoscan as hs
from holoscan import readiness


async def checkpoint():
    loop = asyncio.get_running_loop()
    reached = loop.create_future()
    loop.call_soon(reached.set_result, None)
    await reached


async def main():
    loop = asyncio.get_running_loop()
    started = loop.create_future()
    stopping = loop.create_future()
    release_stop = threading.Event()
    release_stop.set()
    released = threading.Event()
    instances = []

    class Reader(hs.Operator):
        pipe = hs.ResourceSlot("pipe", resource_type=native.PipeBurst)
        ready = hs.ReadableSource("ready")
        output = hs.Output(hs.payload.uint32)

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(self.pipe)
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            spec.resource_source(self.pipe, self.ready)
            spec.output(self.output)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

        def configure(self, ctx):
            self.owner = ctx.resource(self.pipe)
            instances.append(self)

        def start(self):
            loop.call_soon_threadsafe(started.set_result, None)

        def stop(self):
            loop.call_soon_threadsafe(stopping.set_result, None)
            # This bounded gate makes event-loop progress during cleanup observable.
            assert release_stop.wait(5), "event loop did not release the cleanup checkpoint"

        def release(self, _ctx):
            self.owner = None
            released.set()

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, _ctx):
            record = self.owner.consume()
            if record is not None:
                self.output.emit(record)

    graph = hs.Graph("async-fd-output")
    op = graph.op(Reader, "reader")
    endpoint = f"readiness-output-{uuid.uuid4().hex}"
    output = graph.export_topic(
        f"holomq://{endpoint}",
        hs.payload.uint32,
        endpoint_name=endpoint,
        bounds=hs.topics.EndpointBounds(
            subscriber=hs.topics.SubscriberEndpointBounds(queue_depth=8, max_borrowed_samples=1)
        ),
    )
    graph.add_flow(op.output, output.input, queue_depth=8)
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    selection = hs.select_resource(op, "pipe", resource_type=native.PipeBurst)

    with hs.channel.Runtime() as channels:
        subscriber = channels.subscriber(plan.endpoint_catalog, endpoint)
        aio = hs.channel.aio.Subscriber(subscriber)
        try:
            owner = native.PipeBurst(preload=False)
            bindings = hs.RunBindings()
            readiness.bind_resource_fd(bindings, selection, owner)
            async with hs.run_async(plan, bindings=bindings) as session:
                await asyncio.wait_for(started, 5)
                assert not await session.wait_async(timeout=0)
                passive = asyncio.create_task(session.wait_async())
                await checkpoint()
                passive.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await passive
                assert session.is_running
                assert not released.is_set()
                owner.send_burst()
                values = []
                for _ in range(8):
                    sample = await aio.receive(5)
                    values.append(sample.data)
                    del sample  # Respect the one-borrowed-sample endpoint bound.
                assert values == list(range(1, 9))
                session.request_stop()
                assert await asyncio.wait_for(session.wait_async(), 5)
                assert released.is_set()
                assert not owner.in_use
            assert session.termination is hs.RunTermination.STOPPED, session.summary()
            print("async_readiness: output=1..8 passive_cancel_kept_run=1 joined_cleanup=1")

            # Reuse the same Plan with a new Operator, resource and attachment set.
            started = loop.create_future()
            stopping = loop.create_future()
            released.clear()
            release_stop.clear()
            owner = native.PipeBurst(preload=False)
            bindings = hs.RunBindings()
            readiness.bind_resource_fd(bindings, selection, owner)
            sessions = []

            async def own_run():
                async with hs.run_async(plan, bindings=bindings) as owned:
                    sessions.append(owned)
                    await asyncio.Future()

            task = asyncio.create_task(own_run())
            try:
                await asyncio.wait_for(started, 5)
                task.cancel()
                await asyncio.wait_for(stopping, 5)
                task.cancel()  # Cancellation during owning exit still must join.
                heartbeat = 0
                for _ in range(3):
                    await checkpoint()
                    heartbeat += 1
                assert not task.done()
                assert not released.is_set()
                release_stop.set()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
                assert released.is_set()
                assert not owner.in_use
                assert sessions[0].termination is hs.RunTermination.STOPPED
                assert len(instances) == 2
                assert instances[0] is not instances[1]
                print(
                    f"async_readiness: owning_cancel_joined=1 cleanup_heartbeats={heartbeat} "
                    "reused_plan=1"
                )
            finally:
                release_stop.set()
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.wait_for(task, 5)
        finally:
            aio.detach()


if __name__ == "__main__":
    asyncio.run(main())
