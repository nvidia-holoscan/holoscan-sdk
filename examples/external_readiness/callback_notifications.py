# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native vendor-style callbacks with a typed disconnect/drain registration."""

import argparse

import readiness_demo_native as native
from readiness_demo import compile_graph

import holoscan as hs
from holoscan import readiness


class CallbackConsumer(hs.Operator):
    ready = hs.NotificationSource("ready")

    def __init__(self):
        self.binding = readiness.CallbackNotificationBinding()

    def setup(self, spec):
        spec.notification_source(self.ready, capacity=2, sender_reference_capacity=2)
        self.binding.declare(spec, self.ready)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

    def arm(self, context):
        self.backend = native.make_callback_backend()
        self.binding.bind(context, lambda emitter: native.install_callback(self.backend, emitter))

    def contract(self):
        return hs.Contract().trigger(hs.OnNotified(self.ready))

    def compute(self, context):
        if self.backend.activate() == 2:
            context.request_completion()

    def stop(self):
        self.backend.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-mode", choices=("default", "sleeping", "busy"), default="default")
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    graph = hs.Graph("native-callbacks-python")
    op = graph.op(CallbackConsumer, "consumer")
    plan = compile_graph(graph, op, args)
    with hs.run_async(plan) as session:
        assert session.wait(5), session.summary()
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    print("callback_notifications: accepted=2 activations=2 foreign_producer=1 drained=1")


if __name__ == "__main__":
    main()
