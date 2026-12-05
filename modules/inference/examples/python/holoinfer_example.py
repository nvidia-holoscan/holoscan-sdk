# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the InferenceOp YAML examples with synthetic device tensors."""

import argparse
import importlib
import math
import threading
import time
from pathlib import Path


def parse_args():
    """Match the C++ driver's configuration and tick options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ticks", type=int, default=10)
    args = parser.parse_args()
    if args.ticks <= 0:
        parser.error("--ticks must be a positive integer")
    return args


def run_example(config_path, ticks):
    """Feed the configured boundary ports and wait for a finite inference run."""
    cp = importlib.import_module("cupy")
    yaml = importlib.import_module("yaml")
    hs = importlib.import_module("holoscan")
    inference_op = importlib.import_module("holoscan_inference.operators").InferenceOp

    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    graph = hs.Graph("holoinfer-example", default_clock=hs.RealtimeClock)
    # The native loader owns operator validation and YAML-relative model-path resolution.
    inference = inference_op(graph, "infer", config_path=str(config_path))
    inputs = {name for names in config["input_map"].values() for name in names}
    outputs = {name for names in config["output_map"].values() for name in names}
    input_names = sorted(inputs - outputs)
    output_names = sorted(outputs - inputs)
    if not input_names or not output_names:
        raise ValueError("configuration must declare external input and output tensors")

    shape = (1, 256, 256) if config.get("dynamic_input_dims", False) else (1, 3, 256, 256)
    received = dict.fromkeys(output_names, 0)
    tick_times = []
    changed = threading.Lock()
    completed = threading.Event()
    output_attributes = [f"output_{index}" for index in range(len(input_names))]

    class TensorFeeder(hs.Operator):
        def setup(self, spec):
            self.sent = 0
            for attribute in output_attributes:
                spec.output(getattr(self, attribute)).produces_tensor(
                    hs.tensor.OutputSpec(
                        storage="runtime_pool",
                        memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                        dtype="float32",
                        rank=len(shape),
                        bounds=hs.tensor.TensorBounds(max_byte_span=math.prod(shape) * 4),
                    )
                )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.us(100)))

        def compute(self, context):
            # Keep one activation in flight so every external output can drain before the next
            # input set. All input ports receive the same capture time for OnAligned inference.
            with changed:
                if self.sent >= ticks or min(received.values()) < self.sent:
                    return
            with context.stream():
                for attribute in output_attributes:
                    output = getattr(self, attribute)
                    with output.allocate_tensor(
                        shape=shape,
                        dtype="float32",
                        options=hs.EmitOptions(capture_time=context.activation_time),
                    ) as loan:
                        cp.cuda.runtime.memsetAsync(
                            loan.tensor.data,
                            0,
                            loan.tensor.nbytes,
                            cp.cuda.get_current_stream().ptr,
                        )
            self.sent += 1

    # Hosted operators declare ports on their class; generate one descriptor per YAML input.
    feeder_type = type(
        "ConfiguredTensorFeeder",
        (TensorFeeder,),
        {
            attribute: hs.Output(name, hs.payload.Tensor)
            for attribute, name in zip(output_attributes, input_names, strict=True)
        },
    )
    feeder = graph.op(feeder_type, "feeder")
    for name in input_names:
        graph.add_flow(feeder[name], inference[name], queue_depth=4)

    def sink_type(output_name):
        class TensorSink(hs.Operator):
            inp = hs.Input("input", hs.payload.Tensor)

            def setup(self, spec):
                spec.input(self.inp, queue_depth=4)

            def contract(self):
                return hs.Contract().trigger(hs.OnEach(self.inp))

            def compute(self, context):
                self.inp.receive_data()
                with changed:
                    received[output_name] += 1
                    if output_name == output_names[0]:
                        tick_times.append(time.monotonic())
                    if min(received.values()) >= ticks:
                        completed.set()

        return TensorSink

    for name in output_names:
        sink = graph.op(sink_type(name), f"sink_{name}")
        graph.add_flow(inference[name], sink["input"], queue_depth=4)

    deployment = hs.execution.DeploymentBinding()
    for operator_path, names in (("feeder", input_names), ("infer", output_names)):
        for name in names:
            deployment.bind_tensor_output_device(
                operator_path=operator_path,
                output_port=name,
                device=hs.execution.DeviceId(0),
            )
    plan = hs.compile(graph, hs.CompileOptions(deployment=deployment))
    if not plan.ok:
        raise RuntimeError(plan.summary())

    wall_start = time.monotonic()
    with hs.run_async(plan) as session:
        try:
            deadline = time.monotonic() + 30
            while not completed.wait(0.01) and time.monotonic() < deadline:
                if session.wait(timeout=0):
                    break
        finally:
            session.request_stop()
            if not session.wait(timeout=10):
                raise TimeoutError("inference run did not stop within 10 seconds")
    if not completed.is_set() or session.diagnostics:
        raise RuntimeError(
            f"inference did not complete {ticks} ticks: {received}; "
            f"diagnostics={session.diagnostics!r}"
        )
    if session.termination is not hs.RunTermination.STOPPED:
        raise RuntimeError(f"unexpected termination: {session.termination}")

    print(f"Config: {config_path.name}")
    for index, timestamp in enumerate(tick_times, start=1):
        print(f"  tick {index}: {(timestamp - wall_start) * 1000:.3f} ms")
    print(f"Summary: {ticks} ticks in {(time.monotonic() - wall_start) * 1000:.3f} ms")


def main():
    """Parse options before loading the GPU runtime or optional dependencies."""
    args = parse_args()
    run_example(args.config.resolve(), args.ticks)


if __name__ == "__main__":
    main()
