# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the Vision image and detection branches with three deterministic CUDA frames."""

import threading
import time

import cupy as cp
import numpy as np

import holoscan as hs
from holoscan.schema import Header, Image
from holoscan.schema.image import ColorSpace, ImageEncoding
from holoscan_vision import operators as vision

FRAME_COUNT = 3
IMAGE_VALUES = np.arange(16, dtype=np.uint8).reshape(4, 4, 1) + np.array(
    [0, 20, 40], dtype=np.uint8
)
MAP_VALUES = np.array([[[1, 1], [2, 1]], [[1, 2], [2, 2]]], dtype=np.float32)
BOXES_VALUES = np.array([[[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 5, 5]]], dtype=np.int16)
SCORES_VALUES = np.array([[0.9, 0.8, 0.7]], dtype=np.float32)
EXPECTED_IMAGE = np.array([5, 6, 9, 10, 15, 16, 19, 20, 25, 26, 29, 30], dtype=np.float32).reshape(
    3, 2, 2
)
EXPECTED_MASK = np.array([[1, 0, 1]], dtype=np.uint8)


def require(condition, message):
    """Keep validation active when Python is invoked with optimization enabled."""
    if not condition:
        raise ValueError(message)


def copy_to_device(tensor, values):
    """Fill a writable pool loan on the current runtime CUDA stream."""
    require(tuple(tensor.shape) == values.shape, "source tensor shape mismatch")
    require(tensor.nbytes == values.nbytes, "source tensor byte span mismatch")
    cp.cuda.runtime.memcpyAsync(
        tensor.data,
        values.ctypes.data,
        values.nbytes,
        cp.cuda.runtime.memcpyHostToDevice,
        cp.cuda.get_current_stream().ptr,
    )


def copy_to_host(tensor, expected):
    """Copy only a final tensor to the host, completing the copy before releasing its sample."""
    require(tuple(tensor.shape) == expected.shape, "result tensor shape mismatch")
    require(tensor.nbytes == expected.nbytes, "result tensor byte span mismatch")
    code = (
        hs.tensor.DLDataTypeCode.DLFLOAT
        if expected.dtype.kind == "f"
        else hs.tensor.DLDataTypeCode.DLUINT
    )
    require(
        (tensor.dtype.code, tensor.dtype.bits, tensor.dtype.lanes)
        == (code, expected.dtype.itemsize * 8, 1),
        "result tensor dtype mismatch",
    )
    require(
        tensor.__dlpack_device__() == (hs.tensor.DLDeviceType.DLCUDA, 0),
        "result must reside on CUDA device 0",
    )
    require(tensor.is_contiguous(), "result tensor must be contiguous")
    host = np.empty_like(expected)
    cp.cuda.runtime.memcpyAsync(
        host.ctypes.data,
        tensor.data,
        host.nbytes,
        cp.cuda.runtime.memcpyDeviceToHost,
        cp.cuda.get_current_stream().ptr,
    )
    cp.cuda.get_current_stream().synchronize()
    return host


def run_pipeline():
    """Compose the same eight operators, parameters, and numerical fixtures as the C++ example."""
    completed = threading.Event()
    changed = threading.Lock()
    results = {"image": {}, "mask": {}}

    def record(branch, sample):
        metadata = sample.metadata
        require(metadata.valid and metadata.source_clock_id != 0, "invalid sample provenance")
        require(1 <= metadata.frame_id <= FRAME_COUNT, "unexpected frame ID")
        with changed:
            require(metadata.frame_id not in results[branch], "duplicate frame")
            results[branch][metadata.frame_id] = (
                metadata.capture_timestamp_ns,
                metadata.source_clock_id,
            )
            if all(len(frames) == FRAME_COUNT for frames in results.values()):
                completed.set()

    def declare_output(spec, port, values, *, field=None):
        spec.output(port).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=values.dtype,
                rank=values.ndim,
            ),
            hs.tensor.byte_span(values.nbytes),
            field=field,
        )

    class PipelineSource(hs.Operator):
        image = hs.Output("image", Image)
        remap_map = hs.Output("map", hs.payload.Tensor)
        boxes = hs.Output("boxes", hs.payload.Tensor)
        scores = hs.Output("scores", hs.payload.Tensor)

        def setup(self, spec):
            declare_output(spec, self.image, IMAGE_VALUES, field="data")
            declare_output(spec, self.remap_map, MAP_VALUES)
            declare_output(spec, self.boxes, BOXES_VALUES)
            declare_output(spec, self.scores, SCORES_VALUES)
            self.frame = 0
            # Retain host fixtures until runtime quiescence, including asynchronous H2D copies.
            self.images = tuple(IMAGE_VALUES + frame for frame in range(FRAME_COUNT))
            self.box_values = []
            for frame in range(FRAME_COUNT):
                boxes = BOXES_VALUES.copy()
                boxes[:, :, :2] += frame
                self.box_values.append(boxes)
            self.score_values = tuple(
                SCORES_VALUES - np.float32(frame * 0.01) for frame in range(FRAME_COUNT)
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, context):
            # Admit the next frame after both sinks finish, so no fixture can be dropped while
            # the first GPU kernels warm up. Every sample in this frame shares a capture time.
            with changed:
                if self.frame == FRAME_COUNT or any(
                    len(frames) < self.frame for frames in results.values()
                ):
                    return
            frame_id = self.frame + 1
            options = hs.EmitOptions(capture_time=context.activation_time, frame_id=frame_id)
            with context.stream():
                if self.frame == 0:
                    with self.remap_map.allocate_tensor(
                        shape=MAP_VALUES.shape, dtype=MAP_VALUES.dtype, options=options
                    ) as loan:
                        copy_to_device(loan.tensor, MAP_VALUES)
                image = Image(
                    width=4,
                    height=4,
                    encoding=ImageEncoding.RGB8,
                    color_space=ColorSpace.SRGB,
                    significant_bits=7,
                    roi_offset_x=10,
                    roi_offset_y=20,
                    exposure_time_ns=123,
                    gain=2.0,
                    header=Header(
                        capture_timestamp_ns=321, device_sequence=frame_id, frame_id="camera"
                    ),
                )
                request = hs.tensor.LoanRequest(shape=IMAGE_VALUES.shape, dtype=IMAGE_VALUES.dtype)
                with self.image.allocate_tensors(image, {"data": request}, options=options) as loan:
                    copy_to_device(loan.tensors["data"], self.images[self.frame])
                for port, values in (
                    (self.boxes, self.box_values[self.frame]),
                    (self.scores, self.score_values[self.frame]),
                ):
                    with port.allocate_tensor(
                        shape=values.shape, dtype=values.dtype, options=options
                    ) as loan:
                        copy_to_device(loan.tensor, values)
            self.frame += 1

    class ImageSink(hs.Operator):
        inp = hs.Input("input", Image)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            sample = self.inp.receive()
            image = sample.data
            require((image.width, image.height) == (2, 2), "image dimensions mismatch")
            require(image.encoding == ImageEncoding.CUSTOM, "image encoding mismatch")
            require(image.color_space == ColorSpace.UNSPECIFIED, "image color space mismatch")
            require(image.significant_bits == 255, "image precision must be unknown")
            require((image.roi_offset_x, image.roi_offset_y) == (0, 0), "image ROI mismatch")
            require((image.exposure_time_ns, image.gain) == (123, 2.0), "sensor metadata mismatch")
            require(image.header is not None, "missing image header")
            require(
                (
                    image.header.capture_timestamp_ns,
                    image.header.frame_id,
                    image.header.device_sequence,
                )
                == (321, "camera", sample.metadata.frame_id),
                "image header mismatch",
            )
            require(len(image.plane_layouts) == 3, "expected three planar image planes")
            for index, plane in enumerate(image.plane_layouts):
                require(
                    (plane.offset_bytes, plane.row_stride_bytes, plane.size_bytes)
                    == (index * 16, 8, 16),
                    "image plane layout mismatch",
                )
            with context.stream():
                actual = copy_to_host(image.data, EXPECTED_IMAGE)
            np.testing.assert_array_equal(actual, EXPECTED_IMAGE + sample.metadata.frame_id - 1)
            record("image", sample)

    class MaskSink(hs.Operator):
        inp = hs.Input("input", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            sample = self.inp.receive()
            with context.stream():
                actual = copy_to_host(sample.data, EXPECTED_MASK)
            np.testing.assert_array_equal(actual, EXPECTED_MASK)
            record("mask", sample)

    graph = hs.Graph("vision-pipeline", default_clock=hs.RealtimeClock)
    source = graph.op(PipelineSource, "source")
    resize = vision.ResizeOp(
        graph, "resize", width=4, height=4, max_batch_size=1, interpolation="nearest"
    )
    crop = vision.CustomCropOp(graph, "crop", x=1, y=1, width=2, height=2, max_batch_size=1)
    border = vision.CopyMakeBorderOp(
        graph,
        "border",
        max_width=4,
        max_height=4,
        max_batch_size=1,
        top=1,
        bottom=1,
        left=1,
        right=1,
        border_mode="constant",
        border_value=[0.0],
    )
    remap = vision.RemapOp(
        graph,
        "remap",
        width=2,
        height=2,
        max_batch_size=1,
        input_interpolation="nearest",
        map_interpolation="nearest",
        map_value_mode="absolute",
        align_corners=False,
        border_mode="constant",
        border_value=[0.0],
        map_synchronization="latest",
    )
    convert = vision.ConvertToOp(
        graph, "convert", output_type="float32", alpha=1.0, beta=0.0, rounding="nearest"
    )
    normalize = vision.NormalizeOp(
        graph,
        "normalize",
        base=[0.0, 10.0, 20.0],
        scale=[1.0],
        global_scale=1.0,
        shift=0.0,
        epsilon=0.0,
        scale_is_stddev=False,
    )
    reformat = vision.ReformatOp(graph, "reformat", mode="interleaved_to_planar")
    nms = vision.NonMaximumSuppressionOp(
        graph, "nms", max_boxes=3, max_batch_size=1, score_threshold=0.0, iou_threshold=0.5
    )
    image_sink = graph.op(ImageSink, "image-sink")
    mask_sink = graph.op(MaskSink, "mask-sink")
    image_chain = (resize, crop, border, remap, convert, normalize, reformat)
    graph.add_flow(source.image, resize.input)
    for upstream, downstream in zip(image_chain[:-1], image_chain[1:], strict=True):
        graph.add_flow(upstream.output, downstream.input)
    graph.add_flow(source["map"], remap.map)
    graph.add_flow(reformat.output, image_sink["input"])
    graph.add_flow(source.boxes, nms.boxes)
    graph.add_flow(source.scores, nms.scores)
    graph.add_flow(nms.mask, mask_sink["input"])
    graph.partition("application").include_all()

    deployment = hs.execution.DeploymentBinding()
    tensor_outputs = [("source", name) for name in ("image", "map", "boxes", "scores")]
    tensor_outputs += [
        (name, "output")
        for name in ("resize", "crop", "border", "remap", "convert", "normalize", "reformat")
    ]
    tensor_outputs.append(("nms", "mask"))
    for operator_path, output_port in tensor_outputs:
        deployment.bind_tensor_output_device(
            operator_path=operator_path, output_port=output_port, device=hs.execution.DeviceId(0)
        )
    plan = hs.compile(graph, hs.CompileOptions(deployment=deployment))
    if not plan.ok:
        raise RuntimeError(plan.summary())
    with hs.run_async(plan) as session:
        try:
            deadline = time.monotonic() + 5
            while not completed.wait(0.01) and time.monotonic() < deadline:
                if session.wait(timeout=0):
                    break
        finally:
            session.request_stop()
            if not session.wait(timeout=5):
                raise TimeoutError("Vision pipeline did not stop within five seconds")
    require(completed.is_set(), f"incomplete Vision pipeline: {results}; {session.diagnostics!r}")
    require(not session.diagnostics, f"Vision pipeline diagnostics: {session.diagnostics!r}")
    require(session.termination is hs.RunTermination.STOPPED, "unexpected run termination")
    timestamps = []
    for frame_id in range(1, FRAME_COUNT + 1):
        require(results["image"][frame_id] == results["mask"][frame_id], "unaligned branches")
        timestamps.append(results["image"][frame_id][0])
    require(
        all(first < second for first, second in zip(timestamps[:-1], timestamps[1:], strict=True)),
        "capture timestamps must increase",
    )
    print("vision_pipeline_python: image and detection branches passed")


def main():
    """Select CUDA device 0, skipping only when no usable CUDA device is available."""
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            print("vision_pipeline_python skipped: no usable CUDA device")
            return 77
        cp.cuda.Device(0).use()
        cp.cuda.runtime.free(0)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status not in (100, 35):  # cudaErrorNoDevice, cudaErrorInsufficientDriver
            raise
        print("vision_pipeline_python skipped: no usable CUDA device")
        return 77
    run_pipeline()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
