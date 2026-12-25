"""Inspect an exported YOLO graph and convert its actual layout to TFDL.

Ultralytics changes output paths and node numbering across releases. Quantizer
boundaries are therefore selected from ONNX data flow, not model versions or
hard-coded ``/model.23`` names.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration_args import add_calibration_arguments, calibration_options, read_calibration_list


@dataclass(frozen=True)
class YoloGraphPlan:
    stop_tensor: str | None
    protected_nodes: tuple[str, ...]
    avoid_nodes: tuple[str, ...]
    output_names: tuple[str, ...]
    source_version: str | None


def _dimensions(value) -> tuple[int | None, ...]:
    return tuple(dim.dim_value if dim.HasField("dim_value") else None
                 for dim in value.type.tensor_type.shape.dim)


def inspect_graph(path: str | Path) -> YoloGraphPlan:
    """Select conversion boundaries from ONNX topology and output signatures."""
    import onnx

    model = onnx.load_model(str(path), load_external_data=False)
    graph = model.graph
    if not graph.output:
        raise ValueError("ONNX has no graph output")
    metadata = {item.key: item.value for item in model.metadata_props}
    producers = {tensor: node for node in graph.node for tensor in node.output}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for tensor in node.input:
            consumers.setdefault(tensor, []).append(node)

    def ancestors(tensors: list[str]) -> set[int]:
        result: set[int] = set()
        pending = list(tensors)
        while pending:
            node = producers.get(pending.pop())
            if node is None or id(node) in result:
                continue
            result.add(id(node))
            pending.extend(node.input)
        return result

    first_shape = _dimensions(graph.output[0])
    if len(first_shape) != 3:
        raise ValueError(f"Expected a rank-3 YOLO detection output, got {first_shape}")
    # End-to-end segmentation adds mask coefficients to each row, so its last
    # dimension is 6+nm rather than 6. Detect the selection tail itself.
    first_ancestors = ancestors([graph.output[0].name])
    processed = metadata.get("end2end", "").lower() == "true" or any(
        id(node) in first_ancestors and node.op_type in {"TopK", "NonMaxSuppression"}
        for node in graph.node
    )
    stop = None
    if processed:
        # Detection splits box/class channels; segmentation slices box, class,
        # and mask coefficients. Both occur immediately after this Transpose.
        first_selection = min((index for index, node in enumerate(graph.node)
                               if id(node) in first_ancestors
                               and node.op_type in {"TopK", "NonMaxSuppression"}),
                              default=len(graph.node))
        candidates = [node.output[0] for index, node in enumerate(graph.node)
                      if index < first_selection and id(node) in first_ancestors
                      and node.op_type == "Transpose" and node.output
                      and (any(user.op_type == "Split" for user in consumers.get(node.output[0], ()))
                           or sum(user.op_type == "Slice" for user in consumers.get(node.output[0], ())) >= 2)]
        if not candidates:
            raise ValueError(
                "Cannot find the raw detection tensor before YOLO postprocessing. "
                "Re-export with nms=None, simplify=False."
            )
        stop = candidates[-1]

    # Only inspect nodes needed for the actual TFDL outputs. An ONNX file may
    # also contain dead branches left by export or graph simplification.
    targets = [stop or graph.output[0].name, *(item.name for item in graph.output[1:])]
    required = ancestors(targets)

    protected = []
    avoid = []

    def concat_axis(node):
        return next((attr.i for attr in node.attribute if attr.name == "axis"), None)

    def prediction_source(node):
        if node is None:
            return False
        if node.op_type == "Conv":
            return True
        # YOLOv8 exports join box/class Conv predictions before flattening
        # each feature scale. Shape-building Concats are not prediction heads.
        return (node.op_type == "Concat" and concat_axis(node) in (1, -3)
                and len(node.input) >= 2
                and all(tensor in producers and producers[tensor].op_type == "Conv"
                        for tensor in node.input))

    for node in graph.node:
        if id(node) not in required or not node.output:
            continue
        source = producers.get(node.input[0]) if node.input else None
        if (node.op_type == "Reshape" and prediction_source(source)
                and any(user.op_type == "Concat" for user in consumers.get(node.output[0], ()))):
            protected.append(node.name)
        if node.op_type == "Conv" and source is not None:
            # Simplification can absorb the DFL Transpose into Softmax's axis.
            before = source
            if source.op_type == "Transpose":
                before = producers.get(source.input[0]) if source.input else None
            if before is not None and before.op_type == "Softmax":
                avoid.append(node.name)  # DFL projection

    if not protected:
        raise ValueError(
            "Cannot recognize YOLO prediction-head quantization boundaries. "
            "Expected Conv or box/class Conv Concat -> Reshape -> scale Concat; "
            "refusing to silently quantize an unrecognized head."
        )

    protected_outputs = {node.output[0] for node in graph.node
                         if node.name in protected and node.output}
    for node in graph.node:
        if (id(node) in required and node.op_type == "Concat"
                and any(name in protected_outputs for name in node.input)):
            missing = [name for name in node.input if name not in protected_outputs]
            if missing:
                raise ValueError(
                    f"Cannot recognize all prediction branches feeding {node.name}: {missing}"
                )

    for name in (*protected, *avoid):
        if not name:
            raise ValueError("ONNX detection-head nodes need names for TFDL quantization")
    if len(protected) != len(set(protected)) or len(avoid) != len(set(avoid)):
        raise ValueError("ONNX detection-head node names are not unique")
    return YoloGraphPlan(stop, tuple(protected), tuple(avoid),
                         tuple(targets), metadata.get("version"))


class InputShapeAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        shapes = {}
        for value in values:
            try:
                name, dimensions = value.split(":", 1)
                shape = [int(part) for part in dimensions.split(",")]
                if not name or not shape or any(d <= 0 for d in shape):
                    raise ValueError
            except ValueError:
                parser.error(f"Invalid input shape {value!r}; use images:1,3,640,640")
            shapes[name] = shape
        setattr(namespace, self.dest, shapes)


def _prune_to_outputs(converter, outputs):
    """Drop side inputs used only by a removed TopK/NMS tail."""
    producers = {output: name for name, node in converter.nodes.items()
                 for output in node.outputs}
    required = set()
    pending = list(outputs)
    while pending:
        name = producers.get(pending.pop())
        if name is None or name in required:
            continue
        required.add(name)
        pending.extend(converter.nodes[name].inputs)
    converter.nodes = type(converter.nodes)(
        (name, node) for name, node in converter.nodes.items() if name in required)


def letterbox(image, size, *, normalize=False, mean=None, std=None):
    """Fit a decoded image into the model's (width, height) before normalization."""
    import numpy as np

    width, height = size
    h, w = image.shape[:2]
    ratio = min(width / w, height / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    if (nw, nh) != (w, h):
        import cv2

        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if (nw, nh) != (width, height):
        left, top = (width - nw) // 2, (height - nh) // 2
        padded = np.full((height, width) + image.shape[2:], 114, dtype=image.dtype)
        padded[top:top + nh, left:left + nw] = image
        image = padded
    if normalize and mean is not None and std is not None:
        # Match the FP32 calibration files, including the rounding of direct division.
        image = (image.astype(np.float32) - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return image


def build_parser(family: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Convert Ultralytics {family} ONNX to TFDL",
        epilog="Calibration images use centered letterbox padding (114) before mean/std. "
               "--calibration-bin bypasses image preprocessing.",
    )
    parser.add_argument("--onnxpath", required=True)
    parser.add_argument("--testonnxpath", help="ONNX file for numerical verification, if different")
    parser.add_argument("--output_name", required=True)
    parser.add_argument("--input_shapes", nargs="+", action=InputShapeAction)
    parser.add_argument("--cvtype", type=int, default=1, choices=(0, 1, 2))
    parser.add_argument("--mean", type=float, nargs="+")
    parser.add_argument("--std", type=float, nargs="+")
    parser.add_argument("--detectOnly", action="store_true", help="Kept for existing commands; layout is detected from ONNX")
    parser.add_argument("--check", action="store_true", help="Verify ONNX against TFDL, then quantize")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--calibration-backend", default="sdk-cpu",
                        choices=("sdk-cpu", "torch-cpu", "torch-cuda", "tfllm-npu"),
                        help="Activation range collector for INT8 export")
    add_calibration_arguments(parser)
    parser.add_argument("--calibration-threads", type=int, default=16,
                        help="Torch CPU threads shared by NPU calibration request threads")
    parser.add_argument("--calibration-workers", type=int, default=1,
                        help="tfllm-npu request threads sharing one model/runtime")
    parser.add_argument("--calibration-compile", action="store_true",
                        help="Compile fixed-shape threaded NPU calibration; first compilation is included in collection time")
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--chip", type=int, default=0)
    parser.add_argument("--quant-workdir", help="Empty directory for accelerated calibration statistics/report")
    return parser


def _explicit_calibration(args):
    return any(getattr(args, name, None) for name in
               ("calibration_method", "calibration_list", "calibration_bin"))


def build_yolo_converter(args):
    """Select the raw outputs and protect the prediction and DFL boundaries."""
    from TFConvertor import OnnxConvertor

    plan = inspect_graph(args.onnxpath)
    print(f"YOLO graph: Ultralytics {plan.source_version or 'unknown'}, "
          f"outputs={plan.output_names}, protected={len(plan.protected_nodes)}, "
          f"DFL={len(plan.avoid_nodes)}", flush=True)
    converter = OnnxConvertor(args.output_name)
    converter.load(args.onnxpath, stoptensor=[plan.stop_tensor] if plan.stop_tensor else None)
    converter.outputs = list(plan.output_names)
    _prune_to_outputs(converter, plan.output_names)
    converter.optmize()
    _prune_to_outputs(converter, plan.output_names)
    converter.buildTFmodel(inputshape=args.input_shapes, std=args.std, mean=args.mean)

    missing = [name for name in plan.output_names if name not in converter.renames]
    if missing:
        raise ValueError(f"YOLO conversion lost required outputs: {missing}")
    # Prototype masks are often built before predictions. Preserve ONNX output
    # order instead of exposing graph traversal order as the FB interface.
    converter._context.SetOutputs([str(converter.renames[name]) for name in plan.output_names])

    if args.check or _explicit_calibration(args):
        missing = [name for name in (*plan.protected_nodes, *plan.avoid_nodes)
                   if name not in converter.nodeMap]
        if missing:
            raise ValueError(f"YOLO quantization boundaries disappeared during conversion: {missing}")
    return converter, plan


def convert(args: argparse.Namespace) -> YoloGraphPlan:
    from TFDL2 import DECODER_FLAGS
    from TFConvertor.quantization.ranges import RangePolicy

    backend = args.calibration_backend
    range_options = calibration_options(args)
    RangePolicy.from_options(range_options)
    explicit_calibration = _explicit_calibration(args)
    quantize = args.check or explicit_calibration
    image_list = getattr(args, "calibration_list", None)
    binary = getattr(args, "calibration_bin", None)
    if not 1 <= args.calibration_threads <= 256 or args.cuda_device < 0 or args.chip < 0:
        raise ValueError("Invalid calibration thread count or device index")
    if not 1 <= args.calibration_workers <= 16:
        raise ValueError("calibration-workers must be in [1,16]")
    if args.calibration_workers != 1 and backend != "tfllm-npu":
        raise ValueError("multiple calibration workers currently require tfllm-npu")
    if getattr(args, "calibration_compile", False) and backend != "tfllm-npu":
        raise ValueError("compiled calibration requires tfllm-npu")
    if explicit_calibration and args.fp16:
        raise ValueError("Explicit INT8 calibration is incompatible with --fp16")
    if quantize and (explicit_calibration or backend != "sdk-cpu") and not (
        args.quantimgDir or image_list or binary
    ):
        raise ValueError("Supply --calibration-bin, --calibration-list or --quantimgDir")
    Path(args.output_name).parent.mkdir(parents=True, exist_ok=True)
    converter, plan = build_yolo_converter(args)

    if args.check:
        if not converter.verification(targetModel=args.testonnxpath or args.onnxpath):
            raise RuntimeError("YOLO ONNX/TFDL numerical verification failed")
    if args.fp16 and not args.check:
        converter.toFp16()
    converter.dump(args.output_name)

    if quantize:
        images = None
        if image_list:
            images = read_calibration_list(image_list)
            if not images:
                raise ValueError("Empty calibration image list")
        elif args.quantimgDir:
            directory = Path(args.quantimgDir)
            images = sorted(str(path) for path in directory.iterdir()
                            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not images:
                raise ValueError(f"No calibration images found in {directory}")
        elif not binary:
            print("No calibration images supplied; using random calibration")
        backend_options = {}
        if backend != "sdk-cpu" or explicit_calibration:
            backend_options = dict(
                calibration_backend=backend,
                calibration_options=dict(
                    **range_options,
                    calibration_bin=binary,
                    threads=args.calibration_threads, workers=args.calibration_workers,
                    compile=getattr(args, "calibration_compile", False),
                    cuda_device=args.cuda_device, chip=args.chip, workdir=args.quant_workdir,
                    source_onnx=args.onnxpath,
                ),
            )
        converter.quantContext(
            calibration_list=images, decoderflags=DECODER_FLAGS(args.cvtype),
            image_preprocess=partial(letterbox, mean=args.mean, std=args.std) if images else None,
            MergeConcate=False, avoidtensors=plan.avoid_nodes,
            stopquanttensors=plan.protected_nodes,
            **backend_options,
        )
        if backend_options:
            print(f"Calibration report: {converter._quant_workdir}/report.json", flush=True)
        if args.fp16:
            converter.toFp16()
        converter.dump(f"{args.output_name}.quant")
    return plan


def main(family: str) -> None:
    convert(build_parser(family).parse_args())


if __name__ == "__main__":
    main("YOLO")
