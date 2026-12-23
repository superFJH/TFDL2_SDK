"""Run the official SAM3 dense video model on one CPU host without a CUDA worker."""
from functools import wraps
from inspect import signature
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode


class _HostMemory(TorchFunctionMode):
    """Keep RAM-resident cache reads and index transfers on the CPU."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.pin_memory and args[0].device.type == "cpu":
            return args[0]
        if func is torch.Tensor.cuda and args[0].device.type == "cpu":
            tensor = args[0]
            return tensor.float() if tensor.dtype == torch.bfloat16 else tensor
        return func(*args, **(kwargs or {}))


def _host_reads(method):
    @wraps(method)
    def call(*args, **kwargs):
        with _HostMemory():
            return method(*args, **kwargs)
    return call


def _host_state(method, **flags):
    sig = signature(method)

    @wraps(method)
    def init(*args, **kwargs):
        frame_limit = kwargs.pop("frame_limit", None) if "resource_path" in sig.parameters else None
        if frame_limit is not None and (type(frame_limit) is not int or frame_limit <= 0):
            raise ValueError("frame_limit must be a positive integer")
        bound = sig.bind(*args, **kwargs)
        bound.arguments.update(flags)
        if "resource_path" in bound.arguments:
            source = bound.arguments["resource_path"]
            if bound.arguments.get("video_loader_type", "cv2") != "cv2":
                raise ValueError("SAM3 CPU video uses OpenCV or a list of PIL frames")
            bound.arguments["resource_path"] = _frames(source, frame_limit)
        return method(*bound.args, **bound.kwargs)
    return init


def _frames(source, limit):
    """Use upstream's PIL path for decoded video, which rescales RGB to [0,1].

    Some upstream cv2 loaders normalize raw uint8 values directly by 0.5.
    Decoding here also bounds the number of frames held by the video state.
    """
    from PIL import Image
    if isinstance(source, list):
        frames = source[:limit]
    else:
        path = Path(source)
        if path.is_dir():
            if limit is None:
                return str(path)
            names = [p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            frames = []
            for p in sorted(names, key=lambda p: int(p.stem))[:limit]:
                with Image.open(p) as im:
                    frames.append(im.convert("RGB"))
        elif path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"):
            return str(path)
        else:
            import cv2
            cap = cv2.VideoCapture(str(path))
            frames = []
            try:
                while limit is None or len(frames) < limit:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            finally:
                cap.release()
    if not frames:
        raise ValueError("SAM3 video input contains no decodable frames")
    if any(frame.size != frames[0].size for frame in frames):
        raise ValueError("SAM3 expects frames of the same size")
    return frames


def adapt(model, undo=None):
    """Keep official rank-zero detection, association, memory and delayed outputs."""
    if getattr(model, "_tfllm_host_video", False):
        return model
    detector, tracker = model.detector, model.tracker
    if detector.world_size != 1 or detector.rank != 0:
        raise ValueError("TFLLM SAM3 video requires a single process (WORLD_SIZE=1, RANK=0)")

    if undo is not None:
        def remember(obj, name):
            if name in vars(obj):
                value = vars(obj)[name]
                undo.append(lambda: setattr(obj, name, value))
            else:
                undo.append(lambda: vars(obj).pop(name, None))

        for obj, names in ((model, ("init_state", "build_outputs", "_postprocess_output", "_tfllm_host_video")),
                           (tracker, ("init_state", "_prepare_memory_conditioned_features", "add_new_points_or_box")),
                           (detector, ("_gather_tensor",))):
            for name in names:
                remember(obj, name)
    model.init_state = _host_state(model.init_state, offload_video_to_cpu=True, offload_state_to_cpu=True)
    tracker.init_state = _host_state(tracker.init_state, offload_video_to_cpu=True, offload_state_to_cpu=True)
    # Upstream connected_components_cpu stacks a list of masks, which is empty
    # when every detection was matched to an existing track. No holes to fill.
    outputs = model.build_outputs
    outputs_sig = signature(outputs)

    @wraps(outputs)
    def build_outputs(*args, **kwargs):
        plan = outputs_sig.bind(*args, **kwargs).arguments["tracker_update_plan"]
        if len(plan["new_det_fa_inds"]):
            return outputs(*args, **kwargs)
        area, model.fill_hole_area = model.fill_hole_area, 0
        try:
            return outputs(*args, **kwargs)
        finally:
            model.fill_hole_area = area

    model.build_outputs = build_outputs
    model._postprocess_output = _host_reads(model._postprocess_output)
    tracker._prepare_memory_conditioned_features = _host_reads(tracker._prepare_memory_conditioned_features)
    tracker.add_new_points_or_box = _host_reads(tracker.add_new_points_or_box)
    # SAM3 casts the tracker FPN to BF16 for inter-GPU transfer even at world size 1.
    # Preserve that rounding, then widen before the FP32 high-resolution convolutions.
    def gather(x):
        return [x.float() if x.dtype == torch.bfloat16 else x], None
    detector._gather_tensor = gather
    model._tfllm_host_video = True
    return model
