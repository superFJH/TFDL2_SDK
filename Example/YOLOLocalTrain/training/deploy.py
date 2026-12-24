"""Export the trained one-to-many detection path and evaluate the actual INT8 graph."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
import ultralytics
from ultralytics.nn.modules.head import Detect

from ._data import DEFAULT_IMGSZ, validate_imgsz
from ._graph import VERSION, calibrate, calibration_images, digest, export_checked, route, yolo_engine
from .yolo import _Predictor, _settings


class _Raw(nn.Module):
    """Preserve separate quantization ranges for boxes and class logits."""

    def __init__(self, model):
        super().__init__()
        self.layers = model.model

    def forward(self, x):
        memory = {}
        for layer in self.layers[:-1]:
            x = route(layer, x, memory)
            memory[layer.i] = x
        head = self.layers[-1]
        return tuple(
            branch[i](memory[k]) for i, k in enumerate(head.f) for branch in (head.cv2, head.cv3)
        )


def _output_order(reference, outputs):
    # When nc == 4 * reg_max even box/class shapes coincide. Match the two
    # assignments at each stride by their cosine with real floating outputs.
    order = []
    for i in range(0, 6, 2):
        a, b = reference[i : i + 2]
        pair = [j for j, t in enumerate(outputs) if t.shape[-2:] == a.shape[-2:]]
        if len(pair) != 2:
            raise ValueError("Expected two output tensors per detection stride")
        candidates = []
        for j, k in (pair, pair[::-1]):
            if a.shape == outputs[j].shape and b.shape == outputs[k].shape:
                score = sum(
                    nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
                    for x, y in ((a, outputs[j]), (b, outputs[k]))
                )
                candidates.append((score, j, k))
        if not candidates or (len(candidates) == 2 and abs(candidates[0][0] - candidates[1][0]) < 1e-4):
            raise ValueError("Cannot identify box and class outputs")
        order.extend(max(candidates)[1:])
    return order


@torch.no_grad()
def export_yolo(detector, data, *, out, sdk_root, n=0, seed=42, cores=(0,)):
    """Recalibrate the complete trained network on training images only."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    fb = out / "detector.quant.fb"
    meta = out / "detector.json"
    if fb.exists() or meta.exists():
        raise FileExistsError(f"Choose an empty output directory instead of {out}")
    with _settings(4, seed), TemporaryDirectory(dir=out.resolve()) as temp:
        imgsz = detector.imgsz
        images = calibration_images(Path(data), n, seed, imgsz)
        model = deepcopy(detector.model).eval().fuse(verbose=False)
        net = _Raw(model).eval()
        graph = Path(temp) / "detector.onnx"
        names = [f"{kind}{level}" for level in (3, 4, 5) for kind in ("box", "cls")]
        export_s, shapes = export_checked(net, graph, names, imgsz)
        quant_s, cal = calibrate(fb, sdk_root, graph, images)
        engine = yolo_engine(fb, cores, imgsz)
        sample = images[:4]
        raw = net(torch.from_numpy(sample))
        actual = [torch.from_numpy(y) for y in engine(np.rint(sample * 255).astype(np.uint8))]
        order = _output_order(raw, actual)
        record = dict(
            imgsz=imgsz,
            use_cache=engine.use_cache,
            names=list(model.names.values()),
            reg_max=model.model[-1].reg_max,
            stride=model.stride.tolist(),
            outputs=names,
            order=order,
            shapes=shapes,
            ultralytics=VERSION,
            fb=digest(fb),
            calibration=cal,
            export_s=export_s,
            quant_s=quant_s,
        )
        meta.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return meta


class _Quantized(_Predictor):
    def __init__(self, fb, meta, cores):
        super().__init__()
        self.names = dict(enumerate(meta["names"]))
        self.order = meta["order"]
        self.imgsz = validate_imgsz(meta.get("imgsz", DEFAULT_IMGSZ))
        self.engine = yolo_engine(fb, cores, self.imgsz)
        # Only DFL and the anchor/stride decoder are executed from this head.
        with torch.random.fork_rng(devices=[]):
            self.head = Detect(nc=len(self.names), reg_max=meta["reg_max"], ch=(64, 128, 256))
        self.head.stride = torch.tensor(meta["stride"])
        self.head.cv2 = self.head.cv3 = None

    @torch.no_grad()
    def forward(self, x):
        outputs = self.engine((x * 255).round().byte().contiguous().numpy())
        raw = [torch.from_numpy(outputs[j]) for j in self.order]
        features = raw[::2]
        preds = {
            "feats": features,
            "boxes": torch.cat([x.flatten(2) for x in features], 2),
            "scores": torch.cat([x.flatten(2) for x in raw[1::2]], 2),
        }
        return self.head._inference(preds), preds


def load_quantized_yolo(report, *, cores=(0, 2, 4, 6)):
    """Load detector.json and the adjacent detector.quant.fb without COCO weights."""
    report = Path(report)
    meta = json.loads(report.read_text())
    fb = report.with_suffix(".quant.fb")
    if meta["ultralytics"] != VERSION or ultralytics.__version__ != VERSION or digest(fb) != meta["fb"]:
        raise ValueError("Mismatched deployed model or Ultralytics version")
    if (
        sorted(meta["order"]) != list(range(6))
        or meta["reg_max"] not in (1, 16)
        or meta["stride"] != [8, 16, 32]
    ):
        raise ValueError("Unexpected YOLO output metadata")
    return _Quantized(fb, meta, cores).eval()
