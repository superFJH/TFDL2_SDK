"""Static NPU prefixes and FP32 suffixes for Ultralytics detect models."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import nn
import ultralytics
from ultralytics import YOLO

from ._batch import TFBatchExecutor
from ._data import DEFAULT_IMGSZ, letterbox, sample_files, validate_imgsz

VERSION = "8.4.253"
MODELS = tuple(f"yolo{family}{size}" for family in ("v8", "11", "26") for size in "nsml")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def route(layer, x, outputs):
    if layer.f != -1:
        x = (
            outputs[layer.f]
            if isinstance(layer.f, int)
            else [x if j == -1 else outputs[j] for j in layer.f]
        )
    return layer(x)


def boundaries(model):
    b = len(model.yaml["backbone"])
    p3, p4, p5 = model.model[-1].f
    if b not in (10, 11) or (p3, p4, p5) != (b + 5, b + 8, b + 11) or len(model.model) != b + 13:
        raise ValueError("Unexpected detection topology")
    return {
        b: (4, 6, b - 1),
        b + 3: (4, b + 2, b - 1),
        b + 12: (p3, p4, p5),
        8: (4, 6, 7),
        5: (4,),
        b + 6: (p3, b + 2, b - 1),
    }


def load_base(weights):
    if ultralytics.__version__ != VERSION:
        raise RuntimeError(f"Use the isolated ultralytics=={VERSION} for local training")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights), task="detect").model.cpu().float().eval()
    if type(model.model[-1]).__name__ != "Detect" or model.model[-1].nl != 3:
        raise ValueError("Expected a YOLOv8, YOLO11 or YOLO26 detect checkpoint")
    return model


class Frozen(nn.Module):
    def __init__(self, model, cut):
        super().__init__()
        self.layers = model.model[:cut]
        self.ids = boundaries(model)[cut]

    def forward(self, x):
        memory = {}
        for layer in self.layers:
            x = route(layer, x, memory)
            memory[layer.i] = x
        return tuple(memory[i] for i in self.ids)


def suffix(model, cut, features):
    ids = boundaries(model)[cut]
    memory = dict(zip(ids, features, strict=True))
    x = memory[cut - 1]
    for layer in model.model[cut:]:
        x = route(layer, x, memory)
        memory[layer.i] = x
    return x


def resolve_cut(model, freeze):
    b = len(model.yaml["backbone"])
    cuts = boundaries(model)
    k = {"backbone": b, "head": b + 12}.get(freeze, freeze)
    if type(k) is not int or k not in cuts:
        raise ValueError(f"Choose backbone, head or one of {sorted(cuts)}")
    return k


def yolo_engine(path, cores, imgsz):
    # On NPU40T, 512px YOLO26 graphs with useCache enabled returned stale P5
    # features on cores 4/6 when alternating inputs. Apply the same policy to
    # the frozen prefix, export output matching and deployed inference.
    engine = TFBatchExecutor(path, cores=cores, use_cache=imgsz != 512)
    expected = (1, 3, imgsz, imgsz)
    if engine.input_shape != expected:
        raise ValueError(f"FB input shape {engine.input_shape} does not match {expected}")
    if (
        engine.input_zero != (0,)
        or len(engine.input_scale) != 1
        or not math.isclose(engine.input_scale[0], 1 / 255, rel_tol=1e-5)
    ):
        raise ValueError("Expected NCHW UINT8 RGB with scale 1/255 and zero point 0")
    return engine


class Npu:
    def __init__(self, path, cores, imgsz):
        self.calls = 0
        self.engine = yolo_engine(path, cores, imgsz)
        self.imgsz = imgsz
        self.pyramid = [(imgsz // stride,) * 2 for stride in (8, 16, 32)]

    def __call__(self, images):
        outputs = [torch.from_numpy(x) for x in self.engine(images.contiguous().numpy())]
        self.calls += len(images)
        # Conversion can reorder graph outputs. Each split feature has a distinct stride.
        if len(outputs) == 3:
            outputs.sort(key=lambda x: x.shape[-1], reverse=True)
        if (
            len(outputs) not in (1, 3)
            or [tuple(x.shape[-2:]) for x in outputs] != self.pyramid[: len(outputs)]
        ):
            raise ValueError("Unexpected feature pyramid layout")
        return outputs


def check_artifact(weights, cut, prefix, imgsz):
    prefix = Path(prefix)
    if not prefix.name.endswith(".quant.fb"):
        raise ValueError("Expected a .quant.fb prefix with matching .json metadata")
    meta = json.loads(prefix.with_suffix("").with_suffix(".json").read_text())
    actual = validate_imgsz(meta.get("imgsz", DEFAULT_IMGSZ))
    if actual != imgsz:
        raise ValueError(f"Prefix imgsz={actual}, requested imgsz={imgsz}. Rebuild or select a matching prefix.")
    if (
        meta["freeze"] != cut
        or meta["ultralytics"] != VERSION
        or meta["weights"] != digest(weights)
        or meta["fb"] != digest(prefix)
    ):
        raise ValueError("Mismatched prefix, freeze position, Ultralytics version or base weights")
    return meta


def calibrate(output, sdk, graph, images):
    converter = Path(sdk).resolve() / "ConvertTools/python/onnx2tfdl.py"
    if not converter.is_file():
        raise FileNotFoundError(
            f"Missing {converter}. Supply the SDK checkout root or a prepared prefix."
        )
    calibration = graph.with_suffix(".f32")
    images.tofile(calibration)
    cmd = [
        sys.executable,
        str(converter),
        "--onnxpath",
        str(graph),
        "--output_name",
        str(graph.with_suffix("")),
        "--calibration-bin",
        str(calibration),
        "--calibration-backend",
        "sdk-cpu",
        "--quant-workdir",
        str(graph.parent / "work"),
        "--std",
        "255",
        "255",
        "255",
        "--mean",
        "0",
        "0",
        "0",
        "--cvtype",
        "1",
    ]
    log = output.with_suffix(".log")
    start = perf_counter()
    with log.open("w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"SDK conversion failed ({result.returncode}), see {log}")
    elapsed = perf_counter() - start
    shutil.copyfile(graph.with_suffix(".quant.fb"), output)
    return elapsed, digest(calibration)


def export_checked(net, graph, output_names, imgsz):
    import onnxruntime as ort

    img = torch.rand(1, 3, imgsz, imgsz)
    t = perf_counter()
    with torch.no_grad():
        reference = net(img)
        torch.onnx.export(
            net,
            img,
            str(graph),
            opset_version=13,
            input_names=["images"],
            output_names=output_names,
            dynamo=False,
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    for x, y in zip(reference, session.run(None, {"images": img.numpy()}), strict=True):
        torch.testing.assert_close(x, torch.from_numpy(y), atol=4e-4, rtol=4e-4)
    return perf_counter() - t, [list(x.shape) for x in reference]


def calibration_images(data, n, seed, imgsz):
    files = sample_files(data, "train", n, seed)[:32]
    images = torch.stack([letterbox(p, imgsz)[0] for p in files]).permute(0, 3, 1, 2).contiguous()
    return images.float().div(255).numpy()


def prepare(weights, model, cut, out, sdk, images):
    imgsz = images.shape[-1]
    levels = boundaries(model)[cut]
    name = f"f{cut}"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / (name + ".quant.fb")
    if dst.exists() or (out / (name + ".json")).exists():
        raise FileExistsError(f"Use a clean directory or explicitly reuse {dst}")
    net = Frozen(model.fuse(verbose=False), cut).eval()
    with TemporaryDirectory(dir=out.resolve()) as temp:
        graph = Path(temp) / (name + ".onnx")
        export_s, shapes = export_checked(net, graph, ["p3", "p4", "p5"][: len(levels)], imgsz)
        quant_s, calibration = calibrate(dst, sdk, graph, images)
    meta = dict(
        model=weights.stem,
        imgsz=imgsz,
        freeze=cut,
        levels=levels,
        weights=digest(weights),
        fb=digest(dst),
        calibration=calibration,
        ultralytics=VERSION,
        export_s=export_s,
        quant_s=quant_s,
        shapes=shapes,
    )
    (out / (name + ".json")).write_text(json.dumps(meta, indent=2))
    return dst
