"""Local YOLO transfer learning with an immutable NPU prefix."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
import ultralytics
from ultralytics.cfg import get_cfg

from . import _data
from ._data import DEFAULT_IMGSZ, TrainingData, validate_imgsz
from ._graph import (
    Frozen,
    Npu,
    VERSION,
    boundaries,
    calibration_images,
    check_artifact,
    digest,
    load_base,
    prepare,
    resolve_cut,
    suffix,
)


@contextmanager
def _settings(threads, seed):
    previous = torch.get_num_threads(), cv2.getNumThreads()
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        torch.set_num_threads(previous[0])
        cv2.setNumThreads(previous[1])
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])


def extract(images, npu):
    # Batch gathering in NHWC preserves channels-last strides without a second OpenMP pool.
    return [
        torch.from_numpy(np.ascontiguousarray(x.numpy().transpose(0, 2, 3, 1))) for x in npu(images)
    ]


def prepare_epoch(data, epoch, npu):
    t = perf_counter()
    images, labels = data.epoch(epoch)
    transformed = perf_counter()
    cache = extract(images, npu)
    return cache, labels, transformed - t, perf_counter() - transformed


def _new_detector(weights, names, epochs, imgsz):
    m = load_base(weights)
    h = m.model[-1]
    h.nc, h.no = len(names), len(names) + h.reg_max * 4
    h.end2end = False  # Score one-to-many predictions with the same NMS on all families.
    h.xyxy = False
    last = []
    for towers in (h.cv3, getattr(h, "one2one_cv3", None)):
        if towers is None:
            continue
        for branch, stride in zip(towers, h.stride, strict=True):
            branch[-1] = nn.Conv2d(branch[-1].in_channels, len(names), 1)
            # Keep Ultralytics' reference prior at 640, independent of the training crop.
            nn.init.constant_(
                branch[-1].bias, math.log(5 / len(names) / (640 / float(stride)) ** 2)
            )
            last.extend(branch[-1].parameters())
    m.nc = m.yaml["nc"] = len(names)
    m.names = dict(enumerate(names))
    m.args = get_cfg(overrides={"epochs": epochs, "imgsz": imgsz, "task": "detect"})
    return m.eval(), last


def prepare_trainable(m, cut, last):
    m.eval().requires_grad_(False)
    m.model[cut:].train().requires_grad_(True)
    h = m.model[-1]
    h.dfl.requires_grad_(False)
    for layer in m.modules():
        if isinstance(layer, nn.BatchNorm2d) and layer.training:
            layer.momentum = 0.1
    final = {id(p) for p in last}
    body = {id(p) for p in h.parameters()}
    buckets = {}
    for p in m.parameters():
        if p.requires_grad:
            lr = 0.01 if id(p) in final else 0.001 if id(p) in body else 0.0005
            buckets.setdefault(lr, []).append(p)
    return [dict(lr=lr, params=ps) for lr, ps in buckets.items()]


class _Predictor(nn.Module):
    def evaluate(self, data, batch=16, *, report_path=None):
        """Measure AP on every labeled image in images/val."""
        if batch < 1:
            raise ValueError("batch must be positive")
        split = _data.load_split(Path(data), "val", self.imgsz, 0, 0, len(self.names))
        return _data.evaluate(self, split, batch, report_path)

    @torch.no_grad()
    def predict(self, image, conf=0.25):
        """Return XYXY boxes in original image pixels."""
        if not 0 <= conf <= 1:
            raise ValueError("conf must be in [0,1]")
        pixels, (h, w, rh, rw, top, left) = _data.letterbox(image, self.imgsz)
        x = pixels.permute(2, 0, 1).unsqueeze(0).float() / 255
        boxes = _data.non_max_suppression(
            self(x)[0], conf_thres=conf, iou_thres=0.7, nc=len(self.names), max_det=300
        )[0]
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) * w / rw).clamp(0, w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) * h / rh).clamp(0, h)
        return [
            dict(
                xyxy=[round(float(v), 2) for v in b[:4]],
                score=float(b[4]),
                label=self.names[int(b[5])],
            )
            for b in boxes
            if b[2] > b[0] and b[3] > b[1]
        ]


class YOLODetector(_Predictor):
    def __init__(self, model, cut, npu):
        super().__init__()
        self.model, self.cut, self.npu, self.names = model, cut, npu, model.names
        self.imgsz = npu.imgsz

    def forward(self, x):
        return suffix(self.model, self.cut, self.npu((255 * x).round().byte()))


def check_prefix(m, cut, images, npu):
    with torch.no_grad():
        x = images[:4].float() / 255
        expected = Frozen(m, cut).eval()(x)
        torch.testing.assert_close(suffix(m, cut, expected)[0], m(x)[0])
        actual = npu(images[:4])
        cosine = []
        for a, b in zip(actual, expected, strict=True):
            if a.shape != b.shape:
                raise ValueError(f"NPU output shape {a.shape} expected {b.shape}")
            cosine.append(nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean().item())
        if not all(x >= 0.5 for x in cosine):
            raise ValueError(f"Check calibration and output order {cosine}")
        return cosine


def _fit(a, stage):
    previous = None
    if a.resume is not None:
        previous = torch.load(a.resume, map_location="cpu", weights_only=True)
        if previous["signature"].setdefault("imgsz", DEFAULT_IMGSZ) != a.imgsz:
            raise ValueError("Resume requires the original imgsz")
    offset = previous["epochs"] if previous else 0
    model, last = _new_detector(a.weights, a.names, offset + a.epochs, a.imgsz)
    a.cut = resolve_cut(model, a.freeze)
    meta = check_artifact(a.weights, a.cut, a.prefix, a.imgsz)
    if list(boundaries(model)[a.cut]) != meta["levels"]:
        raise ValueError("Wrong feature layout")
    data = TrainingData(a, stage)
    val = _data.load_split(a.data, "val", a.imgsz, 0, a.seed, len(a.names))
    signature = {}
    if previous or a.save_resume:
        signature = dict(
            imgsz=a.imgsz,
            weights=meta["weights"],
            fb=meta["fb"],
            names=a.names,
            cut=a.cut,
            ultralytics=VERSION,
            batch=a.batch,
            seed=a.seed,
            augment=data.settings,
            close_mosaic=a.close_mosaic,
            files=[
                (
                    split,
                    name,
                    digest(a.data / "images" / split / name),
                    digest(a.data / "labels" / split / (Path(name).stem + ".txt")),
                )
                for split, files in (("train", data.files), ("val", val[2]))
                for name in files
            ],
        )
    if previous:
        checkpoint = a.resume.with_name("suffix.pt")
        if previous["signature"] != signature or previous["suffix"] != digest(checkpoint):
            raise ValueError(
                "Resume requires the original checkpoint, dataset, prefix and settings"
            )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.model[a.cut :].load_state_dict(saved["state"], strict=True)
        del saved
        data.seed += offset
    criterion = model.init_criterion()
    if hasattr(criterion, "update"):
        for _ in range(offset):
            criterion.update()
    a.report(dict(stage="features", epoch=offset, total=offset + a.epochs))
    t = perf_counter()
    images, labels = data.epoch(0)
    first = perf_counter() - t
    npu = Npu(a.prefix, a.cores, a.imgsz)
    cos = check_prefix(model, a.cut, images, npu)
    print("CHECK", a.weights.stem, a.cut, cos, type(criterion).__name__, flush=True)
    before = npu.calls
    start = perf_counter()
    cache = extract(images, npu)
    del images
    cache_s = perf_counter() - start
    transforms = first
    wait = first + cache_s
    model.to(memory_format=torch.channels_last)
    groups = prepare_trainable(model, a.cut, last)
    params = [p for g in groups for p in g["params"]]
    frozen = model.model[: a.cut]
    frozen_version = [p._version for p in frozen.parameters()]
    if any(p.requires_grad for p in frozen.parameters()) or any(
        b.training for b in frozen.modules() if isinstance(b, nn.BatchNorm2d)
    ):
        raise RuntimeError("Prefix not frozen")
    opt = torch.optim.AdamW(groups, weight_decay=0.0005, fused=True)
    if previous:
        opt.load_state_dict(previous["optimizer"])
        # Extending a completed run should not jump back to the initial LR.
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 0.1 + 0.9 * (1 + math.cos(math.pi * e / a.epochs)) / 2
        )
    rng = torch.Generator().manual_seed(a.seed)
    if previous:
        rng.set_state(previous["rng"])
        del previous
    history, boxes = [], []
    cpu, loop = process_time(), perf_counter()
    future = None
    with ThreadPoolExecutor(1) as pool:
        for e in range(a.epochs):
            if future is not None:
                t = perf_counter()
                cache, labels, aug, hw = future.result()
                wait += perf_counter() - t
                cache_s += hw
                transforms += aug
            if e + 1 < a.epochs:
                future = pool.submit(prepare_epoch, data, e + 1, npu)
            boxes.append(sum(map(len, labels)))
            total = 0.0
            batches = torch.randperm(len(data.files), generator=rng).split(a.batch)
            for step, idx in enumerate(batches, 1):
                a.report(dict(stage="train", epoch=offset + e, step=step, steps=len(batches)))
                opt.zero_grad(set_to_none=True)
                features = [x.index_select(0, idx).permute(0, 3, 1, 2) for x in cache]
                preds = suffix(model, a.cut, features)
                loss = criterion(preds, _data.targets(labels, idx.tolist()))[0].sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                opt.step()
                total += loss.item()
            if scheduler is not None:
                scheduler.step()
            if hasattr(criterion, "update"):
                criterion.update()
            history.append(round(total / len(data.files), 6))
            seconds = perf_counter() - start + first
            a.report(
                dict(
                    stage="train",
                    epoch=offset + e + 1,
                    loss=history[-1],
                    images_per_s=len(data.files) * (e + 1) / seconds,
                    train_s=seconds,
                    eta_s=seconds / (e + 1) * (a.epochs - e - 1),
                )
            )
            print(
                "EPOCH",
                offset + e + 1,
                history[-1],
                boxes[-1],
                round(perf_counter() - start + first, 3),
                flush=True,
            )
    elapsed = perf_counter() - start + first
    avg = (process_time() - cpu) / (perf_counter() - loop)
    ncalls = npu.calls - before
    if (
        ncalls != len(data.files) * a.epochs
        or any(p.grad is not None for p in frozen.parameters())
        or frozen_version != [p._version for p in frozen.parameters()]
        or any(p.grad is None for p in params)
    ):
        raise RuntimeError("Unexpected gradient, parameter or prefix call count")
    model.to(memory_format=torch.contiguous_format).eval()
    detector = YOLODetector(model, a.cut, npu)
    t = perf_counter()
    a.report(dict(stage="validate"))
    metrics = _data.evaluate(detector, val, a.batch, a.report_path)
    score_time = perf_counter() - t
    row = dict(
        model=a.weights.stem,
        freeze=a.cut,
        levels=meta["levels"],
        backbone=len(model.yaml["backbone"]),
        trainable=sum(p.numel() for p in params),
        learning_rates=[group["lr"] for group in opt.param_groups],
        total=sum(p.numel() for p in model.parameters()),
        criterion=type(criterion).__name__,
        reg_max=model.model[-1].reg_max,
        train_s=elapsed,
        images_per_s=len(data.files) * a.epochs / elapsed,
        eval_s=score_time,
        avg_cpu=avg,
        threads=a.threads,
        cores=a.cores,
        train_calls=ncalls,
        eval_calls=npu.calls - before - ncalls,
        sample_limit=a.n,
        train_images=len(data.files),
        val_images=len(val[0]),
        train_boxes=data.boxes,
        val_boxes=sum(map(len, val[1])),
        seed=a.seed,
        epochs=a.epochs,
        batch=a.batch,
        files=data.files,
        boxes_per_epoch=boxes,
        loss=history,
        transform_s=transforms,
        cache_s=cache_s,
        wait_s=wait,
        cosine=cos,
        weights_sha256=meta["weights"],
        fb_sha256=meta["fb"],
        torch=str(torch.__version__),
        ultralytics=ultralytics.__version__,
        **metrics,
    )

    if row["eval_calls"] != len(val[0]):
        raise RuntimeError("Unexpected validation sample count")
    checkpoint = a.out / "suffix.pt"
    row.update(
        names=a.names,
        imgsz=a.imgsz,
        augment=data.settings,
        close_mosaic=a.close_mosaic,
        prefix=a.prefix.name,
        checkpoint=checkpoint.name,
    )
    state = dict(
        model=a.weights.stem,
        imgsz=a.imgsz,
        cut=a.cut,
        names=a.names,
        weights=meta["weights"],
        fb=meta["fb"],
        state=model.model[a.cut :].state_dict(),
        ultralytics=VERSION,
    )
    torch.save(state, a.out / "suffix.pt.tmp")
    (a.out / "suffix.pt.tmp").replace(checkpoint)
    if a.save_resume:
        row.update(start_epoch=offset, completed_epochs=offset + a.epochs)
        temp = a.out / "resume.pt.tmp"
        torch.save(
            dict(
                epochs=offset + a.epochs,
                suffix=digest(checkpoint),
                optimizer=opt.state_dict(),
                rng=rng.get_state(),
                signature=signature,
            ),
            temp,
        )
        temp.replace(a.out / "resume.pt")
    temp = a.out / "metrics.json.tmp"
    temp.write_text(json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(a.out / "metrics.json")
    return row


def load_yolo(weights, checkpoint, *, prefix=None, cores=(0, 2, 4, 6)):
    """Reload a saved suffix with its original base and calibrated NPU graph."""
    weights, checkpoint = Path(weights), Path(checkpoint)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    k = ckpt["cut"]
    if type(k) is not int or ckpt.get("ultralytics", VERSION) != VERSION:
        raise ValueError("Incompatible checkpoint")
    prefix = Path(prefix) if prefix is not None else checkpoint.parent / f"f{k}.quant.fb"
    imgsz = validate_imgsz(ckpt.get("imgsz", DEFAULT_IMGSZ))
    meta = check_artifact(weights, k, prefix, imgsz)
    if ckpt["weights"] != meta["weights"] or ckpt["fb"] != meta["fb"]:
        raise ValueError("Checkpoint does not match this prefix or base")
    with torch.random.fork_rng(devices=[]):
        model, _ = _new_detector(weights, ckpt["names"], 1, imgsz)
    if list(boundaries(model)[k]) != meta["levels"]:
        raise ValueError("Unexpected prefix output layers")
    model.model[k:].load_state_dict(ckpt["state"], strict=True)
    return YOLODetector(model, k, Npu(prefix, cores, imgsz)).eval()


class YOLOTrainer:
    """Train an Ultralytics detection suffix on CPU using cached NPU features.

    Supply a local, trusted original .pt checkpoint. Freeze counts are top-level
    YOLO modules, including routing layers. Pass resume to extend an existing run.
    imgsz is the square input side shared by the prefix, training and inference.
    """

    def __init__(
        self,
        weights,
        *,
        freeze="backbone",
        imgsz=DEFAULT_IMGSZ,
        cores=(0, 2, 4, 6),
        threads=32,
        sdk_root=None,
    ):
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        if threads < 1:
            raise ValueError("threads must be positive")
        self.threads = threads
        self.cores = tuple(cores)
        self.sdk_root = Path(sdk_root).resolve() if sdk_root is not None else None
        self.freeze = freeze
        self.imgsz = validate_imgsz(imgsz)

    def prepare(self, data, *, out, n=0, seed=42):
        """Build one reusable .quant.fb and its JSON using up to 32 train images."""
        if self.sdk_root is None:
            raise ValueError("Pass sdk_root for conversion or use fit(..., prefix=...)")
        with _settings(min(4, self.threads), seed):
            model = load_base(self.weights)
            k = resolve_cut(model, self.freeze)
            images = calibration_images(Path(data), n, seed, self.imgsz)
            return prepare(self.weights, model, k, Path(out), self.sdk_root, images)

    def fit(
        self,
        data,
        *,
        names,
        out,
        prefix=None,
        n=0,
        epochs=8,
        batch=16,
        seed=42,
        augment=None,
        close_mosaic=2,
        resume=None,
        save_resume=False,
        on_progress=None,
        report_path=None,
    ):
        """Train and validate on YOLO images/{train,val} and labels/{train,val}.

        n=0 uses all training images. A supplied prefix is verified against its
        sidecar. Otherwise, conversion runs once before training, outside train_s.
        save_resume writes resume.pt next to suffix.pt. Pass it back as resume,
        with the original prefix and an empty output directory, for additional
        epochs with restored AdamW moments and the last scheduled learning rates.
        on_progress receives dictionaries for stage, batch and epoch events.
        report_path optionally saves curves and validation overlays from the same forward pass.
        Use separate processes for concurrent training with different thread/RNG settings.
        """
        if (
            isinstance(names, str)
            or not names
            or any(not isinstance(x, str) or not x.strip() for x in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("names must contain distinct nonempty class names in label ID order")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if min(epochs, batch) < 1 or min(n, close_mosaic) < 0:
            raise ValueError("Invalid epochs, batch, image count or close_mosaic")
        data, out = Path(data), Path(out)
        if (out / "metrics.json").exists() or (out / "suffix.pt").exists():
            raise FileExistsError(f"Existing run in {out}. Choose another output directory.")
        report = on_progress if on_progress is not None else lambda event: None
        if resume is not None and prefix is None:
            raise ValueError("Pass the original prefix to resume")
        if prefix is None:
            report(dict(stage="convert"))
            prefix = self.prepare(data, out=out, n=n, seed=seed)
        out.mkdir(parents=True, exist_ok=True)
        with (
            _settings(self.threads, seed),
            TemporaryDirectory(prefix="tfdl-yolo-") as stage,
        ):
            args = SimpleNamespace(
                weights=self.weights,
                imgsz=self.imgsz,
                freeze=self.freeze,
                cores=self.cores,
                threads=self.threads,
                data=data,
                names=list(names),
                out=out,
                prefix=Path(prefix),
                n=n,
                epochs=epochs,
                batch=batch,
                seed=seed,
                augment=[f"{k}={v}" for k, v in (augment or {}).items()],
                close_mosaic=close_mosaic,
                resume=Path(resume) if resume is not None else None,
                save_resume=save_resume,
                report=report,
                report_path=report_path,
            )
            return _fit(args, stage)
