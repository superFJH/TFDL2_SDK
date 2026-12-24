"""YOLO detection datasets, native training transforms and AP evaluation."""

import random
from pathlib import Path
from shutil import copyfile

from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy

from training_options import DEFAULT_IMGSZ as DEFAULT_IMGSZ, IMAGE_SIZES


def validate_imgsz(value):
    if type(value) is not int or value not in IMAGE_SIZES:
        raise ValueError(f"imgsz must be one of {IMAGE_SIZES}, got {value!r}")
    return value


def sample_files(root, split, limit, seed):
    images = sorted(
        p
        for p in (root / "images" / split).iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    )
    if not images or limit < 0 or limit > len(images):
        raise ValueError(f"{split}: found {len(images)} images, requested {limit}")
    if limit:
        images = [images[i] for i in np.random.default_rng(seed).permutation(len(images))[:limit]]
    return images


def letterbox(path, size):
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"Unreadable image: {path}")
    h, w = im.shape[:2]
    ratio = size / max(h, w)
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    top, left = (size - rh) // 2, (size - rw) // 2
    pad = np.full((size, size, 3), 114, dtype=np.uint8)
    pad[top : top + rh, left : left + rw] = cv2.resize(im, (rw, rh))
    return torch.from_numpy(cv2.cvtColor(pad, cv2.COLOR_BGR2RGB)), (h, w, rh, rw, top, left)


def load_split(root, split, size, limit, seed, nc):
    images = sample_files(root, split, limit, seed)
    pixels, labels, viewports = [], [], []
    for path in images:
        pixels_i, (h, w, rh, rw, top, left) = letterbox(path, size)
        pixels.append(pixels_i)
        viewports.append((left, top, rw, rh))
        lab = root / "labels" / split / (path.stem + ".txt")
        rows = [line.split() for line in lab.read_text().splitlines() if line.strip()]
        if any(len(line) != 5 for line in rows):
            raise ValueError(f"Need class, x, y, w, h in {lab}")
        y = torch.tensor([[float(x) for x in line] for line in rows], dtype=torch.float32).view(-1, 5)
        if (
            not torch.isfinite(y).all()
            or (y[:, 0] != y[:, 0].long()).any()
            or (y[:, 0] < 0).any()
            or (y[:, 0] >= nc).any()
            or (y[:, 1:] < 0).any()
            or (y[:, 1:] > 1).any()
            or (y[:, 3:] <= 0).any()
        ):
            raise ValueError(f"Invalid detection label in {lab}")
        y[:, 1:] *= torch.tensor([rw, rh, rw, rh])
        y[:, 1:3] += torch.tensor([left, top])
        y[:, 1:] /= size
        labels.append(y)
    ids = set(torch.cat(labels)[:, 0].int().tolist())
    if ids != set(range(nc)):
        raise ValueError(f"Missing classes in {split}: {set(range(nc)) - ids}")
    return torch.stack(pixels).permute(0, 3, 1, 2).contiguous(), labels, [p.name for p in images], viewports


def targets(labels, indices):
    ys = [labels[i] for i in indices]
    stacked = torch.cat(ys)
    return {
        "batch_idx": torch.cat([torch.full((len(y),), i) for i, y in enumerate(ys)]),
        "cls": stacked[:, :1],
        "bboxes": stacked[:, 1:],
    }


@torch.no_grad()
def evaluate(model, split, batch, report_path=None):
    images, labels, files, viewports = split
    model.eval()
    nc = len(model.names)
    if report_path is not None:
        from .validation import ValidationReport

        report = ValidationReport(model.names)
    checker = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    results = []
    for i in range(0, len(images), batch):
        preds = model(images[i : i + batch].float() / 255)[0]
        det = non_max_suppression(
            preds,
            conf_thres=0.001,
            iou_thres=0.7,
            nc=nc,
            max_det=300,
            multi_label=True,
            max_time_img=5.0,
        )
        for j, p in enumerate(det):
            target = labels[i + j]
            boxes = xywh2xyxy(target[:, 1:]) * images.shape[-1]
            ious = box_iou(boxes, p[:, :4])
            hits = BaseValidator.match_predictions(checker, p[:, 5], target[:, 0], ious)
            results.append((hits, p[:, 4], p[:, 5], target[:, 0]))
            if report_path is not None:
                report.add(files[i + j], viewports[i + j], boxes, target[:, 0], p, hits)
    stats = [torch.cat(col).numpy() for col in zip(*results)]
    curves = ap_per_class(*stats, plot=False, names=model.names)
    ap = curves[5]
    if report_path is not None:
        report.save(report_path, curves)
    return {
        "map50": float(ap[:, 0].mean()),
        "map50_95": float(ap.mean()),
        "ap_by_class": dict(zip(model.names.values(), ap.mean(1).tolist())),
    }


AUGMENT_ARGS = (
    "mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "flipud",
    "fliplr",
    "bgr",
)


def augmentation_config(overrides, imgsz):
    values = {}
    for entry in overrides:
        key, sep, raw = entry.partition("=")
        if not sep or key not in AUGMENT_ARGS:
            raise ValueError(f"Expected name=value for one of {AUGMENT_ARGS}, got {entry}")
        values[key] = float(raw)
        if not np.isfinite(values[key]):
            raise ValueError(entry)
    return get_cfg(overrides=dict(imgsz=imgsz, task="detect", cache="ram", rect=False, **values))


class TrainingData:
    """The native dataset owns the raw image cache. Transformed images are never reused across augmented epochs."""

    def __init__(self, args, stage):
        self.hyp = augmentation_config(args.augment, args.imgsz)
        self.settings = {k: getattr(self.hyp, k) for k in AUGMENT_ARGS}
        self.seed = args.seed
        self.batch = args.batch
        self.root = args.data.absolute()
        paths = sample_files(self.root, "train", args.n, args.seed)
        self.files = [p.name for p in paths]
        if len(set(p.stem for p in paths)) != len(paths):
            raise ValueError("Each training image needs a unique stem")
        stage = Path(stage)
        images = stage / "images/train"
        labels = stage / "labels/train"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        # Isolate Ultralytics' train.cache and the Mosaic/MixUp sampling pool. A
        # Subset of an unrestricted YOLODataset would still mix in other images.
        for image in paths:
            label = self.root / "labels/train" / (image.stem + ".txt")
            if not label.is_file():
                raise FileNotFoundError(f"Missing {label}, use an empty file for known backgrounds")
            # The native JPEG verifier can repair files in place. Keep both
            # repairs and in-flight annotation edits away from the source data.
            copyfile(image, images / image.name)
            copyfile(label, labels / label.name)
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.dataset = build_yolo_dataset(
            self.hyp,
            str(images),
            self.batch,
            {"names": dict(enumerate(args.names))},
            mode="train",
            stride=32,
        )
        positions = {Path(f).name: i for i, f in enumerate(self.dataset.im_files)}
        if set(positions) != set(self.files):
            raise ValueError(f"Ultralytics rejected images: {set(self.files) - positions.keys()}")
        self.order = [positions[f] for f in self.files]
        classes = np.concatenate([r["cls"] for r in self.dataset.labels]).reshape(-1)
        if set(classes) != set(range(len(args.names))):
            raise ValueError("Every class must occur in the selected training set")
        self.boxes = len(classes)
        self.close_at = args.epochs - args.close_mosaic if 0 < args.close_mosaic <= args.epochs else None

    def epoch(self, epoch):
        if epoch == self.close_at:
            self.dataset.close_mosaic(self.hyp)
        random.seed(self.seed + epoch)
        np.random.seed((self.seed + epoch) % 2**32)
        # Torch's large stack/cat would start a second OpenMP team in the
        # prefetch thread. Format already returned normalized xywh and CHW bytes.
        side = self.hyp.imgsz
        images = np.empty((len(self.order), 3, side, side), dtype=np.uint8)
        labels = []
        for i, k in enumerate(self.order):
            sample = self.dataset[k]
            images[i] = sample["img"].numpy()
            labels.append(torch.cat((sample["cls"].reshape(-1, 1), sample["bboxes"]), dim=1))
        return torch.from_numpy(images), labels
