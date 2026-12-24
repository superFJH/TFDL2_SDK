"""Local project manifests and immutable YOLO dataset snapshots."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryFile
import zipfile
import uuid

from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import BadRequest, NotFound


def ident():
    return uuid.uuid4().hex


def child(parent, key):
    if (
        not isinstance(key, str)
        or not re.fullmatch("[0-9a-f]{32}", key)
        or not (parent / key).is_dir()
    ):
        raise NotFound("找不到项目或任务")
    return parent / key


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def require(cond, message):
    if not cond:
        raise BadRequest(message)


def valid_box(coords):
    require(
        isinstance(coords, list)
        and len(coords) == 4
        and all(type(v) in (float, int) and 0 <= v <= 1 and math.isfinite(v) for v in coords),
        "框坐标必须在 0 到 1 之间",
    )
    x, y, w, h = coords
    require(w > 0 and h > 0 and x + w <= 1.000001 and y + h <= 1.000001, "框必须位于图片内")
    return coords


def add_image(folder, project, file, name, split):
    try:
        with Image.open(file, formats=("PNG", "JPEG", "WEBP")) as source:
            w, h = source.size
            require(
                min(w, h) >= 10 and w * h <= 24000000,
                "单张图片边长至少 10 像素，总像素不超过 2400 万",
            )
            im = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise BadRequest("请上传有效的 JPEG、PNG 或 WebP 图片") from exc
    w, h = im.size
    digest = hashlib.sha256(f"{w}x{h}:".encode() + im.tobytes()).hexdigest()
    if digest in project["assets"]:
        return
    im.save(folder / (digest + ".png"), compress_level=2)
    im.thumbnail((480, 360))
    im.save(folder / (digest + ".jpg"), quality=86)
    item = dict(
        id=digest,
        name=Path(name).name[:160],
        width=w,
        height=h,
        split=split,
        reviewed=False,
        boxes=[],
        rev=0,
    )
    project["assets"][digest] = item
    return item


def snapshot(folder, project, dest):
    counts = {}
    for split in ("train", "val"):
        rows = [r for r in project["assets"].values() if r["reviewed"] and r["split"] == split]
        present = {b["cls"] for r in rows for b in r["boxes"]}
        missing = [name for i, name in enumerate(project["classes"]) if i not in present]
        label = "训练集" if split == "train" else "验证集"
        require(not missing, label + "缺少已确认的类别 " + "、".join(missing))
        counts[split] = len(rows)
        for sub in ("labels", "images"):
            (dest / sub / split).mkdir(parents=True)
        for item in rows:
            key = item["id"]
            os.link(folder / (key + ".png"), dest / "images" / split / (key + ".png"))
            (dest / "labels" / split / (key + ".txt")).write_text(yolo_text(item))
    return counts


def yolo_text(item):
    lines = []
    for b in item["boxes"]:
        x, y, w, h = b["box"]
        lines.append(f"{b['cls']} {x + w / 2:.9f} {y + h / 2:.9f} {w:.9f} {h:.9f}\n")
    return "".join(lines)


def parse_labels(stream, nc):
    raw = stream.read(256 * 1024 + 1)
    require(len(raw) <= 256 * 1024, "单个标注文件过大")
    boxes = []
    try:
        for line in raw.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, w, h = line.split()
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
            require(0 <= cls < nc and len(boxes) < 500, "类别编号或目标数量超出范围")
            x, y = cx - w / 2, cy - h / 2
            require(x >= -1e-6 and y >= -1e-6, "标注超出图片范围")
            boxes.append(dict(cls=cls, box=valid_box([max(0, x), max(0, y), w, h])))
    except ValueError as exc:
        raise BadRequest("每行标注需要类别编号、中心 x、中心 y、宽和高") from exc
    return boxes


def dataset_archive(folder, project):
    reviewed = [r for r in project["assets"].values() if r["reviewed"]]
    require(reviewed, "请先确认标注")
    file = TemporaryFile()
    try:
        with zipfile.ZipFile(file, "w") as archive:
            mapping = dict(train="images/train", val="images/val", names=project["classes"])
            archive.writestr("data.yaml", json.dumps(mapping, ensure_ascii=False))
            archive.writestr(
                "filenames.json",
                json.dumps({r["id"]: r["name"] for r in reviewed}, ensure_ascii=False),
            )
            for item in reviewed:
                key, split = item["id"], item["split"]
                archive.write(folder / (key + ".png"), f"images/{split}/{key}.png")
                archive.writestr(f"labels/{split}/{key}.txt", yolo_text(item))
        file.seek(0)
        return file
    except Exception:
        file.close()
        raise
