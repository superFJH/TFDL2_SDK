"""Local-only web API. All model and project paths are chosen by the operator."""

import math
import os
from pathlib import Path
import re
import random
import shutil
import threading
import time

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from download import WEIGHTS
from training_options import DEFAULT_IMGSZ, IMAGE_SIZES
from .engine import Hardware
from .sam import MODES
from .store import (
    add_image,
    child,
    ident,
    read,
    require,
    snapshot,
    valid_box,
    write,
    parse_labels,
    dataset_archive,
)


def create_project(root, name, classes):
    require(isinstance(name, str) and 0 < len(name.strip()) <= 80, "请输入项目名称，最多 80 个字符")
    require(
        isinstance(classes, list)
        and 1 <= len(classes) <= 80
        and all(isinstance(c, str) and 0 < len(c.strip()) <= 64 for c in classes),
        "请提供 1 到 80 个有效类别",
    )
    classes = [c.strip() for c in classes]
    require(len(set(classes)) == len(classes), "类别名称不能重复")
    data = dict(id=ident(), name=name.strip(), classes=classes, created=time.time(), assets={})
    folder = root / data["id"]
    (folder / "jobs").mkdir(parents=True)
    write(folder / "project.json", data)
    return data


def demo_project(root, assets):
    if any(root.glob("*/project.json")):
        return
    source = assets / "medical-pills"
    if not source.is_dir():
        raise FileNotFoundError("请先运行 python3 download.py")
    project = create_project(root, "药片检测 · 示例项目", ["pill"])
    folder = root / project["id"]
    try:
        for split, n in (("train", 36), ("val", 12)):
            files = sorted((source / "images" / split).glob("*.jpg"))
            for i, path in enumerate(random.Random(42).sample(files, n)):
                row = add_image(folder, project, path, path.name, split)
                if not row or (split == "train" and i < 4):
                    continue
                label = source / "labels" / split / (path.stem + ".txt")
                for line in label.read_text().splitlines():
                    cls, x, y, w, h = map(float, line.split())
                    x0, y0 = max(x - w / 2, 0), max(y - h / 2, 0)
                    row["boxes"].append(
                        dict(cls=int(cls), box=[x0, y0, min(w, 1 - x0), min(h, 1 - y0)])
                    )
                row["reviewed"] = True
        write(folder / "project.json", project)
    except Exception:
        shutil.rmtree(folder)
        raise


def integer(body, key, lo, hi):
    value = body.get(key)
    require(type(value) is int and lo <= value <= hi, f"{key} 需要在 {lo} 到 {hi} 之间")
    return value


def payload():
    body = request.get_json()
    require(isinstance(body, dict), "请求需要 JSON 对象")
    return body


def sam_view(body):
    client = body.get("client")
    require(isinstance(client, str) and re.fullmatch(r"[0-9a-f]{32}", client), "标注窗口编号无效")
    return client, integer(body, "seq", 1, 2**53 - 1)


def asset(project, key):
    require(isinstance(key, str) and key in project["assets"], "找不到图片")
    return project["assets"][key]


def jobs(folder):
    records = [read(p) for p in (folder / "jobs").glob("*/status.json")]
    for job in records:
        job.setdefault("imgsz", DEFAULT_IMGSZ)
        job["has_plots"] = job["stage"] == "done" and (
            folder / "jobs" / job["id"] / "validation-plots.json"
        ).is_file()
    return sorted(records, key=lambda j: -j["started"])


def create_app(root, assets, lock_fd=None):
    app = Flask(__name__, static_folder="static")
    app.json.sort_keys = False
    app.config.update(
        MAX_CONTENT_LENGTH=128 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"]
    )
    root, assets = Path(root).resolve(), Path(assets).resolve()
    root.mkdir(parents=True, exist_ok=True)
    hw, mutex = Hardware(), threading.RLock()
    for path in root.glob("*/jobs/*/status.json"):
        job = read(path)
        if job["stage"] not in ("done", "failed"):
            job.update(stage="failed", finished=time.time(), error="服务中断，请重新发起任务")
            write(path, job)

    @app.before_request
    def protect():
        if request.method != "GET" and request.method != "HEAD":
            require(request.headers.get("X-Studio") == "1", "请通过本机工作台操作")

    @app.errorhandler(HTTPException)
    def error(exc):
        return jsonify(error=exc.description), exc.code

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
        )
        if request.path.startswith("/api/") and response.is_json:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.route("/api/projects", methods=["GET", "POST"])
    def projects():
        with mutex:
            if request.method == "POST":
                body = payload()
                return create_project(root, body.get("name"), body.get("classes")), 201
            summaries = []
            for path in root.glob("*/project.json"):
                item = read(path)
                rows = item.pop("assets")
                summaries.append(
                    dict(
                        **item, count=len(rows), reviewed=sum(a["reviewed"] for a in rows.values())
                    )
                )
            return dict(
                projects=sorted(summaries, key=lambda p: -p["created"]),
                cpus=os.cpu_count() or 1,
                image_sizes=IMAGE_SIZES,
                default_imgsz=DEFAULT_IMGSZ,
                models=sorted(m for m in WEIGHTS if (assets / (m + ".pt")).is_file()),
                sam=Path(os.getenv("SAM3_CHECKPOINT", "")).is_file(),
                busy=hw.busy,
            )

    @app.get("/api/<pid>")
    def project(pid):
        with mutex:
            folder = child(root, pid)
            data = read(folder / "project.json")
            return dict(**data, jobs=jobs(folder), busy=hw.busy)

    @app.get("/api/<pid>/jobs")
    def history(pid):
        return dict(jobs=jobs(child(root, pid)), busy=hw.busy)

    @app.get("/api/<pid>/images/<key>")
    def image(pid, key):
        folder = child(root, pid)
        asset(read(folder / "project.json"), key)
        return send_file(folder / (key + (".jpg" if "thumb" in request.args else ".png")))

    @app.post("/api/<pid>/upload")
    def upload(pid):
        uploads = request.files.getlist("images")
        files = [f for f in uploads if not f.filename.lower().endswith(".txt")]
        labels = [f for f in uploads if f.filename.lower().endswith(".txt")]
        by_name = {Path(f.filename).stem: f for f in labels}
        if labels:
            stems = {Path(f.filename).stem for f in files}
            require(
                len(stems) == len(files)
                and len(by_name) == len(labels)
                and set(by_name).issubset(stems),
                "每个 TXT 需要唯一的同名图片",
            )
        split = request.form.get("split", "train")
        require(
            0 < len(files) <= 200 and split in ("train", "val"),
            "每次请上传 1 到 200 张图片，并选择数据集",
        )
        with mutex:
            folder = child(root, pid)
            data = read(folder / "project.json")
            before = set(data["assets"])
            try:
                for entry in files:
                    row = add_image(folder, data, entry.stream, entry.filename, split)
                    label = by_name.get(Path(entry.filename).stem)
                    if row and label is not None:
                        row.update(
                            boxes=parse_labels(label.stream, len(data["classes"])), reviewed=True
                        )
                write(folder / "project.json", data)
            except Exception:
                for key in set(data["assets"]) - before:
                    for ext in (".jpg", ".png"):
                        (folder / (key + ext)).unlink(missing_ok=True)
                raise
            count = len(data["assets"]) - len(before)
            return dict(count=count, duplicates=len(files) - count)

    @app.get("/api/<pid>/dataset.zip")
    def dataset(pid):
        with mutex:
            folder = child(root, pid)
            archive = dataset_archive(folder, read(folder / "project.json"))
        return send_file(archive, as_attachment=True, download_name="dataset.zip")

    @app.post("/api/<pid>/assets")
    def change(pid):
        body = payload()
        action, ids = body.get("action"), body.get("ids")
        require(
            action in ("train", "val", "delete") and isinstance(ids, list) and ids,
            "请选择图片和操作",
        )
        with mutex:
            folder = child(root, pid)
            project = read(folder / "project.json")
            for key in ids:
                row = asset(project, key)
                if action == "delete":
                    del project["assets"][key]
                else:
                    row.update(split=action, rev=row["rev"] + 1)
            write(folder / "project.json", project)
            if action == "delete":
                for key in ids:
                    for ext in (".png", ".jpg"):
                        (folder / (key + ext)).unlink(missing_ok=True)
            return dict(count=len(ids))

    @app.post("/api/<pid>/labels/<key>")
    def label(pid, key):
        body = payload()
        boxes = body.get("boxes")
        require(isinstance(boxes, list) and len(boxes) <= 500, "每张图最多 500 个检测框")
        with mutex:
            folder = child(root, pid)
            project = read(folder / "project.json")
            row = asset(project, key)
            require(body.get("rev") == row["rev"], "图片已被其他页面修改，请刷新后再标注")
            clean = []
            for box in boxes:
                require(isinstance(box, dict), "无效的检测框")
                clean.append(
                    dict(
                        cls=integer(box, "cls", 0, len(project["classes"]) - 1),
                        box=valid_box(box.get("box")),
                    )
                )
            row.update(boxes=clean, reviewed=True, rev=row["rev"] + 1)
            write(folder / "project.json", project)
            return row

    @app.post("/api/sam/cancel")
    def cancel_sam():
        hw.cancel(sam_view(payload()))
        return dict(ok=True)

    @app.post("/api/<pid>/sam/<key>/encode", defaults={"prepare": True})
    @app.post("/api/<pid>/sam/<key>", defaults={"prepare": False})
    def sam(pid, key, prepare):
        body = payload()
        view = sam_view(body) if prepare or "client" in body or "seq" in body else None
        mode = body.get("mode", "balanced")
        require(isinstance(mode, str) and mode in MODES, "不支持的 SAM3 编码模式")
        folder = child(root, pid)
        asset(read(folder / "project.json"), key)
        require(Path(os.getenv("SAM3_CHECKPOINT", "")).is_file(), "请先配置 SAM3_CHECKPOINT")
        path = folder / (key + ".png")
        if prepare:
            return hw.segment(path, None, None, 0.05, mode, view=view)
        text = body.get("text", "")
        box = body.get("box")
        threshold = body.get("threshold", 0.25)
        require(
            type(threshold) in (int, float)
            and math.isfinite(threshold)
            and 0.05 <= threshold <= 0.95,
            "置信度范围为 0.05 到 0.95",
        )
        require(
            isinstance(text, str) and len(text) <= 180 and (box is not None or text.strip()),
            "请输入目标名称或框选目标",
        )
        if box is not None:
            valid_box(box)
            text = ""
        return hw.segment(path, text.strip(), box, threshold, mode, view=view)

    @app.post("/api/<pid>/jobs")
    def start(pid):
        body = payload()
        kind = body.get("kind")
        require(kind in ("train", "extend", "export"), "未知的任务类型")
        with mutex:
            folder = child(root, pid)
            data = read(folder / "project.json")
            key = ident()
            dest = folder / "jobs" / key
            if kind == "train":
                imgsz = body.get("imgsz", DEFAULT_IMGSZ)
                require(type(imgsz) is int and imgsz in IMAGE_SIZES, "不支持这个输入尺寸")
                model = body.get("model")
                require(isinstance(model, str) and model in WEIGHTS, "请选择支持的 YOLO 模型")
                b = 10 if model.startswith("yolov8") else 11
                cut = integer(body, "freeze", 5, b + 12)
                require(cut in (5, 8, b, b + 3, b + 6, b + 12), "不支持这个冻结位置")
                job = dict(
                    model=model,
                    imgsz=imgsz,
                    freeze=cut,
                    batch=integer(body, "batch", 1, 64),
                    classes=data["classes"],
                    threads=integer(body, "threads", 1, os.cpu_count() or 1),
                    parent=None,
                    snapshot=key,
                    loss=[],
                    epoch=0,
                    sha256=WEIGHTS[model],
                )
            else:
                prev = read(child(folder / "jobs", body.get("parent")) / "status.json")
                require(
                    prev["stage"] == "done" and prev["kind"] != "export", "请选择已完成的训练任务"
                )
                job = {
                    k: prev[k]
                    for k in (
                        "model",
                        "freeze",
                        "batch",
                        "classes",
                        "threads",
                        "snapshot",
                        "loss",
                        "epoch",
                        "sha256",
                        "counts",
                    )
                }
                original = prev.get("imgsz", DEFAULT_IMGSZ)
                if "imgsz" in body:
                    require(type(body["imgsz"]) is int and body["imgsz"] == original,
                            "续训和导出须沿用原训练尺寸")
                job.update(parent=prev["id"], imgsz=original)
            weights = assets / (job["model"] + ".pt")
            require(weights.is_file(), "缺少基座权重，请先用 download.py 下载")
            add = 0 if kind == "export" else integer(body, "epochs", 1, 500)
            hw.acquire(kind)
            try:
                dest.mkdir()
                if kind == "train":
                    job.update(counts=snapshot(folder, data, dest / "data"))
                job.update(
                    id=key,
                    kind=kind,
                    started=time.time(),
                    stage="queued",
                    add=add,
                    total=job["epoch"] + add,
                )
                write(dest / "status.json", job)
                hw.launch(dest, weights, lock_fd)
            except Exception:
                shutil.rmtree(dest, ignore_errors=True)
                hw.release()
                raise
            return job, 202

    @app.get("/api/<pid>/jobs/<key>/val/<name>")
    def validation_image(pid, key, name):
        folders = child(root, pid) / "jobs"
        job = read(child(folders, key) / "status.json")
        require(job["stage"] == "done" and re.fullmatch(r"[0-9a-f]{64}\.png", name), "图片不可用")
        path = child(folders, job["snapshot"]) / "data/images/val" / name
        require(path.is_file(), "该图片不在验证快照中")
        return send_file(path)

    @app.get("/api/<pid>/jobs/<key>/<name>")
    def artifact(pid, key, name):
        folder = child(child(root, pid) / "jobs", key)
        job = read(folder / "status.json")
        allowed = {"worker.log"}
        if job["stage"] == "done":
            allowed.add("validation-plots.json")
            if job["kind"] == "export":
                allowed.update(
                    ("detector.zip", "detector.quant.fb", "detector.json", "validation.json")
                )
            else:
                allowed.update(("metrics.json", "suffix.pt"))
        require(name in allowed and (folder / name).is_file(), "文件暂不可用")
        return send_file(folder / name, as_attachment=True)

    return app
