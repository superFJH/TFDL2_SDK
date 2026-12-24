"""Measure uncached SAM3 image encoding and one-class detection on YOLO labels."""

import argparse
import json
import math
from pathlib import Path
import random
from statistics import median

from .sam import MODES, Segmenter


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    area = max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))
    return area / (w * h + W * H - area)


def matches(items, gt):
    targets = list(gt)
    hits = []
    for candidate in sorted(items, key=lambda obj: -obj["score"]):
        if not targets:
            break
        overlaps = [iou(candidate["box"], box) for box in targets]
        best = max(overlaps)
        if best >= 0.5:
            hits.append(best)
            targets.pop(overlaps.index(best))
    return hits


def report(records):
    times = sorted(r["encode_ms"] for r in records)
    hits = [hit for r in records for hit in matches(r["items"], r["gt"])]
    truth = sum(len(r["gt"]) for r in records)
    predicted = sum(len(r["items"]) for r in records)
    return dict(
        images=len(times),
        median_encode_ms=round(median(times), 2),
        median_decode_ms=round(median(r["decode_ms"] for r in records), 2),
        median_total_ms=round(median(r["total_ms"] for r in records), 2),
        p90_encode_ms=times[math.ceil(0.9 * len(times)) - 1],
        objects=truth,
        matched=len(hits),
        false_positives=predicted - len(hits),
        missed=truth - len(hits),
        precision=round(len(hits) / predicted, 4) if predicted else None,
        recall=round(len(hits) / truth, 4) if truth else None,
        mean_matched_iou=round(sum(hits) / len(hits), 4) if hits else None,
    )


def evaluate(model, paths, args, mode):
    model.features.clear()
    model.results.clear()
    model.predict(paths[0], args.text, mode=mode, threshold=args.conf)
    records = []
    for path in paths:
        # Explicit cache misses even on a dataset with just one image.
        model.features.clear()
        result = model.predict(path, args.text, mode=mode, threshold=args.conf, reuse=False)
        if result["cache"] != "none" or result["encode_ms"] <= 0:
            raise RuntimeError("Expected an uncached image encoding")
        gt = []
        for line in (args.data / "labels" / "val" / (path.stem + ".txt")).read_text().splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = map(float, line.split())
            if cls == args.cls:
                gt.append([x - w / 2, y - h / 2, w, h])
        records.append(
            dict(
                file=path.name,
                encode_ms=result["encode_ms"],
                decode_ms=result["decode_ms"],
                total_ms=result["ms"],
                npu_text_layers=result["npu_text_layers"],
                npu_fpn_conv_layers=result["npu_fpn_conv_layers"],
                npu_fpn_upsample_calls=result["npu_fpn_upsample_calls"],
                npu_fusion_linear_calls=result["npu_fusion_linear_calls"],
                npu_window_calls=result["npu_window_calls"],
                npu_fusion_calls=result["npu_fusion_calls"],
                gt=gt,
                items=[dict(score=p["score"], box=p["box"]) for p in result["items"]],
            )
        )
    return dict(summary=report(records), samples=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("assets/medical-pills"))
    parser.add_argument("--text", default="pill")
    parser.add_argument("--cls", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--out", type=Path, default=Path("runs/encoder.json"))
    args = parser.parse_args()
    images = sorted(
        p
        for p in (args.data / "images" / "val").iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not 0 < args.count <= len(images) or not 0.05 <= args.conf <= 0.95:
        parser.error("Check --count and --conf for this validation set")
    paths = random.Random(args.seed).sample(images, args.count)
    result = dict(text=args.text, cls=args.cls, conf=args.conf, seed=args.seed, modes={})
    model = Segmenter()
    try:
        for mode in args.modes:
            row = evaluate(model, paths, args, mode)
            print(mode, row["summary"], flush=True)
            result["modes"][mode] = row
    finally:
        model.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
