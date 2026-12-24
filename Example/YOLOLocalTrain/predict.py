"""Reload a trained hybrid detector. Predict images and/or evaluate a validation split."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("YOLO_OFFLINE", "true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="suffix.pt from train.py or detector.json from deploy.py"
    )
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--weights", type=Path, default=Path("assets/yolov8s.pt"))
    parser.add_argument("--prefix", type=Path, help="Needed if the prefix is in a different directory")
    parser.add_argument("--data", type=Path, help="Also compute AP on images/val")
    parser.add_argument("--cores", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, help="Optional JSON output")
    a = parser.parse_args()
    if not a.images and not a.data:
        parser.error("Provide images and/or --data")
    import torch
    from training import load_yolo, load_quantized_yolo

    torch.set_num_threads(a.threads)
    if a.checkpoint.suffix == ".json":
        detector = load_quantized_yolo(a.checkpoint, cores=a.cores)
    else:
        detector = load_yolo(a.weights, a.checkpoint, prefix=a.prefix, cores=a.cores)
    results = {"predictions": {str(path): detector.predict(path, conf=a.conf) for path in a.images}}
    if a.data:
        results["validation"] = detector.evaluate(a.data)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
