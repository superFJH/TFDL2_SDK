"""Convert a trained suffix to a complete INT8 graph and remeasure validation AP."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("YOLO_OFFLINE", "true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--weights", type=Path, default=Path("assets/yolov8s.pt"))
    p.add_argument("--prefix", type=Path)
    p.add_argument("--data", type=Path, default=Path("assets/medical-pills"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sdk-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--cores", type=int, nargs="+", default=[0, 2, 4, 6])
    a = p.parse_args()
    import torch
    from training import load_yolo, export_yolo, load_quantized_yolo

    torch.set_num_threads(8)
    run = json.loads(a.checkpoint.with_name("metrics.json").read_text())
    detector = load_yolo(a.weights, a.checkpoint, prefix=a.prefix, cores=a.cores)
    report = export_yolo(
        detector,
        a.data,
        out=a.out,
        sdk_root=a.sdk_root,
        n=run.get("sample_limit", run["train_images"]),
        seed=run["seed"],
        cores=a.cores,
    )
    del detector
    deployed = load_quantized_yolo(report, cores=a.cores)
    metrics = deployed.evaluate(a.data, batch=run["batch"])
    metrics.update(imgsz=deployed.imgsz, batch=run["batch"])
    (a.out / "validation.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
    )
    print(f"AP50-95  hybrid={100 * run['map50_95']:.2f}  INT8={100 * metrics['map50_95']:.2f}")
    print(f"Deploy {report} with {report.with_suffix('.quant.fb')}")


if __name__ == "__main__":
    main()
