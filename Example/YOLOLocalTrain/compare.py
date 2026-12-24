"""Compare supported model sizes and freeze positions with a fixed training budget."""

import argparse
import csv
import os
from pathlib import Path
from time import strftime

from training_options import add_imgsz

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("YOLO_OFFLINE", "true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_imgsz(p)
    p.add_argument("--models", nargs="+", default=["yolov8s"], help="Model stems in assets, or all")
    p.add_argument("--all-cuts", action="store_true", help="Measure all six supported cut positions")
    p.add_argument("--out", type=Path, default=Path("runs") / strftime("compare-%Y%m%d-%H%M%S"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--data", type=Path, default=Path("assets/medical-pills"))
    p.add_argument("--names", nargs="+", default=["pill"])
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--cores", nargs="+", type=int, default=[0, 2, 4, 6])
    p.add_argument("--threads", type=int, default=32)
    args = p.parse_args()
    from training import MODELS, YOLOTrainer

    models = MODELS if args.models == ["all"] else args.models
    for model in models:
        if model not in MODELS or not (args.assets / (model + ".pt")).is_file():
            p.error(f"Download the supported checkpoint first: {model}")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["model", "freeze", "imgsz", "seconds", "images_per_second", "AP50", "AP50_95", "trainable"]
        )
        for model in models:
            backbone = 10 if model.startswith("yolov8") else 11
            cuts = (
                (5, 8, backbone, backbone + 3, backbone + 6, backbone + 12)
                if args.all_cuts
                else (backbone,)
            )
            for cut in cuts:
                trainer = YOLOTrainer(
                    args.assets / (model + ".pt"),
                    freeze=cut,
                    imgsz=args.imgsz,
                    threads=args.threads,
                    cores=args.cores,
                    sdk_root=Path(__file__).resolve().parents[2],
                )
                r = trainer.fit(
                    args.data,
                    names=args.names,
                    out=args.out / f"{model}_f{cut}",
                    n=args.n,
                    epochs=args.epochs,
                    batch=args.batch,
                )
                writer.writerow(
                    [
                        model,
                        cut,
                        r["imgsz"],
                        round(r["train_s"], 3),
                        round(r["images_per_s"], 3),
                        round(r["map50"] * 100, 3),
                        round(r["map50_95"] * 100, 3),
                        r["trainable"],
                    ]
                )
                stream.flush()
                print(
                    f"{model}  imgsz={r['imgsz']}  freeze={cut}  {r['train_s']:.2f}s  AP50-95={r['map50_95'] * 100:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
