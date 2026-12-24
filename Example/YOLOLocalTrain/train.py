"""Train a YOLOv8, YOLO11 or YOLO26 detector on an NPU40T board."""

import argparse
import os
from pathlib import Path
from time import strftime

from training_options import add_imgsz

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("YOLO_OFFLINE", "true")


def freeze(value):
    if value in ("backbone", "head"):
        return value
    if value.isdecimal():
        return int(value)
    raise argparse.ArgumentTypeError("choose backbone, head or a supported layer count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_imgsz(parser)
    parser.add_argument("--weights", type=Path, default=Path("assets/yolov8s.pt"))
    parser.add_argument("--data", type=Path, default=Path("assets/medical-pills"))
    parser.add_argument("--names", nargs="+", default=["pill"], help="Class names in YOLO ID order")
    parser.add_argument("--freeze", type=freeze, default="backbone")
    parser.add_argument(
        "--out", type=Path, help="New output directory (default runs/<model>-<timestamp>)"
    )
    parser.add_argument("--sdk-root", type=Path, default=Path(__file__).resolve().parents[2])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only", action="store_true", help="Export and calibrate, without training"
    )
    mode.add_argument("--prefix", type=Path, help="Reuse .quant.fb and its matching JSON")
    parser.add_argument("--n", type=int, default=64, help="Number of training images. Use 0 for all.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--cores", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--close-mosaic", type=int, default=2)
    parser.add_argument("--augment", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    try:
        augment = dict(item.split("=", 1) for item in args.augment)
    except ValueError:
        parser.error("Use --augment mosaic=0.5 fliplr=0.5")
    from training import YOLOTrainer

    trainer = YOLOTrainer(
        args.weights, freeze=args.freeze, imgsz=args.imgsz, cores=args.cores,
        threads=args.threads, sdk_root=args.sdk_root,
    )
    out = args.out or Path("runs") / (args.weights.stem + strftime("-%Y%m%d-%H%M%S"))
    if args.prepare_only:
        print(trainer.prepare(args.data, out=out, n=args.n, seed=args.seed))
        return
    result = trainer.fit(
        args.data,
        names=args.names,
        out=out,
        prefix=args.prefix,
        n=args.n,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        augment=augment,
        close_mosaic=args.close_mosaic,
    )
    print(
        f"{result['model']}  imgsz={result['imgsz']}  freeze={result['freeze']}  {result['train_s']:.2f}s  "
        f"{result['images_per_s']:.2f} img/s  AP50={result['map50'] * 100:.2f}  "
        f"AP50-95={result['map50_95'] * 100:.2f}"
    )
    print(f"Saved {out / 'metrics.json'} and {out / 'suffix.pt'}")


if __name__ == "__main__":
    main()
