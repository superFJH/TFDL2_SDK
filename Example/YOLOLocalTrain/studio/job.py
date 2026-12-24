"""Isolated training/export worker. The server exclusively owns job creation."""

import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

from .store import read, write

SDK = Path(__file__).resolve().parents[3]


def execute(folder, weights):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    status = folder / "status.json"
    job = read(status)
    base = folder.parent / job["snapshot"]
    data = base / "data"
    previous = folder.parent / job["parent"] if job["parent"] else None

    def update(event):
        if "loss" in event:
            job["loss"].append(event.pop("loss"))
        job.update(event)
        write(status, job)

    try:
        update(dict(stage="loading"))
        import torch
        from training import YOLOTrainer, export_yolo, load_yolo, load_quantized_yolo
        from training._graph import digest

        if digest(weights) != job["sha256"]:
            raise ValueError("基座权重校验失败，请用 download.py 重新下载")
        prefix = base / f"f{job['freeze']}.quant.fb"
        plots = folder / "validation-plots.json"
        if job["kind"] == "export":
            torch.set_num_threads(8)
            update(dict(stage="quantize"))
            model = load_yolo(weights, previous / "suffix.pt", prefix=prefix)
            if model.imgsz != job["imgsz"]:
                raise ValueError("训练记录和模型的输入尺寸不一致")
            report = export_yolo(model, data, out=folder, sdk_root=SDK)
            del model
            update(dict(stage="validate"))
            metrics = load_quantized_yolo(report).evaluate(data, batch=job["batch"], report_path=plots)
            write(folder / "validation.json", dict(metrics, imgsz=job["imgsz"], batch=job["batch"]))
            with zipfile.ZipFile(folder / "detector.zip", "w") as archive:
                for name in ("detector.json", "detector.quant.fb", "validation.json"):
                    archive.write(folder / name, name)
            update(dict(size=(folder / "detector.quant.fb").stat().st_size, **metrics))
        else:
            trainer = YOLOTrainer(
                weights, freeze=job["freeze"], imgsz=job["imgsz"], threads=job["threads"], sdk_root=SDK
            )
            metrics = trainer.fit(
                data,
                out=folder,
                names=job["classes"],
                batch=job["batch"],
                epochs=job["add"],
                save_resume=True,
                on_progress=update,
                report_path=plots,
                prefix=prefix if previous else None,
                resume=previous / "resume.pt" if previous else None,
            )
            update(
                {
                    k: metrics[k]
                    for k in (
                        "map50",
                        "map50_95",
                        "ap_by_class",
                        "train_s",
                        "eval_s",
                        "images_per_s",
                        "avg_cpu",
                        "trainable",
                        "train_images",
                        "val_images",
                    )
                }
            )
        update(dict(stage="done", finished=time.time(), eta_s=0))
    except Exception as exc:
        traceback.print_exc()
        update(dict(stage="failed", error=str(exc)[-800:], finished=time.time()))
        raise


if __name__ == "__main__":
    execute(Path(sys.argv[1]), Path(sys.argv[2]))
