"""Check SDK batch inference, checkpoint reload and validation AP on the board."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_OFFLINE", "true")


def check_batch(path, cores, batch):
    from TFDL2 import TFContext, TFExecutor

    x = np.random.default_rng(42).integers(0, 256, (7, *batch.input_shape[1:]), dtype=np.uint8)
    actual = batch(x)
    # A non-multiple of the core count tests sample ordering. Calling again
    # before comparing also catches outputs that alias a reused SDK buffer.
    for one, many in zip(batch(x[:1]), actual, strict=True):
        np.testing.assert_array_equal(one[0], many[0])
    # Alternate different images on every core, then replay the original batch.
    batch(x[::-1].copy())
    for repeated, original in zip(batch(x), actual, strict=True):
        np.testing.assert_array_equal(repeated, original)
    for invalid in (x[:0], x[:, :, :-1].copy(), x[..., ::-1], x.astype(np.float32)):
        try:
            batch(invalid)
        except (ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid batch")
    single = TFExecutor(
        TFContext(path=str(path)),
        dict(
            UseHardware=True,
            Core=[cores[0]],
            cpuLimit=1,
            useCache=batch.use_cache,
            FrugalMode=True,
            optimize=dict(
                MakeAlign=True,
                RuntimeQuantConv=True,
                RuntimeQuantMatMul=True,
                RuntimeQuantPostProcess=True,
            ),
        ),
    )
    for i in range(len(x)):
        single.GetInputs()[0].fromNumpy(x[i : i + 1])
        for t, y in zip(single(), actual, strict=True):
            fp32 = (t.toNumpy().astype(np.float32) - t.qzeropoint[0]) * np.float32(t.qscale[0])
            np.testing.assert_array_equal(fp32[0], y[i])
    print("PASS  batch matches TFExecutor exactly")


def check_ap(detector, data, expected):
    actual = detector.evaluate(data, batch=expected.get("batch", 16))
    for key in ("map50", "map50_95"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-6)
    print(f"PASS  AP50-95={100 * actual['map50_95']:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--weights", type=Path, default=Path("assets/yolov8s.pt"))
    p.add_argument("--prefix", type=Path)
    p.add_argument("--deploy", type=Path, help="Also check the INT8 deployment directory")
    p.add_argument("--cores", type=int, nargs="+", default=[0, 2, 4, 6])
    p.add_argument("--data", type=Path, default=Path("assets/medical-pills"))
    a = p.parse_args()
    import torch
    from training import load_yolo, load_quantized_yolo

    metrics = json.loads((a.run / "metrics.json").read_text())
    torch.set_num_threads(metrics["threads"])
    if (
        metrics["train_calls"] != metrics["train_images"] * metrics["epochs"]
        or metrics["eval_calls"] != metrics["val_images"]
    ):
        raise AssertionError("Incorrect NPU image counts")
    prefix = a.prefix or (a.run / metrics["prefix"])
    model = load_yolo(a.weights, a.run / "suffix.pt", prefix=prefix, cores=a.cores)
    if model.imgsz != metrics["imgsz"]:
        raise AssertionError("Training metrics and checkpoint input sizes differ")
    check_ap(model, a.data, metrics)
    check_batch(prefix, a.cores, model.npu.engine)
    del model
    if a.deploy:
        model = load_quantized_yolo(a.deploy / "detector.json", cores=a.cores)
        if model.imgsz != metrics["imgsz"]:
            raise AssertionError("Deployment and training input sizes differ")
        check_ap(model, a.data, json.loads((a.deploy / "validation.json").read_text()))
        check_batch(a.deploy / "detector.quant.fb", a.cores, model.engine)


if __name__ == "__main__":
    main()
