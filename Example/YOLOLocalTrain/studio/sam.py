"""One resident official SAM3 image model, with TFLLM Torch vision projections."""

import argparse
from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from types import MethodType

MODES = {"original": 1008, "quality": 1008, "balanced": 1008, "fast": 672}


def _mlp(self, x):
    # Some upstream ViTDet versions call F.linear with fc1.weight directly.
    # Calling the modules preserves the transform and lets TFLLM intercept fc1.
    return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


def _put(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)


def _sam3_paths(sdk):
    paths = [p for p in os.getenv("SAM3_PYTHONPATH", "").split(os.pathsep) if p]
    # Only the SAM3 worker needs TFLLM. Its runtime resolves the matching
    # native library relative to the CMake-installed Python package.
    root = sdk / "tfllm"
    python = root / "share/tfllm/python"
    if (not os.getenv("TFLLM_TORCH_LIBRARY")
            and (python / "tfllm/torch/runtime.py").is_file()
            and any((root / "lib" / name).is_file()
                    for name in ("libtfllm-torch.so", "libtfllm-torch.dylib"))):
        paths.insert(0, str(python))
    return paths


class Segmenter:
    def __init__(self):
        sys.path[:0] = _sam3_paths(Path(__file__).resolve().parents[3])
        os.environ.setdefault("TFLLM_CPU_THREADS", "8")
        import torch
        from tfllm.torch import NpuRuntime, optimize, restore
        from tfllm.vision.loaders import build
        from .encoder import Encoder

        torch.set_num_threads(int(os.environ.get("SAM3_THREADS", min(40, os.cpu_count() or 1))))
        torch.set_num_interop_threads(1)
        torch.manual_seed(317)
        opts = {"bpe_path": os.environ["SAM3_BPE"]} if os.getenv("SAM3_BPE") else {}
        self.model, self.proc, _ = build(
            "sam3",
            os.environ["SAM3_CHECKPOINT"],
            provider="official",
            model_options=opts,
        )
        visual = self.model.backbone.vision_backbone
        for layer in visual.modules():
            if (type(layer).__module__, type(layer).__name__) == (
                "sam3.model.vitdet",
                "Mlp",
            ):
                layer.forward = MethodType(_mlp, layer)
        self.runtime = NpuRuntime(
            memory_fraction=0.125,
            attention_fast=True,
            attention_policy="hybrid",
            attention_fuse_workers=32,
            attention_score_mib=16,
        )
        # The optional text MLP and SDPA routes are selected separately by Encoder.
        optimize(
            visual,
            runtime=self.runtime,
            operators=("linear",),
            precision="fp16",
            predicate=lambda path, m: type(m) is torch.nn.Linear
            and min(m.in_features, m.out_features) >= 256,
        )
        self.layers = sum(
            "forward" in m.__dict__ and type(m) is torch.nn.Linear for m in visual.modules()
        )
        if not self.layers:
            raise RuntimeError("No SAM3 vision projections attached to TFLLM")
        try:
            self.encoder = Encoder(
                self.model, self.proc, self.runtime, conv_policy=os.getenv("SAM3_NPU_CONV", "off"),
                window=os.getenv("SAM3_NPU_WINDOW") == "1",
                fusion=os.getenv("SAM3_NPU_FUSION") == "1",
                text=os.getenv("SAM3_NPU_TEXT") == "1",
                fpn=os.getenv("SAM3_NPU_FPN") == "1",
                fusion_linear=os.getenv("SAM3_NPU_FUSION_LINEAR", "0"),
            )
        except Exception:
            restore(visual)
            self.runtime.close()
            raise
        self.features, self.results = OrderedDict(), OrderedDict()

    def close(self):
        from tfllm.torch import restore

        self.encoder.close()
        restore(self.model.backbone.vision_backbone)
        self.runtime.close()

    def _encode(self, path, mode, side, cancel):
        from PIL import Image

        def checkpoint(*_):
            if cancel is not None and cancel.is_set():
                raise CancelledError

        checkpoint()
        with Image.open(path) as im:
            image = im.convert("RGB")
        # Bound output mask allocation for large originals. Outputs are normalized.
        image.thumbnail((1600, 1600))
        checkpoint()
        with ExitStack() as hooks:
            if cancel is not None:
                # Let in-flight NPU work finish. Unwind the forward before the next
                # ViT block, leaving the packed model and completed features intact.
                for block in self.model.backbone.vision_backbone.trunk.blocks:
                    hooks.enter_context(block.register_forward_pre_hook(checkpoint))
            state = self.encoder.encode(image, mode, side)
        checkpoint()
        return state

    def predict(self, path, text, box=None, threshold=0.25, mode="balanced", *, reuse=True, cancel=None):
        """A None text without a box prepares only the image, never a prompt."""
        import torch

        start = time.perf_counter()
        side = MODES[mode]
        feature_key = (path, mode)
        prepare = text is None and box is None
        key = (feature_key, text, tuple(box or ()), threshold)
        cached = feature_key in self.features
        hit = not prepare and reuse and key in self.results
        encode = decode = 0
        with torch.inference_mode():
            npu_convs = self.encoder.convs.select(mode)
            npu_fpn = self.encoder.fpn.select(mode)
            npu_text = self.encoder.select_prompt(mode)
            if hit:
                self.results.move_to_end(key)
                items = self.results[key]
            else:
                if not cached:
                    state = self._encode(path, mode, side, cancel)
                    _put(self.features, feature_key, state, 2)
                    encode = time.perf_counter() - start
                self.features.move_to_end(feature_key)
                if prepare:
                    return dict(
                        mode=mode, resolution=side, cache="features" if cached else "none",
                        encode_ms=round(1000 * encode, 2),
                    )
                state = self.features[feature_key]
                if cancel is not None and cancel.is_set():
                    raise CancelledError
                prompt_start = time.perf_counter()
                self.proc.set_confidence_threshold(threshold)
                try:
                    if box:
                        x, y, w, h = box
                        self.proc.add_geometric_prompt([x + w / 2, y + h / 2, w, h], True, state)
                    else:
                        self.proc.set_text_prompt(prompt=text, state=state)
                    items = proposals(state, mask_boxes=mode == "fast")
                finally:
                    self.proc.reset_all_prompts(state)
                decode = time.perf_counter() - prompt_start
                _put(self.results, key, items, 32)
        return dict(
            items=items,
            mode=mode,
            resolution=side,
            cache="result" if hit else "features" if cached else "none",
            encode_ms=round(encode * 1000, 2),
            decode_ms=round(decode * 1000, 2),
            ms=round(1000 * (time.perf_counter() - start), 3),
            npu_layers=self.layers,
            npu_conv_layers=npu_convs + npu_fpn,
            npu_fpn_conv_layers=npu_fpn,
            npu_fpn_upsample_calls=self.encoder.fpn.upsample_calls,
            npu_fusion_linear_calls=self.encoder.fusion_linear.calls,
            npu_text_layers=npu_text,
            npu_window_calls=self.encoder.calls["window"],
            npu_fusion_calls=self.encoder.calls["fusion"],
        )


def proposals(state, *, mask_boxes=False):
    import cv2

    w, h = state["original_width"], state["original_height"]
    items = []
    for i in state["scores"].flatten().argsort(descending=True)[:100].tolist():
        x1, y1, x2, y2 = state["boxes"][i].tolist()
        x1, x2 = max(x1 / w, 0), min(x2 / w, 1)
        y1, y2 = max(y1 / h, 0), min(y2 / h, 1)
        if not (x2 > x1 and y2 > y1):
            continue
        mask = state["masks"][i].reshape(h, w).byte().numpy()
        paths, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygon = []
        if paths:
            contour = max(paths, key=cv2.contourArea)
            # At 672 the detector can shift boxes away from its own masks.
            # Use the extent of the displayed component before simplification.
            if mask_boxes and cv2.contourArea(contour) > 0:
                left, top, width, height = cv2.boundingRect(contour)
                x1, y1 = left / w, top / h
                x2, y2 = (left + width) / w, (top + height) / h
            points = cv2.approxPolyDP(contour, max(1.0, cv2.arcLength(contour, True) * 0.005), True)
            polygon = [[round(x / w, 5), round(y / h, 5)] for x, y in points[:, 0].tolist()]
        items.append(
            dict(
                box=[x1, y1, x2 - x1, y2 - y1],
                polygon=polygon,
                score=round(float(state["scores"].flatten()[i]), 5),
            )
        )
    return items


def benchmark():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--text", default="cat")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--mode", choices=MODES, default="balanced")
    args = p.parse_args()
    start = time.perf_counter()
    model = Segmenter()
    print(
        "load_s",
        round(time.perf_counter() - start, 2),
        "npu_layers",
        model.layers,
        flush=True,
    )
    try:

        def run(kind):
            if kind == "full":
                model.features.clear()
            result = model.predict(args.image, args.text, mode=args.mode, reuse=kind == "result")
            print(
                kind,
                result["ms"],
                "encode",
                result["encode_ms"],
                "decode",
                result["decode_ms"],
                "objects",
                len(result["items"]),
                "npu_window_calls", result["npu_window_calls"],
                "npu_fusion_calls", result["npu_fusion_calls"],
                flush=True,
            )
            return result

        ref = run("full")
        for kind in ("full", "features", "result"):
            samples = [run(kind) for _ in range(args.repeat)]
            print(
                json.dumps(
                    dict(
                        mode=args.mode,
                        cache=kind,
                        median_encode_ms=median(r["encode_ms"] for r in samples),
                        median_ms=median(r["ms"] for r in samples),
                        identical=all(r["items"] == ref["items"] for r in samples),
                    )
                ),
                flush=True,
            )
    finally:
        model.close()


if __name__ == "__main__":
    benchmark()
