import argparse
import json
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_cls_dataset, check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER, TQDM, colorstr, emojis
from ultralytics.utils.ops import Profile

from TFDL2 import Option, TFContext, TFExecutor


class TFDLValidator(DetectionValidator):
    legacy_scale = False
    raw_end2end = False

    def init_metrics(self, model):
        super().init_metrics(model)
        if self.raw_end2end:
            # A PT model can default to its one-to-many head even though the
            # exported TFDL graph uses the one-to-one head and stops before Top-K.
            head = model.model.model[-1]
            if getattr(head, "one2one_cv2", None) is None or not hasattr(head, "postprocess"):
                raise ValueError("--raw-end2end requires matching PT weights with a one-to-one detection head")
            self.end2end = True
            self._end2end_head = head
            head.max_det = self.args.max_det
            head.agnostic_nms = self.args.agnostic_nms

    def postprocess(self, preds):
        if self.raw_end2end:
            if preds.ndim != 3 or preds.shape[-1] != 4 + self.nc:
                raise ValueError(f"Expected [batch, anchors, {4 + self.nc}] xyxy and scores, got {tuple(preds.shape)}")
            preds = self._end2end_head.postprocess(preds)
        return super().postprocess(preds)

    def scale_preds(self, predn, pbatch):
        """Optionally use the single resize gain from older Ultralytics validators."""
        if self.legacy_scale:
            (gain_h, _), pad = pbatch["ratio_pad"]
            pbatch = {**pbatch, "ratio_pad": ((gain_h, gain_h), pad)}
        return super().scale_preds(predn, pbatch)

    def preprocess(self, batch):
        """Keep the validator's padded RGB tensor in the SDK's uint8 input range."""
        batch["img"] = batch["img"].to(device=self.device, dtype=torch.uint8)
        for k in ("batch_idx", "cls", "bboxes"):
            batch[k] = batch[k].to(self.device)
        return batch

    @torch.inference_mode()
    def __call__(self, trainer=None, model=None):
        self.training = False
        # We bypass BaseValidator.__call__, so args.device alone does not set
        # the device consumed by get_dataloader(). TFDL selects its own NPU.
        self.device = torch.device("cpu")
        self.names = model.names
        self.stride = 32
        if str(self.args.data).split(".")[-1] in {"yaml", "yml"}:
            self.data = check_det_dataset(self.args.data)
        elif self.args.task == "classify":
            self.data = check_cls_dataset(self.args.data, split=self.args.split)
        else:
            raise FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ❌"))
        self.dataloader = self.get_dataloader(self.data.get(self.args.split), 1)
        dt = tuple(Profile(device=self.device) for _ in range(4))
        bar = TQDM(self.dataloader, desc=self.get_desc(), total=len(self.dataloader))
        self.init_metrics(model)
        self.jdict = []  # empty before each val
        for batch_i, batch in enumerate(bar):
            self.run_callbacks("on_val_batch_start")
            self.batch_i = batch_i
            with dt[0]:
                batch = self.preprocess(batch)
            with dt[1]:
                preds = self.runModel(batch["img"])
            with dt[3]:
                preds = self.postprocess(preds)

            self.update_metrics(preds, batch)
            if self.args.plots and batch_i < 3:
                self.plot_val_samples(batch, batch_i)
                self.plot_predictions(batch, preds, batch_i)

            self.run_callbacks("on_val_batch_end")
        self.gather_stats()
        stats = self.get_stats()
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader.dataset) * 1e3 for x in dt)))
        self.finalize_metrics()
        self.print_results()
        self.run_callbacks("on_val_end")
        LOGGER.info(
            "Speed: {:.1f}ms preprocess, {:.1f}ms inference, {:.1f}ms loss, {:.1f}ms postprocess per image".format(
                *self.speed.values()
            )
        )
        with (self.save_dir / "predictions.json").open("w") as f:
            LOGGER.info(f"Saving {f.name}...")
            json.dump(self.jdict, f)
        if not self.jdict:
            raise RuntimeError("No detections to evaluate. Check the model and its input/output formats.")
        if self.is_coco:
            stats = self.eval_coco(stats)
        else:
            stats = self.eval_json(stats)
        if self.args.plots or self.args.save_json:
            LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
        return stats

    def eval_coco(self, stats):
        """Fail the CI run if COCO scoring fails instead of returning internal YOLO metrics."""
        if find_spec("faster_coco_eval") is not None:
            from faster_coco_eval import COCO, COCOeval_faster as COCOeval

            kwargs = {"print_function": LOGGER.info}
        else:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            kwargs = {}

        root = Path(self.data["path"])
        configured = self.data.get("annotations", {}).get(self.args.split, "instances_val2017.json")
        ann = root / configured
        if not ann.is_file():
            ann = root / "annotations" / "instances_val2017.json"
        gt = COCO(str(ann))
        ids = [int(Path(p).stem) for p in self.dataloader.dataset.im_files]
        if len(set(ids)) != len(ids) or not set(ids).issubset(gt.getImgIds()):
            raise ValueError("Duplicate image IDs or validation images missing from the COCO annotations")
        dt = gt.loadRes(str(self.save_dir / "predictions.json"))
        evaluator = COCOeval(gt, dt, "bbox", **kwargs)
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        ap, ap50, ap75, small, medium, large = map(float, evaluator.stats[:6])
        summary = dict(images=len(ids), AP=ap, AP50=ap50, AP75=ap75, legacy_scale=self.legacy_scale)
        with (self.save_dir / "coco_metrics.json").open("w") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        LOGGER.info(f"COCO bbox ({len(ids)} images) AP={ap:.6f} AP50={ap50:.6f} AP75={ap75:.6f}")
        stats.update({
            "metrics/mAP50-95(B)": ap,
            "metrics/mAP50(B)": ap50,
            "metrics/mAP_small(B)": small,
            "metrics/mAP_medium(B)": medium,
            "metrics/mAP_large(B)": large,
            "fitness": 0.9 * ap + 0.1 * ap50,
        })
        return stats

    def prepareModel(self, modelpath, core=(0,), imgsz=None):
        self.model = {}
        self.context = TFContext(path=modelpath)
        self.option = deepcopy(Option)
        self.option["Core"] = list(core)
        self.option["ignoreDepthwise"] = True
        self.option["optimize"].update(MakeAlign=True, AttnSoftmaxImpl=True)
        if imgsz is not None:
            self._executor((1, 3, *imgsz))

    def _executor(self, shape):
        # Keep each executor alive for the entire validation. Releasing one
        # before compiling the next shape changed raw outputs on Node1.
        if shape not in self.model:
            config = {**self.option, "InputShape": [{"NodeName": "TFDL_Placeholder_0", "Shape": list(shape)}]}
            self.model[shape] = TFExecutor(context=self.context, config=config)
        return self.model[shape]

    def runModel(self, img):
        executor = self._executor(tuple(img.shape))
        executor.GetInputs()[0].fromNumpy(img.numpy())
        return torch.from_numpy(executor()[0].toNumpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 TFDL 验证 COCO 检测精度")
    parser.add_argument("--model-path", required=True, help="TFDL 模型路径")
    parser.add_argument("--model-name", required=True, help="结果子目录名称")
    parser.add_argument("--save-dir", default="runs/val", help="结果保存目录")
    parser.add_argument("--config", default="coco.yaml", help="coco.yaml 路径")
    parser.add_argument("--core", type=int, default=0, help="NPU core ID")
    parser.add_argument("--raw-end2end", action="store_true", help="对 Top-K 前的 YOLO26 单匹配检测输出执行端到端筛选")
    parser.add_argument("--legacy-scale", action="store_true", help="复查旧版结果时，横纵坐标均按高度缩放比还原")
    parser.add_argument("--pt-path", required=True, help="用于初始化评测类别的 PT 模型路径")
    args = parser.parse_args()

    save_dir = Path(args.save_dir) / args.model_name
    validargs = dict(
        mode="val", rect=True, data=args.config, batch=1, save_json=True,
        imgsz=640, conf=0.001, iou=0.7, max_det=300, workers=0, plots=False,
    )
    validator = TFDLValidator(args=validargs, save_dir=save_dir)
    validator.legacy_scale = args.legacy_scale
    validator.raw_end2end = args.raw_end2end
    validator.prepareModel(args.model_path, core=[args.core])
    metrics = validator(model=YOLO(args.pt_path))
