"""Studio validation plots from the same NMS and matches used to compute AP."""

import json
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ConfusionMatrix


class ValidationReport:
    # This threshold only affects the image overlays and confusion matrix.
    confidence = 0.25

    def __init__(self, names):
        self.names = [names[i] for i in range(len(names))]
        self.matrix = ConfusionMatrix(names=names)
        self.targets = np.zeros(len(names), dtype=np.int64)
        self.recall = np.zeros((len(names), 100))
        self.samples = []

    def add(self, filename, viewport, boxes, classes, pred, hits):
        self.matrix.process_batch(
            dict(cls=pred[:, 5], conf=pred[:, 4], bboxes=pred[:, :4]),
            dict(cls=classes, bboxes=boxes),
            conf=self.confidence, iou_thres=0.5,
        )
        # NMS returns descending confidence. The validator matches greedily in
        # that order. Each per-image, per-class prefix therefore gives TP@K.
        self.targets += np.bincount(classes.numpy().astype(int), minlength=len(self.names))
        for cls in pred[:, 5].unique().tolist():
            matched = hits[pred[:, 5] == cls][:100].numpy().mean(axis=1)
            self.recall[int(cls), :len(matched)] += matched

        truth = [[int(c), *box] for c, box in zip(classes.tolist(), boxes.tolist())]
        predictions = [
            [int(c), x1, y1, x2, y2, score]
            for x1, y1, x2, y2, score, c in pred[pred[:, 4] > self.confidence].tolist()
        ]
        self.samples.append(dict(file=filename, viewport=viewport, truth=truth, predictions=predictions))

    def save(self, path, stats):
        # Ultralytics 8.4.253 returns equally spaced samples over [0, 1].
        _, _, _, _, _, _, ids, p, r, f1, _, pr = stats
        if ids.tolist() != list(range(len(self.names))):
            raise ValueError("Validation must include every class")
        ar = self.recall.cumsum(axis=1) / self.targets[:, None]
        result = dict(
            names=self.names, confidence=self.confidence, samples=self.samples,
            matrix=self.matrix.matrix.astype(int).tolist(),
            curves={k: v.round(6).tolist() for k, v in dict(pr=pr, p=p, r=r, f1=f1, ar=ar).items()},
        )
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                       encoding="utf-8")
        tmp.replace(path)
