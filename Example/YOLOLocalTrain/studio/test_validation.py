"""Small deterministic examples for the training and deployed-model report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch


class ValidationTest(unittest.TestCase):
    def evaluate_boxes(self, detections):
        # Studio uses a separate training process. Don't let Ultralytics'
        # global HEIF loader patch leak into the server's image upload tests.
        with patch.object(Image, "open", Image.open):
            from training._data import evaluate

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "validation-plots.json"
        model = torch.nn.Identity()
        model.names = {0: "a", 1: "b"}
        # One target per class in the first image, then only class a.
        split = (
            torch.zeros((2, 3, 100, 100), dtype=torch.uint8),
            [torch.tensor([[0, .2, .2, .2, .2], [1, .8, .8, .2, .2]]),
             torch.tensor([[0, .2, .2, .2, .2]])],
            ["a.png", "b.png"], [(0, 0, 100, 100), (0, 10, 100, 80)],
        )
        with patch("training._data.non_max_suppression", return_value=detections) as nms:
            metrics = evaluate(model, split, 2, path)
            nms.assert_called_once()
        return metrics, json.loads(path.read_text())

    def test_ar_ranks_restart_for_each_image_and_class(self):
        _, report = self.evaluate_boxes([
            torch.tensor([[45, 45, 55, 55, .9, 0], [70, 70, 90, 90, .8, 1],
                          [10, 10, 30, 30, .7, 0]]),
            torch.tensor([[10, 10, 30, 30, .1, 0]]),
        ])
        self.assertEqual(report["curves"]["ar"][0][:3], [.5, 1, 1])
        self.assertEqual(report["curves"]["ar"][1][0], 1)
        self.assertEqual(report["matrix"], [[1, 0, 1], [0, 1, 0], [1, 0, 0]])
        self.assertEqual(report["samples"][1]["viewport"], [0, 10, 100, 80])
        self.assertEqual(report["samples"][1]["predictions"], [])
        self.assertEqual(len(report["curves"]["pr"][1]), 1000)

    def test_no_predictions(self):
        metrics, report = self.evaluate_boxes([torch.empty(0, 6), torch.empty(0, 6)])
        self.assertEqual(metrics["map50_95"], 0)
        self.assertEqual(report["matrix"][-1], [2, 1, 0])
        for values in report["curves"].values():
            self.assertFalse(np.any(values))
