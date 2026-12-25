"""Exercise the two conversion CLIs without the native SDK or an ONNX model."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "TFConvertor")]
from example import yolo_tfdl_common as detector
from quantization import ranges, read_images
from quantization.metrics import compare
from quantization.search import RecursiveRollback


class ConversionEntrypoints(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.output = str(self.work / "out" / "model")
        self.args = ["--onnxpath", "model.onnx", "--output_name", self.output]
        self.converter = Mock(_quant_workdir=str(self.work))
        self.plan = detector.YoloGraphPlan(
            "raw", ("head1", "head2"), ("projection",), ("raw",), None
        )
        self.bindings = {
            "TFDL2": SimpleNamespace(DECODER_FLAGS=int, TFDataType=object, Op=object),
            "TFConvertor": SimpleNamespace(OnnxConvertor=Mock(return_value=self.converter),
                                           TFConvertor=object, OnnxNodeConvertor=object,
                                           NodeConvertor=object),
            "TFConvertor.quantization.ranges": ranges,
        }

    def run_detector(self, *options):
        args = detector.build_parser("YOLO").parse_args([*self.args, *options])
        with patch.dict(sys.modules, self.bindings), redirect_stdout(StringIO()), patch.object(
            detector, "build_yolo_converter", return_value=(self.converter, self.plan)
        ):
            return detector.convert(args)

    def test_generic_cli_keeps_cosine_search_and_nncf(self):
        help_text = StringIO()
        with patch.dict(sys.modules, self.bindings), patch.object(
            sys, "argv", ["onnx2tfdl.py", "--help"]
        ), redirect_stdout(help_text), self.assertRaises(SystemExit) as stop:
            runpy.run_path(str(ROOT / "onnx2tfdl.py"), run_name="__main__")
        self.assertEqual(stop.exception.code, 0)
        self.assertIn("--auto-fallback", help_text.getvalue())
        self.assertIn("--nncf", help_text.getvalue())
        self.assertNotIn("--yolo", help_text.getvalue())
        x = [np.eye(2)]
        result = RecursiveRollback(["a"], lambda *_: compare(x, x)).run()
        self.assertEqual(result["stop_reason"], "baseline_satisfied")

    def test_detector_rejects_search_flags_and_multiple_sources(self):
        parser = detector.build_parser("YOLO")
        for flags in (["--auto-fallback"], ["--yolo"], ["--max-search-evals", "5"],
                      ["--calibration-bin", "cal.f32", "--quantimgDir", "images"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*self.args, *flags])

    def test_binary_mixed_calibration_preserves_manual_boundaries(self):
        self.run_detector("--calibration-method", "mixed", "--calibration-bin", "cal.f32")
        self.converter.verification.assert_not_called()
        self.converter.quantContext.assert_called_once()
        kwargs = self.converter.quantContext.call_args.kwargs
        self.assertFalse(kwargs["MergeConcate"])
        self.assertEqual(kwargs["stopquanttensors"], self.plan.protected_nodes)
        self.assertEqual(kwargs["avoidtensors"], self.plan.avoid_nodes)
        self.assertFalse(kwargs.get("auto_fallback"))
        self.assertIsNone(kwargs["calibration_list"])
        self.assertIsNone(kwargs["image_preprocess"])
        self.assertEqual(kwargs["calibration_options"]["calibration_bin"], "cal.f32")
        self.assertEqual(kwargs["calibration_options"]["calibration_method"], "mixed")
        self.converter.dump.assert_called_with(self.output + ".quant")

    def test_list_paths_resolve_from_list_directory(self):
        listing = self.work / "cal.txt"
        listing.write_text("a.jpg\n\nb.png\n")
        self.run_detector("--calibration-list", str(listing))
        kwargs = self.converter.quantContext.call_args.kwargs
        self.assertEqual(kwargs["calibration_list"],
                         [str(self.work.resolve() / n) for n in ("a.jpg", "b.png")])
        self.assertIs(kwargs["image_preprocess"].func, detector.letterbox)

    def test_legacy_directory_verification_and_float_only(self):
        self.run_detector()
        self.converter.quantContext.assert_not_called()
        self.converter.dump.assert_called_once_with(self.output)
        (self.work / "image.jpg").touch()
        self.run_detector("--check", "--quantimgDir", str(self.work),
                          "--mean", "0", "0", "0", "--std", "255", "255", "255")
        self.converter.verification.assert_called_once_with(targetModel="model.onnx")
        kwargs = self.converter.quantContext.call_args.kwargs
        self.assertEqual(kwargs["calibration_list"], [str(self.work / "image.jpg")])
        self.assertNotIn("calibration_options", kwargs)
        image = np.full((2, 6, 3), 255, np.uint8)
        raw = kwargs["image_preprocess"](image, (6, 5), normalize=False)
        expected = np.full((5, 6, 3), 114, np.uint8)
        expected[1:3] = image
        np.testing.assert_array_equal(raw, expected)

    def test_binary_skips_image_processing(self):
        path = self.work / "cal.f32"
        source = np.arange(12, dtype="<f4").reshape(1, 3, 2, 2)
        source.tofile(path)
        transform = Mock(side_effect=AssertionError("binary was preprocessed"))
        actual = read_images(SimpleNamespace(shape=source.shape), None, 1, path, transform)
        np.testing.assert_array_equal(actual, source)

    @unittest.skipIf(cv2 is None, "OpenCV required to decode and resize images")
    def test_mixed_directory_letterboxes_rgb_before_normalization(self):
        bgr = np.arange(4 * 2 * 3, dtype=np.uint8).reshape(4, 2, 3)
        self.assertTrue(cv2.imwrite(str(self.work / "test.PNG"), bgr))
        self.run_detector("--calibration-method", "mixed", "--quantimgDir", str(self.work),
                          "--mean", "0", "0", "0", "--std", "255", "255", "255")
        kwargs = self.converter.quantContext.call_args.kwargs
        graph = SimpleNamespace(shape=(1, 3, 6, 8), mean=0, scale=np.float32(1 / 255))
        images = read_images(graph, kwargs["calibration_list"], kwargs["decoderflags"],
                             image_preprocess=kwargs["image_preprocess"])
        rgb = np.full((6, 8, 3), 114, np.uint8)
        rgb[:, 2:5] = cv2.resize(bgr, (3, 6), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        expected = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        np.testing.assert_array_equal(images, expected)
        self.assertTrue(images.flags.c_contiguous)
        # The generic converter retains direct resizing and its graph normalization.
        generic = read_images(graph, kwargs["calibration_list"], 0)
        stretched = cv2.resize(bgr, (8, 6)).transpose(2, 0, 1)[None]
        np.testing.assert_array_equal(generic, stretched * graph.scale)

    @unittest.skipIf(cv2 is None, "OpenCV required to resize images")
    def test_letterbox_extreme_grayscale_aspect_ratio(self):
        image = np.full((1, 100), 24, np.uint8)
        result = detector.letterbox(image, (8, 4), normalize=True, mean=[4], std=[2])
        expected = np.full((4, 8), 55, np.float32)
        expected[1] = 10
        np.testing.assert_array_equal(result, expected)

    def test_mixed_never_uses_random_calibration(self):
        with self.assertRaisesRegex(ValueError, "calibration-bin"):
            self.run_detector("--calibration-method", "mixed")
        self.converter.quantContext.assert_not_called()
