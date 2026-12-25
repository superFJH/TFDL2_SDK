"""Range calibration rules can be tested without native SDK bindings or Torch."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "TFConvertor")]
from calibration_args import add_calibration_arguments, calibration_options
from Optimize.MergePadConv import MergePadConvOnnx
from quantization.parallel_collect import merge_ranges
from quantization.ranges import RangePolicy, merge_sums


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.mixed = RangePolicy.from_options(dict(calibration_method="mixed"))

    def cli(self, *args):
        parser = argparse.ArgumentParser()
        add_calibration_arguments(parser)
        return RangePolicy.from_options(calibration_options(parser.parse_args(args)))

    def test_default_is_unchanged(self):
        full = {"x": (-27, 20)}
        ranges, report = self.cli().apply(full, None, 0, [], set(), set())
        self.assertIs(ranges, full)
        self.assertEqual(report, {"method": "minmax"})

    def test_uneven_shards_use_per_sample_extrema(self):
        # Samples 1, 2 in one worker, 3 in the other. Neither cumulative
        # bounds nor equally weighted worker means give the correct average.
        parts = [{"x": (-1, 3)}, {"x": (-2, 6)}, {"x": (-24, 21)}]
        sums = merge_sums([merge_sums(parts[:2], {"x"}), parts[2]], {"x"})
        self.assertEqual(sums, {"x": (-27, 30)})
        full = merge_ranges(parts, {"x"})
        self.assertEqual(full["x"], (-24, 21))
        result, report = self.mixed.apply(full, sums, 3, [], set(), set())
        self.assertAlmostEqual(result["x"][0], -24 * .35 - 9 * .65)
        self.assertAlmostEqual(result["x"][1], 21 * .35 + 10 * .65)
        self.assertEqual(report["changed"], 1)

    def test_no_silu_model_and_custom_weight(self):
        ops = [("Convolution2", ["x"], ["features"]), ("ReLU", ["features"], ["relu"]),
               ("InnerProduct2", ["relu"], ["logits"]), ("Squeeze", ["logits"], ["out"])]
        full = {n: (-20., 10.) for n in ("x", "features", "relu", "logits", "out")}
        policy = self.cli("--calibration-method", "mixed", "--calibration-minmax-weight", "0")
        ranges, report = policy.apply(full, full, 2, ops, {"x", "out"}, set())
        self.assertEqual(ranges["features"], (-10., 5.))
        self.assertEqual(ranges["logits"], full["logits"])
        self.assertEqual(report["protected"], ["logits", "out", "x"])
        self.assertEqual(report["silu_clipped"], [])

    def test_clip_requires_exclusive_swish_and_typical_negative_tail(self):
        full = {n: (-20., 10.) for n in ("single", "shared", "protected", "outlier")}
        sums = {**full, "outlier": (-10., 10.)}
        ops = [("Swish", [n], [n + "_activated"]) for n in full]
        ops.append(("Add", ["shared", "single_activated"], ["skip"]))
        ranges, report = self.mixed.apply(full, sums, 2, ops, {"protected"}, set())
        self.assertEqual(report["silu_clipped"], ["single"])
        self.assertEqual(ranges["single"][0], -6)
        self.assertEqual(ranges["shared"][0], -13.5)
        self.assertEqual(ranges["protected"], full["protected"])
        self.assertEqual(ranges["outlier"][0], -10.25)
        for weight, floor in (("0", -6), ("1", -6)):
            policy = self.cli("--calibration-method", "mixed", "--calibration-minmax-weight", weight)
            self.assertEqual(policy.apply(full, sums, 2, ops, set(), set())[0]["single"][0], floor)
        no_clip = self.cli("--calibration-method", "mixed", "--no-silu-clip")
        self.assertEqual(no_clip.apply(full, sums, 2, ops, set(), set())[0]["single"][0], -13.5)

    def test_manual_stop_and_join_use_dataflow(self):
        ops = [("Concat", ["reg", "cls"], ["joined"]),
               ("Reshape2", ["joined"], ["stop"]), ("Swish", ["stop"], ["act"])]
        full = {n: (-20., 10.) for n in ("reg", "cls", "joined", "stop", "act", "unrelated")}
        ranges, report = self.mixed.apply(full, full, 2, ops, {"act"}, {"stop"})
        self.assertEqual(report["changed"], 1)
        self.assertNotEqual(ranges["unrelated"], full["unrelated"])
        for n in ("reg", "cls", "joined", "stop", "act"):
            self.assertEqual(ranges[n], full[n])

    def test_keep_small_constant_probability_and_integer_ranges(self):
        full = dict(small=(-.2, .1), flat=(0, 6), prob=(0, 1), shape=(1, 640), neg=(-30, -15))
        sums = dict(small=(-.2, .1), flat=(3, 3), prob=(0.2, 1.8), shape=(2, 800), neg=(-50, -32))
        ops = [("Softmax", ["logits"], ["prob"]), ("Swish", ["neg"], ["act"])]
        ranges, report = self.mixed.apply(full, sums, 2, ops, {"shape"}, set())
        for n in ("small", "flat", "prob", "shape"):
            self.assertEqual(ranges[n], full[n])
        self.assertEqual(report["silu_clipped"], [])
        self.assertLess(ranges["neg"][0], ranges["neg"][1])

    def test_invalid_options_and_coverage(self):
        for opts in (dict(calibration_method="unknown"), dict(no_silu_clip=True),
                     dict(calibration_minmax_weight=0.4)):
            with self.assertRaises(ValueError):
                RangePolicy.from_options(opts)
        for value in ("nan", "inf", "-0.1", "1.1"):
            with self.assertRaises(ValueError):
                self.cli("--calibration-method", "mixed", "--calibration-minmax-weight", value)
        for part in ({}, {"x": (3, 2)}, {"x": (0, float("inf"))}):
            with self.assertRaises(ValueError):
                merge_sums([part], {"x"})
            with self.assertRaises(ValueError):
                self.mixed.apply({"x": (0, 4)}, part, 2, [], set(), set())


class LegacyPaddingTests(unittest.TestCase):
    def model(self):
        pad = SimpleNamespace(op="Pad", name="pad", inputs=["x"], outputs=["padded"],
                              attr={"pads": [0, 0, 1, 2, 0, 0, 3, 4]})
        conv = SimpleNamespace(op="Conv", name="conv", inputs=["padded", "w"], outputs=["y"],
                               attr={"kernel_shape": [3, 3], "pads": [1, 0, 0, 1]})
        return SimpleNamespace(nodes=dict(pad=pad, conv=conv), outputs=["y"])

    def test_fold_asymmetric_zero_padding_in_onnx_order(self):
        model = self.model()
        MergePadConvOnnx(model)
        self.assertEqual(list(model.nodes), ["conv"])
        self.assertEqual(model.nodes["conv"].inputs, ["x", "w"])
        self.assertEqual(model.nodes["conv"].attr["pads"], [2, 2, 3, 5])

    def test_preserve_public_shared_or_nonzero_pad(self):
        for case in ("output", "shared", "constant", "negative", "channel", "auto", "dynamic"):
            with self.subTest(case=case):
                model = self.model()
                pad, conv = model.nodes.values()
                if case == "output":
                    model.outputs.append("padded")
                elif case == "shared":
                    model.nodes["branch"] = SimpleNamespace(op="ReLU", inputs=["padded"], outputs=["z"])
                elif case == "constant":
                    pad.attr["value"] = 1
                elif case == "negative":
                    pad.attr["pads"][3] = -1
                elif case == "channel":
                    pad.attr["pads"][1] = 2
                elif case == "auto":
                    conv.attr["auto_pad"] = "SAME_UPPER"
                else:
                    pad.inputs.append("pads")
                MergePadConvOnnx(model)
                self.assertIn("pad", model.nodes)
                self.assertEqual(conv.inputs[0], "padded")
