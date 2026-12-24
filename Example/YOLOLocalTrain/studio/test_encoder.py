"""Hardware-free operator, prompt cache, and detection metric checks."""

from collections import OrderedDict
from concurrent.futures import CancelledError
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .bench_encoder import matches
from .encoder import (
    ConvRoutes, Encoder, FpnRoutes, FusionRoutes, TextRoutes, _FusionLinear,
    _GlobalAttention, _Sam3Attention, _non_overlapping, _upsample,
)
from .sam import _sam3_paths, proposals, Segmenter


class EncoderTest(unittest.TestCase):
    def test_sdk_tfllm_paths(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, clear=True):
            sdk = Path(tmp)
            extra = ["sam3", "deps"]
            os.environ["SAM3_PYTHONPATH"] = os.pathsep.join(extra)
            self.assertEqual(_sam3_paths(sdk), extra)
            python = sdk / "tfllm/share/tfllm/python"
            runtime = python / "tfllm/torch/runtime.py"
            runtime.parent.mkdir(parents=True)
            runtime.touch()
            self.assertEqual(_sam3_paths(sdk), extra)
            lib = sdk / "tfllm/lib/libtfllm-torch.so"
            lib.parent.mkdir()
            lib.touch()
            self.assertEqual(_sam3_paths(sdk), [str(python), *extra])
            os.environ["TFLLM_TORCH_LIBRARY"] = "/custom/libtfllm-torch.so"
            self.assertEqual(_sam3_paths(sdk), extra)

    @torch.inference_mode()
    def test_fusion_linear_scope(self):
        routes = FusionRoutes(None, None, "0")
        routes.policy = "1"
        w, b = torch.randn(12, 4), torch.randn(12)
        packed = Mock(side_effect=lambda x: F.linear(x, w[4:8], b[4:8]))
        routes.weights[w[4:].data_ptr()] = (w[4:8], b[4:8], packed, False)
        for mode, rows, expected in (("balanced", 5184, 1), ("fast", 2304, 0), ("balanced", 33, 0)):
            x = torch.rand(rows, 1, 4)
            packed.reset_mock()
            with _FusionLinear(routes, mode):
                y = F.linear(x, w[4:8], b[4:8])
                # Same storage but a packed KV slice or different bias must stay on Torch.
                F.linear(x, w[4:], b[4:])
                F.linear(x, w[4:8], b[:4])
                F.linear(x, w[:4], b[:4])
            self.assertEqual(packed.call_count, expected)
            torch.testing.assert_close(y, F.linear(x, w[4:8], b[4:8]))
        routes.weights[w[4:].data_ptr()] = (w[4:8], b[4:8], packed, True)
        with _FusionLinear(routes, "fast"):
            F.linear(torch.rand(1, 2304, 4), w[4:8], b[4:8])
        self.assertEqual(routes.calls, 2)
        routes.close()
        packed.close.assert_called_once()
        with self.assertRaisesRegex(ValueError, "SAM3_NPU_FUSION_LINEAR"):
            FusionRoutes(None, None, "unknown")

    @torch.inference_mode()
    def test_fpn_projection_layout_and_overlap(self):
        class Linear:
            def __init__(self, w, b, runtime):
                self.w, self.b = w, b
            def __call__(self, x):
                return F.linear(x, self.w, self.b)
            def close(self):
                pass
        def conv(layer, **kwargs):
            return SimpleNamespace(forward=layer.forward, close=Mock())
        bridge = SimpleNamespace(NpuLinear=Linear, NpuConv2d=SimpleNamespace(from_conv2d=conv))
        levels = [SimpleNamespace(conv_1x1=nn.Conv2d(8, 4, 1).eval(),
                                  conv_3x3=nn.Conv2d(4, 4, 3, padding=1).eval()) for _ in range(4)]
        model = Mock()
        visual = model.backbone.vision_backbone
        visual.convs = levels
        model.segmentation_head.pixel_decoder.conv_layers = [
            nn.Conv2d(4, 4, 3, padding=1).eval() for _ in range(2)]
        up = nn.ConvTranspose2d(8, 4, 2, stride=2).eval()
        x = torch.randn(1, 8, 9, 7).contiguous(memory_format=torch.channels_last)
        ref = levels[0].conv_1x1(x)
        with patch.dict(sys.modules, {"tfllm.torch": bridge}):
            fpn = FpnRoutes(visual, object(), True)
            other = ConvRoutes(model, object(), "spatial", fpn=True)
            project = _upsample(up, fpn)
        self.assertEqual(fpn.select("balanced"), 8)
        self.assertEqual(other.select("balanced"), 2)
        self.assertFalse({m for m, _ in fpn.layers} & {m for m, _ in other.layers})
        torch.testing.assert_close(levels[0].conv_1x1(x), ref)
        spatial = levels[0].conv_3x3(ref.contiguous())
        self.assertTrue(spatial.is_contiguous(memory_format=torch.channels_last))
        torch.testing.assert_close(project(x), up(x))
        self.assertEqual(fpn.upsample_calls, 1)
        self.assertEqual(fpn.select("quality"), 0)
        torch.testing.assert_close(project(x), up(x))
        self.assertEqual(fpn.upsample_calls, 0)
        fpn.close()
        other.close()
        self.assertTrue(all("forward" not in vars(m) for lvl in levels for m in vars(lvl).values()))

    def test_optional_text(self):
        layers = nn.Module()
        layers.block = nn.Module()
        layers.block.mlp = nn.Module()
        layers.block.mlp.c_fc = nn.Linear(1024, 4096, device="meta")
        layers.block.mlp.c_proj = nn.Linear(4096, 1024, device="meta")
        layers.block.out_proj = nn.Linear(1024, 1024, device="meta")
        model = Mock()
        model.backbone.language_backbone = layers.eval()
        factory = Mock(side_effect=lambda *args, **kwargs: Mock())
        with patch.dict(sys.modules, {"tfllm.torch": SimpleNamespace(NpuLinear=SimpleNamespace(from_linear=factory))}):
            routes = TextRoutes(model, object(), True)
        self.assertEqual(factory.call_count, 2)
        for mode in ("quality", "balanced", "fast", "original", "fast"):
            self.assertEqual(routes.select(mode), 2 if mode in ("fast", "balanced") else 0)
            self.assertNotIn("forward", vars(layers.block.out_proj))
        routes.close()
        self.assertNotIn("forward", vars(layers.block.mlp.c_fc))

    @torch.inference_mode()
    def test_sam3_dispatch_and_prompt_mode(self):
        runtime = Mock()
        enc = Encoder.__new__(Encoder)
        enc.runtime, enc.wrapped, enc.calls = runtime, [], {}
        enc.text, enc.window, enc.fusion = TextRoutes(None, None, False), True, True
        enc.convs = ConvRoutes(None, None, "off")
        enc.upsamplers = []
        enc.fusion_linear = FusionRoutes(None, None, "0")
        # The image encoder's last mode can differ on a feature cache hit.
        enc.mode = "fast"
        q = torch.ones(64).expand(4, 16, 576, 64)
        f = torch.ones(32).expand(1, 8, 5184, 32)
        runtime.sam3_window_attention.return_value = q
        runtime.attention.return_value = f
        def sdpa(x):
            return F.scaled_dot_product_attention(x, x, x, None, 0., False)
        local, fusion = SimpleNamespace(forward=sdpa), SimpleNamespace(forward=sdpa)
        enc._wrap(local, "window")
        enc._wrap(fusion, "fusion")
        enc.select_prompt("balanced")
        self.assertIs(local.forward(q), q)
        self.assertIs(fusion.forward(f), f)
        self.assertEqual(enc.calls, dict(window=1, fusion=1))
        enc.select_prompt("quality")
        self.assertEqual(enc.calls, dict(window=0, fusion=0))
        small = torch.rand(1, 2, 7, 8)
        mask = torch.triu(torch.full((7, 7), -torch.inf), 1)
        for kwargs in (dict(attn_mask=mask), dict(is_causal=True), dict(scale=.25), {}):
            with _Sam3Attention(runtime, "fusion", enc.calls):
                out = F.scaled_dot_product_attention(small, small, small, **kwargs)
            torch.testing.assert_close(out, F.scaled_dot_product_attention(small, small, small, **kwargs))
        self.assertEqual(enc.calls, dict(window=0, fusion=0))
        enc.close()
        self.assertIs(fusion.forward, sdpa)

    def test_optional_convs(self):
        self.assertEqual(ConvRoutes(None, None, "off").select("balanced"), 0)
        with self.assertRaisesRegex(ValueError, "SAM3_NPU_CONV"):
            ConvRoutes(None, None, "unknown")
        layers = [nn.Conv2d(2, 2, 3, padding=1).eval() for _ in range(4)]
        layers.append(nn.Conv2d(3, 2, 14, stride=14).eval())
        model = Mock()
        visual = model.backbone.vision_backbone
        visual.convs = [SimpleNamespace(conv_3x3=layer) for layer in layers[:2]]
        model.segmentation_head.pixel_decoder.conv_layers = layers[2:4]
        visual.trunk.patch_embed.proj = layers[4]
        for policy, count in (("spatial", 4), ("spatial_patch", 5)):
            factory = Mock(side_effect=lambda *a, **k: Mock())
            bridge = SimpleNamespace(NpuConv2d=SimpleNamespace(from_conv2d=factory))
            with patch.dict(sys.modules, {"tfllm.torch": bridge}):
                routes = ConvRoutes(model, object(), policy)
            self.assertEqual([c.kwargs["implementation"] for c in factory.call_args_list],
                             ["native"] * 4 + (["gemm"] if count == 5 else []))
            packed = [p for _, p in routes.layers]
            for mode in ("balanced", "fast", "original", "quality", "fast"):
                enabled = mode in ("fast", "balanced")
                self.assertEqual(routes.select(mode), count if enabled else 0)
                self.assertEqual([m for m in layers if "forward" in vars(m)],
                                 layers[:count] if enabled else [])
            routes.close()
            self.assertFalse(any("forward" in vars(m) for m in layers))
            for p in packed:
                p.close.assert_called_once()

    def test_nonoverlap_upsampling(self):
        for bias in (False, True):
            layer = nn.ConvTranspose2d(8, 5, 2, stride=2, bias=bias).eval()
            self.assertTrue(_non_overlapping(layer))
            with torch.inference_mode():
                for layout in (torch.contiguous_format, torch.channels_last):
                    x = torch.randn(2, 8, 7, 11).contiguous(memory_format=layout)
                    torch.testing.assert_close(_upsample(layer)(x), layer(x))
        for layer in (
            nn.ConvTranspose2d(8, 4, 3, stride=2),
            nn.ConvTranspose2d(8, 4, 2, stride=2, padding=1),
            nn.ConvTranspose2d(8, 4, 2, stride=2, groups=2),
        ):
            self.assertFalse(_non_overlapping(layer))

    def test_attention_scope(self):
        runtime = Mock()
        q = torch.ones(1, 1, 5184, 1)
        runtime.attention.return_value = q
        small = torch.rand(1, 1, 8, 4)
        with _GlobalAttention(runtime):
            self.assertIs(F.scaled_dot_product_attention(q, q, q), q)
            actual = F.scaled_dot_product_attention(small, small, small)
            masked = F.scaled_dot_product_attention(small, small, small, is_causal=True)
        runtime.attention.assert_called_once()
        torch.testing.assert_close(actual, F.scaled_dot_product_attention(small, small, small))
        torch.testing.assert_close(
            masked, F.scaled_dot_product_attention(small, small, small, is_causal=True)
        )

    def test_mask_extent(self):
        state = dict(
            original_width=20,
            original_height=10,
            boxes=torch.tensor([[1.0, 1.0, 10.0, 7.0]]),
            scores=torch.tensor([0.8]),
            masks=torch.zeros(1, 1, 10, 20),
        )
        state["masks"][0, 0, 2:8, 4:14] = 1
        self.assertEqual(proposals(state)[0]["box"], [0.05, 0.1, 0.45, 0.6])
        self.assertEqual(
            [round(x, 3) for x in proposals(state, mask_boxes=True)[0]["box"]], [0.2, 0.2, 0.5, 0.6]
        )
        state["masks"].zero_()
        self.assertEqual(proposals(state, mask_boxes=True), proposals(state))

    def test_mode_specific_caches(self):
        model = Segmenter.__new__(Segmenter)
        model.features, model.results = OrderedDict(), OrderedDict()
        model.layers = 128
        model.encoder, model.proc = Mock(), Mock()
        model.encoder.calls = dict(window=0, fusion=0)
        model.encoder.convs.select.return_value = 0
        model.encoder.fpn.select.return_value = 0
        model.encoder.encode.return_value = dict(
            original_width=20, original_height=20, scores=torch.empty(0)
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            Image.new("RGB", (20, 20)).save(path)
            for mode, text, cache in [
                ("balanced", "one", "none"),
                ("fast", "one", "none"),
                ("balanced", "two", "features"),
                ("fast", "one", "result"),
                ("quality", "one", "none"),
                ("fast", "three", "none"),
            ]:
                result = model.predict(path, text, mode=mode)
                self.assertEqual(result["cache"], cache)
                if cache != "none":
                    self.assertEqual(result["encode_ms"], 0)
                if cache == "result":
                    self.assertEqual(result["decode_ms"], 0)
        self.assertEqual(model.encoder.encode.call_count, 4)
        self.assertEqual(model.proc.reset_all_prompts.call_count, 5)

    def test_cancel_between_blocks_and_reuse_completed_features(self):
        model = Segmenter.__new__(Segmenter)
        model.features, model.results = OrderedDict(), OrderedDict()
        model.layers = 128
        model.encoder, model.proc, model.model = Mock(), Mock(), Mock()
        model.encoder.calls = dict(window=0, fusion=0)
        model.encoder.convs.select.return_value = model.encoder.fpn.select.return_value = 0
        blocks = [nn.Identity(), nn.Identity()]
        model.model.backbone.vision_backbone.trunk.blocks = blocks
        stop = threading.Event()
        executed = []

        def encode(image, mode, side):
            for i, block in enumerate(blocks):
                block(torch.zeros(1))
                executed.append(i)
                if len(executed) == 1:
                    stop.set()
            return dict(original_width=20, original_height=20, scores=torch.empty(0))

        model.encoder.encode.side_effect = encode
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (20, 20)).save(path)
            with self.assertRaises(CancelledError):
                model.predict(path, None, cancel=stop)
            self.assertEqual(executed, [0])
            self.assertFalse(model.features or model.results)
            self.assertFalse(any(b._forward_pre_hooks for b in blocks))
            stop.clear()
            self.assertEqual(model.predict(path, None, cancel=stop)["cache"], "none")
            self.assertEqual(model.predict(path, None, cancel=stop)["cache"], "features")
            model.proc.set_text_prompt.assert_not_called()
            model.proc.add_geometric_prompt.assert_not_called()
            self.assertFalse(model.results)
            self.assertEqual(model.predict(path, "pill", cancel=stop)["encode_ms"], 0)
            self.assertEqual(model.predict(path, "", [.1, .1, .5, .5])["cache"], "features")
            self.assertEqual(executed, [0, 0, 1])
            self.assertFalse(any(b._forward_pre_hooks for b in blocks))

    def test_one_detection_per_label(self):
        box = [0, 0, 1, 1]
        self.assertEqual(matches([dict(score=0.5, box=box)] * 2, [box]), [1.0])
