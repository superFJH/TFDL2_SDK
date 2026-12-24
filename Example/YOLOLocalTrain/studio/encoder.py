"""Inference-only adaptations for the official SAM3 image encoder on NPU40T."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode


class _GlobalAttention(TorchFunctionMode):
    """Intercept only unmasked self-attention inside one global ViT block."""

    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention and len(args) == 3 and not kwargs:
            q, k, v = args
            if q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[-2] >= 4096:
                return self.runtime.attention(q, k, v)
        return func(*args, **(kwargs or {}))


class _Sam3Attention(TorchDispatchMode):
    """Observe SDPA inside the official composite multi_head_attention_forward."""

    def __init__(self, runtime, kind, calls):
        super().__init__()
        self.runtime, self.kind, self.calls = runtime, kind, calls

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # ATen elides default arguments. Preserve all mask/scale/GQA variants.
        if func is torch.ops.aten.scaled_dot_product_attention.default and len(args) == 3 and not kwargs:
            q, k, v = args
            if (q.shape == k.shape == v.shape and q.ndim == 4
                    and all(t.device.type == "cpu" and t.dtype == torch.float32
                            and t.stride(-1) == 1 and not t.is_neg() for t in (q, k, v))):
                if self.kind == "window" and q.shape[0] in (4, 9) and q.shape[1:] == (16, 576, 64):
                    self.calls["window"] += 1
                    return self.runtime.sam3_window_attention(q, k, v)
                if self.kind == "fusion" and q.shape == (1, 8, 5184, 32):
                    self.calls["fusion"] += 1
                    return self.runtime.attention(q, k, v)
        return func(*args, **(kwargs or {}))


def _upsample(layer, fpn=None):
    # For stride == kernel == 2, every output pixel has exactly one parent.
    # Pack matrices in [dy, dx, output channel, input channel] order once.
    weight = layer.weight.detach().permute(2, 3, 1, 0).reshape(-1, layer.in_channels).contiguous()
    bias = None if layer.bias is None else layer.bias.detach().repeat(4)

    if fpn is not None and fpn.enabled:
        from tfllm.torch import NpuLinear
        packed = NpuLinear(weight, bias, runtime=fpn.runtime)
        fpn.upsamples.append(packed)

    def forward(x):
        n, _, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(-1, layer.in_channels)
        if fpn is not None and fpn.active:
            y = packed(tokens)
            fpn.upsample_calls += 1
        else:
            y = F.linear(tokens, weight, bias)
        y = y.view(n, h, w, 2, 2, layer.out_channels)
        return y.transpose(2, 3).reshape(n, 2 * h, 2 * w, layer.out_channels).permute(0, 3, 1, 2)

    return forward


def _non_overlapping(layer):
    return (
        type(layer) is nn.ConvTranspose2d
        and layer.kernel_size == layer.stride == (2, 2)
        and layer.padding == layer.output_padding == (0, 0)
        and layer.dilation == (1, 1)
        and layer.groups == 1
    )


class _PackedRoutes:
    """Switch a serial inference worker between original and packed projections."""

    def select(self, mode):
        # Select before decoding even for a feature-cache hit. The previous
        # request may have used a different resolution or quality policy.
        enabled = bool(self.layers) and mode in ("balanced", "fast")
        if enabled != self.active:
            for layer, packed in self.layers:
                if enabled:
                    layer.forward = packed.forward
                else:
                    del layer.forward
            self.active = enabled
        return len(self.layers) if enabled else 0

    def close(self):
        self.select("original")
        for _, packed in self.layers:
            packed.close()
        self.layers.clear()


class ConvRoutes(_PackedRoutes):
    def __init__(self, model, runtime, policy, *, fpn=False):
        self.layers = []
        self.active = False
        if policy == "off":
            return
        if policy not in ("spatial", "spatial_patch"):
            raise ValueError("SAM3_NPU_CONV must be off, spatial or spatial_patch")
        from tfllm.torch import NpuConv2d

        visual = model.backbone.vision_backbone
        decoder = model.segmentation_head.pixel_decoder
        # The full FPN policy already owns these two convolutions.
        targets = [] if fpn else [visual.convs[i].conv_3x3 for i in (0, 1)]
        targets += [decoder.conv_layers[i] for i in (0, 1)]
        if policy == "spatial_patch":
            targets.append(visual.trunk.patch_embed.proj)
        try:
            for i, layer in enumerate(targets):
                patch = policy == "spatial_patch" and i == len(targets) - 1
                kernel = (14, 14) if patch else (3, 3)
                if (type(layer) is not nn.Conv2d or layer.training or "forward" in vars(layer)
                        or layer.kernel_size != kernel or layer.dilation != (1, 1)
                        or layer.stride != (kernel if patch else (1, 1))
                        or layer.padding != ((0, 0) if patch else (1, 1))):
                    raise ValueError(f"Unexpected SAM3 convolution at position {i}")
                packed = NpuConv2d.from_conv2d(
                    layer, runtime=runtime, implementation="gemm" if patch else "native"
                )
                self.layers.append((layer, packed))
        except Exception:
            self.close()
            raise


class _FpnConv:
    """Retain SAM3's channels-last feature maps for the downstream mask head."""

    def __init__(self, layer, runtime):
        from tfllm.torch import NpuConv2d, NpuLinear
        self.pointwise = layer.kernel_size == (1, 1)
        if self.pointwise:
            self.packed = NpuLinear(layer.weight.flatten(1), layer.bias, runtime=runtime)
        else:
            self.packed = NpuConv2d.from_conv2d(layer, runtime=runtime, implementation="native")

    def forward(self, x):
        if self.pointwise:
            return self.packed(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.packed.forward(x).contiguous(memory_format=torch.channels_last)

    def close(self):
        self.packed.close()


class FpnRoutes(_PackedRoutes):
    def __init__(self, visual, runtime, enabled):
        self.layers, self.upsamples = [], []
        self.runtime, self.enabled, self.active = runtime, enabled, False
        self.upsample_calls = 0
        if not enabled:
            return
        try:
            for i in range(4):
                level = visual.convs[i]
                for size, layer in ((1, level.conv_1x1), (3, level.conv_3x3)):
                    if (type(layer) is not nn.Conv2d or layer.training or "forward" in vars(layer)
                            or layer.kernel_size != (size, size) or layer.groups != 1
                            or layer.stride != (1, 1) or layer.dilation != (1, 1)
                            or layer.padding != (size // 2,) * 2 or layer.padding_mode != "zeros"):
                        raise ValueError(f"Unexpected SAM3 FPN convolution at level {i}")
                    self.layers.append((layer, _FpnConv(layer, runtime)))
        except Exception:
            self.close()
            raise

    def select(self, mode):
        self.upsample_calls = 0
        return super().select(mode)

    def close(self):
        super().close()
        for packed in self.upsamples:
            packed.close()
        self.upsamples.clear()


class _FusionLinear(TorchDispatchMode):
    """Match exact static weight slices used by the official functional MHA."""

    def __init__(self, routes, mode):
        super().__init__()
        self.routes, self.mode = routes, mode

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.linear.default and len(args) in (2, 3) and not kwargs:
            x, weight = args[:2]
            bias = args[2] if len(args) == 3 else None
            rows = 5184 if self.mode == "balanced" else 2304
            if (x.device.type == weight.device.type == "cpu" and x.dtype == torch.float32
                    and x.ndim >= 2 and x.numel() == rows * x.shape[-1]
                    and weight.is_contiguous() and not weight.is_neg()):
                entry = self.routes.weights.get(weight.data_ptr())
                if entry is not None:
                    w, b, packed, ffn = entry
                    if (weight.shape == w.shape and weight.dtype == w.dtype
                            and (ffn or (self.mode == "balanced" and self.routes.policy == "1"))
                            and ((b is None and bias is None) or (b is not None and bias is not None
                                 and bias.shape == b.shape and bias.dtype == b.dtype and bias.is_contiguous()
                                 and not bias.is_neg() and bias.data_ptr() == b.data_ptr()))):
                        self.routes.calls += 1
                        return packed(x)
        return func(*args, **(kwargs or {}))


class FusionRoutes:
    """Keep small text KV on Torch. Dispatch the wider image projections at both sizes."""

    def __init__(self, model, runtime, policy):
        self.weights, self.policy, self.calls = {}, policy, 0
        if policy == "0":
            return
        if policy not in ("ffn", "1"):
            raise ValueError("SAM3_NPU_FUSION_LINEAR must be 0, ffn or 1")
        from tfllm.torch import NpuLinear

        def add(w, b, ffn=False):
            self.weights[w.data_ptr()] = (w, b, NpuLinear(w, b, runtime=runtime), ffn)

        try:
            for layer in model.transformer.encoder.layers:
                if layer.training:
                    raise ValueError("SAM3 fusion projections require eval mode")
                for m in (layer.linear1, layer.linear2):
                    add(m.weight, m.bias, True)
                if policy == "1":
                    for m in (layer.self_attn, layer.cross_attn_image):
                        if m.in_proj_weight is None or m.in_proj_weight.shape != (768, 256):
                            raise ValueError("Expected SAM3 packed QKV projections")
                        # Cross-attention K/V share a short 33-token input.
                        for j in range(3 if m is layer.self_attn else 1):
                            rows = slice(j * 256, (j + 1) * 256)
                            add(m.in_proj_weight[rows], None if m.in_proj_bias is None else m.in_proj_bias[rows])
                        add(m.out_proj.weight, m.out_proj.bias)
        except Exception:
            self.close()
            raise

    def close(self):
        for _, _, packed, _ in self.weights.values():
            packed.close()
        self.weights.clear()


class TextRoutes(_PackedRoutes):
    def __init__(self, model, runtime, enabled):
        self.layers = []
        self.active = False
        if not enabled:
            return
        from tfllm.torch import NpuLinear

        try:
            for name, layer in model.backbone.language_backbone.named_modules():
                if not name.endswith((".mlp.c_fc", ".mlp.c_proj")):
                    continue
                if (type(layer) is not nn.Linear or layer.training or "forward" in vars(layer)
                        or (layer.in_features, layer.out_features) not in ((1024, 4096), (4096, 1024))):
                    raise ValueError(f"Unexpected SAM3 text projection {name}")
                self.layers.append((layer, NpuLinear.from_linear(layer, runtime=runtime)))
            if not self.layers:
                raise ValueError("Missing SAM3 text MLP layers")
        except Exception:
            self.close()
            raise


class Encoder:
    """A worker issues serial set_image calls. No process-wide Torch patches."""

    def __init__(self, model, processor, runtime, *, conv_policy="off",
                 window=False, fusion=False, text=False, fpn=False, fusion_linear="0"):
        self.model, self.runtime = model, runtime
        self.processors = {1008: processor}
        self.mode = None
        visual = model.backbone.vision_backbone
        self.globals = [block.attn for block in visual.trunk.blocks if not block.window_size]
        self.upsamplers = []
        self.side = 1008
        self.window, self.fusion = window, fusion
        self.prompt_mode = None
        self.calls = dict(window=0, fusion=0)
        self.wrapped = []
        if window and not getattr(runtime, "supports_sam3_window", False):
            raise RuntimeError("SAM3_NPU_WINDOW requires a matching TFLLM Python and NPU library")
        self.convs = ConvRoutes(model, runtime, conv_policy, fpn=fpn)
        try:
            self.fpn = FpnRoutes(visual, runtime, fpn)
            self.upsamplers = [
                (m, m.forward, _upsample(m, self.fpn)) for m in visual.convs.modules() if _non_overlapping(m)
            ]
            self.text = TextRoutes(model, runtime, text)
            self.fusion_linear = FusionRoutes(model, runtime, fusion_linear)
            if self.fusion_linear.weights:
                self._wrap(model.transformer.encoder, "linear")
            for module in self.globals:
                self._wrap(module, "global")
            if window:
                for block in visual.trunk.blocks:
                    if block.window_size == 24:
                        self._wrap(block.attn, "window")
            if fusion:
                for layer in model.transformer.encoder.layers:
                    self._wrap(layer.self_attn, "fusion")
        except Exception:
            self.close()
            raise

    def select_prompt(self, mode):
        self.calls.update(window=0, fusion=0)
        self.prompt_mode = mode
        self.fusion_linear.calls = 0
        return self.text.select(mode)

    def close(self):
        self.convs.close()
        for name in ("text", "fpn", "fusion_linear"):
            if hasattr(self, name):
                getattr(self, name).close()
        for layer, original, _ in self.upsamplers:
            layer.forward = original
        for module, original in self.wrapped:
            module.forward = original
        self.wrapped.clear()

    def _wrap(self, module, kind):
        original = module.forward

        def forward(*args, **kwargs):
            if (kind == "linear" and self.fusion_linear.policy != "0"
                    and self.prompt_mode in ("balanced", "fast")):
                with _FusionLinear(self.fusion_linear, self.prompt_mode):
                    return original(*args, **kwargs)
            if kind == "global" and self.mode == "balanced":
                with _GlobalAttention(self.runtime):
                    return original(*args, **kwargs)
            if ((kind == "window" and self.window and self.mode in ("balanced", "fast"))
                    or (kind == "fusion" and self.fusion and self.prompt_mode == "balanced")):
                with _Sam3Attention(self.runtime, kind, self.calls):
                    return original(*args, **kwargs)
            return original(*args, **kwargs)

        self.wrapped.append((module, original))
        module.forward = forward

    def encode(self, image, mode, side):
        if side != self.side:
            # A patch spans 14 pixels. Only global blocks see a different
            # token grid. Local blocks keep their original 24x24 RoPE.
            for attn in self.globals:
                if not attn.rope_interp or attn.use_ve_rope:
                    raise ValueError("SAM3 requires interpolated ViTDet RoPE for resizing")
                attn.input_size = (side // 14,) * 2
                attn._setup_rope_freqs()
            self.side = side
        if side not in self.processors:
            self.processors[side] = type(self.processors[1008])(
                self.model, resolution=side, device="cpu"
            )
        if mode != self.mode:
            for layer, original, fast in self.upsamplers:
                layer.forward = original if mode == "original" else fast
            self.mode = mode
        return self.processors[side].set_image(image)
