"""Model-local NPU40T routes for the official SAM3 video graph, fixed 1008 input."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from ..torch import NpuConv2d, NpuLinear, optimize, restore
from .sam3_video import adapt


def _replace(state, layer, forward):
    if 'forward' in vars(layer) or layer.training:
        raise ValueError(f"SAM3 routes require unmodified eval forwards, got {type(layer)}")
    layer.forward = forward
    state.undo.append(lambda: vars(layer).pop("forward", None))


def _wrap(state, layer, mode):
    original = layer.forward

    def forward(*args, **kwargs):
        with mode():
            return original(*args, **kwargs)
    _replace(state, layer, forward)


def _mlp(layer):
    # Some ViTDet releases pass the raw fc1 weight to addmm_act.
    def forward(x):
        return layer.drop2(layer.fc2(layer.norm(layer.drop1(layer.act(layer.fc1(x))))))
    return forward


def _convolution(state, path, layer):
    """Use NHWC Linear for 1x1 and non-overlapping 2x2, native 3x3, unfolded patch GEMM."""
    if layer.groups != 1 or layer.dilation != (1, 1) or layer.padding_mode != "zeros":
        return
    if type(layer) is nn.ConvTranspose2d:
        if (layer.kernel_size != (2, 2) or layer.stride != (2, 2)
                or layer.padding != (0, 0) or layer.output_padding != (0, 0)):
            return
        weight = layer.weight.detach().permute(2, 3, 1, 0).reshape(-1, layer.in_channels)
        bias = None if layer.bias is None else layer.bias.detach().repeat(4)
        packed = NpuLinear(weight, bias, runtime=state.runtime)

        def project(x):
            b, _, h, w = x.shape
            out = packed(x.permute(0, 2, 3, 1))
            out = out.view(b, h, w, 2, 2, layer.out_channels).transpose(2, 3)
            return out.reshape(b, 2*h, 2*w, layer.out_channels).permute(0, 3, 1, 2)
    elif layer.kernel_size == (1, 1) and layer.stride == (1, 1) and layer.padding == (0, 0):
        packed = NpuLinear(layer.weight.flatten(1), layer.bias, runtime=state.runtime)

        def project(x):
            return packed(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    elif ((layer.kernel_size == (3, 3) and layer.stride == layer.padding == (1, 1)) or
          (layer.kernel_size == layer.stride == (14, 14) and layer.padding == (0, 0))):
        impl = "native" if layer.kernel_size == (3, 3) else "gemm"
        packed = NpuConv2d.from_conv2d(layer, runtime=state.runtime, implementation=impl)

        def project(x):
            return packed(x).contiguous(memory_format=torch.channels_last)
    else:
        return

    def forward(x):
        y = project(x)
        state.report.record(path, "npu")
        return y
    state.undo.append(packed.close)
    _replace(state, layer, forward)
    state.report.add(path, type(layer).__name__, "routed", "SAM3 video convolution")


_VIDEO_CONVS = {
    "detector.backbone.vision_backbone.trunk.patch_embed.proj",
    "detector.segmentation_head.pixel_decoder.conv_layers.0",
    "detector.segmentation_head.pixel_decoder.conv_layers.1",
    "detector.segmentation_head.instance_seg_head",
    "tracker.sam_mask_decoder.output_upscaling.0",
    "tracker.sam_mask_decoder.output_upscaling.3",
    "tracker.maskmem_backbone.mask_downsampler.encoder.12",
    "tracker.maskmem_backbone.pix_feat_proj",
    "tracker.maskmem_backbone.out_proj",
}


def _eligible(*tensors):
    return all(t.device.type == "cpu" and t.dtype == torch.float32 and t.ndim == 4
               and t.stride(-1) == 1 and not t.is_neg() for t in tensors)


class _Attention(TorchFunctionMode):
    """The official module computes RoPE, including its unrotated object pointers."""
    def __init__(self, state, path, tracker):
        super().__init__()
        self.state, self.path, self.tracker = state, path, tracker

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (func is F.scaled_dot_product_attention and len(args) == 3
                and (not kwargs or kwargs == {"dropout_p": 0.0}) and _eligible(*args)):
            q, k, v = args
            rt = self.state.runtime
            if self.tracker and q.shape[1:] == (1, 5184, 256) and k.shape == v.shape:
                if k.size(2) <= 16384:
                    y = rt.attention(q, k, v)
                elif k.size(2) <= 65536 and rt.supports_sam3_memory:
                    y = rt.sam3_memory_attention(q, k, v)
                else:
                    return self.state.fallback(self.path, "unsupported memory length or library", func, *args, **(kwargs or {}))
                self.state.report.record(self.path, "npu", f"keys={k.size(2)}")
                return y
            if not self.tracker and q.shape == k.shape == v.shape:
                if q.shape == (9, 16, 576, 64) and rt.supports_sam3_window:
                    y = rt.sam3_window_attention(q, k, v)
                elif q.shape == (1, 16, 5184, 64):
                    y = rt.attention(q, k, v)
                else:
                    return func(*args, **(kwargs or {}))
                self.state.report.record(self.path, "npu")
                return y
        return func(*args, **(kwargs or {}))


class _Fusion(TorchDispatchMode):
    """Torch MHA uses packed functional projections, including sliced Q/K/V."""
    def __init__(self, state, weights, attention):
        super().__init__()
        self.state, self.weights, self.attention = state, weights, attention

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.linear.default and len(args) in (2, 3) and not kwargs:
            x, w = args[:2]
            bias = args[2] if len(args) == 3 else None
            entry = self.weights.get(w.data_ptr())
            if entry is not None:
                path, weight, b, packed = entry
                if (x.device.type == "cpu" and x.dtype == w.dtype == weight.dtype == torch.float32
                        and x.ndim >= 2 and x.numel() == 5184 * x.size(-1)
                        and w.shape == weight.shape and w.is_contiguous() and not w.is_neg()
                        and ((b is None and bias is None) or (b is not None and bias is not None
                             and bias.data_ptr() == b.data_ptr() and bias.shape == b.shape
                             and bias.dtype == b.dtype and bias.is_contiguous() and not bias.is_neg()))):
                    y = packed(x)
                    self.state.report.record(path, "npu")
                    return y
        # ATen canonicalizes omitted and default arguments. Preserve nondefault
        # masks, scale, dropout, causal and grouped-query semantics on Torch.
        if (self.attention and func is torch.ops.aten.scaled_dot_product_attention.default and len(args) == 3
                and not kwargs and _eligible(*args) and all(t.shape == (1, 8, 5184, 32) for t in args)):
            y = self.state.runtime.attention(*args)
            self.state.report.record("detector.fusion.sdpa", "npu")
            return y
        return func(*args, **(kwargs or {}))


def _fusion(state, encoder, enabled):
    weights = {}

    def add(path, w, b):
        packed = NpuLinear(w, b, runtime=state.runtime)
        weights[w.data_ptr()] = path, w, b, packed
        state.undo.append(packed.close)
        state.report.add(path, "linear", "routed", "functional MHA projection")

    for i, layer in enumerate(encoder.layers):
        for name in ("self_attn", "cross_attn_image"):
            m = getattr(layer, name)
            path = f"detector.transformer.encoder.layers.{i}.{name}"
            if not enabled(path, m) or m.in_proj_weight is None or m.in_proj_weight.shape != (768, 256):
                continue
            for j, label in enumerate("qkv" if name == "self_attn" else "q"):
                sl = slice(256*j, 256*(j+1))
                add(path+"."+label, m.in_proj_weight[sl], None if m.in_proj_bias is None else m.in_proj_bias[sl])
            add(path+".out", m.out_proj.weight, m.out_proj.bias)
    allow_attention = enabled("detector.transformer.encoder", encoder)
    if weights or allow_attention:
        _wrap(state, encoder, lambda: _Fusion(state, weights, allow_attention))


def install(model, runtime, policy, strict, predicate):
    """Attach a reversible plan. The reference policy keeps every op on Torch."""
    if policy not in ("torch", "detector", "full"):
        raise ValueError("SAM3 video policy must be torch, detector or full")
    if policy != "torch" and (runtime.backend != "npu" or not runtime.attention_fast):
        raise ValueError("SAM3 video acceleration requires NPU with attention_fast=True")

    def enabled(path, module):
        return predicate is None or predicate(path, module)

    def projection(path, m):
        if policy == "torch" or type(m) is not nn.Linear or not enabled(path, m):
            return False
        if path.startswith("detector.backbone.vision_backbone.trunk.blocks."):
            return min(m.in_features, m.out_features) >= 256
        if path.startswith("detector.backbone.language_backbone."):
            return path.endswith((".mlp.c_fc", ".mlp.c_proj"))
        if path.startswith("detector.transformer.encoder.layers."):
            return path.endswith((".linear1", ".linear2"))
        return policy == "full" and path.startswith(("tracker.transformer.encoder.layers.",
                                                     "tracker.maskmem_backbone.fuser."))
    optimize(model, runtime=runtime, strict=strict, operators=("linear",), predicate=projection)
    state = model._tfllm_optimization
    state.sam3_video = True
    state.report.scope = f"Official SAM3 single-process video ({policy}), all other operations on Torch"
    try:
        adapt(model, state.undo)
        if policy == "torch":
            return
        for path, m in list(model.named_modules()):
            if not enabled(path, m):
                continue
            if path.startswith("detector.backbone.vision_backbone.trunk.blocks."):
                if type(m).__module__ == "sam3.model.vitdet" and type(m).__name__ == "Mlp":
                    _replace(state, m, _mlp(m))
                if path.endswith(".attn"):
                    _wrap(state, m, lambda p=path: _Attention(state, p+".sdpa", False))
            elif path.startswith("detector.backbone.vision_backbone.convs.") or (
                    policy == "full" and (path in _VIDEO_CONVS or
                                          path.startswith("detector.backbone.vision_backbone.sam2_convs."))):
                if type(m) in (nn.Conv2d, nn.ConvTranspose2d):
                    _convolution(state, path, m)
            elif (policy == "full" and path.startswith("tracker.transformer.encoder.layers.")
                  and type(m).__name__ == "RoPEAttention"):
                _wrap(state, m, lambda p=path: _Attention(state, p+".sdpa", True))
        _fusion(state, model.detector.transformer.encoder, enabled)
    except Exception:
        restore(model)
        raise
