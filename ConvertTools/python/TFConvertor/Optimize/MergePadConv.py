"""Fold legacy ONNX Pad attributes into the only consuming 2D convolution."""

from .ActivationPatterns import graph_edges


def MergePadConvOnnx(model):
    _, consumers = graph_edges(model)
    for pad in list(model.nodes.values()):
        if pad.op != "Pad" or len(pad.inputs) != 1 or len(pad.outputs) != 1:
            continue
        if pad.attr.get("mode", "constant") != "constant" or pad.attr.get("value", 0) != 0:
            continue
        # ONNX NCHW order is [N, C, H, W] starts followed by ends.
        p = pad.attr.get("pads", ())
        if len(p) != 8 or any(p[i] for i in (0, 1, 4, 5)) or min(p) < 0:
            continue
        output = pad.outputs[0]
        users = consumers.get(output, [])
        if output in model.outputs or len(users) != 1:
            continue
        conv = users[0]
        if (conv.op != "Conv" or conv.inputs[0] != output
                or len(conv.attr.get("kernel_shape", ())) != 2
                or conv.attr.get("auto_pad", "NOTSET") != "NOTSET"):
            continue
        existing = conv.attr.get("pads", [0] * 4)
        if len(existing) != 4:
            continue
        conv.attr["pads"] = [a + p[i] for a, i in zip(existing, (2, 3, 6, 7))]
        conv.inputs[0] = pad.inputs[0]
        del model.nodes[pad.name]
