import numpy as np
import onnx
from onnx import numpy_helper,external_data_helper,helper
from .TFConvertor import TFConvertor,NodeConvertor,tfdtype2npdtype,npdtype2tfdtype
from TFDL2.Op import *
from TFDL2 import TFConverType,TFSymbol
from TFDL2 import TFExecutor,Option
from .Optimize.MergeBatchnorm import MergeBatchNormOnnx,ReplaceBatchNorm
from .Optimize.MergeHardSwish import MergeHardSwishOnnx
from .Optimize.MergeHardSigmoid import MergeHardSigmoidOnnx
from .Optimize.MergeLayerNorm import MergeLayerNormOnnx
from .Optimize.MergeSwish import MergeSwishOnnx
from .Optimize.MergePadConv import MergePadConvOnnx
from .Optimize.PrepareParam import ReshapConvTransposeWeightOnnx,ReshapGemmWeightOnnx,RemoveCastOnnx
from .Optimize.Clip2ReLUX import Clip2RuLUXOnnx
from .Optimize.MergeBiasAdd import MergeBiasAddOnnx
from .Optimize.MergeGeLU import MergeGeLUOnnx
from .Optimize.MergeMaskSoftmax import MergeMaskSoftmaxOnnx
from .Optimize.MergeBert import MergeBertOnnx,MergeConvBertOnnx
from .Optimize.replacedilationconv import ReplaceDilationConv
from .Optimize.SplitConv import SplitConvOnnx
from .Optimize.TransformerNPU import TransformerNPUOptimizeOnnx,RemoveSoftmaxMatMulPassThroughOnnx,RefreshTransformerShapesOnnx,MergeAdjacentConcatParamsOnnx
def parseAttr(attr):
    if attr.type == 1:
        return attr.f
    elif attr.type == 2:
        return attr.i
    elif attr.type == 3:
        return str(attr.s,encoding='utf-8')
    elif attr.type == 4:
        return numpy_helper.to_array(attr.t)
    elif attr.type == 5:
        raise NotImplementedError("{} not implemented".format("graph type"))
    elif attr.type == 6:
        return list(attr.floats)
    elif attr.type == 7:
        return list(attr.ints)
    elif attr.type == 8:
        res = []
        for tt in attr.strings:
            res.append(str(tt,encoding='utf-8'))
        return res
    elif attr.type == 9:
        res = []
        for tt in attr.tensors:
            res.append(numpy_helper.to_array(tt))
        return res

def onnxDytpe2TFDtype(dtype):
    if dtype == onnx.TensorProto.FLOAT:
        return TFDataType.TFDL_FLOAT
    elif dtype == onnx.TensorProto.UINT8:
        return TFDataType.TFDL_UINT8
    elif dtype == onnx.TensorProto.INT16:
        return TFDataType.TFDL_INT16
    elif dtype == onnx.TensorProto.INT32:
        return TFDataType.TFDL_INT32
    elif dtype == onnx.TensorProto.INT64:
        return TFDataType.TFDL_INT64
    elif dtype == onnx.TensorProto.FLOAT16:
        return TFDataType.TFDL_FLOAT16
    elif dtype == onnx.TensorProto.DOUBLE:
        return TFDataType.TFDL_FLOAT64
    elif dtype == onnx.TensorProto.STRING:
        return TFDataType.TFDL_STRING
    else:
        raise NotImplementedError("{} not implemented".format(dtype))

class OnnxParser(object):
    @classmethod
    def get_converter(cls, opset):
        """Get converter matches given opset.

        Parameters
        ----------
        opset: int
            opset from model.

        Returns
        -------
        converter, which should be `_impl_vx`. Number x is the biggest
            number smaller than or equal to opset belongs to all support versions.
        """
        versions = [int(d.replace("_impl_v", "")) for d in dir(cls) if "_impl_v" in d]
        versions = sorted(versions + [opset])
        version = versions[max([i for i, v in enumerate(versions) if v == opset]) - 1]
        if hasattr(cls, "_impl_v{}".format(version)):
            return getattr(cls, "_impl_v{}".format(version))
        raise NotImplementedError("opset version {} of {} not implemented".format(version, cls.__name__))

class ConvolutionParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        kernel_shape = node.attr["kernel_shape"]
        if len(kernel_shape) == 1:
            kernel_shape = kernel_shape[0]
        strides = node.attr["strides"]
        if len(strides) == 1:
            strides = strides[0]
        
        if "pads" not in node.attr and "auto_pad" in node.attr:
            if "auto_pad" in node.attr and node.attr["auto_pad"] == "SAME_UPPER":
                if(kernel_shape[0] == 2 and strides[0] == 1):
                    pads = [0,0,1,1]
                elif(kernel_shape[0] == 3 and strides[0] == 1):
                    pads = [1,1,1,1]
                elif(kernel_shape[0] == 3 and strides[0] == 2):
                    pads = [0,0,1,1]
                elif(kernel_shape[0] == 1):
                    pads = [0,0,0,0]
                else:
                    raise Exception(f"unknown pad {kernel_shape} {strides}")
            else:
                raise Exception("unknown pad")
        else:
            pads = node.attr["pads"]    
        if len(pads) == 1:
            pads = pads[0]
        else:
            pads = [pads[0],pads[2],pads[1],pads[3]]
        group = node.attr["group"]
        assert node.attr["dilations"][0] == node.attr["dilations"][1],"dilations must eq"
        dilations = node.attr["dilations"][0]
        Bias = None
        if len(args) > 2:
            Bias = args[2]

        outchannel = node.graph.params[node.inputs[1]].shape[0]

        return Convolution2(args[0],args[1],Bias,kernel_shape,pads,strides,dilations,outchannel,group)

class PoolingParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if node.op == "GlobalAveragePool":
            return GlobalAvePooling(args[0])
        elif node.op == "GlobalMaxPool":
            # NCHW global max pooling is a maximum over both spatial axes;
            # keepdims preserves the (N,C,1,1) output that the ONNX node defines.
            return ReduceMax(args[0],(2,3),True)
        else:
            kernel_shape = node.attr["kernel_shape"]
            if len(kernel_shape) == 1:
                kernel_shape = kernel_shape[0]
            strides = node.attr["strides"]
            if len(strides) == 1:
                strides = strides[0]
            if "pads" not in node.attr:
                if "auto_pad" in node.attr and node.attr["auto_pad"] == "SAME_UPPER":
                    if(kernel_shape[0] == 2 and strides[0] == 1):
                        pads = [0,0,1,1]
                    else:
                        raise Exception("unknown pad")
                else:
                    raise Exception("unknown pad")
            else:
                pads = node.attr["pads"]
            if len(pads) == 1:
                pads = pads[0]
            else:
                pads = [pads[0],pads[2],pads[1],pads[3]]
            if "ceil_mode" in node.attr.keys():
                ceil_mode = bool(node.attr["ceil_mode"])
            else:
                ceil_mode = False
            if node.op == "AveragePool":
                return AvePooling(args[0],kernel_shape,pads,strides,ceil_mode)
            else:
                return MaxPooling(args[0],kernel_shape,pads,strides,ceil_mode)

class MatMulParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):

        transB = node.attr["transB"] == 1 if "transB" in node.attr else False
        transA = node.attr["transA"] == 1 if "transA" in node.attr else False
        Bias = None
        bias2Rows = False
        if len(args) > 2:
            Bias = args[2]
            if str(args[1]) in node.graph.params:
                channels1 = node.graph.params[str(args[1])].shape[0]
                channels2 = node.graph.params[str(args[2])].shape[0]
                bias2Rows = (channels1 == channels2)
            else:
                channels1 = node.graph.params[str(args[0])].shape[0]
                channels2 = node.graph.params[str(args[2])].shape[0]
                bias2Rows = (channels1 == channels2)
            

        return MatMul2(args[0],args[1],Bias,transA,transB,bias2Rows)

class GemmParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):   
        #transB = node.attr["transB"] == 1 if "transB" in node.attr else False
        #transA = node.attr["transA"] == 1 if "transA" in node.attr else False
        #Bias = None
        #bias2Rows = False
        channels1 = node.graph.params[str(args[1])].shape[0]
        a = InnerProduct2(args[0],args[1],None if len(args) < 3 else args[2],channels1)
        return Squeeze(a,(2,3))

class LinearConvParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        batch = node.attr["batch"]
        seq_len = node.attr["seq_len"]
        seq_h = node.attr["seq_h"]
        seq_w = node.attr["seq_w"]
        in_channels = node.attr["in_channels"]
        out_channels = node.attr["out_channels"]
        output_shape = tuple(node.attr["output_shape"])

        hidden = args[0]
        hidden = Reshape(hidden,(batch,seq_len,in_channels))
        hidden = Transpose(hidden,(0,2,1))
        hidden = Reshape(hidden,(batch,in_channels,seq_h,seq_w))
        hidden = Convolution2(
            hidden,
            args[1],
            None if len(args) < 3 else args[2],
            kernel=1,
            pad=0,
            stride=1,
            dilation=1,
            outChannel=out_channels,
            group=1,
        )
        hidden = Reshape(hidden,(batch,out_channels,seq_len))
        hidden = Transpose(hidden,(0,2,1))
        if len(output_shape) != 3 or output_shape[0] != batch or output_shape[1] != seq_len or output_shape[2] != out_channels:
            hidden = Reshape(hidden,output_shape)
        return hidden

class MLPLinearConvParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        batch = node.attr["batch"]
        seq_len = node.attr["seq_len"]
        seq_h = node.attr["seq_h"]
        seq_w = node.attr["seq_w"]
        in_channels = node.attr["in_channels"]
        mid_channels = node.attr["mid_channels"]
        out_channels = node.attr["out_channels"]
        output_shape = tuple(node.attr["output_shape"])
        activation = node.attr["activation"]

        hidden = Reshape(args[0],(batch,seq_len,in_channels))
        hidden = Transpose(hidden,(0,2,1))
        hidden = Reshape(hidden,(batch,in_channels,seq_h,seq_w))
        hidden = Convolution2(
            hidden,
            args[1],
            args[2],
            kernel=1,
            pad=0,
            stride=1,
            dilation=1,
            outChannel=mid_channels,
            group=1,
        )
        if activation == "GeLU":
            hidden = GeLU(hidden)
        elif activation == "Swish":
            hidden = Swish(hidden)
        elif activation == "Relu6":
            hidden = ReLUX(hidden,6.0)
        elif activation == "ReLU":
            hidden = ReLU(hidden)
        else:
            raise NotImplementedError("{} activation not implemented for MLPLinearConv".format(activation))
        hidden = Convolution2(
            hidden,
            args[3],
            args[4],
            kernel=1,
            pad=0,
            stride=1,
            dilation=1,
            outChannel=out_channels,
            group=1,
        )
        hidden = Reshape(hidden,(batch,out_channels,seq_len))
        hidden = Transpose(hidden,(0,2,1))
        if len(output_shape) != 3 or output_shape[0] != batch or output_shape[1] != seq_len or output_shape[2] != out_channels:
            hidden = Reshape(hidden,output_shape)
        return hidden

class QKVLinearConvParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        batch = node.attr["batch"]
        seq_len = node.attr["seq_len"]
        seq_h = node.attr["seq_h"]
        seq_w = node.attr["seq_w"]
        in_channels = node.attr["in_channels"]
        out_channels = node.attr["out_channels"]

        hidden = Reshape(args[0],(batch,seq_len,in_channels))
        hidden = Transpose(hidden,(0,2,1))
        hidden = Reshape(hidden,(batch,in_channels,seq_h,seq_w))

        q = Convolution2(hidden,args[1],args[2],kernel=1,pad=0,stride=1,dilation=1,outChannel=out_channels,group=1)
        k = Convolution2(hidden,args[3],args[4],kernel=1,pad=0,stride=1,dilation=1,outChannel=out_channels,group=1)
        v = Convolution2(hidden,args[5],args[6],kernel=1,pad=0,stride=1,dilation=1,outChannel=out_channels,group=1)

        def conv_to_head(tensor, prefix):
            shape = tuple(node.attr[f"{prefix}_shape"])
            layout = node.attr[f"{prefix}_layout"]
            if len(shape) != 4:
                return Reshape(tensor,shape)
            num_heads = shape[1]
            if layout == "BHSD":
                head_dim = shape[3]
                tensor = Reshape(tensor,(batch,num_heads,head_dim,seq_len))
                return Transpose(tensor,(0,1,3,2))
            if layout == "BHDS":
                head_dim = shape[2]
                return Reshape(tensor,(batch,num_heads,head_dim,seq_len))
            return Reshape(tensor,shape)

        return [conv_to_head(q,"q"), conv_to_head(k,"k"), conv_to_head(v,"v")]

class AttentionOutLinearConvParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        batch = node.attr["batch"]
        seq_len = node.attr["seq_len"]
        seq_h = node.attr["seq_h"]
        seq_w = node.attr["seq_w"]
        in_channels = node.attr["in_channels"]
        out_channels = node.attr["out_channels"]
        output_shape = tuple(node.attr["output_shape"])
        attn_shape = tuple(node.attr["attn_shape"])
        attn_layout = node.attr["attn_layout"]

        hidden = args[0]
        if len(attn_shape) == 4 and attn_layout == "BHSD":
            hidden = Transpose(hidden,(0,1,3,2))
        hidden = Reshape(hidden,(batch,in_channels,seq_h,seq_w))
        hidden = Convolution2(
            hidden,
            args[1],
            args[2],
            kernel=1,
            pad=0,
            stride=1,
            dilation=1,
            outChannel=out_channels,
            group=1,
        )
        hidden = Reshape(hidden,(batch,out_channels,seq_len))
        hidden = Transpose(hidden,(0,2,1))
        if len(output_shape) != 3 or output_shape[0] != batch or output_shape[1] != seq_len or output_shape[2] != out_channels:
            hidden = Reshape(hidden,output_shape)
        return hidden

class ConvTransposeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        kernel_shape = node.attr["kernel_shape"]
        if len(kernel_shape) == 1:
            kernel_shape = kernel_shape[0]
        strides = node.attr["strides"]
        if len(strides) == 1:
            strides = strides[0]
        pads = node.attr["pads"]
        if len(pads) == 1:
            pads = pads[0]
        else:
            pads = [pads[0],pads[2],pads[1],pads[3]]
        group = node.attr["group"]
        assert node.attr["dilations"][0] == node.attr["dilations"][1],"dilations must eq"
        dilations = node.attr["dilations"][0]
        outPadH = 0
        outPadW = 0
        if "output_padding" in node.attr:
            if isinstance(node.attr["output_padding"],list):
                if len(node.attr["output_padding"]) > 2:
                    raise Exception("deconv only support same outPadH or outpadW")
                outPadH = node.attr["output_padding"][0]
                if len(node.attr["output_padding"]) == 2:
                    outPadW = node.attr["output_padding"][1]
                else:
                    outPadW = outPadH
            elif isinstance(node.attr["output_padding"],int):
                outPadW = node.attr["output_padding"]
                outPadH = node.attr["output_padding"]
        Bias = None
        if len(args) > 2:
            Bias = args[2]

        outchannel = node.graph.params[node.inputs[1]].shape[0]

        return DeConvolution2(args[0],args[1],Bias,kernel_shape,pads,strides,dilations,outchannel,group,outPadH,outPadW)

class ActivationParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if node.op == "LeakyRelu":
            return LeakyReLU(args[0],node.attr["alpha"])
        elif node.op == "Relu6":
            return ReLUX(args[0],6.0)
        elif node.op == "ReluX":
            return ReLUX(args[0],node.attr["max"])
        elif node.op == "Tanh":
            return Tanh(args[0])
        elif node.op == "Relu":
            return ReLU(args[0])
        elif node.op == "Exp":
            return Exp(args[0])
        elif node.op == "Sigmoid":
            return Sigmoid(args[0])
        elif node.op == "Swish":
            return Swish(args[0])
        elif node.op == "Mish":
            return Mish(args[0])
        elif node.op == "HardSigmoid":
            # ONNX defaults differ from the SDK's fixed x/6 + 0.5 variant.
            # Pass both parameters even when the ONNX omits either attribute.
            return HardSigmoid2(args[0], node.attr.get("alpha", 0.2),
                                node.attr.get("beta", 0.5))
        elif node.op == "HardSwish":
            return HardSwish(args[0])
        elif node.op == "GeLU":
            return GeLU(args[0])
        else:
            raise NotImplementedError("{} not implemented".format(node.op))



class SoftmaxParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Softmax(args[0],node.attr["axis"])

class ResizeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if len(node.inputs) > 3:
            scale = args[2] if str(args[2]).startswith("TFDL_") else (node.graph.params[str(args[2])] if str(args[2]) in node.graph.params else None)
            size = args[3] if str(args[3]).startswith("TFDL_") else (node.graph.params[str(args[3])] if str(args[3]) in node.graph.params else None)
        else:
            scale = args[2] if str(args[2]).startswith("TFDL_") else (node.graph.params[str(args[2])] if str(args[2]) in node.graph.params else None)
            size = None

        if node.attr["mode"] == "nearest":
            if scale is not None and type(scale) == str:
                raise Exception("不支持 scale 作为输入，必须作为参数")
            elif scale is not None and type(scale) == np.ndarray and scale.size > 0:
                assert scale.size == 4 and scale[2] == scale[3]
                return NearestReSize2(args[0],scale=scale[3])
            elif size is not None and type(size) == TFSymbol:
                return NearestReSize3(args[0],size)
            elif size is not None and type(size) == np.ndarray and size.size > 0:
                assert size.size == 4 
                return NearestReSize1(args[0],size[2],size[3])
            else:
                raise Exception("Unknown Resize type")
        elif node.attr["mode"] == "linear":
            assert 'coordinate_transformation_mode' in node.attr.keys(), "coordinate_transformation_mode must in attr"
            align_corners = node.attr['coordinate_transformation_mode'] == 'align_corners'
            half_pixel = node.attr['coordinate_transformation_mode'] == 'half_pixel'
            assert align_corners or half_pixel, "coordinate_transformation_mode must be align_corners or half_pixel"

            if scale is not None and type(scale) == str:
                raise Exception("不支持 scale 作为输入，必须作为参数")
            elif scale is not None and type(scale) == np.ndarray and scale.size > 0:
                assert scale.size == 4 and scale[2] == scale[3]
                return BilnearReSize2(args[0],scale=scale[3],align_corners=align_corners)
            elif size is not None and type(size) == TFSymbol:
                return BilnearReSize3(args[0],size,align_corners)
            elif size is not None and type(size) == np.ndarray and size.size > 0:
                assert size.size == 4 
                return BilnearReSize1(args[0],size[2],size[3],align_corners)
            else:
                raise Exception(f"Unknown Resize type {scale} {size}")
        else:
            raise NotImplementedError("{} not implemented".format(node.attr["mode"]))

class ShapeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Shape(args[0])

def _static_tensor_value(graph, tensor_name, stack=None):
    if tensor_name in graph.params:
        return graph.params[tensor_name]
    if not tensor_name:
        return None
    cache = getattr(graph, "_static_tensor_cache", None)
    if cache is None:
        cache = {}
        graph._static_tensor_cache = cache
    if tensor_name in cache:
        return cache[tensor_name]
    if stack is None:
        stack = set()
    if tensor_name in stack:
        return None
    stack = set(stack)
    stack.add(tensor_name)
    producers = getattr(graph, "_onnx_producers", None)
    if producers is None:
        producers = {output: node for node in graph.nodes.values() for output in node.outputs}
        graph._onnx_producers = producers
    node = producers.get(tensor_name)
    if node is None:
        return None

    values = [_static_tensor_value(graph, name, stack) for name in node.inputs if name]
    result = None
    try:
        if node.op == "Shape":
            shape = getattr(graph, "tensor_shapes", {}).get(node.inputs[0])
            if shape is not None and all(dim > 0 for dim in shape):
                result = np.asarray(shape, dtype=np.int64)
        elif node.op == "Gather" and len(values) == 2 and all(value is not None for value in values):
            result = np.take(values[0], values[1], axis=node.attr.get("axis", 0))
        elif node.op == "Unsqueeze" and values and values[0] is not None:
            axes = node.attr.get("axes")
            if axes is None and len(values) > 1 and values[1] is not None:
                axes = values[1].reshape(-1).tolist()
            result = values[0]
            for axis in sorted(int(value) for value in axes or []):
                result = np.expand_dims(result, axis)
        elif node.op == "Squeeze" and values and values[0] is not None:
            axes = node.attr.get("axes")
            if axes is None and len(values) > 1 and values[1] is not None:
                axes = values[1].reshape(-1).tolist()
            result = np.squeeze(values[0], axis=tuple(int(value) for value in axes)) if axes is not None else np.squeeze(values[0])
        elif node.op == "Concat" and values and all(value is not None for value in values):
            result = np.concatenate(values, axis=node.attr["axis"])
        elif node.op in ("Add", "Sub", "Mul", "Div", "Mod") and len(values) == 2 and all(value is not None for value in values):
            if node.op == "Add":
                result = values[0] + values[1]
            elif node.op == "Sub":
                result = values[0] - values[1]
            elif node.op == "Mul":
                result = values[0] * values[1]
            elif node.op == "Div":
                result = values[0] // values[1] if np.issubdtype(values[0].dtype, np.integer) else values[0] / values[1]
            else:
                result = np.mod(values[0], values[1])
        elif node.op == "Cast" and values and values[0] is not None:
            dtype_map = {
                onnx.TensorProto.INT32: np.int32,
                onnx.TensorProto.INT64: np.int64,
                onnx.TensorProto.FLOAT: np.float32,
                onnx.TensorProto.DOUBLE: np.float64,
            }
            if node.attr.get("to") in dtype_map:
                result = values[0].astype(dtype_map[node.attr["to"]])
        elif node.op == "Sqrt" and len(values) == 1 and values[0] is not None:
            result = np.sqrt(values[0])
        elif node.op == "ConstantOfShape" and len(values) == 1 and values[0] is not None:
            shape = tuple(int(v) for v in values[0].reshape(-1))
            # Bound allocation before materializing an exported Expand shape.
            if all(v >= 0 for v in shape) and np.prod(shape, dtype=object) <= 4096:
                value = np.asarray(node.attr.get("value", np.array([0.], np.float32)))
                if value.size == 1:
                    result = np.full(shape, value.reshape(-1)[0], dtype=value.dtype)
        elif node.op == "Equal" and len(values) == 2 and all(v is not None for v in values):
            result = np.equal(values[0], values[1])
        elif node.op == "Where" and len(values) == 3 and all(v is not None for v in values):
            result = np.where(*values)
        elif node.op == "Expand" and len(values) == 2 and all(v is not None for v in values):
            shape = np.broadcast_shapes(values[0].shape, tuple(int(v) for v in values[1].reshape(-1)))
            if np.prod(shape, dtype=object) <= 4096:
                result = np.broadcast_to(values[0], shape)
        elif node.op == "Reshape" and len(values) == 2 and all(value is not None for value in values):
            result = np.reshape(values[0], tuple(int(value) for value in values[1].reshape(-1)))
        elif node.op == "Transpose" and values and values[0] is not None:
            axes = node.attr.get("perm")
            result = np.transpose(values[0], axes=tuple(axes) if axes is not None else None)
        elif node.op == "Slice" and len(values) >= 3 and all(value is not None for value in values):
            starts = values[1].reshape(-1).tolist()
            ends = values[2].reshape(-1).tolist()
            axes = values[3].reshape(-1).tolist() if len(values) > 3 else list(range(len(starts)))
            steps = values[4].reshape(-1).tolist() if len(values) > 4 else [1] * len(starts)
            slices = [slice(None)] * values[0].ndim
            for axis, start, end, step in zip(axes, starts, ends, steps):
                slices[int(axis)] = slice(int(start), int(end), int(step))
            result = values[0][tuple(slices)]
    except (ValueError, TypeError, IndexError, ZeroDivisionError):
        result = None
    if result is not None:
        # Keep ONNX scalar tensors as rank-0 arrays.  np.ascontiguousarray()
        # promotes a scalar to shape (1,), which makes a following Unsqueeze
        # produce (1, 1) and prevents shape-only Concat chains (notably the
        # dynamic padding calculation exported by timm Swin) from folding.
        result = np.asarray(result)
        if result.ndim > 0:
            result = np.ascontiguousarray(result)
    cache[tensor_name] = result
    return result


def FoldStaticShapeSubgraphsOnnx(graph):
    """Fold small shape-only expressions after transformer shape recovery.

    onnxslim cannot fold a Shape chain whose source shape was left symbolic by
    ONNX inference.  TransformerNPUOptimize recovers those fixed shapes, so a
    second, deliberately size-limited fold removes runtime padding/reshape
    bookkeeping without materializing activation tensors or large weights.
    """

    foldable_ops = {
        "Shape", "Gather", "Unsqueeze", "Squeeze", "Concat", "Add", "Sub",
        "Mul", "Div", "Mod", "Cast", "Reshape", "Slice", "Transpose", "Sqrt",
        "ConstantOfShape", "Equal", "Where", "Expand",
    }
    graph._static_tensor_cache = {}
    graph._onnx_producers = {
        output: node for node in graph.nodes.values() for output in node.outputs
    }
    remove = []
    for name, node in graph.nodes.items():
        if node.op not in foldable_ops or not node.outputs:
            continue
        values = [_static_tensor_value(graph, output) for output in node.outputs]
        if not all(value is not None and np.asarray(value).size <= 4096 for value in values):
            continue
        for output, value in zip(node.outputs, values):
            value = np.asarray(value)
            graph.params[output] = np.ascontiguousarray(value) if value.ndim > 0 else value
        remove.append(name)
    for name in remove:
        del graph.nodes[name]

    used_params = {
        input_name
        for node in graph.nodes.values()
        for input_name in node.inputs
        if input_name
    }
    used_params.update(graph.outputs)
    for name in list(graph.params):
        if name not in used_params:
            del graph.params[name]
    graph._static_tensor_cache = {}
    graph._onnx_producers = {
        output: node for node in graph.nodes.values() for output in node.outputs
    }
    if remove:
        print("[StaticShapeFold] fold {} shape-only nodes".format(len(remove)))
    return len(remove)

class ReshapeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if len(args) > 1:
            static_shape = _static_tensor_value(node.graph, node.inputs[1]) if len(node.inputs) > 1 else None
            if static_shape is not None:
                shape = tuple(int(value) for value in static_shape.reshape(-1))
                input_shape = getattr(node.graph, "tensor_shapes", {}).get(node.inputs[0])
                resolved = list(shape)
                unknown = [index for index, dim in enumerate(resolved) if dim < 0]
                if input_shape is not None and all(dim > 0 for dim in input_shape) and len(unknown) == 1:
                    known = int(np.prod([dim for dim in resolved if dim > 0]))
                    total = int(np.prod(input_shape))
                    if known > 0 and total % known == 0:
                        resolved[unknown[0]] = total // known
                if all(dim > 0 for dim in resolved):
                    node.graph.tensor_shapes[node.outputs[0]] = resolved
                    node.graph._static_tensor_cache = {}
                    shape = tuple(resolved)
                return Reshape(args[0],shape)
            target = getattr(node.graph, "tensor_shapes", {}).get(node.outputs[0])
            input_shape = getattr(node.graph, "tensor_shapes", {}).get(node.inputs[0])
            if target is not None and input_shape is not None and all(dim > 0 for dim in input_shape):
                resolved = list(target)
                unknown = [index for index, dim in enumerate(resolved) if dim <= 0]
                if len(unknown) == 1:
                    known = int(np.prod([dim for dim in resolved if dim > 0]))
                    total = int(np.prod(input_shape))
                    if known > 0 and total % known == 0:
                        resolved[unknown[0]] = total // known
                if all(dim > 0 for dim in resolved):
                    return Reshape(args[0],tuple(resolved))
            return Reshape2(*args)
        else:
            return Reshape(args[0],node.attr["shape"])

class GatherParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
       return Gather(args[0],args[1],node.attr["axis"] if "axis" in node.attr else 0)

class BinaryOpParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        assert len(args) == 2,"BinaryOp need two inputs"
        if node.op == "Add":
            return args[0] + args[1]
        elif node.op == "Mul":
            return args[0] * args[1]
        elif node.op == "Sub":
            return args[0] - args[1]
        elif node.op == "Div":
            return args[0] / args[1]

class IdentityParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return args[0]

class ConcatOpParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        input_shapes = [getattr(node.graph, "tensor_shapes", {}).get(name) for name in node.inputs]
        if input_shapes and all(shape is not None and all(dim > 0 for dim in shape) for shape in input_shapes):
            axis = node.attr["axis"] % len(input_shapes[0])
            if all(len(shape) == len(input_shapes[0]) and all(shape[index] == input_shapes[0][index] for index in range(len(shape)) if index != axis) for shape in input_shapes):
                output_shape = list(input_shapes[0])
                output_shape[axis] = sum(shape[axis] for shape in input_shapes)
                node.graph.tensor_shapes[node.outputs[0]] = output_shape
                node.graph._static_tensor_cache = {}
        return Concat(tuple(args),node.attr["axis"])

class SliceOpParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if "starts" in node.attr and "ends" in node.attr and 'axes' in node.attr:
            return Crop3(args[0],startAxis=node.attr['axes'][0],crops=((node.attr["starts"][0],node.attr['ends'][0]-1,1),))
        if len(node.inputs) >= 3 and all(name in node.graph.params for name in node.inputs[1:] if name):
            starts = node.graph.params[node.inputs[1]].reshape(-1).tolist()
            ends = node.graph.params[node.inputs[2]].reshape(-1).tolist()
            axes = (
                node.graph.params[node.inputs[3]].reshape(-1).tolist()
                if len(node.inputs) > 3 and node.inputs[3]
                else list(range(len(starts)))
            )
            steps = (
                node.graph.params[node.inputs[4]].reshape(-1).tolist()
                if len(node.inputs) > 4 and node.inputs[4]
                else [1] * len(starts)
            )
            ordered = sorted(zip(axes, starts, ends, steps))
            ordered_axes = [int(item[0]) for item in ordered]
            if ordered_axes == list(range(ordered_axes[0], ordered_axes[0] + len(ordered_axes))):
                crops = []
                input_shape = getattr(node.graph, "tensor_shapes", {}).get(node.inputs[0])
                output_shape = list(input_shape) if input_shape is not None and all(dim > 0 for dim in input_shape) else None
                for axis, start, end, step in ordered:
                    step = int(step)
                    axis = int(axis)
                    if input_shape is not None and axis < len(input_shape) and input_shape[axis] > 0:
                        start, stop, step = slice(int(start), int(end), step).indices(input_shape[axis])
                        inclusive_end = stop - 1 if step > 0 else stop + 1
                        if output_shape is not None:
                            output_shape[axis] = len(range(start, stop, step))
                    else:
                        start = int(start)
                        inclusive_end = int(end) - 1 if step > 0 else int(end) + 1
                    # ONNX uses INT64_MAX/MIN for an open slice boundary,
                    # while the TFDL Crop binding accepts C++ int.
                    inclusive_end = max(min(inclusive_end, np.iinfo(np.int32).max), np.iinfo(np.int32).min)
                    start = max(min(int(start), np.iinfo(np.int32).max), np.iinfo(np.int32).min)
                    crops.append((start, inclusive_end, step))
                if output_shape is not None:
                    node.graph.tensor_shapes[node.outputs[0]] = output_shape
                    node.graph._static_tensor_cache = {}
                return Crop3(args[0],tuple(crops),ordered_axes[0])
        return Crop2(*args)

class PadOpParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if node.attr.get("mode", "constant") != "constant":
            raise NotImplementedError("Pad mode {} not implemented".format(node.attr["mode"]))
        if len(args) < 2:
            raise NotImplementedError("legacy Pad requires private zero padding before a 2D Conv")
        if len(node.inputs) > 2 and node.inputs[2] not in ("", "ISNULL"):
            raise NotImplementedError("Pad with a non-default constant value is not implemented")
        pads = _static_tensor_value(node.graph, node.inputs[1]) if len(node.inputs) > 1 else None
        if pads is not None:
            pads = np.asarray(pads).reshape(-1)
            input_shape = getattr(node.graph, "tensor_shapes", {}).get(node.inputs[0])
            if input_shape is not None and len(pads) == 2 * len(input_shape):
                output_shape = [
                    int(dim + pads[index] + pads[index + len(input_shape)])
                    if dim > 0 else dim
                    for index, dim in enumerate(input_shape)
                ]
                node.graph.tensor_shapes[node.outputs[0]] = output_shape
                node.graph._static_tensor_cache = {}
            # Fixed-shape exports often retain PyTorch's dynamic padding
            # construction even though every pad is zero.  Do not emit the
            # runtime shape subgraph/Pad in that case.
            if np.all(pads == 0):
                return args[0]
        return Pad2(args[0],args[1])

class CastParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Cast(args[0],onnxDytpe2TFDtype(node.attr["to"]))

class UnsqueezeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if "axes" not in node.attr:
            if len(args) == 1:
                raise Exception("Unsqueeze need at least two inputs")
            if str(args[1]) not in node.graph.params:
                raise Exception("Unsqueeze need axes as param not input")
            
            return ExpandDims(args[0],tuple(node.graph.params[str(args[1])].tolist()))
        else:
            return ExpandDims(args[0],node.attr["axes"])

class SqueezeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if "axes" not in node.attr and len(args) == 1:
            return Squeeze(args[0],(0,))
        else:
            if "axes" not in node.attr:
                return Squeeze(args[0],tuple(node.graph.params[node.inputs[1]].tolist()))     
            return Squeeze(args[0],tuple(node.attr["axes"]))

class SplitParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if "split" not in node.attr:
            return Slice(args[0],node.attr["axis"],tuple(node.graph.params[node.inputs[1]].tolist()))
        return Slice(args[0],node.attr["axis"],tuple(node.attr["split"]))

class CropParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Crop3(args[0],node.attr["crops"],node.attr["startAxis"])

class ReduceMeanParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return ReduceMean(args[0],tuple(node.attr["axes"]),bool(node.attr["keepdims"]))

class ReduceMaxParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return ReduceMax(args[0],tuple(node.attr["axes"]),bool(node.attr["keepdims"]))

class ReduceMinParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return ReduceMin(args[0],tuple(node.attr["axes"]),bool(node.attr["keepdims"]))

class ReduceL2Parser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        # axes may be an attribute (<= opset 17) or an int64 input constant (>= 18)
        if "axes" in node.attr:
            axes = tuple(int(axis) for axis in np.asarray(node.attr["axes"]).reshape(-1))
        elif len(node.inputs) > 1 and node.inputs[1] and node.inputs[1] in node.graph.params:
            axes = tuple(int(axis) for axis in np.asarray(node.graph.params[node.inputs[1]]).reshape(-1))
        else:
            raise NotImplementedError("ReduceL2 without a constant axes input")
        keep_dims = bool(node.attr["keepdims"]) if "keepdims" in node.attr else True
        # A dedicated Pow keeps the graph free of self-duplicated inputs, which
        # TFDL operators do not support (see TFConvertor._reject_duplicate_inputs).
        return Sqrt(ReduceSum(Pow(args[0],2), axes, keep_dims))

class ClipParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if "min" in node.attr or "max" in node.attr:
            raise NotImplementedError("Clip with attribute bounds (pre-opset 11) is not supported")
        result = args[0]
        if len(args) > 1 and node.inputs[1]:
            result = Max(result, args[1])
        if len(args) > 2 and node.inputs[2]:
            result = Min(result, args[2])
        return result
    


class MathOpParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if node.op == "Floor":
            return Floor(args[0])
        elif node.op == "Sqrt":
            return Sqrt(args[0])
        elif node.op == "Erf":
            return MathOp(args[0],MathOpType.MathErf)
        elif node.op == "Equal":
            assert len(args) == 2
            return EQ(args[0],args[1])
        elif node.op == "Mod":
            # ONNX integer Mod in the timm Swin graphs is used for positive
            # tensor dimensions and padding. TFDL has no native Mod operator;
            # integer division is truncating for these non-negative values.
            assert len(args) == 2
            return args[0] - (args[0] / args[1]) * args[1]
        elif node.op == "Cos":
            return MathOp(args[0],MathOpType.MathCos)
        elif node.op == "Sin":
            return MathOp(args[0],MathOpType.MathSin)
        elif node.op == "Log":
            # ONNX natural log: Depth Anything style heads reconstruct depth as
            # exp/clip -> log, so this operator is on the critical path for the
            # YOLO26 depth models.
            return MathOp(args[0],MathOpType.MathLog)
        else:
            raise NotImplementedError("{} not implemented".format(node.op))

class LayerNormalParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if len(args) == 3:
            return LayerNorm2(*args)
        else:
            return LayerNorm2(args[0],args[-2],args[-1])

class ConstantOfShapeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        value = node.attr["value"]
        dtype = npdtype2tfdtype(value.dtype.type)
        print(value,dtype)
        return ConstantOfShape(args[0],dtype,value=value)

class WhereParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Where(*args)

class TransposeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Transpose(args[0],tuple(node.attr["perm"]))

class RangeParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Range(*args)

class ArgParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        if node.op == "ArgMax":
            return ArgMax(args[0],node.attr["axis"],bool(node.attr["keepdims"]) if "keepdims" in node.attr else True)
        elif node.op == "ArgMin":
            return ArgMin(args[0],node.attr["axis"],bool(node.attr["keepdims"]) if "keepdims" in node.attr else True)

class FlattenParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Flatten2Matrix(args[0],node.attr.get("axis", 1))

class MaskSoftmaxParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return MaskSoftmax(args[0],node.attr["axis"],node.attr["upper"],node.attr["diagonals"],node.attr["mod"])

class ScaleParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        return Scale2(args[0],args[1],args[2] if len(args)>2 else None)

class TFUnfoldParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        a = Squeeze(args[0],(0,))
        a = ExpandDims(a,(1,))
        a = Unfold(a,kernel=node.attr["kernel_size"],pad=1,stride=1,dilation=1,reverse=True)
        a = Reshape(a,(1,-1,node.attr["kernel_size"][0],node.attr["kernel_size"][1]))
        return a

class ExpandParser(OnnxParser):
    @classmethod
    def _impl_v11(cls,*args,node:NodeConvertor):
        assert len(args) == 2
        return Expand(args[0],args[1])

def _get_convert_map(opset):
    return {
        "Conv":ConvolutionParser.get_converter(opset),
        "GlobalAveragePool":PoolingParser.get_converter(opset),
        "GlobalMaxPool":PoolingParser.get_converter(opset),
        "MaxPool":PoolingParser.get_converter(opset),
        "AveragePool":PoolingParser.get_converter(opset),
        "MatMul":MatMulParser.get_converter(opset),
        "Gemm":GemmParser.get_converter(opset),
        "LinearConv":LinearConvParser.get_converter(opset),
        "MLPLinearConv":MLPLinearConvParser.get_converter(opset),
        "QKVLinearConv":QKVLinearConvParser.get_converter(opset),
        "AttentionOutLinearConv":AttentionOutLinearConvParser.get_converter(opset),
        "ConvTranspose":ConvTransposeParser.get_converter(opset),
        "Relu":ActivationParser.get_converter(opset),
        "Relu6":ActivationParser.get_converter(opset),
        "ReluX":ActivationParser.get_converter(opset),
        "Swish":ActivationParser.get_converter(opset),
        "HardSigmoid":ActivationParser.get_converter(opset),
        "HardSwish":ActivationParser.get_converter(opset),
        "Tanh":ActivationParser.get_converter(opset),
        "Elu":ActivationParser.get_converter(opset),
        "Sigmoid":ActivationParser.get_converter(opset),
        "Exp":ActivationParser.get_converter(opset),
        "LeakyRelu":ActivationParser.get_converter(opset),
        "GeLU":ActivationParser.get_converter(opset),
        "Softmax":SoftmaxParser.get_converter(opset),
        "Upsample":ResizeParser.get_converter(opset),
        "Resize":ResizeParser.get_converter(opset),
        "Shape":ShapeParser.get_converter(opset),
        "Reshape":ReshapeParser.get_converter(opset),
        "Gather":GatherParser.get_converter(opset),
        "Add":BinaryOpParser.get_converter(opset),
        "Mul":BinaryOpParser.get_converter(opset),
        "Sub":BinaryOpParser.get_converter(opset),
        "Div":BinaryOpParser.get_converter(opset),
        "Identity":IdentityParser.get_converter(opset),
        "Concat":ConcatOpParser.get_converter(opset),
        "Slice":SliceOpParser.get_converter(opset),
        "Pad":PadOpParser.get_converter(opset),
        "Cast":CastParser.get_converter(opset),
        "Unsqueeze":UnsqueezeParser.get_converter(opset),
        "Floor":MathOpParser.get_converter(opset),
        "Sqrt":MathOpParser.get_converter(opset),
        "Erf":MathOpParser.get_converter(opset),
        "Equal":MathOpParser.get_converter(opset),
        "Mod":MathOpParser.get_converter(opset),
        "Cos":MathOpParser.get_converter(opset),
        "Sin":MathOpParser.get_converter(opset),
        "Log":MathOpParser.get_converter(opset),
        "Split":SplitParser.get_converter(opset),
        "InstanceNormalization":LayerNormalParser.get_converter(opset),
        "LayerNorm":LayerNormalParser.get_converter(opset),
        "LayerNormalization":LayerNormalParser.get_converter(opset),
        "ConstantOfShape":ConstantOfShapeParser.get_converter(opset),
        "Where":WhereParser.get_converter(opset),
        "Transpose":TransposeParser.get_converter(opset),
        "Range":RangeParser.get_converter(opset),
        "ArgMax":ArgParser.get_converter(opset),
        "ArgMin":ArgParser.get_converter(opset),
        "Flatten":FlattenParser.get_converter(opset),
        "MaskSoftmax":MaskSoftmaxParser.get_converter(opset),
        "Crop":CropParser.get_converter(opset),
        "Squeeze":SqueezeParser.get_converter(opset),
        "ReduceMean":ReduceMeanParser.get_converter(opset),
        "TFUnfold":TFUnfoldParser.get_converter(opset),
        "Scale":ScaleParser.get_converter(opset),
        "Expand":ExpandParser.get_converter(opset),
        "ReduceMax":ReduceMaxParser.get_converter(opset),
        "ReduceMin":ReduceMinParser.get_converter(opset),
        "ReduceL2":ReduceL2Parser.get_converter(opset),
        "Clip":ClipParser.get_converter(opset),
    }

class OnnxNodeConvertor(NodeConvertor):
    def __init__(self,graph):
        super(OnnxNodeConvertor,self).__init__(graph=graph)

    def load(self,proto:object):
        self.proto = proto
        self.inputs = list(proto.input)
        self.name = proto.name
        self.outputs = list(proto.output)
        if self.name == "":
            self.name = self.outputs[0]
        self.op = proto.op_type
        for attr in proto.attribute:
            self.attr[attr.name] = parseAttr(attr=attr)

    def __call__(self, *args, **kwargs):
        opsetConvertors = _get_convert_map(self.graph.opset)
        if self.op in self.graph.customNodeConvertormap:
            return self.graph.customNodeConvertormap[self.op](node=self,*args)
        else:
            if self.op in opsetConvertors:
                return opsetConvertors[self.op](node=self,*args)
            else:
                raise NotImplementedError("{} not implemented".format(self.op))


class OnnxConvertor(TFConvertor):
    def __init__(self,name:str):
        self.type = TFConverType.ONNX2TFDL
        super(OnnxConvertor,self).__init__(name)

    def load(self,path:str,stoptensor=None):
        assert path is not None
        self.onnxmodel = onnx.load_model(path)
        self.tensor_shapes = {}
        try:
            inferred_model = onnx.shape_inference.infer_shapes(self.onnxmodel)
            values = list(inferred_model.graph.input) + list(inferred_model.graph.value_info) + list(inferred_model.graph.output)
            for value in values:
                dims = []
                for dim in value.type.tensor_type.shape.dim:
                    dims.append(int(dim.dim_value) if dim.dim_value > 0 else 0)
                if dims:
                    self.tensor_shapes[value.name] = dims
        except Exception:
            pass
        if type(stoptensor) is not list:
            self.stoptensor = [stoptensor]
        else:
            self.stoptensor = stoptensor
        self.opset = self.onnxmodel.opset_import[0].version
        self.producer_name = self.onnxmodel.producer_name
        self.producer_version = self.onnxmodel.producer_version
        #load all weight
        for pp in self.onnxmodel.graph.initializer:
            self.params[pp.name] = numpy_helper.to_array(pp)

        ignoreTensors = {}
        for stopname in self.stoptensor:
            ignoreTensors[stopname] = set([stopname])
        # load all node and constant
        for nodeproto in self.onnxmodel.graph.node:
            nodeconvert = OnnxNodeConvertor(self)
            nodeconvert.load(nodeproto)
            if nodeconvert.op == "Constant":
                '''
                if hasattr(nodeconvert.attr["value"],"size"):
                    if nodeconvert.attr["value"].size == 1:
                        self.params[nodeconvert.name] = nodeconvert.attr["value"].flatten()[0]
                    else:
                        continue
                else:
                    self.params[nodeconvert.name] = nodeconvert.attr["value"]
                '''
                if type(nodeconvert.attr['value']) is np.ndarray:
                    self.params[nodeconvert.name] = nodeconvert.attr["value"]
                    if len(nodeconvert.outputs) > 0:
                        self.params[nodeconvert.outputs[0]] = nodeconvert.attr["value"]
                else:
                    raise RuntimeError("Constant value is not np")
                continue
            elif nodeconvert.op == "Identity" and nodeconvert.inputs[0] in self.params:
                # Consumers reference the Identity output tensor, not the ONNX
                # node name. Keep activation Identity nodes in the graph.
                self.params[nodeconvert.outputs[0]] = self.params[nodeconvert.inputs[0]]
                continue
            isIgnore = False
            for stopname in self.stoptensor:
                if any([inputtensor in ignoreTensors[stopname] for inputtensor in nodeconvert.inputs]):
                    ignoreTensors[stopname].update(nodeconvert.outputs)
                    isIgnore = True
                    break
            if isIgnore:
                continue
            self.nodes[nodeconvert.name] = nodeconvert

        # load model inputs
        for input in self.onnxmodel.graph.input:
            input_name = input.name
            if input_name in self.params:
                continue
            input_type = onnxDytpe2TFDtype(input.type.tensor_type.elem_type)
            input_shape = []
            for dim in input.type.tensor_type.shape.dim:
                input_shape.append(dim.dim_value if dim.dim_value > 0 else 1)
            self.inputs[input_name] = {"dtype":input_type,"shape":input_shape}
        
        for output in self.onnxmodel.graph.output:
            for stopname in self.stoptensor:
                if output.name in ignoreTensors[stopname]:
                    self.outputs.append(stopname)    
                    break
            else:
                self.outputs.append(output.name)
                
        self.outputs = list(set(self.outputs))
        removeParams = []
        for name in self.params.keys():
            ifremove = True
            for node in self.nodes.values():
                if name in node.inputs:
                    ifremove = False
                    break
            if ifremove:
                removeParams.append(name)

        for name in removeParams:
            del self.params[name]

    def optmize(self,CustomOptimize:list=[], *, preserve_quantization=False, protected_parameters=()):
        if preserve_quantization:
            if CustomOptimize:
                raise ValueError('CustomOptimize is not supported with preserve_quantization')
            from .Optimize.QuantizedGraph import OptimizeQuantizedOnnx
            return OptimizeQuantizedOnnx(self, FoldStaticShapeSubgraphsOnnx, protected_parameters)
        Clip2RuLUXOnnx(self)
        if "Pad" not in self.customNodeConvertormap and "Conv" not in self.customNodeConvertormap:
            MergePadConvOnnx(self)
        #ReplaceDilationConv(self)
        ReshapConvTransposeWeightOnnx(self)
        ReshapGemmWeightOnnx(self)
        MergeBiasAddOnnx(self)
        MergeBatchNormOnnx(self)
        MergeHardSwishOnnx(self)
        MergeGeLUOnnx(self)
        MergeHardSigmoidOnnx(self)
        MergeLayerNormOnnx(self)
        MergeSwishOnnx(self)
        MergeMaskSoftmaxOnnx(self)
        ReplaceBatchNorm(self)
        #RemoveCastOnnx(self)
        #RemoveCastOnnx(self)
        #MergeConvBertOnnx(self)
        MergeAdjacentConcatParamsOnnx(self)
        RemoveSoftmaxMatMulPassThroughOnnx(self)
        transformer_linear_count = TransformerNPUOptimizeOnnx(self)
        # Swin's later blocks derive their spatial shape from the previous
        # block's dynamic Reshape target.  Folding one layer exposes the fixed
        # target needed to recover the next, so alternate the two bounded
        # passes until no more shape-only nodes can be removed.
        for _ in range(24):
            folded = FoldStaticShapeSubgraphsOnnx(self)
            if folded == 0:
                break
            RefreshTransformerShapesOnnx(self)
        # Static folding can recover a previously symbolic final projection
        # shape (for example Swin global-pool [B,C] -> classifier Gemm). Run a
        # second bounded rewrite so those late-known Linear nodes also become
        # shape-preserving 1x1 Conv instead of rank-expanding InnerProduct.
        transformer_linear_count += TransformerNPUOptimizeOnnx(self)
        if transformer_linear_count == 0:
            MergeBertOnnx(self)
        SplitConvOnnx(self)
        for opt in CustomOptimize:
            opt(self)

    def verification(self,targetModel=None,checktensors=[]):
        import onnxruntime
        #newoutput = ["onnx::Cast_163"]
        #self.onnxmodel.graph.output.pop()
        #self.onnxmodel.graph.output.extend([onnx.ValueInfoProto(name=newoutput[0])])

        inputs = {}
        outputs = []
        newoption = Option
        newoption["UseHardware"] = False
        newoption["FrugalMode"] = False
        self.executor = TFExecutor(self._context,newoption)
        tfinputs = self.executor.GetInputs()
        for tfin in tfinputs:
            for key,value in self.renames.items():
                if tfin.name == str(value):
                    tfin.fromNumpy(np.random.randint(0,255,tfin.shape).astype(tfdtype2npdtype(tfin.dtype)))
                    break
        tfout = self.executor()
        for tfin in tfinputs:
            for key,value in self.renames.items():
                if tfin.name == str(value):
                    inputs[key] = tfin.toNumpy()
                    break
        if targetModel is None:
            onnex_model = onnxruntime.InferenceSession(self.onnxmodel.SerializeToString())
            try:
                for oname in self.onnxmodel.graph.output:
                    outputs.append(oname.name)

                onnxout = onnex_model.run(outputs,inputs)
            except Exception as e:
                print("OnnxRunTime Fail, or you can dump tfdl model without verification ")
                print(str(e))
                return False
        else:
            targetModel = onnx.load_model(targetModel)
            # 如果要删除特定输出
            while targetModel.graph.output:
                targetModel.graph.output.pop()

            setoutpunames = [onnx.ValueInfoProto(name=tensorname) for tensorname in checktensors]
            setoutpunames.extend([onnx.ValueInfoProto(name=tensorname) for tensorname in self.outputs])
            targetModel.graph.output.MergeFrom(setoutpunames)
            #targetModel.graph.output.extend(setoutpunames)
            

            onnex_model = onnxruntime.InferenceSession(targetModel.SerializeToString())
            try:
                for oname in targetModel.graph.output:#self.onnxmodel.graph.output:
                    outputs.append(oname.name)

                onnxout = onnex_model.run(outputs,inputs)
            except Exception as e:
                print("OnnxRunTime Fail, or you can dump tfdl model without verification ")
                print(str(e))
                return False

        res = True
        for i,name in enumerate(outputs):
            tfname = str(self.renames[name])
            onnxdata = onnxout[i]
            tfdata = None
            #for tfd in tfout:
            #    if tfd.name == tfname:
            #        tfdata = tfd.toNumpy()
            #        break
            tfdata = self.executor.GetTensorByName(tfname).toNumpy()
            if tfdata is not None:
                onnxdata = onnxdata.flatten()
                tfdata = tfdata.flatten()
                result = (np.dot(tfdata,onnxdata)/(np.linalg.norm(tfdata)*np.linalg.norm(onnxdata)))
                print('{0} l2 norm loss is {1}'.format(name,result))
                print('please check data: tfdl and onnx')
                print(tfdata[:10])
                print(onnxdata[:10])
                if result < 0.9:
                    res = False
                    #break
            else:
                print("{0} {1} can't find in TFDL model".format(name,tfname))
                res = False

        return res
