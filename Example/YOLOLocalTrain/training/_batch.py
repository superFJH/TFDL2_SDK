"""Multi-core batch inference for static, batch-one UINT8 graphs."""

from concurrent.futures import ThreadPoolExecutor
import math
import os
from threading import Lock

import numpy as np
from TFDL2 import TFContext, TFDataType, TFExecutor
from TFDL2.TFDL2 import GetDeviceNum


def _format(tensor):
    shape = tuple(tensor.shape)
    scale, zero = tensor.qscale, tensor.qzeropoint
    if (
        tensor.dtype != TFDataType.TFDL_UINT8
        or not shape or shape[0] != 1 or min(shape) < 1
        or len(scale) != 1 or not math.isfinite(scale[0]) or scale[0] <= 0
        or len(zero) != 1 or not 0 <= zero[0] <= 255
    ):
        raise ValueError("Expected per-tensor UINT8 with a fixed batch of one")
    return shape, tuple(scale), tuple(zero)


class TFBatchExecutor:
    """Run one immutable quantized graph on distinct NPU cores.

    The input is a C-contiguous uint8 NumPy array in the model's native layout
    and quantization, with the batch dimension replaced by N. Outputs are new,
    dequantized float32 arrays in SDK output order and original sample order.
    Each core owns its context and executor. Calls on one instance serialize.
    use_cache sets the SDK useCache option for all of these executors.
    """

    def __init__(self, path, cores=(0,), cpu_limit=1, *, use_cache=True):
        if type(use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")
        self.use_cache = use_cache
        cores = tuple(cores)
        if not cores or any(type(i) is not int or not 0 <= i < 8 for i in cores):
            raise ValueError("Specify NPU core IDs in 0..7 on a single chip")
        if len(set(cores)) != len(cores) or type(cpu_limit) is not int or cpu_limit < 1:
            raise ValueError("Expected distinct cores and a positive integer cpu_limit")
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        count = GetDeviceNum()
        if count < 1:
            raise RuntimeError("No NPU device")
        if max(cores) >= count:
            raise ValueError(f"Core ID out of range ({count} devices)")
        self._lock = Lock()
        self._executors = tuple(
            TFExecutor(
                TFContext(path=path),
                dict(
                    UseHardware=True,
                    FrugalMode=True,
                    Core=[core],
                    cpuLimit=cpu_limit,
                    useCache=use_cache,
                    optimize=dict(
                        MakeAlign=True,
                        RuntimeQuantConv=True,
                        RuntimeQuantMatMul=True,
                        RuntimeQuantPostProcess=True,
                    ),
                ),
            )
            for core in cores
        )
        self._inputs = []
        for executor in self._executors:
            (tensor,) = executor.GetInputs()
            self._inputs.append(tensor)
        spec = _format(self._inputs[0])
        if any(_format(t) != spec for t in self._inputs[1:]):
            raise ValueError("Inconsistent executor inputs")
        self.input_shape, self.input_scale, self.input_zero = spec

    def __call__(self, batch):
        if not isinstance(batch, np.ndarray) or batch.dtype != np.uint8 or not batch.flags.c_contiguous:
            raise TypeError("Expected a contiguous uint8 NumPy batch")
        if not batch.ndim or not len(batch) or batch.shape[1:] != self.input_shape[1:]:
            raise ValueError(f"Expected a nonempty batch of shape (N, {self.input_shape[1:]})")
        n = len(batch)
        workers = min(n, len(self._executors))
        formats = None
        outputs = []
        init = Lock()

        def run(worker):
            nonlocal formats
            for i in range(worker, n, workers):
                self._inputs[worker].fromNumpy(batch[i : i + 1])
                tensors = self._executors[worker]()
                # TFExecutor exposes output metadata only after the first forward.
                # Allocate once per batch and write to disjoint rows on each core.
                if i == worker:
                    spec = tuple(_format(t) for t in tensors)
                    with init:
                        if not spec:
                            raise ValueError("Missing model outputs")
                        if formats is None:
                            formats = spec
                            for shape, _, _ in spec:
                                outputs.append(np.empty((n, *shape[1:]), dtype=np.float32))
                        elif spec != formats:
                            raise ValueError("Inconsistent executor outputs")
                for t, (shape, scale, zero), out in zip(tensors, formats, outputs, strict=True):
                    raw = t.toNumpy()
                    if raw.dtype != np.uint8 or raw.shape != shape:
                        raise ValueError("Unexpected model output format")
                    row = out[i : i + 1]
                    np.subtract(raw, zero[0], out=row, dtype=np.float32)
                    row *= np.float32(scale[0])

        # The SDK releases the GIL during ForwardExecutorAlone.
        with self._lock:
            if workers == 1:
                run(0)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(run, range(workers)))
        return outputs
