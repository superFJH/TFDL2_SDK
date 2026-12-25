# SDK 原生自动量化

通用模型使用 `onnx2tfdl.py`，YOLO 检测与分割使用 `example/yolo_tfdl_common.py` 或对应系列的示例脚本。
两类入口都通过 `quantContext()` 使用公共校准后端。
自动路径复用 SDK Python 的构图、校准、权重量化、执行和 FB 导出，不再依赖
`NPU40TQuantize/`、额外 FlatBuffer schema 或独立 C++ 辅助程序。

## 安装

自动流程使用 Python 3.10 或更新版本。需要在有 SDK 运行库的目标机器上重新构建 Python 绑定。本次增加了按名读取
TFContext 张量及量化配置的接口，并记录 Op 构图调用：

```sh
cd /root/TFDL2_SDK/Python
python3 -m pip install .
cd ../ConvertTools/python
python3 -m pip install -r requirements.txt
```

`sdk-cpu` 校准不依赖 Torch。`torch-cpu`、`torch-cuda` 和 `tfllm-npu` 另需安装对应 Torch/tfllm；
`torch-cuda` 需要支持 CUDA 的 PyTorch 及可用的 NVIDIA GPU，设备不可用时直接报错。
tfllm 需提供 `tfllm.torch.NpuRuntime`、`optimize`、`optimization_report`。
运行时统一使用已安装的 SDK Python 包及其配套库，不再通过 `--sdk-lib` 混用另一套库。

## 命令

```sh
python3 onnx2tfdl.py \
  --onnxpath /absolute/model.onnx --output_name /absolute/result/model \
  --std 255 255 255 --mean 0 0 0 --cvtype 0 \
  --quantimgDir /absolute/flower_photos --calibration-count 20 \
  --calibration-backend tfllm-npu \
  --auto-fallback --cosine-distance 0.002 --min-cosine 0.90 \
  --max-search-evals 128 --quant-workdir /absolute/result/work
```

`work` 必须为空。最终模型为 `model.quant.fb`。
`--calibration-backend` 可选 `sdk-cpu`、`torch-cpu`、`torch-cuda`、`tfllm-npu`。
校准数据三选一：图片目录、`--calibration-list` 图片路径列表，或
`--calibration-bin` 已预处理的小端 float32 `[N,C,H,W]` 文件。bin 不会再次除以 255。
`onnx2tfdl.py` 按输入尺寸直接用 INTER_LINEAR 缩放图片，`cvtype=0/1/2` 分别为 BGR/RGB/灰度，
遵循原转换器的 `(pixel-mean)/std`。目录分组均衡抽样，固定种子可用 `--seed` 设置。

当前图像流程要求单个固定 FP32 NCHW 输入、batch1、C=1 或 3。
`--fp16` 不与这条 FP32 参考守卫流程混用；回退恢复原始 FP32 权重和激活精度，
支持的浮点算子仍可由运行时动态量化送 NPU。

## 通用混合范围校准

用 `--calibration-method mixed` 抑制少数校准样本的极值对整层量化步长的影响。
分类、检测及其他符合上述输入约束的图像模型都可以使用。默认保留 MinMax 和旧命令行为。
显式指定 `--calibration-method minmax` 或 `mixed` 都会使用真实校准数据并导出 INT8 FB。
单独使用混合校准只改变激活范围，不添加推理算子，不增加浮点回退层。

```sh
# 通用模型。使用与模型训练一致的预处理，下面以 RGB / 255 为例。
python3 onnx2tfdl.py \
  --onnxpath model.onnx --output_name out/model \
  --mean 0 0 0 --std 255 255 255 --cvtype 1 \
  --calibration-list calibration.txt --calibration-backend torch-cpu \
  --calibration-method mixed --quant-workdir out/mixed
```

保持校准样本、预处理、后端和线程数相同，分别用 `minmax` 和 `mixed` 对照。
请给两次导出指定不同的输出名和空工作目录。分类模型可以同时加
`--validation-bin val.f32 --validation-labels labels.json` 查看独立验证集的 Top-1。
建议直接检查业务指标。例如在 1,000 张 ImageNet 验证图上，MobileNetV2 和
EfficientNet-B0 的 Top-1 分别提高 7.2、8.7 个百分点，ResNet50v1 的余弦提高，
Top-1 却下降了 1.1 个百分点。该结果仅适用于这组模型和数据。

### 计算与保护规则

每个张量同时记录全局最小值、最大值和逐样本最小值、最大值的和。
两端独立计算 `w × 全局极值 + (1 − w) × 逐样本极值均值`。

| 参数 | 用法 |
|---|---|
| `--calibration-minmax-weight` | `mixed` 下的全局权重，范围 0 到 1，默认 0.35。设为 0 使用逐图均值，设为 1 使用全局极值，SiLU 规则仍可生效 |
| `--no-silu-clip` | 关闭下述 SiLU 输入裁剪。与权重 1 同用时可核对 MinMax 范围 |

- 输入、输出、非浮点张量、手动避开和停止量化的张量保留全局范围。停止点的直接输入
  及其经过 Concat 拼接的分支也受保护。对末端视图变换、Sigmoid 或 Softmax 回溯保护其输入。
- Sigmoid、HardSigmoid、Softmax 输出，以及全局跨度小于 1 或均值跨度不超过 0.001
  的张量保留原范围。规则使用 SDK 算子类型和连接关系，不依赖模型名或层编号。
- 对其余张量，只有唯一消费者为 SiLU（SDK Swish），并且逐图均值范围跨过
  `−6`（下界 ≤ −6 < 上界）时，才把混合下界设为 −6。多分支共用的激活仍可混合，
  不施加该下限。
- `sdk-cpu` 的原生观察器会累计极值。混合模式从同一个浮点 FB 为每个样本独立初始化观察器，
  增加转换时间。Torch 后端一次前向收集两种统计量，CUDA 保持设备端累计。
  `tfllm-npu` 对各分片的极值总和求和，再除以样本总数。

`report.json` 中 `calibration_method` 标记算法，混合模式的 `range_calibration` 记录权重、
受保护的张量、SiLU 裁剪列表和调整张量数。`ranges-minmax.json` 保存原始全局范围，
`ranges.json` 保存提交给 SDK 的范围。与回退或外部参数组合时，另存
`ranges-mixed.json`，用于查看范围合并和外部覆盖前的结果。外部 QDQ 显式映射优先。

Python 调用使用 `converter.quantContext(calibration_list=paths, calibration_backend="torch-cpu",
calibration_options={"calibration_method": "mixed", "calibration_minmax_weight": 0.35})`。
加 `auto_fallback=True` 会从这套范围开始搜索。校准不会使用验证集选择参数。

## YOLO 专用转换与量化

`example/yolo_tfdl_common.py` 可以直接运行。`example/yolov5_tfdl.py`、
`example/yolov8_tfdl.py`、`example/yolo11_tfdl.py` 和 `example/yolo26_tfdl.py`
也调用这套逻辑。脚本从 ONNX 图结构识别预测头和 DFL 投影，
在需要时截取 TopK 或 NMS 之前的输出。部署端要按照实际输出形状接回筛选或 NMS。

```sh
python3 example/yolo_tfdl_common.py \
  --onnxpath yolo26n.onnx --output_name out/yolo26n \
  --input_shapes images:1,3,640,640 --mean 0 0 0 --std 255 255 255 \
  --calibration-method mixed --calibration-backend torch-cpu \
  --quantimgDir ./calibration_images --quant-workdir out/yolo26n-work
```

- 只传模型和输出名时导出浮点 FB。显式指定校准方法、图片列表或二进制输入时，
  还会生成 `out/yolo26n.quant.fb`。加 `--check` 可先做 ONNX 和浮点 FB 的数值校验。
  旧的 `--check --quantimgDir DIR` 命令仍可用。
- `--quantimgDir` 按文件名排序读取目录顶层的 JPEG 和 PNG 图片，也可用
  `--calibration-list cal.txt` 按行指定图片，列表中的相对路径以列表所在目录为准。
  两种入口都使用 letterbox，按模型输入宽高等比缩放（INTER_LINEAR），
  居中填充像素值 114。补边为奇数时，右侧或下侧多补一个像素。
- 默认读取 RGB。补边后按模型的 `--mean` 和 `--std` 做归一化。上例将像素除以 255，
  如果模型内已经包含这一操作，应省略这两个参数。部署时应使用相同的预处理方式。
  也可以用 `--calibration-bin cal.f32` 直接传入处理好的 FP32 NCHW 张量，
  脚本会跳过图片解码、缩放、补边和归一化。
- 专用脚本通过 `stopquanttensors` 保护预测头后面的解码路径，通过
  `avoidtensors` 保护 DFL 投影，并设 `MergeConcate=False`。这些边界在 MinMax
  和 mixed 下都生效，直接调用 SDK 量化，不搜索浮点回退层。
- 在检测模型上，应分别检查框坐标、分类分数和业务 AP。若框与分数共用同一输出
  UINT8 量化范围，分数可能全部量化为零，整体输出余弦仍可能很高。

### 其他需要特殊处理的模型

为模型单独编写转换脚本，负责选择输出、确定量化边界、设置后处理并验证任务指标。
公共层复用 `calibration_args.py` 的校准参数和 `quantContext()` 接口。
需要保留浮点的算子及量化停止点由脚本传入。通用入口保留余弦回退和 NNCF，
公共校准代码不依赖示例脚本。

## 常规后端与余弦自动回退

省略 `--auto-fallback` 时，用所选后端采集激活范围（默认 MinMax），
把范围写回 SDK，然后直接调用原来的 `TFCalibration.Quantize` 导出，
不重建混合图、不运行候选搜索、不添加自动浮点回退。Python 手动指定的
`avoidtensors`、`stopquanttensors` 仍交给原生 Quantize 处理。

开启 `--auto-fallback` 后，`--calibration-backend` 同时决定范围采集、FP32 参考输出和
每轮候选评估的后端：`sdk-cpu` 使用 SDK CPU TFExecutor；`torch-cpu` 使用 Torch CPU；
`torch-cuda` 使用 `--cuda-device` 指定的 CUDA 设备；`tfllm-npu` 使用 `--chip` 指定的
tfllm NPU runtime。后端不可用时直接报错，不自动切换到 SDK CPU。

非 SDK 候选评估复用同一个 Torch 图和 runtime，按每轮浮点算子集合切换原始 FP32 权重与
SDK 量化权重的反量化值，并根据 SDK 激活范围模拟 Quantize/DeQuantize（包括浮点到量化
算子的输入边界）。这仍是混合精度模拟，不能保证与 SDK 整数内核逐位一致；报告中
`evaluator.approximate=true`。tfllm 的 Conv/Linear 加速沿用收集阶段的算子覆盖规则，
不支持的算子保留 Torch 执行，并记录实际 NPU 调用；完全没有 NPU 调用时失败。

非 SDK 模拟的 `mean_ms` 不代表 SDK FB 的推理延迟，所以达标配置优先选择更少的浮点
算子，再比较后端耗时；`sdk-cpu` 仍优先比较实测耗时。`report.json` 的
`search_objective` 记录该选择规则，`eval-*.json` 的 `backend` 记录候选执行后端。
`--calibration-workers` 和 `--calibration-compile` 目前只用于范围采集，候选评估仍串行。

最终导出仍由 SDK 构图，并重新加载实际 FB 做验收：`sdk-cpu` 在 SDK CPU 上验收，
其余后端在 SDK NPU 上验收（配置记录在 `run.json`，实际耗时记录在 `export_check`）。
独立验证集的 FP32 参考使用所选后端，候选搜索不使用该验证集。最终 FB 的余弦阈值作为
对照目标：未达到时记录 `satisfied=false` 并打印警告，保留模型并继续转换，不再次回退。
NaN/Inf、输出结构或类型异常、整数输出不一致和运行错误仍会报错。

```sh
# CUDA 校准，原生 SDK 量化导出，无自动回退
python3 onnx2tfdl.py \
  --onnxpath /absolute/model.onnx --output_name /absolute/result/cuda \
  --std 255 255 255 --mean 0 0 0 --cvtype 0 \
  --quantimgDir /absolute/flower_photos --calibration-count 20 \
  --calibration-backend torch-cuda --cuda-device 0 \
  --quant-workdir /absolute/result/cuda-work

# 同一路径改用 tfllm NPU 校准
python3 onnx2tfdl.py \
  --onnxpath /absolute/model.onnx --output_name /absolute/result/npu \
  --std 255 255 255 --mean 0 0 0 --cvtype 0 \
  --quantimgDir /absolute/flower_photos --calibration-count 20 \
  --calibration-backend tfllm-npu --chip 0 \
  --quant-workdir /absolute/result/npu-work
```

Python 入口同样支持：

```python
convertor.quantContext(
    calibration_list=images,
    decoderflags=DECODER_FLAGS.TFCV_BGR,
    calibration_backend="torch-cuda",  # 或 "tfllm-npu"
    auto_fallback=False,
    calibration_options={"cuda_device": 0, "threads": 8},
)
```

`--cuda-device` 是 `CUDA_VISIBLE_DEVICES` 过滤后的逻辑 GPU 编号，
`--chip` 是 tfllm 校准或候选/验收推理使用的 NPU 编号，二者独立。
CUDA 模式把参数、常量、输入和范围统计放到 GPU；关闭 autocast 和 TF32，
按 FP32 运算采集范围（图中显式 Cast 除外），结束后恢复调用者设置。
CPU/CUDA 内核仍可能存在浮点舍入差异，不承诺逐位一致。
CUDA/NPU 后端加速统计和自动回退评估，权重量化和 FB 导出仍由 SDK 完成。
只做校准导出时 CUDA 后端不执行 NPU 推理；开启回退时在 CUDA 上搜索，最终 FB 验收使用 SDK NPU。
未指定新后端/新校准选项时，旧的默认 SDK CPU 流程保持原样。
CUDA 精度控制按 [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
区分新旧接口，不混用 `fp32_precision` 与 `allow_tf32`。

## NPU 并行收集

`tfllm-npu` 新增 `--calibration-workers`（默认 1，范围 1–16）。
NPU 校准默认使用 native 卷积和单进程请求线程，无需额外选择卷积路径或执行器。
`--calibration-threads` 是进程内共享的 CPU/Torch 线程数；所有请求线程使用 `--chip`
指定的同一 NPU。样本按索引分片，各请求线程共享只读 Torch 图、权重和 NPU runtime，
分别收集统计，最后逐张量合并各分片的最小值和最大值，再执行原生量化。
混合校准还会合并逐图极值之和。stop/avoid、自动回退和最终 SDK Quantize 的规则保持不变。

```sh
# 数据较多时：4 个请求线程，共享 16 个 Torch CPU 线程
python3 onnx2tfdl.py \
  --onnxpath /absolute/model.onnx --output_name /absolute/result/model \
  --std 255 255 255 --mean 0 0 0 --cvtype 0 \
  --quantimgDir /absolute/images --calibration-count 128 \
  --calibration-backend tfllm-npu --calibration-workers 4 --calibration-threads 16 \
  --quant-workdir /absolute/new-work
```

YOLO 例子也支持这两个参数。Python API 使用
`calibration_options={"workers": 4, "threads": 16, "chip": 0}`。
多 worker 目前仅支持 `tfllm-npu`；CPU/CUDA 仍用单 worker。
样本数少于请求实例数时，只启动非空分片，并在报告记录实际数量。
任何 worker 失败都会中止收集并停止其余实例，完整统计返回前不会执行 SDK Quantize。

以下为此前显式使用 gemm 卷积、独立进程执行器的历史记录，不代表当前默认配置：
12.65 实测：YOLOv8s、640×640、同一 NPU、40 个 CPU 核心。
所有配置的逐张量范围与串行结果完全一致：

| 实例数 × 每实例线程 | 20 张图 | 128 张图 |
|---|---:|---:|
| 1 × 8（原默认配置） | 8.34 s | 45.85 s |
| 1 × 16 | 6.66 s | 41.03 s |
| 4 × 4 | 6.67 s | 21.49 s |
| 4 × 8 | 6.47 s | 20.09 s |

上述历史进程模式中，各实例具有独立的线程配置、权重副本和 NPU 缓存占用。
当前默认请求线程共享模型和全局 Torch 线程配置。
三张图的抽样分段计时中，总收集 1.25 秒，范围统计约 0.10 秒，其他 Torch/Python
计算约 0.59 秒，原生算子 API 约 0.39 秒，准备与关闭约 0.17 秒。
原生 API 计时同时包含其 CPU 预处理、NPU 执行和回写。多个实例可交错处理这些工作。
这些数值包含模型准备、输入/图快照、进程启动、合并及 runtime 关闭，
不含图片预处理和 SDK Quantize。新报告的 `collector.seconds` 使用这个完整收集口径，
单实例另保留 `execution_seconds`，对应此前较窄的执行阶段。
校准入口已写出的输入文件会直接复用，避免为各 worker 重复预处理和复制整个数据集。

检测、姿态、分割（含 FP16 输出）和 SE-Inception 四类模型追加验证中，
串行/并行范围完全一致，导出后在两张独立图片上的 NPU 输出逐位一致。
这验证并行化保持统计与导出行为；各模型的原有量化误差仍需按任务数据集验收。
报告、分片索引和日志保留在 `work/collector-workers/` 与 `work/report.json`。
实测记录见 `tests/calibration-parallel-validation-20261028.json`。

### 单进程请求线程

NPU 校准默认使用一个只读 Torch 模型和一个 NPU runtime，
每个 worker 是一个请求线程；`--calibration-threads 16` 在主线程设置一次，
不会在各请求之间反复修改 Torch 的全局线程配置。
每个线程保留自己的样本分片与逐层统计，全部请求完成后合并 MinMax 和可选的逐图极值之和。
任一线程失败会停止剩余样本，并等待在途原生调用结束后关闭 runtime。
卷积默认走 native；命令行不再提供卷积路径与执行器选择参数。

```sh
export TFLLM_NPU_WORKSPACE_CACHE_INSTANCES=512
export TFLLM_NPU_WORKSPACE_CACHE_MIB=2048
python3 onnx2tfdl.py \
  --onnxpath /absolute/model.onnx --output_name /absolute/result/model \
  --std 255 255 255 --mean 0 0 0 --cvtype 0 \
  --quantimgDir /absolute/images --calibration-count 128 \
  --calibration-backend tfllm-npu \
  --calibration-workers 4 --calibration-threads 16 \
  --quant-workdir /absolute/new-work
```

`chip=0` 已调度第一颗芯片的 TFACC 0–7 八个核心，不是只用一个核心。
请求数和硬件核心数不必相等；四个 pair worker 与 CPU 工作的交错情况决定最佳实例数。
额外提供 `--calibration-compile`，通过配套 tfllm 的 `compile_snapshot()` 编译前向及
逐层范围统计。它仅支持线程执行器，要求固定形状和只读模型，不支持输入数据相关的
Python 分支。首次编译需要数十秒，完整 `collector.seconds` 会计入，不适合据此宣传小样本加速。

Python 配置为 `calibration_options={"workers":4,"threads":16,"compile":False}`。
`auto_fallback=False` 时仍直接使用原生 Quantize。
编译与线程模式均不修改 stop/avoid 和检测头量化边界。

此前 gemm 使用逐位置展开的近似卷积路径，与当前默认 native 的统计数值可能不同；
历史 gemm 结果应单独标注。线程数变化则应保持同一路径的 MinMax 一致。
CPU 编译融合也可能通过舍入改变量化边界，报告保留该配置，默认不启用。

2026-10-29 在 12.65 追加实测（YOLOv8s，Torch 16 线程，20 张相同校准图）：
native 路径完整收集从串行的 3.39 秒降到 4 个请求线程的 1.65 秒，8 个请求线程为
1.77 秒；三组逐张量 MinMax 完全一致。这组时间包含准备、收集合并与关闭，
不含图片预处理和 SDK Quantize。不要与上一节默认 gemm 路径的旧数据直接归因为线程加速。

另用 108 张独立 COCO128 图片测试固定形状的 `compile_snapshot()` 前向：

| 后端 | CPU intra-op 线程 | 请求线程 | 单请求平均耗时 | 总吞吐 |
|---|---:|---:|---:|---:|
| ORT CPU | 40 | 1 | 72.00 ms | 13.67 张/s |
| tfllm native + CPU 编译 | 16 | 1 | 60.67 ms | 16.19 张/s |
| ORT CPU | 16 | 8 | 357.91 ms | 21.77 张/s |
| tfllm native + CPU 编译 | 16 | 4 | 157.56 ms | 24.95 张/s |
| tfllm native + CPU 编译 | 16 | 8 | 326.40 ms | 23.79 张/s |
| ORT CPU | 32 | 8 | 224.51 ms | 34.55 张/s |

每组两轮；单请求耗时计同步前向，总吞吐还包含输出复制和请求调度。
输入已预处理，不计 resize、NMS、准备和编译。
tfllm 原生 runtime 还有自己的工作线程，表中 intra-op 数不表示进程线程总数。
单请求延迟已经优于所测 ORT 配置；最大并发吞吐仍未超过调优后的 ORT。
网络快照的本次首次调用含编译耗时 8.37 秒，已命中磁盘编译缓存；逐层范围快照另测
首次编译约 40.93 秒，20 张完整收集共 46.39 秒，因此少量校准图不要打开编译选项。

这 108 张图的 mAP50:95：ORT 54.14%，tfllm native 编译前向 53.23%（差 0.90 个百分点），
20 张 native 范围校准后导出的 quant.fb 为 50.91%（差 3.23 个百分点）。
后者不能据此认定量化精度达标。全部输出的 cosine 易被框坐标主导，分类分量的
平均 cosine 分别为 0.99515 和 0.96643，仍需检查任务指标。
这不是完整 COCO val2017 结果。新配置和精度边界、完整计时、测试及哈希记录见
`tests/tfllm-torch-speed-20261029.json`；原生 Quantize、stop/avoid 策略保持原样。

### 与 ONNX Runtime 的速度对照

以下保留此前默认 gemm 路径的定位数据。默认 worker 是独立进程，每个进程里的 Torch CPU 算子可使用多个线程；
`--calibration-threads` 控制 Torch intra-op 线程及子进程的 OMP/BLAS 配置，
并不限制整个进程的 OS 线程总数。tfllm 原生 runtime 还有自己的工作线程。
例如这次 8 线程配置的单实例进程观测到 56 个 OS 线程，其中包含辅助/等待线程。

当前 `tfllm-npu` 是逐算子的 Torch/NPU 混合校准。默认 `gemm` 卷积在 CPU 上
执行 `unfold` 和布局整理，再分块调用 NPU；输入动态量化、同步等待及输出转换也有开销。
它与最终编译好的 TFDL INT8 整图推理是不同流程，选择 NPU 后端不保证收集比 ORT 快。

12.65 上同一 YOLOv8s、同一 20 张已预处理的 640×640 图片，预热后各测两轮取平均：

| 稳态执行阶段（20 张） | 配置 8 线程 | 配置 16 线程 |
|---|---:|---:|
| ORT CPU，仅最终输出 | 2.74 s | 1.60 s |
| ORT CPU，逐层输出加 Min/Max | 4.00 s | 2.86 s |
| tfllm NPU，单实例逐层 Min/Max | 7.33 s | 6.47 s |

此表不含导入、图片预处理、模型/runtime 准备和关闭，也不含 SDK Quantize，
因此与上表包含完整收集启动/关闭的 `collector.seconds` 口径不同。
ORT 统计全部 333 个 ONNX 节点输出，Torch 统计 277 个 SDK 构图输出；两边节点边界不同，
该对照用于定位执行开销，不表示统计范围或校准数值可以直接互换。

8 线程 NPU 收集的 7.33 秒中，Min/Max 约 0.75 秒，CPU `unfold` 约 1.18 秒，
原生 Linear/Pointwise 接口约 2.33 秒，其余 padding、Torch 运算、布局整理及 Python
调度约 3.07 秒。原生接口时间包含 CPU 工作，并非纯 NPU 计时。
每张图有约 336 次原生 Linear/Pointwise 调用；关闭观察器后，前向仍约 6.19 秒/20 张。
多实例的加速来自交错处理这些工作；此前的 2.28 倍指相对 NPU 单实例收集的提升。
后续优化重点是减少 CPU 展开/复制、分块提交次数和逐算子精度边界转换。
完整记录见 `tests/calibration-ort-comparison-20261028.json`。

## 如何复用 SDK

- `Op.capture_operations()` 记录原转换器实际调用的算子，以及 TFSymbol 运算符，
  不另写 ONNX 导入器。候选模型通过这些 Op 调用重建。
- `TFCalibration` 完成 CPU 统计；tfllm 模式由同一份构图记录建立 Torch 观察器，
  Conv/Linear 送 NPU，其他运算和统计在 CPU。实际调用及 fallback 写入报告；零 NPU 调用报错。
- `TFContext.AddInt8Config` 写入统计；不开回退时直接 `TFCalibration.Quantize`。
  只有自动回退路径通过 `TFCalibration.QuantizeLite` 产生权重的
  SDK 量化结果；按消费者恢复浮点/量化权重，共享参数不会被另一分支覆盖。
- `Op.Quantize/DeQuantize` 明确处理分支精度边界，`TFContext.Modify` 设置输出类型。
  标量仿射计算复用 `Scale2`；需要浮点常量输入的二元计算保留 SDK 浮点内核并显式 Q/DQ。
  回退单元表示激活精度选择，不等于整个模型只有这些算子使用浮点计算。
- `TFExecutor` 运行 SDK CPU 候选及正式导出模型；非 SDK 候选使用对应后端的 Q/DQ 模拟。
  SDK 执行时 `TFTensor.toNumpy()` 解码全部输出，
  `TFContext.Dump` 编码 FB。没有 Python 手写 FB 编码步骤。

TFContext 的形状保持/广播等量化参数契约继续执行。自动回退路径的观察范围先在对应组内合并，
Sigmoid/Softmax 等理论范围保留 SDK 规则。自动回退中未验证的 UINT8 算子保留浮点并写入报告；
带隐式可训练权重的 Op 需改用 `Convolution2/InnerProduct2/Scale2` 等显式权重接口。
自定义算子或原生准备步骤产生未记录张量时明确报错。

tfllm 校准是近似动态量化计算，报告标记 `approximate_calibration`。
Torch 观察器目前覆盖常见 CNN、形状和二元运算；不支持的 Op/属性在打开设备前报错。
SDK CPU 后端不受这份 Torch 算子映射限制。

## 搜索和验收

先测 INT8 激活基线；未达标时测完整浮点回退守卫，再按拓扑分组尝试重新量化。
失败的组撤回后二分，广度优先继续；每次测当前完整组合，不假定层误差可相加。
SDK CPU 在预算内保留实测延迟最低的达标组合；非 SDK 模拟优先保留浮点算子最少的达标组合。
预算耗尽明确记录，不承诺全局最优。SDK CPU 每轮从原始构图和原始权重重建；
非 SDK 复用 Torch 图，并在原始权重和 SDK 量化权重的反量化值之间切换，避免累计量化误差。

`--tolerate` 默认 16：连续 16 个新的候选都未减少达标配置中的浮点算子数时提前退出，
并导出已有的最佳达标配置。`--tolerate 0` 关闭该提前退出条件，继续受
`--max-search-evals` 限制。缓存命中的重复配置不计数；基线和浮点守卫不计入停滞次数。
任一达标配置减少浮点算子数后计数清零，单纯耗时变小不清零。
这是启发式提前退出，可能错过队列中后续的改进。

每轮日志的 `float_units` 为本轮尝试值，`best_float_units` 为目前达标配置的最少浮点数，
`stalled_evaluations` 为连续停滞次数。最终 `search_stopped` 和报告中的 `search.stop_reason`
记录停止原因；因停滞退出时为 `tolerate`，不表示本轮候选已经达标。
最终 FB 检查保持独立验收，不会再次搜索或自动修改已导出的模型。
检查会打印并保存 `export_check`：实测 `mean_distance`、`mean_cosine`、`min_cosine`，
目标 `target_distance`、`target_min_cosine`，以及超出目标的 `distance_excess` 和
`min_cosine_shortfall`（未超出时为 0）。有搜索结果时还记录相对最佳模拟候选的差值：
`mean_distance_delta_from_search` 为实测距离减模拟距离，正值表示误差增大；
`min_cosine_delta_from_search` 为实测最低相似度减模拟最低相似度，负值表示变差。
余弦未达标时状态为 `exported_target_not_met`，该状态不代表模型导出失败。
实际任务精度仍应结合独立验证数据判断；显式设置的验证集硬门槛继续生效。

默认平均 cosine 距离 `1-cos <= 0.002`，所有样本/输出中的最低 cosine `>=0.90`。
多个浮点输出等权计入；整数输出精确比较。参考输出使用所选后端和原始浮点权重，
其中 tfllm 内部仍有动态量化误差。原 ONNX 转换可另用 `--check` 核验。

独立验收数据不会用于挑选回退组合：

```sh
# 在转换命令后添加
  --validation-bin /absolute/validation.f32 \
  --validation-labels /absolute/labels.json \
  --max-accuracy-loss 1.0
```

labels 为整数列表，或 `{"samples":[{"label_alphabetical":0}, ...]}`。
`--max-accuracy-loss 1.0` 是硬门槛，表示准确率损失不超过 1 个绝对百分点，并要求
验收样本不与校准张量重复。`--require-validation-target` 另外强制验收 cosine 达标。
未启用硬门槛时仍记录未达标状态，不将校准通过解释成验收通过。

普通量化输出 `source-float.fb`、`model.quant.fb`、`run.json`、`ranges.json`、`report.json`，
报告的 `quantization_mode` 为 `sdk-standard`，不代表已通过 cosine 验收。
自动回退另外生成 `profile.json`、逐候选 JSON、`reference.npz` 和导出检查 NPZ，
`quantization_mode` 为 `mixed-search`；显式验收另有验收 NPZ。
运行混合模型时使用同次生成的 `run.json`。

## 代码与测试

实现集中在 `TFConvertor/quantization/`：原生图重建、Torch 后端、范围收集、
`evaluation.py` 后端分派、`torch_evaluator.py` 混合精度模拟、搜索、指标及流程编排。
`calibration_backend.py` 只是转换器接入点。

```sh
python3 -m unittest discover -s tests -p 'test*.py' -v
```

`test_backend_evaluation.py` 使用真实 Torch CPU 和 SDK/tfllm stub 验证后端分派、混合精度
切换、搜索选择及 FB 验收流程；需要 NumPy/PyTorch，不需要原生 SDK 或 NPU。
CUDA 实机测试在没有 CUDA 时跳过，tfllm 实机精度和性能仍需目标机器验证。
纯策略测试不需 NPU；原生图测试需重建的 SDK Python 和运行库。
以下为候选评估改为跟随所选后端之前的历史记录，不代表当前模拟搜索的实机结果。
2026-10-28 在 12.65 的 20 张 flower / 16 候选集成检查中，tfllm 3540 次 NPU 调用，
正式导出平均距离约 0.00137。独立 500 张平均距离约 0.00145、最低 cosine 约 0.938，
准确率 96.6%，SDK FP32 参考 96.4%，延迟约 102 ms。逐层日志确认硬件 MatMul 执行。
这是有限预算的流程验证；默认 128 候选会改变组合，需重新验收。
这些 500 张已参与此前方案检查，不能视为未接触的最终测试集。

后端解耦验证见 `tests/backend-validation-20261028.json`：12.65 共 16 项通过、
1 项 CUDA 实机测试跳过；验证了标准量化、自动回退、显式验收和 CUDA 不可用报错。
SE 的 20 张未回退 MinMax 导出能在 NPU 运行，SDK CPU 校准的平均 cosine 约 0.519，
tfllm 校准约 0.457，均未达精度目标。这是后端/导出功能验证；
开启加速校准本身不会解决该模型的 MinMax 量化精度损失。CUDA 精度/性能仍需 GPU 实测。

## 导入 ONNX Runtime 的量化参数

`onnx2tfdl.py --external-qparams-json FILE` 接受
`Example/Benchmark/se_inception_ort_qparams.py` 导出的 JSON。该脚本调用开源
ONNX Runtime 的 `quantize_static` 生成 QDQ ONNX，支持 MinMax、Entropy 和 Percentile；
再从 QDQ 初始化常量导出激活和权重的 `scale`/`zero_point`。对未插入 QDQ 的浮点
ONNX 张量，使用同一校准算法推导 UINT8 参数，并在 JSON 的 `origin` 中标明来源。
`Example/Benchmark/se_inception_nncf_qparams.py` 也可从 NNCF QDQ 导出相同格式，
未被 NNCF 量化的张量使用 ORT MinMax 兜底，并在 `origin` 中注明。

NNCF 导出的 JSON 可额外包含 `precision_policy`。该字段中的
`float_onnx_outputs` 记录需保留浮点的原 ONNX 输出名，
`qdq_onnx_sha256` 记录判定所用 QDQ 文件的哈希。生成器从 QDQ 图中寻找
激活或权重输入没有对应 `DequantizeLinear` 的 Conv/Gemm/MatMul，
再向前后追踪到 Q/DQ 边界，保留这一段的浮点计算。它不会把
`Conv → Relu → Q` 误判为浮点卷积，因为 Conv 两个输入都可以从 DQ 来。
转换器按 ONNX 名映射到 SDK 输出，也保护 Gemm 拆解产生的 SDK 内部
InnerProduct 输出。映射失败、源 ONNX 哈希不匹配或无效策略会报错。

```json
{
  "precision_policy": {
    "format": "onnx-qdq-float-islands-v1",
    "qdq_onnx_sha256": "<64 位 SHA-256>",
    "float_onnx_outputs": ["/block/Concat_output_0", "/block/conv/Conv_output_0"]
  }
}
```

使用该字段时，转换器通过 SDK 图重建显式量化/反量化边界，并核对导出 FB
中的浮点输出类型；没有该字段的旧 JSON 继续走原生 SDK Quantize。
`--auto-fallback` 也会把这些浮点区域当作必需回退，不纳入搜索。
混合 FB 的主干仍可有 INT8 算子，具体数量须检查最终 FB。
策略只决定哪些输出保留浮点，并不能复制 NNCF 的整数权重、偏置修正或
精确的 Q/DQ 位置；NPU 实际精度要另行验证。

导入时按 ONNX 输出名映射到转换器记录的 TFDL 张量名，检查 ONNX 与校准输入的 SHA-256，
然后把激活参数转为有效 `min/max` 传给 SDK `AddInt8Config`。ONNX 图没有对应物的
TFDL 内部张量仍由所选后端采集范围。这条外部范围导入路径不直接设置激活 `scale/zero_point`，
也不导入 ORT 权重参数；SDK 会处理共享量化范围并自行量化权重。因此最终 FB 的
`scale/zero_point` 可能与外部 JSON 不同，应以
`Example/Benchmark/export_tfdl_qparams.py` 从最终 FB 导出的 JSON 为准。

SE-Inception 的 ORT 与 NNCF 实测命令、逐层参数和 NPU 精度结果见
`Doc/se_inception_open_source_ptq_20261103.md`；量化 ONNX 与 FB 的逐层差异、
`MergeConcate` 对照和 `--no-merge-concat` 结果见
`Doc/se_inception_onnx_fb_alignment_20261103.md`。

## 可选 NNCF 量化优化

客户使用原始浮点 ONNX，加 **`--nncf`** 即可完成 NNCF 校准、量化及原生 TFDL FB
导出。无需先手动生成量化 ONNX、外部参数 JSON 或调用 QDQ 导入。
原 `--import-qdq`、`--qdq-native-only` 命令行参数已移除；QDQ 转换现在是内部步骤。

### 安装与启用

NNCF 不加入基础 requirements，不会自动安装。未开启 `--nncf` 时不导入 NNCF，
原有 SDK/Torch 校准、递归回退和普通模型转换流程继续使用原路径。
开启后若缺少 NNCF，则停止并提示当前 Python 环境的安装命令，不静默切换算法。
可选依赖当前固定为已验证的 **NNCF 3.4.0，Python ≥ 3.10**：

```bash
python3 -m pip install -r ConvertTools/python/requirements-nncf.txt
```

SE-Inception 示例（在当前 SDK 和用户自行安装 NNCF 的 Python 环境执行）：

```bash
python3 ConvertTools/python/onnx2tfdl.py \
  --onnxpath /path/to/SE_Inception_resnet_v2_224_slim.onnx \
  --output_name /tmp/SE_Inception_resnet_v2 \
  --quantimgDir /path/to/calibraImgs \
  --cvtype 0 --mean 0 0 0 --std 255 255 255 \
  --calibration-count 20 --calibration-threads 8 --nncf --check
```

不传 `--nncf` 即不启用 NNCF。普通图片读取仍需现有工具链的 OpenCV。

### 校准与预处理

继续使用已有的三种输入，三选一：

- `--quantimgDir DIR`：按种子、类别子目录均衡抽样；`--calibration-count` 默认 20。
- `--calibration-list FILE`：每行一张图片，路径相对列表文件；使用列表中的全部图片。
- `--calibration-bin FILE`：已归一化、little-endian FP32 NCHW 数据，使用全部样本。

图片按 `--cvtype` 解码（0=BGR、1=RGB、2=灰度），INTER_LINEAR 缩放后计算
`(pixel-mean)/std`。mean/std 可各提供一个值或逐通道值；缺省为 0/1。
导出 FB 与原 SDK 量化流程统一：**`SetInput` 为 UINT8**，内部记录 mean 和
`scale=1/std`，并保存输入量化参数。本例 `mean=0、std=255` 时，SetInput 直接承接
NNCF 首个输入 Quant 的参数：`qscale=0.003842368256300688、zero_point=0`，
输入 Quant 合并到 SetInput，图的开头为 **SetInput → Pad → UINT8 Conv**。
注意，归一化 `scale=1/std` 与输入量化 `qscale` 是两种参数。

二进制校准文件仍是已归一化的 FP32，不会在 NNCF 校准时再次归一化。
校验最终 FB 时，根据实际输入张量的 scale/zero-point 转为 UINT8：

```python
codes = np.clip(np.floor(normalized / input_scale + input_zero_point + 0.5), 0, 255).astype(np.uint8)
input_tensor.fromNumpy(codes)
```

手动 `fromNumpy` 写入的是量化码，不能一律把原像素字节当作量化码。
**实测当前 SDK 的 `TFCV::DumpImgData` 对 UINT8 张量直接写入原像素，未根据
mean/std 和 qscale 编码**；使用该接口时还需按上式处理，不能直接推理。
例如本模型原 BGR 像素 37/119/203 对应的输入码为 38/121/207。
若二进制校准也需保存 BGR/255 图片预处理参数，
命令中仍指定 `--mean 0 --std 255`。
NNCF 要求真实校准数据，不使用随机数据兜底。

NNCF ONNX 校准由 **NNCF 自己的 ORT CPU 后端**执行，采用库默认线程设置；
`--calibration-threads` 在这条路径中只控制额外的 ORT/TFDL 输出校验。
NNCF 路径不使用 `--calibration-backend torch-cpu/torch-cuda/tfllm-npu`。
也不能与 `--auto-fallback`、`--external-qparams-json`、`--fp16`、`--fuse-se-block`、
`--stoptensor`、`--calibration-method` 或编译校准组合，这些配置会明确报错。
SEBlock 及其普通转换流程继续保留。

### 导出结果与检查

上述示例生成：

- `/tmp/SE_Inception_resnet_v2.quant.fb`：最终原生 TFDL 模型。
- `/tmp/SE_Inception_resnet_v2.nncf/report.json`：版本、输入哈希、预处理、源模型与
  最终 FB 哈希、算子计数、校验结果和状态。
- 同目录 `model.nncf.onnx`、`import.json`：内部量化图及整数权重/激活参数映射，留作复现。

`--quant-workdir DIR` 可指定报告和中间文件目录。NNCF 使用打包的 `quantize`，
启用 Fast Bias Correction。**2026-11-06 起，`--nncf` 默认使用权重 per-channel、
激活 per-tensor**，无需额外参数。不再用 SDK 重采范围或重新量化 NNCF 权重。

- Conv 权重按输出通道（ONNX `axis=0`，包括等价负轴）保存各自的 scale/zero-point；
  普通、分组和 depthwise 卷积均走原生整数输入/权重路径。INT8 权重码和零点同时加 128，
  转成 SDK 的 UINT8 存储，不把权重改回浮点重新量化。
- 浮点分支中的常量权重按 ONNX `axis` 正确反量化，包括 Gemm 的非零轴；该分支仍使用
  原有浮点算子，不因逐通道权重支持就新增整数 Gemm/MatMul 内核。
- 激活量化仍仅接受标量参数；原生整数 Conv 的逐通道权重仅接受输出通道轴，其他轴明确报错。
- 对 opset < 13 的原始模型，先用 ONNX version converter 转到 13，随后在全部校准输入上
  对比转换前后的浮点输出（`rtol=1e-5, atol=1e-6`）；不满足就停止。不是直接修改版本号。
  opset >= 13 保留原版本，普通非 NNCF 转换流程不做此升级。
- `report.json` 的 `quantization.activations_per_channel/weights_per_channel` 区分两种配置，
  `opset_conversion` 记录版本转换与浮点检查，`native_weight_granularity` 记录实际原生卷积
  权重粒度。`import.json` 的 `integer_weights` 保存 `axis`、源 scale、SDK 注册后的 scale、
  zero-point 和整数码哈希。SDK 通过逐通道 min/max 序列化权重，导入时核对零点相同、
  scale 相对误差不超过 `2e-7`（FP32 范围重建的舍入），并在保存后测试参数和输出。

此前文档中的 SE-Inception、COCO 结果使用旧 per-tensor 权重配置，不能代替本次配置的验证。
输入 qscale 也应从实际导出的 FB 读取，前面的数值是历史模型示例。

本次 SE-Inception 实测（2026-11-06）：同一源模型、同一 20 张校准图和 500 张验证图；
校准与验证无归一化图像内容重叠。opset 11→13 在校准图上的浮点输出最大绝对误差为 0。

| 模型 | 验证正确数 | Top1 准确率 |
|---|---:|---:|
| FP32 ONNX | 482/500 | 96.4% |
| 历史 per-tensor FB | 479/500 | 95.8% |
| 本次 per-channel FB，CPU / 12.65 NPU | 480/500 | 96.0% |

132 个原生整数卷积权重全部采用 per-channel，共 40,592 组参数；其中 112 个卷积输出
为 UINT8、20 个为 FP32。12.65 日志对应 112 个 Hardware、20 个 Software 卷积；
所有整数权重码、零点和参数读回检查通过。500 图 CPU/NPU 的 2,500 个 logits 逐位一致。
SDK 范围重建的 scale 最大相对误差为 `1.1869e-7`。52 项转换回归测试通过，包含
分组/depthwise、INT8/UINT8、负轴、Gemm 权重广播和保存后重载。

新 FB 相比浮点的分类损失为 0.4 个百分点，通过本次 `--max-accuracy-loss 1.99`，
但默认余弦门槛仍未通过（平均距离 `0.00338505`、最低余弦 `0.85909346`）。
本轮分类正确数仅比旧 FB 多 1 张，且沿用已有回归集，不代表客户新数据上的收益。
[完整转换与 NPU 汇总](../../Doc/benchmark_data/se_inception_nncf_per_channel_20261106/summary.json)、
[转换命令及日志目录](../../Doc/benchmark_data/se_inception_nncf_per_channel_20261106/)。

NNCF 导入默认接入 `OnnxConvertor.optmize(preserve_quantization=True)`，无需额外开关：

- 复用普通转换的 Clip→ReLUX、标准 erf 公式 GeLU 局部融合；Clip 支持旧版
  min/max 属性及 opset ≥ 11 的常量输入。共享中间结果、公开输出和 Q/DQ 边界不被跨越。
- 复用有大小限制的静态形状/小常量折叠，包含 Sqrt、ConstantOfShape、Equal、Where、
  Expand；单个折叠结果不超过 4096 个元素，避免物化大激活或广播权重。
- 保留 NNCF 的 Q/DQ 名称、连接、参数及整数 Conv 权重，优化前后检查指纹。涉及卷积
  权重重写的 Conv/BN 融合、量化范围重采样和 attention 重构不在此模式执行。
- NNCF 模式暂保留显式 Sigmoid×Mul，不合并 Swish。现有 YOLO 回归显示，融合后的浮点
  舍入差别会经后续量化放大；普通转换仍支持 Swish 融合。跳过原因记录在 `optimization.skipped`。
- 独立 Sqrt 映射到现有 `Op.Sqrt`；独立 Erf 映射到 `Op.MathOp(..., MathOpType.MathErf)`，
  不是把单个 Erf 当作 GeLU。两者也可用于普通 ONNX 转换。

`import.json` 和主 `report.json` 的 `optimization` 字段记录模式、逐项融合/折叠数量及
保留的量化边界、参数、整数卷积权重数量。优化在依赖分析之前执行，避免已融合节点
留下失效连接。该模式不改变 NNCF 的量化算法，也不会自动恢复已在 NNCF 阶段损失的精度。

默认去掉浮点路径直接相连的 Quant→DeQuant；同一个 Quant 若仍供 INT8 消费者使用则
保留，整数卷积输出进入浮点算子时保留必要的 DeQuant。部署目标是保留原始浮点值，
不要求复现 NNCF QDQ 的浮点分支舍入。2026-11-03 的 SE-Inception 输入合并版为 **109 个原生量化卷积、
24 个 Quant、54 个 DeQuant、0 个 Custom，直接 Quant→DeQuant 和
DeQuant→Quant 连接均为 0**。原先固定输入 qscale=1/255 造成的一对输入转换已去掉。

`--check` 在校准输入上报告 FP32 ONNX、NNCF ONNX、最终 FB 三者的差异；
FB 检查在 **TFDL CPU** 上进行。量化后输出可改变，默认只对错误形状、类型、非有限值
等执行失败；指标不等于分类准确率，也不是 NPU 实测结果。
支持已有 `--validation-bin`、`--validation-labels`；可继续使用
`--require-validation-target` 或 `--max-accuracy-loss` 检查独立性和精度门槛。
此处是最终 FB 验收，不会自动调用 NNCF 的 accuracy-control 重新搜索模型。
只有输入仍有真实浮点消费者时才创建输入 DeQuant，整数入口直接复用 SetInput。
当前 SDK 的直接输入卷积在非零 mean 或各通道 std 不同时，对已经编码的 UINT8
输入存在特殊预处理限制；这类配置保留独立输入范围和转换边界，并在报告
`input_quantization_policy` 中说明，不能把本例的折叠结论推广到任意预处理。

当前集成支持单个固定形状、batch=1、C=1 或 3 的 FP32 NCHW 图像输入；动态输入用
`--input_shapes` 固定。安全 Conv→Relu→Q 区域使用原生 UINT8 输出卷积。
其它已有输入和权重量化参数的 Conv 使用原生 UINT8 输入/权重、FP32 输出，保留原始
FP32 bias；不为 SiLU 前缺少输出量化参数的结果新增量化器。同尺度的 Concat、Split、
Reshape、Transpose、MaxPool、nearest Resize 等布局路径可保留整数视图；不同尺度的
Concat 不直接拼接整数码。真实浮点消费者保留独立浮点视图，Split 仅生成存活的 Crop。
报告的 `native_conv_output_dtypes` 区分 UINT8 与 FP32 结果，`integer_layout_views`
记录布局路径。原生卷积数量描述 UINT8 入口，硬件执行位置需查看目标 SDK 的运行日志。

本次实际重跑：原 SE-Inception、20 张相同校准数据，经二进制入口和图片目录入口
均导出成功；两者内部 NNCF ONNX 与此前已验证模型的 SHA-256 相同。
图片入口带预处理及 `--check`，20 张 FB 对 FP32 ONNX 的 top1 全部相同。
当前测试与原始数据见 `Doc/benchmark_data/se_inception_nncf_toolchain_20261103/`。
随后已从同一 `--nncf` 图片入口重新转换，并在 `10.10.12.65` 完成两组新的 500 图 NPU
验证：运行时三项全开为 **479/500（95.8%）**、平均 **107.83 ms**、P99 **119.27 ms**；
三项全关正确数同为 479，平均 115.60 ms。两者有 2 张预测不同。
该轮记录的是旧 FP32 输入 FB。统一 UINT8 并去掉输入 DeQuant→Quant 后再测 500 图：
三项全开仍为 **479/500**，全部 2,500 个 logits 与旧 FP32 输入版逐位一致；
平均 **108.25 ms**、P99 **122.04 ms**。三关平均 117.49 ms，正确数相同。
当前模型、输入编码和新测结果见
[输入 Quant 合并验证报告](../../Doc/se_inception_nncf_input_fold_20261103.md)。

2026-11-04 的泛化补充识别了此前遗漏的 FP32 输出量化卷积。SE-Inception 当前可识别
132 个整数输入卷积，其中 112 个 UINT8 输出、20 个 FP32 输出；500 图 CPU 回归仍为
479/500，500 张 top1 与旧 FB 全部相同，logits 有变化。旧 FB 保留，旧报告的 NPU 时延
不能直接作为新导出的性能数据。

COCO 泛用性验证覆盖 YOLO11n、YOLOv8n、YOLOv5s-u：100 张固定校准、4,900 张独立
评估，用同一 RGB letterbox、输入编码与 COCOeval 比较 FP32 ONNX、NNCF ONNX、FB CPU。
本轮配置强制权重/激活逐张量量化，结果仅适用于该配置。准备数据和评估程序分别为
`Example/Benchmark/coco_nncf_prepare.py`、`Example/Benchmark/coco_nncf_evaluate.py`。

**目标 SDK 的 NPU 支持仍有已复现的限制**：这三个模型在 12.65 开启 MakeAlign 时，
DFL 投影的 8,400 宽输入触发 MakeAlign_40T 的 QuantInfo 拷贝崩溃；关闭 MakeAlign 可
单图运行，但 W8A8→FP32 卷积全部选择 Software。CPU 精度评估与 NPU 硬件加速需要
分别验证。完整 mAP、配置、模型、日志及单层复现见
[COCO NNCF 泛用性报告](../../Doc/coco_nncf_generality_20261104.md)。

上游接口依据：[NNCF PTQ 用法](https://github.com/openvinotoolkit/nncf/blob/v3.4.0/docs/usage/post_training_compression/post_training_quantization/Usage.md)、
[ONNX 后端说明](https://github.com/openvinotoolkit/nncf/blob/v3.4.0/docs/usage/post_training_compression/post_training_quantization/ONNX.md)。
