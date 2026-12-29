# YOLOv8、YOLO11、YOLO26 在 COCO val2017 上的 mixed INT8 精度

2026-12-29 在 NPU40T 上用 8 核并行实测。每组均使用 COCO val2017 **全部 5000 张图片**，输入尺寸参数为 `imgsz=640`。YOLOv8、YOLO11 和 YOLO26 各覆盖 n、s、m、l、x 五档，YOLO26 分别评测常规头和端到端头。

AP 指 COCO bbox mAP@0.50–0.95。表中指标采用 100 分制，差值为 mixed INT8 实测 AP 减去对应检测头的官方 AP，单位为点。官方值取自 Ultralytics 的 [YOLOv8](https://docs.ultralytics.com/models/yolov8/)、[YOLO11](https://docs.ultralytics.com/models/yolo11/) 和 [YOLO26](https://docs.ultralytics.com/models/yolo26/) 检测结果。差值也受模型转换、软件版本和运行设备影响。

## 常规检测头 + NMS

模型输出 `[1, 84, N]`，由验证器执行多标签 NMS。YOLO26 使用一对多检测头，对照官方默认头的 AP。

| 模型 | mixed AP | 官方 AP | 差值（点） | AP50 | AP75 | 小目标 AP | 中目标 AP | 大目标 AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | **36.85** | 37.3 | -0.45 | 51.98 | 40.05 | 18.29 | 40.62 | 52.53 |
| YOLOv8s | **44.75** | 44.9 | -0.15 | 61.55 | 48.37 | 25.89 | 49.69 | 60.71 |
| YOLOv8m | **50.11** | 50.2 | -0.09 | 66.98 | 54.48 | 32.27 | 55.81 | 66.11 |
| YOLOv8l | **52.72** | 52.9 | -0.18 | 69.63 | 57.57 | 35.29 | 58.17 | 68.89 |
| YOLOv8x | **53.79** | 53.9 | -0.11 | 70.80 | 58.72 | 35.99 | 58.96 | 70.23 |
| YOLO11n | **38.98** | 39.5 | -0.52 | 54.75 | 42.33 | 19.77 | 43.00 | 56.72 |
| YOLO11s | **46.56** | 47.0 | -0.44 | 63.51 | 50.47 | 28.80 | 51.51 | 63.95 |
| YOLO11m | **51.21** | 51.5 | -0.29 | 68.30 | 55.68 | 33.43 | 56.57 | 67.33 |
| YOLO11l | **53.03** | 53.4 | -0.37 | 69.90 | 58.15 | 36.21 | 58.96 | 67.94 |
| YOLO11x | **54.50** | 54.7 | -0.20 | 71.44 | 59.37 | 37.31 | 59.41 | 69.49 |
| YOLO26n | **39.94** | 40.9 | -0.96 | 56.17 | 43.35 | 20.81 | 44.11 | 57.54 |
| YOLO26s | **47.67** | 48.6 | -0.93 | 65.02 | 52.07 | 29.13 | 52.01 | 64.52 |
| YOLO26m | **51.98** | 53.1 | -1.12 | 70.14 | 57.04 | 35.49 | 56.22 | 68.21 |
| YOLO26l | **54.21** | 55.0 | -0.79 | 72.28 | 59.50 | 37.49 | 58.69 | 70.37 |
| YOLO26x | **56.01** | 57.5 | -1.49 | 74.52 | 61.99 | 40.19 | 60.39 | 71.59 |

## YOLO26 端到端检测头（E2E）

模型使用一对一检测头和 Top-K 筛选，跳过 IoU NMS。下表对照官方 E2E 的 AP。相同 PT 权重下，常规头加 NMS 的五档平均 AP 比 E2E 高 **0.92 点**。

| 模型 | mixed AP | 官方 AP | 差值（点） | AP50 | AP75 | 小目标 AP | 中目标 AP | 大目标 AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n | **38.48** | 40.1 | -1.62 | 54.06 | 41.70 | 18.27 | 43.05 | 56.80 |
| YOLO26s | **46.52** | 47.8 | -1.28 | 63.65 | 51.05 | 28.97 | 50.78 | 62.88 |
| YOLO26m | **51.32** | 52.5 | -1.18 | 68.96 | 56.26 | 34.85 | 55.64 | 67.54 |
| YOLO26l | **53.11** | 54.4 | -1.29 | 70.33 | 58.42 | 36.84 | 57.35 | 68.58 |
| YOLO26x | **55.81** | 56.9 | -1.09 | 73.50 | 61.20 | 39.85 | 59.94 | 72.25 |

<details>
<summary>查看 20 组模型的平均召回率（AR）</summary>

AR@1、AR@10、AR@100 分别限制每张图每类最多 1、10、100 个检测框，IoU 从 0.50 到 0.95。按目标尺寸统计的 AR 以及固定 IoU 的 AR50、AR75 均使用 `maxDets=100`。AR50、AR75 分别在 IoU 为 0.50、0.75 时统计，换算后保留一位小数。

| 模型 | 检测头 | AR@1 | AR@10 | AR@100 | 小目标 AR | 中目标 AR | 大目标 AR | AR50 | AR75 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | NMS | 31.61 | 53.04 | 58.59 | 36.28 | 65.16 | 76.63 | 80.9 | 63.8 |
| YOLOv8s | NMS | 35.54 | 58.94 | 64.35 | 43.98 | 70.83 | 80.29 | 85.7 | 69.9 |
| YOLOv8m | NMS | 38.24 | 63.37 | 68.35 | 51.25 | 74.46 | 83.24 | 88.7 | 74.1 |
| YOLOv8l | NMS | 39.29 | 65.37 | 70.32 | 52.80 | 76.04 | 85.30 | 89.6 | 76.7 |
| YOLOv8x | NMS | 39.83 | 65.95 | 70.80 | 53.98 | 76.22 | 85.36 | 90.0 | 77.2 |
| YOLO11n | NMS | 32.27 | 53.74 | 59.32 | 36.65 | 65.81 | 77.62 | 81.4 | 64.7 |
| YOLO11s | NMS | 35.95 | 59.71 | 65.09 | 47.15 | 70.87 | 81.04 | 86.7 | 70.8 |
| YOLO11m | NMS | 38.46 | 64.02 | 69.04 | 51.46 | 74.73 | 83.87 | 89.0 | 75.2 |
| YOLO11l | NMS | 39.26 | 65.44 | 70.28 | 52.29 | 76.26 | 85.49 | 89.7 | 76.8 |
| YOLO11x | NMS | 39.93 | 66.46 | 71.21 | 55.48 | 76.65 | 85.19 | 89.9 | 77.5 |
| YOLO26n | NMS | 32.66 | 54.26 | 59.79 | 36.53 | 66.68 | 77.75 | 82.5 | 64.9 |
| YOLO26s | NMS | 36.68 | 61.14 | 66.55 | 48.69 | 72.28 | 81.91 | 88.0 | 72.6 |
| YOLO26m | NMS | 38.48 | 64.57 | 69.96 | 53.36 | 74.75 | 84.15 | 90.8 | 76.9 |
| YOLO26l | NMS | 39.33 | 66.43 | 71.76 | 56.16 | 77.18 | 85.86 | 92.0 | 78.8 |
| YOLO26x | NMS | 40.26 | 67.30 | 72.51 | 57.80 | 77.46 | 86.20 | 92.7 | 79.8 |
| YOLO26n | E2E | 32.10 | 53.76 | 60.03 | 37.96 | 65.12 | 77.99 | 81.0 | 64.9 |
| YOLO26s | E2E | 36.22 | 60.94 | 67.22 | 49.91 | 72.35 | 82.34 | 87.2 | 73.2 |
| YOLO26m | E2E | 38.45 | 64.91 | 71.32 | 55.03 | 76.23 | 85.15 | 90.3 | 78.0 |
| YOLO26l | E2E | 39.37 | 66.49 | 72.85 | 57.37 | 78.02 | 85.99 | 91.6 | 79.6 |
| YOLO26x | E2E | 40.32 | 67.78 | 73.65 | 58.60 | 77.90 | 87.27 | 92.2 | 80.5 |

</details>

## 复现评测

### 与 Ultralytics 验证对齐

按 [Ultralytics 的检测精度复现命令](https://docs.ultralytics.com/tasks/detect/) 和 [8.4.208 的验证配置](https://github.com/ultralytics/ultralytics/blob/v8.4.208/ultralytics/cfg/default.yaml) 评测。下面的 PT 命令用于在 GPU 上复查官方口径，TFDL2 的量化模型命令见下文。

```bash
yolo detect val model=yolo11s.pt data=coco.yaml imgsz=640 batch=16 rect=True device=0
yolo detect val model=yolo26s.pt data=coco.yaml imgsz=640 batch=16 rect=True device=0 nms=False
```

- **输入分组**　官方独立验证默认按宽高比排序，每 16 张共用一个补边尺寸。脚本用 `--rect-batch 16` 设置这一分组，每个 NPU 核仍一次推理 1 张。先在完整验证集上确定尺寸，再分给各核，因此核数不会改变补边。
- **检测头**　YOLO26 的常规头沿用默认配置，端到端头对应官方 `nms=False`。
- **一致性验证**　用 YOLO11s 运行官方 `YOLO.val()`，仅将前向计算换成同一份 TFDL2 mixed INT8 模型。5000 张的 `predictions.json` 与本脚本逐字节一致。官方 AP 列来自发布表。
- **旧结果复查**　加 `--rect-batch 1` 可复查 12 月 28 日的单图补边结果。两种分组下，5000 张中有 129 张的补边尺寸不同。例如 `000000298251.jpg` 的输入高宽从 192×672 变为 288×672。切换分组时请使用不同的结果目录。

### 环境和数据

- 评测环境为 TFDL2 2.0.0、tfacc2 0.9.2、Python 3.10.12、Ultralytics 8.4.208、PyTorch 2.14.1 和 Torchvision 0.29.1。安装 `pycocotools` 2.0.11 或 `faster-coco-eval` 1.8.1 即可评分。本次用两者复核了全部 20 组 AP、AP50、AP75，结果一致。
- 在 [coco.yaml](coco.yaml) 中将 `path` 设为 COCO 数据集根目录，保留 `val: val2017.txt`。清单应包含 5000 张验证图片，图片文件名对应标注中的图像 ID。将 `annotations.val` 指向 `instances_val2017.json`。为启用 Ultralytics 的 COCO 类别映射，验证清单的完整路径需包含 `coco` 并以 `/val2017.txt` 结尾。
- 使用 `--calibration-method mixed` 量化的检测模型。本次校准使用 val2017 中的 32 张图片，完整评测也包含这 32 张。实际推理使用 `.quant.fb`，对应的 `.pt` 用于读取类别信息和执行端到端检测头的后处理。

### 运行命令

从仓库根目录运行 [val.py](val.py)。将 `MODEL_DIR` 和 `PT_DIR` 设为本机的量化模型目录和 PT 权重目录。以下示例分别保存结果，避免两种 YOLO26 检测头相互覆盖。

```bash
MODEL_DIR=/path/to/mixed-models
PT_DIR=/path/to/pt-weights

# YOLOv8 或 YOLO11，替换 m 即可切换型号
m=yolo11s
python3 Example/cocoEval/val.py --config Example/cocoEval/coco.yaml \
  --model-path "$MODEL_DIR/$m.quant.fb" --pt-path "$PT_DIR/$m.pt" \
  --model-name "$m" --core 0 --save-dir runs/coco

# YOLO26 常规头，图外多标签 NMS
python3 Example/cocoEval/val.py --config Example/cocoEval/coco.yaml \
  --model-path "$MODEL_DIR/yolo26s_nms.quant.fb" --pt-path "$PT_DIR/yolo26s.pt" \
  --model-name yolo26s_nms --core 0 --save-dir runs/coco

# YOLO26 端到端头，模型输出停在 Top-K 之前
python3 Example/cocoEval/val.py --config Example/cocoEval/coco.yaml \
  --model-path "$MODEL_DIR/yolo26s.quant.fb" --pt-path "$PT_DIR/yolo26s.pt" \
  --model-name yolo26s_e2e --core 0 --save-dir runs/coco --raw-end2end
```

仅当端到端模型输出为 Top-K 前的 `[1, N, 84]`（xyxy 和 80 个类别分数）时使用 `--raw-end2end`。常规头输出 `[1, 84, N]` 或端到端模型已输出最终检测框 `[1, N, 6]` 时，省略该参数。

### 8 核并行评测

使用已包含动态尺寸切换修复的 NPU40T 运行库（本仓库提交 `1df35e9` 或后续版本）。如果之前安装过 TFDL2 Python 包，请确认包内 `TFDL2/lib/libNPU40T.so` 也已更新。旧版本在核 1、3 上释放执行器再切换尺寸时可能产生错误输出。

下面以 YOLO11x 为例，沿用上面的模型目录。用 `tfsmi` 确认核空闲后执行。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 Example/cocoEval/val.py --config Example/cocoEval/coco.yaml \
  --model-path "$MODEL_DIR/yolo11x.quant.fb" --pt-path "$PT_DIR/yolo11x.pt" \
  --model-name yolo11x_8core --cores 0 1 2 3 4 5 6 7 --save-dir runs/coco
```

一个进程内的多个核共同完成同一模型的 5000 张验证图。验证器按补边后像素数将图像分成连续区间，每核一次处理一张，最后恢复原始图像顺序并统一计算 COCO 指标。可通过 `--cores` 选择部分核，或用 `--core 0` 单核运行。多核模式下每核默认 `--cpu-limit 4`，用于限制 SDK 的 CPU 线程数。

各核共享一个 `TFContext`，每核只保留一个当前尺寸的 `TFExecutor`，换尺寸前先释放旧执行器。8 核同时最多保留 8 个执行器。SDK 可能继续保留已申请的设备内存供后续尺寸复用。

### 核对结果

查看 `runs/coco/<模型名>/coco_metrics.json`，确认 `images=5000`、`rect_batch=16`、`legacy_scale=false`。将其中的 `AP`、`AP50`、`AP75` 乘以 100 即可与表格对照。例如 YOLO11s 的 `AP=0.465621` 对应 **46.56**。逐框预测保存在同目录的 `predictions.json`。Ultralytics 进度输出中的 `all` 行采用另一种统计方法。

- **耗时**　`coco_metrics.json` 中的 `loop_seconds` 和 `images_per_second` 统计验证循环的墙钟时间及吞吐，包含读图、预处理、切换执行器、推理和后处理，不含启动、写入 JSON 和最终评分。`images_by_core` 和 `builds_by_core` 分别记录各核处理的图片数和创建执行器的次数。
- **输入**　Ultralytics [数据加载器](https://github.com/ultralytics/ultralytics/blob/v8.4.208/ultralytics/data/base.py) 先将长边缩放至 640，短边向上取整，再按分组尺寸补边（`rect=True`、`stride=32`、`pad=0.5`）。NPU 接收 RGB uint8 张量。本次共 313 组、23 种尺寸，逐图核对了全部 5000 张输入，与同版本 `YOLO.val()` 的数据加载器一致。
- **后处理**　`conf=0.001`、`max_det=300`，常规头沿用 [DetectionValidator](https://github.com/ultralytics/ultralytics/blob/v8.4.208/ultralytics/models/yolo/detect/val.py) 的多标签 NMS（`iou=0.7`，本次使用 Torchvision）。框还原沿用 dataloader 的 `ratio_pad`，本次未启用 `--legacy-scale`。COCO AP 按 `maxDets=100` 计算。
