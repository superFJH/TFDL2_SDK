# 用 TFDL2 在 NPU40T 上定制 YOLO

用少量现场图片和 YOLO 格式的标注训练检测模型。NPU 执行冻结部分的 INT8 前向。CPU 以 FP32 训练其余层，计算损失和更新权重。训练结束后可以继续混合推理，也可以导出整网 INT8 模型并重新验证 AP。

支持 YOLOv8、YOLO11、YOLO26 的 n、s、m、l 检测权重。输入可选 320 × 320（默认）、416 × 416、512 × 512、640 × 640。分割、姿态和旋转框模型不在本例范围内。

## 在浏览器中标注和训练

[TFDL2 Studio 启动与操作说明](STUDIO.md) 提供项目管理、图片与 YOLO 标签导入、SAM3 文字和框选提示、手工标注、实时 loss 曲线、追加训练以及 FB 导出与复测。准备好下方训练环境与示例数据后，在本例目录运行 `python3 web.py --demo`，打开 [本机工作台](http://127.0.0.1:7860)。智能标注还需要 TFLLM Torch、官方 SAM3 包和本地权重，具体配置见操作说明。

## 从一组药片图片开始

在已装好驱动的 NPU40T Linux aarch64 板上，从 SDK 根目录执行。建议使用单独的 Python 3.10+ 环境。需要 C++14 编译器、Python 开发头文件和匹配的 CPU 版 PyTorch、torchvision。实测环境为 Python 3.10、PyTorch 2.14.1+cpu、torchvision 0.29.1+cpu、ONNX 和 ONNX Runtime 1.23.2。训练代码均在本例的 `training/` 目录中。已安装标准 TFDL2 推理包的用户可跳过前两条命令。

```bash
python3 -m pip install setuptools wheel pybind11
python3 -m pip install --no-build-isolation ./Python
cd Example/YOLOLocalTrain
python3 -m pip install -r requirements.txt
python3 download.py
python3 train.py --out runs/pills
python3 predict.py runs/pills/suffix.pt assets/medical-pills/images/val/c_0760991455.jpg --out runs/pills/boxes.json
python3 check.py runs/pills
```

下载脚本从 [Ultralytics 官方资产](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 获取 YOLOv8s 和 [medical-pills 数据集](https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip)，写入 `assets/` 并核对 SHA-256。其他模型可用 `python3 download.py --models yolo11n yolo26l --weights-only`。也可在联网机器运行下载脚本，将 `assets/` 和所需依赖拷至离线板端。使用自己的可信权重时可跳过下载。请遵守所用模型、数据集及依赖各自的许可条款。

训练默认从 train 随机选 64 张，seed 42，batch 16，8 轮。Ultralytics 8.4.253 的 YOLODataset 对图像和框做同步增强，最后两轮关闭 Mosaic。每轮用增强后的新图片提取特征，后台预取下一轮。使用 32 个 PyTorch 线程，NPU 核 0、2、4、6 各有独立的执行器。单核运行可传 `--cores 0`。

### 选择输入尺寸

`train.py`、`train.py --prepare-only` 和 `compare.py` 均接受 `--imgsz`。640 的输入像素数是 320 的 4 倍。小目标可优先试 640，内存紧张时先降低批大小，或减少缓存的训练样本数。下面的命令在本例目录执行。

```bash
python3 train.py --imgsz 640 --batch 4 --out runs/pills640
python3 deploy.py runs/pills640/suffix.pt --out runs/deployed640
python3 check.py runs/pills640 --deploy runs/deployed640
```

每个 FB 都是固定尺寸。改变尺寸时新建训练目录，重新转换和校准前缀。复用 `--prefix` 时要指定与前缀相同的 `--imgsz`。预测、验证和整网导出自动读取训练尺寸。旧版没有记录尺寸的模型按 320 加载。

在 NPU40T 上，512 输入的 YOLO26n 在多核交替推理时曾出现同一图片输出不一致。本例对 512 档的前缀和整网设置 `useCache=False`。自行用 TFDL2 加载整网时，请将 `detector.json` 中的 `use_cache` 传给执行器的 `useCache` 选项。

| 输出文件 | 用途 |
|---|---|
| `f10.quant.fb`、`f10.json` | 冻结前 10 个模块的计算图和匹配信息。数字随冻结位置变化 |
| `suffix.pt` | 训练后的 CPU 后缀。加载时同时需要原始基座、匹配的量化前缀及其 JSON |
| `metrics.json` | 训练时间、吞吐量、AP、可训练参数量、逐轮损失、文件名及模型哈希 |
| `f10.quant.log` | 转换器日志，便于排查 ONNX 导出后的量化问题 |

每次训练使用新的输出目录。复用别处的前缀时，训练、预测、检查与部署均传同一个 `--prefix`，保持同名 JSON 与 FB 相邻。训练前会核对基座、冻结位置、输入尺寸、版本和文件哈希。

```bash
python3 train.py --prefix runs/pills/f10.quant.fb --out runs/second --epochs 4
python3 predict.py runs/second/suffix.pt --prefix runs/pills/f10.quant.fb --data assets/medical-pills
```

## 在 Python 项目里调用

以下代码从示例目录运行，`training` 指当前目录下的本地模块。使用现有前缀时省略 `sdk_root`，向 `fit` 传入 `prefix` 即可。首次转换与整网导出需要 SDK 仓库中的 `ConvertTools/python/onnx2tfdl.py`。Python 包本身不携带转换器。

```python
from pathlib import Path
from training import YOLOTrainer, load_yolo

weights = Path("assets/yolov8s.pt")
data = Path("assets/medical-pills")
out = Path("runs/python")
trainer = YOLOTrainer(weights, freeze="backbone", imgsz=320, cores=(0, 2, 4, 6),
                      threads=32, sdk_root=Path("../.."))
metrics = trainer.fit(data, names=["pill"], out=out, n=64, epochs=8, batch=16)
print(metrics["images_per_s"], metrics["map50_95"] * 100)

detector = load_yolo(weights, out / "suffix.pt")
print(detector.predict(data / "images/val/c_0760991455.jpg", conf=0.25))
print(detector.evaluate(data))
```

`fit` 每次从原始权重重新训练。准备和训练会临时调整进程的 PyTorch、OpenCV 线程及随机数状态，退出时恢复。需要并发训练时请使用独立进程和互不冲突的 NPU 核。

本例的 `training/_batch.py` 为每个 NPU 核建立独立的 `TFExecutor`。标准 TFDL2 在执行前向时释放 GIL，多个线程可以同时处理图片。输入为连续的 UINT8 数组，输出按输入顺序还原为 FP32。无需为此编译额外的 Python 扩展。

## 换成自己的数据

```text
my-data/
  images/train/001.jpg
  images/val/101.jpg
  labels/train/001.txt
  labels/val/101.txt
```

每行格式为 `class_id cx cy width height`。类别从 0 开始，坐标和尺寸按原图归一化。每张图必须有同名 txt，确认过的背景图用空文件。每个类别在选中的训练图和验证图中都需有实例。请单独保留未用于训练的验证图。默认缓存所选训练图和一轮特征，内存不足时减少 `--n` 或使用更小的模型。

```bash
python3 train.py --weights assets/yolo11n.pt --freeze 8 --data my-data \
    --names bottle cap --n 0 --epochs 8 --batch 8 --cores 0 2 \
    --augment mosaic=0.5 fliplr=0.5 --out runs/parts
```

`--n 0` 使用全部训练图。命令行默认 64 张，少于 64 张时可用 0。Python 的 `fit` 默认使用全部训练图。可单独运行 `train.py --prepare-only --out runs/prefix` 在开发板提前生成前缀。首次校准只从选中的训练图片中取最多 32 张，使用 RGB NCHW 和 1/255 归一化。换场景后建议复查量化后的验证 AP。

### 可选的本机自动标注

如果已有兼容 OpenAI Chat Completions 的本机 LocateAnything 服务，可先为单一类别打候选框。仅向本机回环地址提交选中的 train 图片。示例不启动服务，也不需要为人工标注流程安装大模型。

```bash
python3 label.py --data my-data --category bottle --port 18765 --n 64 --out runs/review
```

脚本保存请求信息、原始回答和能解析的 YOLO 文本。先检查候选框，补齐漏标，确认标记为 REVIEW 的空结果或截断结果。将复核过的 txt 放入 `my-data/labels/train/`，类别 ID 为 0，训练时用 `--names bottle`，保持相同的图片数和种子。验证集保留人工标注。

## 选择冻结位置并对照速度

`--freeze K` 冻结编号 0 到 K−1 的顶层模块，包含拼接和上采样。默认 `backbone` 冻结整个主干，`head` 只训练检测头。YOLO26 训练一对多和一对一分支，验证和整网导出使用一对多分支配合 NMS。

| 模型系列 | 可用 K | backbone | head |
|---|---|---:|---:|
| YOLOv8 | 5、8、10、13、16、22 | 10 | 22 |
| YOLO11、YOLO26 | 5、8、11、14、17、23 | 11 | 23 |

```bash
python3 download.py --models yolov8s yolo11n yolo26n
python3 compare.py --models yolov8s yolo11n yolo26n --all-cuts --out runs/compare
```

每个配置独立训练并逐行写入 `runs/compare/results.csv`。省略 `--all-cuts` 只比较主干冻结。准备好全部 12 份权重后，可传 `--models all --all-cuts` 跑 72 组。建议先在一小组现场图上选层，再用另一组图片复核。

## 导出并验证整网 INT8

```bash
python3 deploy.py runs/pills/suffix.pt --out runs/deployed
python3 predict.py runs/deployed/detector.json assets/medical-pills/images/val/c_0760991455.jpg --out runs/deployed/boxes.json
python3 check.py runs/pills --deploy runs/deployed
```

导出会合并基座和后缀，重新校准整网，并用实际量化模型计算验证 AP。部署只需要 `detector.quant.fb` 与 `detector.json` 这两个模型文件。图输出三个尺度各自的框回归和分类张量。示例仍使用 CPU 及 Python 训练依赖进行解码和 NMS，预测框为原图像素坐标 `xyxy`。部署回测保存为 `validation.json`。请按部署结果验收精度。

`check.py` 会重新加载检查点，校验训练与验证的前向次数，比较 AP，并用单张和 7 张输入逐元素比对批量接口与原 `TFExecutor`。传入 `--deploy` 后还会重测整网 AP。SDK 在部分核上可能打印 Crop 等算子的描述符告警。是否完成推理应结合运行退出状态、数值对照和验证 AP 判断。

## NPU40T 实测

### 同一模型的输入尺寸对比

使用标准 TFDL2 推理包和本例多核执行器实测。YOLO11n 冻结前 11 层，使用 Studio 药片示例的同一组 32 张训练图、12 张验证图，batch 4，CPU 32 线程，NPU 核 0、2、4、6，每档从相同基座独立训练 2 轮。吞吐按 64 张次除以训练秒数计算。每档只测一次，混合模型重载后复测 AP 一致。样本和轮数很少，不能据此确定其他数据集的最佳尺寸。

| 输入 | 训练秒数 | 图/秒 | AP50 (%) | mAP50–95 (%) |
|---|---:|---:|---:|---:|
| 320 × 320 | 3.19 | 20.09 | 71.57 | 35.34 |
| 416 × 416 | 4.07 | 15.73 | 74.63 | 41.00 |
| 512 × 512 | 5.58 | 11.47 | 60.36 | 30.08 |
| 640 × 640 | 7.90 | 8.11 | 60.08 | 36.38 |

### 固定尺寸的模型对比（迁移前的历史数据）

同一组 64 张训练图、112 张验证图，320 输入、batch 16、8 轮。训练耗时包含原生增强、特征提取和 CPU 参数更新，不含首次转换、读取原图、预热、验证和保存。AP 为 mAP50–95 × 100，JSON 中按 0 到 1 保存。单次结果用于检查示例，具体速度和精度取决于硬件、数据及校准图。

| 模型 | K | 训练秒数 | 图/秒 | 混合 AP | 整网 INT8 AP |
|---|---:|---:|---:|---:|---:|
| YOLOv8s | 10 | 24.76 | 20.68 | 76.78 | 76.33 |
| YOLO11n | 8 | 15.91 | 32.18 | 70.41 | 70.01 |
| YOLO26n | 5 | 21.80 | 23.49 | 69.23 | 67.86 |

YOLOv8s 另一次复用不同校准图生成的前缀时，训练 24.94 秒，混合 AP 77.11，整网 INT8 AP 76.73。现场数据分布、校准图片及标注质量都会影响结果。
