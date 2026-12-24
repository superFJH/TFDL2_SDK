# TFDL2 Studio 本地标注与训练

在浏览器里创建检测项目，导入图片，用 SAM3 或手动画框，训练 YOLO 并下载部署模型。页面的脚本、图标和样式都在本例中。图片、标注、训练与分割均留在运行服务的机器上。

## 启动

先按 [YOLOLocalTrain 安装说明](README.md#从一组药片图片开始) 安装标准 TFDL2 和本例的 `requirements.txt` 依赖。以下命令从 SDK 根目录执行。服务端使用 Linux 文件锁，建议在 NPU40T 板上运行。

```bash
python3 -m pip install './tfllm[vision]'
cd Example/YOLOLocalTrain
python3 download.py --models yolov8s yolo11n yolo26n
```

首次安装用上面的 `[vision]` 命令准备依赖。以后从 Git 拉取 SDK 更新后，重启工作台即可加载新版 TFLLM。SAM3 进程和编码基准优先使用同一 SDK 下的 `tfllm/share/tfllm/python` 与 `tfllm/lib/libtfllm-torch.so`，请一起更新这两部分。若新版增加了依赖，请再次运行安装命令。单独复制示例、缺少成套运行库或显式设置了 `TFLLM_TORCH_LIBRARY` 时，按当前 Python 环境和路径配置加载。要跟随 SDK 更新，请清除旧的 `TFLLM_TORCH_LIBRARY` 覆盖。

SAM3 使用官方 Python 包、官方图像模型权重和 BPE 词表。请在有权使用这些资源的环境中准备本地文件，安装与其匹配的依赖。详见 [TFLLM 视觉模型说明](../../tfllm/VISION.md)。以下路径需要按本机情况替换。已经安装官方 sam3 包时可省略 `SAM3_PYTHONPATH`。独立的依赖目录可以用冒号追加到这个变量中，只在 SAM3 进程加载。

```bash
export SAM3_CHECKPOINT=/models/sam3/sam3.pt
export SAM3_BPE=/opt/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz
export SAM3_PYTHONPATH=/opt/sam3
python3 web.py --demo --root runs/studio --port 7860
```

打开 [本机工作台](http://127.0.0.1:7860)。在另一台电脑使用时，在那台电脑执行 `ssh -N -L 7860:127.0.0.1:7860 user@board` 后访问同一地址。工作台为单机单用户示例，不含账号、租户隔离或公网访问控制。服务只监听回环地址，请勿直接暴露到公网。

- 首次启动空目录时，`--demo` 从 medical-pills 取 36 张训练图和 12 张验证图，留 4 张训练图待标注。去掉此选项即可从空项目开始。不配置 SAM3 时仍可用手工标注和 YOLO 训练。
- 页面只列出 `--assets` 目录中存在的受支持权重。默认为 `assets/`，训练前会校验官方权重的 SHA-256。可用 `python3 download.py --weights-only --models yolo11s yolo26m` 补充模型。服务不会自动下载模型。
- 数据目录默认是 `runs/studio/`。一次只运行一个工作台实例，SAM3、训练和导出串行使用同一块板。服务使用 Flask 内置服务器。训练或导出开始时会释放常驻的 SAM3，下一次标注会重新加载它。

## 从图片到部署

1. **新建项目**。输入名称和按类别编号排列的类别名，用逗号或换行分开。项目创建后固定类别顺序。左侧下拉框可切换项目。
2. **数据资产**。分别导入训练集和验证集，支持 JPG、PNG、WebP，每批最多 200 张、总计 128 MB。图片按 EXIF 方向转正并存为 RGB PNG，同一项目内按像素去重。可以同时选择同名 YOLO 检测 TXT，标注按转正后的坐标解释，空文件表示背景，配对导入后直接标为已确认。重复导入不会覆盖旧标注。勾选图片可批量移动或删除。导出数据集会打包已确认的图片、归一化标签、类别配置和原文件名映射。
3. **智能标注**。先选目标类别。输入简短英文提示词，如 `pill`，或切换到“框选提示”拖出正样本框。两种提示独立生效。黄色区域是 SAM3 候选的外轮廓预览。识别时一次取回 5% 以上的候选，最多 100 个。拖动最低置信度（5%–95%）时，浏览器即时筛选，不重复调用模型。调低可找回隐藏候选。采纳和丢弃仅作用于当前可见的候选，已处理的框不会随阈值变动再次出现。可手动画框、拖动已有框、拖右下角缩放，或选中框后修改类别。确认后只保存目标检测框。空图需再次确认才会作为背景参与训练。未确认的候选不会自动写入标签。
4. **训练中心**。每个类别都要在训练集和验证集各出现至少一次。在“开始训练”中选择模型、冻结层数、轮数、批大小、CPU 线程数和输入尺寸。可选 320 × 320（默认）、416 × 416、512 × 512、640 × 640。小目标可试 640，内存紧张时可将批大小降到 4。页面约每秒读取一次任务状态，展示转换、特征提取、批次、逐轮 loss、速度、预计剩余训练时间以及最终验证 AP。速度仅统计训练段，包含数据增强与 NPU 提取，不含转图和最终验证。浏览器关闭后任务仍在板上运行。
5. **继续训练**。从已完成的任务选择追加轮数。每次追加产生独立记录，累计显示之前的曲线。复用原训练和验证快照、量化前缀、已训练后缀、AdamW 动量、末次学习率和打乱顺序的随机数状态。新一段增强按累计轮数换种子，并按本段轮数关闭 Mosaic。需要加入新标注时，点击“开始训练”建立新快照。中断任务只有日志和已上报的进度，无逐批恢复。
6. **模型导出**。从已完成的训练中选取一条记录。服务用原训练集校准整网 INT8，在原验证集复测 AP。下载完整部署包后解压，保持 `detector.quant.fb` 和 `detector.json` 相邻，`validation.json` 为精度报告。推理不需要原始 YOLO 权重。

续训和导出自动沿用原训练尺寸。旧任务按 320 × 320 读取。要改变尺寸，请新建训练任务。YOLO 的输入尺寸与 SAM3 标注时的图像编码模式相互独立，原图和标注保持不变。升级旧工作台时，更新本例目录和依赖后重启服务即可。

```bash
python3 -m zipfile -e detector.zip runs/deployed
python3 predict.py runs/deployed/detector.json assets/medical-pills/images/val/c_0760991455.jpg
```

每个项目目录下的 `project.json` 记录资产、类别与标注，`jobs/<任务编号>/` 记录进度、日志和产物。初次训练快照用同一文件系统内的硬链接保留图片，单独保存当时的标签。删除工作区图片后，已形成的快照仍持有原图。请按现场数据保留要求管理整个数据目录。续训文件包含优化器状态，存储空间通常大于推理权重。不要将客户数据、日志或模型提交到 Git。

## 查看验证结果

训练或续训结束后，在训练中心选中一条任务，向下滚动到训练损失下方。导出页另有整网 INT8 的独立结果。两者均使用该次任务保存的验证集快照。图表和 AP 共用同一次前向和 NMS。点击“图表数据”可下载 `validation-plots.json`，包含曲线数组、混淆矩阵、标注与预测坐标。请按项目数据管理。

- **验证集对照** 逐图并排显示真实标注和预测。用左右按钮翻页，点击任一图片放大，密集场景可取消“显示标签”。预测展示置信度高于 25% 的框。混淆矩阵也使用此阈值，行表示预测，列表示真值，背景列和背景行分别对应误检和漏检。
- **PR、P-C、R-C、F1-C** 直接使用 Ultralytics 在 IoU 0.50 下计算的曲线。PR 以召回率为横轴，其余三条以置信度为横轴，可读取 F1 峰值及其对应的阈值。选择单个类别或全部类别的宏平均。鼠标移动或聚焦曲线后按左右键查看各点。
- **AR@K** 取每张图每个类别按置信度排列的前 K 个检测，K 从 1 到 100。在 IoU 0.50 到 0.95 的 10 个阈值上按类别求平均召回率。报告显示 AR@1、AR@10 和 AR@100。曲线和 AP 都基于置信度下限 0.001、NMS IoU 0.70、每图最多 300 个预测的验证输出。

## Python 接口

训练页和命令行共用本例目录下的 `training/` 模块。只在需要续训时指定 `save_resume=True`。以下代码在本例目录运行。

```python
from pathlib import Path
from training import YOLOTrainer

trainer = YOLOTrainer("assets/yolov8s.pt", freeze=10, imgsz=320, sdk_root=Path("../.."))
options = dict(data="assets/medical-pills", names=["pill"], n=32, batch=16,
               save_resume=True, on_progress=print)
trainer.fit(out="runs/first", epochs=6, **options)
trainer.fit(out="runs/extra", epochs=3, resume="runs/first/resume.pt",
            prefix="runs/first/f10.quant.fb", **options)
```

`resume.pt` 和同目录的 `suffix.pt` 必须匹配，原始基座、量化前缀、类别顺序、增强调度、批大小、种子和数据内容也会校验。每次调用的 `metrics.json` 描述本段轮数、loss 和速度，`completed_epochs` 为累计轮数。回调接收带 `stage` 的字典，轮末还有 `epoch`、`loss`、`images_per_s` 和 `eta_s`。

## 板上实测与复验

### SAM3 新图编码

进入智能标注、切换图片或调整“图像编码”模式时，工作台自动在后台准备当前图像特征。此时可输入提示、手动画框或直接点击“识别目标”。识别会等待同图同模式正在进行的编码，图像已就绪时直接使用缓存。后台编码本身不会运行提示解码，也不会生成、保存或修改标注。

快速切图时只保留最新的等待请求。正在计算的视觉主干会在下一个 ViT 块开始前检查取消信号，已提交的单个算子会先执行完毕。已完成的特征按图片和模式缓存，未完成的特征不会写入。首次加载模型时切图会复用这次加载。离开标注页会取消未完成的请求，训练、续训和导出优先于后台编码。

页面会显示本次是初始化还是复用模型，以及编码、提示与后处理、服务端总耗时。首次标注、服务重启或训练和导出释放模型后的第一次标注会出现初始化。接口的 `model_init_ms` 包含导入依赖、加载权重和配置 TFLLM，复用时为 0。`encode_ms` 包含读图和预处理，`decode_ms` 包含提示编码、目标解码和候选框及轮廓处理。`request_ms` 包含子进程启动和通信，不含浏览器网络和绘制时间。`ms` 仍为子进程内单次推理耗时。

| 模式 | 输入 | 编码中位数 | P90 | 命中 / 真值 | 误检 | 匹配框平均 IoU |
|---|---:|---:|---:|---:|---:|---:|
| 优化前 original | 1008 | 3.285 s | 3.333 s | 64 / 65 | 3 | 0.902 |
| 精细 quality | 1008 | 2.795 s | 2.826 s | 64 / 65 | 3 | 0.902 |
| 均衡 balanced，默认 | 1008 | 2.584 s | 2.640 s | 64 / 65 | 3 | 0.902 |
| 快速 fast | 672 | 1.172 s | 1.346 s | 65 / 65 | 3 | 0.888 |

实测使用 NPU40T 的 40 个 CPU 核，从 medical-pills 验证集按 seed 42 取相同的 12 张图，预热后逐张编码。包括打开图片、缩放、预处理、视觉主干和特征金字塔，不含权重加载、提示解码、网络传输和页面绘制。每张都跳过特征与结果缓存。文本提示为 `pill`，置信度 0.25，按分数从高到低与同图真实框一对一匹配，IoU 至少 0.5。表中指标只用于对比这批数据上的标注质量。

另取 16 张没有参与调试的验证图（seed 0）复测，三种路径均命中全部 156 个目标，优化前和均衡档各有 5 个误检，快速档有 6 个。两批合计 28 张不同图片、221 个目标。逐图合并后的编码中位数分别为 3.322、2.628、1.157 秒，匹配框平均 IoU 分别为 0.909、0.908、0.909。快速档在这批药片图上约快 2.87 倍，输入尺寸和取框方法均有改变，现场应按目标大小复测。精细档只测了首批 12 张。

- **精细**在 Torch 中把三处核和步幅均为 2 的无重叠转置卷积改成等价的线性投影与像素重排。其余注意力计算不变。12 张图的候选框、输出分数和简化轮廓与原路径一致。
- **均衡**在此基础上将 4 层全局注意力交给 TFLLM NPU，28 层窗口注意力继续用 Torch。全局注意力数值存在轻微差异。对很小或密集的目标可以切回精细模式复核。
- **快速**使用 672 × 672 输入，按 48 × 48 全局网格重建旋转位置编码，保留 24 × 24 局部窗口。用最大有效分割轮廓的外接矩形生成检测框，无有效轮廓时使用模型框。对这批样本，直接使用低分辨率模型框的平均匹配 IoU 为 0.774。336 × 336 试验漏掉 38 个目标，未提供给标注页面。

默认由 `tfllm.torch.optimize` 接管视觉主干的 128 个大型 Linear。CPU 使用最多 40 个 Torch 线程，可用 `SAM3_THREADS` 调整。工作进程保留两组图像特征和 32 组候选结果。每次解码后清除提示状态，大图的分割预览最长边限制为 1600 像素。更改输入尺寸只影响 SAM3，YOLO 训练仍读取保存的原图。

### 可选的窗口、融合和文本加速

三个环境变量默认关闭，须在启动工作进程前设置。精细和 original 保留原有路径。
开启窗口加速需要 TFLLM Python 包和动态库同时支持 `sam3_window_attention`。旧版 SDK 可保留默认关闭设置。

| 开关 | balanced 1008 | fast 672 |
|---|---|---|
| `SAM3_NPU_WINDOW=1` | 28 层窗口，每层 9 窗 × 16 头 | 28 层窗口，每层 4 窗 × 16 头 |
| `SAM3_NPU_TEXT=1` | 24 个文本块各 2 个 MLP Linear | 同左 |
| `SAM3_NPU_FUSION=1` | 6 层无掩码的图像序列自注意力 | 保留 Torch |

在示例目录按需启用，以下命令分别用于工作台和离线评测。

```bash
SAM3_NPU_WINDOW=1 SAM3_NPU_TEXT=1 python3 web.py --demo --root runs/studio --port 7860
SAM3_NPU_WINDOW=1 SAM3_NPU_TEXT=1 SAM3_NPU_FUSION=1 python3 -m studio.bench_encoder --modes balanced fast --out runs/attention-check.json
```

`npu_window_calls` 和 `npu_fusion_calls` 为本次实际分派次数。命中特征缓存后窗口调用为 0。
`npu_text_layers` 是当前模式选中的层数，命中结果缓存时不会重新编码文本。
带掩码的图文交叉注意力和目标解码保留 Torch。三个开关只影响 SAM3 推理。

NPU40T 实测以同一进程、交替顺序、预热后 12 张无缓存请求取平均，卷积开关关闭。
三项全开时，1008 档总耗时从 3024 降到 2903 ms，672 档从 1467 降到 1453 ms。
672 档只看图像编码从 1047 到 1053 ms，窗口单算子的收益未在整段编码中体现。
另在 28 张药片图上按上述阈值核对 221 个目标，1008 档命中 220 个，误检由 8 增至 9 个。
仅开窗口仍为 220 个命中、8 个误检。672 档命中 221 个，三项全开后误检由 9 降至 7 个。
672 档可优先只开文本 MLP。单开文本的独立配对实验中，平均耗时从 1574 降到 1544 ms，28 张图全部命中 221 个目标、误检 8 个。量化会影响候选结果，建议用客户现场数据和提示词分别复测。

### 特征金字塔和图文融合投影

新增两个独立可选项，只用于均衡和快速模式。两者默认关闭，使用随 SDK 提供的 TFLLM Torch 库，无需修改官方 SAM3 的安装目录。

| 环境变量 | 均衡 1008 | 快速 672 |
|---|---|---|
| `SAM3_NPU_FPN=1` | 三个上采样投影、四个 1×1 与四个 3×3 | 同左 |
| `SAM3_NPU_FUSION_LINEAR=ffn` | 仅六个融合块的 12 个前馈投影 | 同左 |
| `SAM3_NPU_FUSION_LINEAR=1` | 12 个前馈投影和 36 个注意力图像投影 | 仅 12 个前馈投影 |

融合中的注意力投影与 `SAM3_NPU_FUSION` 控制的 SDPA 分开选择。33 个 token 的文本 K/V 保留 Torch。权重只在启动时打包，部署时需为静态参数与工作区预留内存。金字塔的 1×1 按像素做 Linear，3×3 走原生卷积。输出恢复为 channels-last 布局以便复用图像特征。与 `SAM3_NPU_CONV=spatial` 或 `spatial_patch` 同时启用时，金字塔前两层 3×3 只执行一次，原有配置继续控制掩码头和图像入口。

在示例目录运行以下命令复现五项同时开启的配置。

```bash
SAM3_NPU_WINDOW=1 SAM3_NPU_TEXT=1 SAM3_NPU_FUSION=1 SAM3_NPU_CONV=off \
SAM3_NPU_FPN=1 SAM3_NPU_FUSION_LINEAR=1 \
python3 -m studio.bench_encoder --modes balanced fast --out runs/fpn-check.json
```

每张图的 JSON 记录中，`npu_fpn_conv_layers` 表示选中卷积层数，`npu_fpn_upsample_calls` 和 `npu_fusion_linear_calls` 是本次实际调用数。正常无缓存请求分别为 8、3 和 48 或 12。特征缓存命中时跳过上采样，命中结果缓存时也跳过融合投影。

板端 12 张图交替对照，上述配置与只开启窗口、文本和融合 SDPA 的版本相比，1008 档无缓存平均总耗时由 2895 降到 2813 ms，672 档由 1477 降到 1432 ms。28 张药片图上，1008 档命中 220/221，误检 9 → 8。672 档命中 221/221，误检保持 7 个。单图多提示的对照中，融合投影未稳定降低整段解码时间，现场可先启用 `SAM3_NPU_FPN=1`，再按完整请求耗时选择融合配置。

### 可选的 SAM3 卷积加速

更新本 SDK 的 TFLLM Python 包后，在启动 Studio 前设置 `SAM3_NPU_CONV`。只对均衡和快速模式生效，精细和 original 保留 Torch 卷积。不同策略使用的量化范围不同，建议先用自己的图片和提示词复测。

| 设置 | 接入 NPU 的卷积 |
|---|---|
| `off`（默认） | 无，保留现有 Linear 与注意力加速 |
| `spatial` | 特征金字塔的前两层 3×3 和掩码解码器的前两层 3×3 |
| `spatial_patch` | 在 spatial 基础上，将 14×14、步长 14 的图像入口按 patch 展开，交给 NPU Linear |

例如从 SDK 根目录重新安装后，可在示例目录执行以下命令。

```bash
SAM3_NPU_CONV=spatial python3 web.py --demo --root runs/studio --port 7860
SAM3_NPU_CONV=spatial_patch python3 -m studio.bench_encoder --modes balanced fast --out runs/conv-check.json
```

两条命令分别用于启动工作台和离线复测，请分开运行。返回记录中的 `npu_conv_layers` 表示当前模式启用的卷积层数。命中特征缓存时会跳过图像编码，命中结果缓存时不会重新推理。

使用与官方 SAM3 图像模型相匹配的 ViTDet 代码和支持 FAST attention 的 TFLLM 运行库。以下命令分别复测多图编码及检测框质量、单图缓存与无硬件单元测试。运行板端性能测试时请让工作台空闲。

```bash
python3 -m studio.bench_encoder --count 12 --seed 42 --out runs/encoder.json
python3 -m studio.bench_encoder --count 16 --seed 0 --modes fast balanced original --out runs/encoder-check.json
python3 -m studio.sam /path/to/cat.jpg --text cat --repeat 3 --mode balanced
python3 -m unittest -v studio.test_studio studio.test_encoder studio.test_validation
```

在自己的 YOLO 数据上加 `--data /path/to/dataset --text "red car" --cls 0`，确保提示词与目标类别对应。报告包含每张图片的编码耗时、预测框、分数和真值，请按项目数据管理。抽样数量请勿超过验证集图片数。

### YOLO 训练与导出

示例任务用 32 张训练图、12 张验证图，YOLOv8s 冻结前 10 层，320 像素输入，batch 16，32 个 CPU 线程。小样本结果用于检查工作流，实际部署精度请用独立现场数据评估。

| 阶段 | 训练速度 | 最后一轮 loss | AP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 初次 6 轮 | 19.56 张/秒 | 2.4391 | 89.50% | 54.99% |
| 追加 3 轮 | 18.58 张/秒 | 2.3554 | 89.34% | 55.94% |
| 第 9 轮导出整网 INT8 | — | — | 89.62% | 56.52% |

续训使用同一份第 6 轮快照做过一次对照。将学习率拉回初始值再跑 3 轮得到 39.85% mAP50–95，保留末次学习率得到 55.94%。页面采用后者。测试未覆盖所有数据集与冻结层组合。
