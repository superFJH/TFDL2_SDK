# Breeze-TTS-2 语音合成

`tfllm speak` 与 `tfllm serve --task tts` 使用 Breeze 专用 C++ runtime，接受
`general.architecture=breeze-tts-2` 的 GGUF，或原始
`BreezeForConditionalGeneration` HF 检查点。运行覆盖 T5Gemma2 文本编码器、
Qwen3 主干、每帧 15 步深度解码、Qwen3TTSTokenizerV2 声码器与参考音频编码。
输出为单声道 24 kHz PCM16 WAV，HTTP 另支持流式 PCM16LE。

## 构建与安装

沿用固定版本 llama.cpp 中的 ggml；模型加载不调用 `llama_model_load_from_file`。
`TFLLM_WITH_BREEZE` 默认跟随 `TFLLM_WITH_LLAMA`，可以单独关闭。

```sh
sh TFLLM/tools/fetch_llama.sh
cmake -S TFLLM -B build/tfllm-tts -DCMAKE_BUILD_TYPE=Release \
  -DTFLLM_WITH_LLAMA=ON -DTFLLM_WITH_BREEZE=ON
cmake --build build/tfllm-tts -j4
```

板端沿用 SDK 的 `WITH_TFLLM=ON` / `TFLLM_WITH_NPU40T=ON` 构建及安装。
普通/profile 两套库均包含 Breeze 入口。SDK 安装会带上转换脚本、固定版本 gguf-py
及第三方源码许可证；更新 pip wheel 时仍需重装完整 SDK。

已有 GGUF 的合成不需要 PyTorch、Transformers、NumPy 或音频 Python 库。
从 HF 导入时安装 `python -m pip install './SDK/tfllm[tts]'`（替换为实际安装目录），
或安装 NumPy、PyYAML、tqdm；下载仓库 ID 另需 huggingface-hub。

## 直接运行 Q8 GGUF

```sh
tfllm speak /models/breeze-tts-2-q8_0.gguf \
  --text '你好，欢迎使用语音合成。' \
  --instruction '自然清晰的年轻女声，语气亲切。' \
  --output hello.wav
```

默认使用 NPU；本机软件验证显式加 `--backend cpu`。CPU 模式保留 GGUF 的原始
权重编码。模型架构、参数量、文件边界、主要 Transformer 张量形状及词表会在加载时检查。

参考音频克隆：

```sh
tfllm speak /models/breeze-tts-2-q8_0.gguf \
  --text '这是需要合成的新句子。' \
  --ref-audio reference.wav --ref-text '这是参考录音的准确文字稿。' \
  --instruction '清晰自然地说话。' --cfg-scale 3 --output clone.wav
```

参考 WAV 最多 30 秒、16 MiB，支持常见 PCM/FP32 WAV，合并声道并线性重采样至
24 kHz。`--cfg-scale 1` 运行单分支；更高值使用条件/无条件双分支。
`--max-tokens` 是每段音频的帧数上限，每帧 80 ms，默认 750 帧。
长文本沿用上游分句及参考码本续接。CLI 完成后才原子发布输出 WAV。

## 从原始 HF 导入和量化

```sh
tfllm speak /models/Breeze-TTS-2 \
  --tts-quantization q8_0 --text '你好。' --output hello.wav

tfllm speak BreezeBlue/Breeze-TTS-2 --model-source huggingface \
  --tts-quantization q8_0 --text '你好。' --output hello.wav
```

HF 目录必须包含 `config.json`、`tokenizer.json`、主模型 safetensors 和
`audio_tokenizer/` 的配置、safetensors。支持 shard index 和 HF snapshot 的 shard
symlink。主干参数取 `backbone_config`；音频编码器与声码器取 `audio_tokenizer/`。
主检查点内的旧 Mimi codec 不用于合成。

导出默认将兼容的二维矩阵直接从 BF16/F32 量化为 ggml Q8_0，不先经过 F16。
Norm、bias、码本、卷积、depthwise 核及三维深度输出头保持 F32；不兼容 Q8 块宽的
矩阵使用 F16。`--tts-quantization q4_0` 可导出 Q4，`f16/f32` 可用于精度对照；
`--depth-quantization q4_0/q8_0/f16/f32` 只覆盖深度部分的普通矩阵。
`preserve` 表示沿用所选全局导出精度，敏感 F32 张量始终保留。
`--backbone-quantization` 提供相同选项，只覆盖 backbone 普通矩阵。
Backbone prefill 与 decode 共用这些权重，因此该选项同时影响两者的数值。

例如，保留其他部分 Q8，仅将 DD 的普通矩阵从原始 HF 权重量化为 Q4：

```sh
tfllm speak /models/Breeze-TTS-2 --backend cpu \
  --tts-quantization q8_0 --depth-quantization q4_0 \
  --text '你好。' --output hello-dd-q4.wav
```

Q4_0 含缩放后为 18 字节/32 个权重，Q8_0 为 34 字节/32 个权重。
Q4 改变生成结果，速度收益与音质须分别验证；默认精度仍为 Q8。

## 流式对话流水线

流式对话需要同时检查首个可播放 PCM 延迟、RTF 和逐包播放断粮。
`--tts-dialogue --tts-pipeline-frames 2` 让 CPU 主模型生成声码时，独立声码器重建并输出上一包。
每包 160 ms 音频，包完成即输出；要求 `--tts-lookahead 0 --tts-startup-buffer-ms 0`。
可用 `--backend npu --npu-stages te,bb --tts-backbone-decode cpu` 加速文本编码器的投影与主干
prefill。主干 prefill 投影达到 80 个输入行时使用 NPU，较短 prefill 使用 CPU。启动时准备 NPU 权重，
完成后再开放 HTTP 请求。对话模式的异步声码器使用独立 CPU 线程池。
该模式覆盖 `chunk_first/chunk_max` 的包长增长策略，保留原有帧间和 DD 自回归关系。

开发机使用主模型 24 线程、声码器 12 线程，配合
`--tts-cpu-repack on --tts-backbone-repack on`。两个线程池同时运行，线程数需要一起规划。
`--tts-backbone-repack` 要求 BB decode 在 CPU。混合模式下，NPU 从 GGUF 原始布局准备 prefill 权重，
CPU decode 保留重排后的权重。重排默认关闭。
HTTP `response_format=pcm` 输出流式 PCM16LE，`wav` 仍等待整个请求结束。

受控 HTTP 热测中，6.4 秒短对话首 PCM 355 ms、RTF 0.933；两次 66 秒长文首 PCM 400–405 ms、
RTF 0.971–0.978，首包立即播放后均无断粮。较重的其他任务会使该机失去实时性，且 RTF 余量仍小。
测试条件、负载对照、命令和试听见 [流式对话测试](BREEZE_TTS_DIALOGUE_20261118.md)。
后续 [连续对话压测](BREEZE_TTS_STREAM_STRESS_20261118.md) 完成 60 轮、长文、逐句接续和打断恢复，均无播放断粮；
当前单 engine 的 2／4 路并发仍串行排队，不能据此宣称多用户低延迟。

### 12.65 的 CPU／NPU 对照

同一份 BB/DD Q4 GGUF、CFG=1、两帧包、零启动缓冲。各组跑 12 个热态短请求和同一篇长文。
以下为加入行数门槛与启动预热前的对照。三组 NPU 配置均用 CPU 逐帧 decode 和 CPU 声码器。

| NPU 阶段 | 短句首 PCM P50 | 短句 RTF P50 | 长文首 PCM | 长文 RTF |
| --- | ---: | ---: | ---: | ---: |
| 无（全 CPU） | 350 ms | 0.904 | 396 ms | 0.9805 |
| `te` | **329 ms** | **0.902** | **363 ms** | 0.9776 |
| `bb` prefill | 383 ms | 0.920 | 418 ms | 0.9784 |
| `te,bb` prefill | 353 ms | 0.904 | 384 ms | **0.9711** |

四组首包后均无播放断粮。NPU W8A8 重量化会改变生成音频，长文输出分别为 66.00、65.92、64.16 和
80.00 秒。首次请求包含 NPU 权重准备，`te`、`bb`、`te,bb` 的首 PCM 分别约为 1.15、2.19 和 2.97 秒。

固定短输出、延长输入并取三次热测中位数，主干 prefill 在按 16 对齐的 M=48 时
为 CPU 78.2 ms、NPU 94.0 ms，M=80 时为 127.6／110.2 ms，M=144 时为
238.3／148.1 ms，M=272 时为 473.7／249.3 ms。现有门槛按 80 个逻辑输入行选路。

最终自动选路复测中，12 个短请求的首 PCM P50 为 329 ms、RTF P50 为 0.9132。
同一篇长文生成 65.68 秒音频，耗时 62.69 秒，首 PCM 363.5 ms、RTF 0.9544。
长文的文本编码与主干 prefill 合计从全 CPU 的 2.55 秒降至 1.55 秒。
短请求和长文均无播放断粮。服务启动到就绪约 5.2 秒，之后第一个请求的首 PCM 为 355 ms。
板端日志在 `/root/tfllm-breeze-mixed-20261124/measure/`。

## 网页实时播放 demo

最新 TTS 服务直接提供 `/` 和 `/demo` 页面，无须额外前端服务或跨域配置。
输入文字和声音指令，点击「播放语音」，浏览器通过 `fetch` 读取 PCM 流；
首批样本到达就送入 Web Audio，后续音频接在已排好的声音后面，接收结束后继续播放剩余队列。
不会先收完整 WAV 再播放，也不添加数秒启动缓冲。支持停止、换文字重播和下载本次 WAV。

开发机已部署的独立版本：

```sh
# 在 10.10.12.65 上执行；当前服务已运行，重启前需先结束原进程。
/root/tfllm-breeze-demo-20261120/start.sh
```

浏览器直接访问 **http://10.10.12.65:18120/**。
独立目录包含本次 Python 前端、已验证的流水线运行库及 Q4 模型链接，不依赖系统旧 `tfllm` 命令支持新参数。
模型使用硬链接保存到该目录，不会再次复制数 GB 的权重。

脚本的完整服务命令为：

```sh
/root/tfllm-breeze-demo-20261120/bin/tfllm serve \
  /root/tfllm-breeze-demo-20261120/models/breeze-bb-dd-q4.gguf \
  --task tts --backend cpu \
  --threads 24 --tts-text-threads 24 --tts-backbone-threads 24 \
  --tts-depth-threads 24 --tts-vocoder-threads 12 \
  --tts-cpu-repack on --tts-backbone-repack on \
  --tts-dialogue --tts-pipeline-frames 2 \
  --tts-lookahead 0 --tts-startup-buffer-ms 0 \
  --cfg-scale 1 --seed 42 --max-tokens 750 \
  --instruction '年轻女性，声音清晰自然，语气亲切。' \
  --host 0.0.0.0 --port 18120 \
  --served-model-name breeze-dialogue-q4 --max-pending-requests 4
```

完整 SDK 更新后，可将命令前两行替换为自己的 `tfllm serve /models/breeze-bb-dd-q4.gguf`。
`--max-tokens 750` 是每个自然片段的帧数上限，最多约 60 秒；长文仍自动分段。
多个客户端同时请求仍会排队；如要隔离访问，可沿用服务的 `--api-key`，在页面「连接设置」填写。
静态页面公开可加载，模型 API 和健康接口仍检查所配置的密钥；密钥不写入浏览器持久存储。

页面显示点击到首 PCM、首帧排程、RTF、已接收/已播放时长和排程断粮次数。
首帧排程不等于真实扬声器发声时刻，浏览器、声卡和蓝牙耳机还可能增加输出延迟。
播放器 `20261120.2` 在多轮之间复用一个 AudioContext，仅在离开页面时关闭，
避免每句话重新打开音频设备。接收 PCM 不再等待 `AudioContext.resume()`；
「首 PCM」记录实际读取到样本的时间，设备等待只体现在设备就绪和排程延迟中。
页面「延迟明细」另列服务端首 PCM（含排队）、浏览器响应头和音频设备就绪时间。
服务返回 `X-TTS-First-PCM-Ms` / `X-TTS-Request-ID`，并在日志记录 `TTS_TIMING`，便于区分模型、排队和浏览器等待。
本次 WebKit 连续四轮回归首 PCM 为 403、355、354、357 ms，均无断粮，四轮只调用一次设备 resume、未逐轮关闭。
人工注入 3 秒设备就绪延迟时，新版分别显示首 PCM 308 ms、设备就绪 3007 ms、首帧排程 3010 ms，
不再把设备等待混入首 PCM。原生 Safari 的具体设备等待尚未在自动化环境稳定复现；
现场若仍出现秒级延迟，应以新版「延迟明细」和对应服务日志判断，不能只凭一个总数归因。
播放器使用 24 kHz `AudioBufferSourceNode`，由 Web Audio 适配设备采样率，普通局域网 HTTP 也能使用，
不依赖仅在安全上下文中可用的 AudioWorklet。

源码为 `python/tfllm_cli/tts_web.py`，随现有 Python SDK 安装流程一起发布。
浏览器 PCM 拆包、播放排程、断粮、末尾排空及取消测试位于 `tests/breeze_player_test.mjs`。

## 分句前瞻与启动缓冲

`--tts-lookahead 2/4` 在单个长文本请求内合批生成独立段落，再按原文顺序输出。
首段作为公共声音参考；已有参考音频时直接复用。`--tts-lookahead 1` 使用同样分句的串行对照，
默认 `0` 沿用原始生成流程。HTTP 多用户请求仍排队，本选项不改变 `max_sequences=1`。

`--tts-segment-chars` 和 `--tts-first-segment-chars` 控制自然边界的加权分句预算，
非 ASCII 字符按 3 计，默认 120/60。`--tts-startup-buffer-ms` 可先积累指定长度的音频再输出首块，
默认 0；积累期间推理继续。音频短于门槛时正常在结束时输出。

长文缓冲播放的历史实验参数为 `--tts-lookahead 2 --tts-segment-chars 40
--tts-first-segment-chars 60 --tts-startup-buffer-ms 3000 --tts-cpu-repack on`。
两次长文本 HTTP 实测均用约 59 秒合成 70.4 秒音频，首 PCM 约 3.5 秒，之后无播放缺口。
更高 batch 的总吞吐更好，但最前一段可能更慢，需结合缓冲和分句选择。
这组 3 秒启动缓冲参数不用于低延迟对话验收。
完整对照、试听与复现命令见 [分句前瞻实测](BREEZE_TTS_LOOKAHEAD_20261118.md)。

## HF 转换输出

转换先收集 metadata，再逐张量写入同一临时输出文件，不缓存整个模型，也不另存一份
全模型 F16 中间文件。完成后原子发布到 `--cache-dir/breeze/<key>/model.gguf`，
同目录的 `breeze.json` 记录策略。缓存键包含源文件身份、转换实现及量化选项；
复用缓存不会改写原始权重。直接打开已有 GGUF 时不重新量化文件。

也可独立导出：

```sh
python TFLLM/adapters/breeze/convert.py /models/Breeze-TTS-2 \
  --dtype q8_0 --output breeze-q8.gguf
```

## NPU 执行范围与精度

默认 `--npu-stages te,bb` 接管文本编码器和主干的静态 Linear，包含主干逐帧 decode。
`--npu-stages te,bb,dd` 可进一步接管深度解码矩阵；`codec` 可用于声码器/参考编码器的
Linear 实验。阶段名必须来自 `te,bb,dd,codec`。

接管矩阵会按 GGUF 实际编码解码一次，准备成 TFLLM 逐行对称 UINT8，执行 W8A8，
输入和输出使用 FP32 接口。**这是一次额外重量化，不是原 Q8_0 block 的零复制执行。**
每个模型复用已准备的静态权重；每次图执行复用有界命令和工作区。
模型持有跨请求的深度图及声码器实例池，各请求重置音频/KV 状态。Embedding、Norm、
非线性、Attention 和卷积目前继续由 ggml CPU 执行，F32 深度输出头也保留 CPU 路径。
深度矩阵默认留在原始 ggml 路径，启用 `dd` 后需要特别检查长音频的误差累积。

上游深度解码的 15 步融合图及其 replay、CFG 分支隔离、每帧 KV 重置、声码器卷积历史和
滑窗 KV 都保留。当前一个 engine 串行处理请求；HTTP 并发请求进入有界等待队列，
尚未接入上游跨请求合批调度器。上游 GPU 性能数据不能用作 NPU40T 性能结论。

### 导入时的激活格式

新 HF 导入默认沿用原来的 FP32 Transformer KV。显式传入 `--tts-kv-cache-type fp16` 时，新导出的 GGUF 会写入 `tfllm.breeze.kv_cache_dtype=fp16`，运行时据此以 FP16 分配主干、深度解码及声码器 Transformer 的 K/V。独立转换器的对应参数是 `--kv-cache-dtype fp16`。两种导入策略使用独立缓存。

直接加载 GGUF 或已导入的缓存时，运行时沿用 GGUF 声明的格式。此前带 FP16 标记的包仍用 FP16。从 HF 源目录按默认参数导入可得到 FP32 KV 版本。`activation_contract.kv_cache` 在引擎信息中报告实际缓存格式。权重编码仍由单独的导入选项控制。

## AArch64 执行设置

同机实测中，NPU 的多行 prefill 与逐帧 decode 适合不同的执行设置。可显式让
主干 decode 保留 CPU，NPU 仍接管文本编码和主干多行 prefill：

```sh
tfllm speak /models/breeze-q8.gguf --backend npu --npu-stages te,bb \
  --threads 24 --tts-text-threads 4 --tts-vocoder-threads 32 \
  --tts-backbone-decode cpu --tts-cpu-repack off \
  --text '你好，这是语音合成测试。' --output hello.wav
```

`--tts-backbone-decode` 默认 `npu`，选择 `cpu` 时 CFG 两行 decode 以及单行主干
输出头也留在 CPU。`--tts-text-threads`、`--tts-backbone-threads`、
`--tts-depth-threads`、`--tts-vocoder-threads` 均默认跟随 `--threads`。
这些数值是此开发机的对照设置，不代表所有 AArch64 设备的最优线程数。

默认合并相同输入的 NPU QKV 和 gate/up 投影；可用 `--tts-projection-fusion off`
关闭。CPU 声码器的静态卷积矩阵在加载时预排布，约增加 106.9 MB 内存。
Linux CPU 权重分配会请求透明大页，不更改系统配置。`--tts-cpu-repack auto/on/off`
控制 DD Q4/Q8 的 CPU 布局；auto 仅在支持的 ARM DOTPROD 后端且 DD 线程少于 16 时
启用，因为此板高线程数下没有测得收益。NPU DD 始终使用原编码来源准备其权重。
CPU backend 在启动时创建可复用的线程池，各阶段按自己的线程数执行，闲置线程睡眠。

CPU 优化对照的热 RTF 从 2.102 降到 1.662–1.664，PCM 逐字节一致；已部署的
NPU prefill + CPU decode 服务，热 HTTP PCM RTF 为 1.672–1.673，首 PCM 约 258 ms。
**仍未达到 RTF < 1，流式持续供给也未通过。** 数值基线、重复测量、限制与未启用的实验见
[优化进度](BREEZE_TTS_OPTIMIZATION_20261117.md)。
当前算法各阶段的矩阵运算量、逻辑访存/带宽需求、热态耗时与实时预算见
[算力、访存与耗时清单](BREEZE_TTS_COST_BREAKDOWN_20261117.md)。
开发机 DDR 配置、cache/NoC 可见信息及带宽上限修正见
[2026-11-18 硬件核对](BREEZE_TTS_HARDWARE_20261118.md)。
CPU memcpy 与 8 核 NPU eltwise 的单独/并发实测见
[CPU/NPU 带宽对照](BREEZE_TTS_CPU_NPU_BANDWIDTH_20261118.md)。

## HTTP 与统计

```sh
tfllm serve /models/breeze-tts-2-q8_0.gguf --task tts \
  --served-model-name breeze --host 127.0.0.1 --port 8118

curl http://127.0.0.1:8118/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"你好。","instructions":"温柔自然的女声","response_format":"wav"}' \
  --output hello.wav
```

`response_format=pcm` 使用 HTTP chunked streaming，内容是单声道 24 kHz PCM16LE。
支持 `voice=breeze/default`，音色描述用 `instructions`，采样参数包括 `cfg_scale`、
`temperature`、`top_k`、`top_p`、`seed`、`max_tokens`。`/health` 和 `/v1/models`
可查询状态。沿用 `--api-key`；队列长度取 `--max-pending-requests`。
HTTP 不接受服务器本地参考音频路径，参考音频克隆使用本地 `speak` 命令。

CLI 每次请求输出 `TFLLM_TTS_REQUEST` JSON，包含首音频时间、文本编码、参考编码、
prefill、主干、深度、声码器耗时、帧数、时长及 NPU Linear 调用数。

```sh
tfllm_profile speak /models/breeze-tts-2-q8_0.gguf \
  --text '你好。' --output hello.wav --profile /tmp/breeze-profile
```

profile 版输出 CSV/JSONL；记录请求及接管 Linear/NPU 的算子跨度，阶段总耗时仍在 JSON
统计中。CPU ggml 各节点目前没有独立 trace。普通版不启用 profile。

## 验证边界

```sh
cmake -S TFLLM -B build/tfllm-tts-test -DCMAKE_BUILD_TYPE=Release \
  -DTFLLM_WITH_BREEZE=ON -DTFLLM_BUILD_TESTS=OFF -DTFLLM_BREEZE_BUILD_TESTS=ON
cmake --build build/tfllm-tts-test -j4
ctest --test-dir build/tfllm-tts-test -R '^tfllm-breeze-' --output-on-failure
```

独立 Breeze 测试开关允许在其余可选 fixture 不完整时验证本模块。
HF/端到端测试需 NumPy 与固定版本 gguf-py；不下载真实模型。
测试覆盖 BF16/F32 到 Q4/Q8、F32 敏感张量、Gemma Norm 偏移、分阶段精度覆盖、源快照不变、
缓存复用、四阶段生成、参考音频、CFG、取消及恢复、HTTP WAV/PCM、profile、截断文件、
图 replay 和流式声码器。桥接还与独立 ggml 输出比较，并通过注入 SDK 验证 NPU 调度、
量化、权重复用和错误传播。GPU embedding 对照在没有 GPU 后端时明确跳过。

2026-11-17 另已下载并校验 `xuran4502/Breeze-TTS-2.cpp` 的真实 Q8 文件
（3,568,844,480 字节，SHA-256
`a02bcc4b69b0601032727f8040c4942149b1b73aa0f69022fe5aaa6a8f0ef879`），
在本机 4 线程 CPU 路径完成英文、中文、中文 CFG=3 三条合成，分别输出
2.88、2.00、2.16 秒 WAV。长度、非静音、有限值及格式检查通过。
原始统计与音频见 [本机验证记录](artifacts/breeze-native-20261117/report.json)。

真实文件检查还确认：decoder metadata 的 `codebook_dim=512` 并不是 RVQ 码本的宽度；
码本实际为 256 维，投影到 512 维。加载器按投影张量检查码本形状，回归 fixture 也覆盖了
配置字段与实际 RVQ 宽度不同的情况。

上述本机验证未做听感/ASR 可懂度评分或长音频稳定性验收；后续板端性能记录如下。
同日，开发机已从 ModelScope 完整 HF 检查点导出 583 个 Q8_0、578 个 F32 张量，
并在 40 核 Cortex-A77 上完成 `te,bb` NPU 路径合成：2.64 秒音频耗时 19.928 秒，
首音频 7.705 秒。首次请求包含 NPU 权重准备，最初 trace 因 10 万事件上限截断。
随后在开发机常驻服务复测，50 万上限的四条 trace 均未丢事件；普通构建热请求
合成同一段 2.64 秒音频耗时 12.30–12.64 秒，客户端流式首 PCM 为 0.55–0.64 秒。
七次合成的 PCM 完全一致，当前热态仍非实时生成。
详见 [板端 profile 与服务记录](BREEZE_TTS_A77_PROFILE_20261117.md)。

同板进一步将 CPU 线程调整到 16，普通服务热请求耗时降至 7.23–7.25 秒，RTF 约 2.74，
客户端流式首 PCM 约 0.33 秒，输出 PCM 与 4 线程一致。深度解码和主干 decode 合计
仍占约 83%，距离 RTF < 1 还需改进核心执行路径。
线程微测、分块到达和优化预算见 [实时合成分析](BREEZE_TTS_REALTIME_ANALYSIS_20261117.md)。
这些是较早的基线；最新部署、持久线程池和 HTTP 实测见
[优化进度](BREEZE_TTS_OPTIMIZATION_20261117.md)。

2026-11-18 按用户选择实测 Q4：固定输入 DD 85.76 → 47.62 ms/帧，约 1.80 倍；
BB + DD Q4 的 CPU 短句平均 RTF 1.147，中文长句平均 1.092，仍未实时。
量化开关、音质对照、试听文件与复现命令见 [Q4 decode 实测](BREEZE_TTS_Q4_DECODE_20261118.md)。

源码参考：

- [Breeze-TTS-2.cpp，固定提交 155e608](https://github.com/HoppouAI/Breeze-TTS-2.cpp/tree/155e60818433ea6322367aff8f8436ba790f6fbe)
- [原始模型](https://huggingface.co/BreezeBlue/Breeze-TTS-2)
- [官方 PyTorch 推理，核对提交 a43d19e](https://github.com/breezeblue-ai/breeze-tts/tree/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21)

第三方代码为 Apache-2.0；模型权重和自部署输出的授权沿用原模型许可证。
