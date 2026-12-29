# tfsmi 和 tfsmbios · NPU40T 节点监控与板级信息

两个程序都只依赖 Python 3.8+ 标准库。以下命令在 `Driver/driver` 或独立包解压目录中执行。

## 安装和更新

运行 `sudo ./install_tools.sh` 用项目版本覆盖 `/usr/local/bin/tfsmi` 和 `/usr/local/bin/tfsmbios`，无需重载驱动。构建驱动和执行 `insmodTFDriver.sh insmod` 时都会自动安装这两个工具，包括驱动已加载的情况。

## tfsmbios 板级信息

```sh
sudo ./tfsmbios                     # 板卡、BIOS、内存、时钟、媒体、传感器、ECC
sudo ./tfsmbios --json              # 单次 JSON 输出
sudo ./tfsmbios --format prometheus # 供 Prometheus 文本采集器读取
sudo ./tfsmbios --read-only         # 不启动温度和电压转换
sudo ./tfsmbios --firmware-only     # 仅读 Linux 固件接口，不打开 /dev/mem
```

- `tfsmbios` 独立运行，不需要加载 tfacc2。主板和 BIOS 来自 `/sys/class/dmi/id`，处理器和 DIMM 来自 `/sys/firmware/dmi/tables/DMI` 的 SMBIOS 类型 4 和 17。CPU 数量取操作系统在线 CPU 数。无需安装 dmidecode。
- 仅在识别出 ThinkForce 7140 的小端 AArch64 节点上访问固定硬件寄存器。芯片数量和跨芯片地址步长与驱动的 `readSocketInfo()` 一致。按芯片列出 CPU、DSU、CMN、DDR、四对 TFACC 时钟及四通道 ECC 状态，媒体和传感器显示芯片 0 的数据。PLL 读值表示配置频率，DDR 采用 MT/s。ECC 状态为寄存器状态位，不能当作错误次数。程序不读取错误数据内容、不清除 ECC 记录。
- 默认采集温度和电压时，程序通过 `/run/tfsmbios.lock` 互斥，只对四个传感器页建立可写映射。每次转换最多等待约 200 ms，结束或超时后恢复控制和采样周期。忙碌的传感器会跳过。严格只读巡检可使用 `--read-only`。不要为 HTTP 采集服务放宽 `/dev/mem` 权限。
- 数据不完整时保留可用字段并返回退出码 1，JSON 中查看 `warnings`，文本指标中查看 `tfsmbios_up`。只需要固件数据时可显式选择 `--firmware-only`。
- 需要云端采集时，可将 `--format prometheus` 的输出写入 node_exporter 的 textfile 目录。建议先写同目录临时文件，再重命名为 `tfsmbios.prom`。这些 `tfsmbios_*` 指标和下方常驻服务的 `tfsmi_*` 指标分别采集。

## tfsmi 运行监控

在装有 tfacc2 的 Linux ARM64 宿主机上运行。采集整台机器的物理核，忽略推理进程的 `TF_VISIBLE_DEVICES`。每个节点运行一个采集器即可。

```sh
sudo ./tfsmi                           # 采集 1 秒，显示一次
sudo ./tfsmi -l -i 2                   # 每个窗口 2 秒，Ctrl+C 退出
sudo ./tfsmi --details                 # 查看 Lock15s、Pending、分方向带宽等明细
sudo ./tfsmi --json -c 3               # 3 行独立 JSON
sudo ./tfsmi --format prometheus       # 单次文本输出
sudo ./tfsmi --listen                  # 默认仅监听 127.0.0.1:9835
```

`-i` 的范围为 0.1–300 秒。队列默认约每 5 ms 读一次，并加入 ±10% 抖动以减轻与周期性任务同步的问题。`--poll-ms` 可设为 1–100，调小会增加 MMIO 访问。短窗口要同时看样本数。

### 如何看利用率

默认表格第一行给出整机 `NPU-Util~`。每片显示本窗口有过活动的核数、Full 和 Lite 各自的平均利用率、估算读写总带宽和内存池用量。逐核行显示状态、百分比、条形图、估算带宽和窗口结束时观察到的持有者 PID（TGID）。同一进程能持有多个核，一个窗口内也可能多次换进程。

| 读数 | 含义 |
|---|---|
| NPU-Util~ | 队列 0 中有任务尚未确认完成的样本数除以总样本数。尾指针非零，且命令头或结果确认头与尾指针不同，即计入一次。 |
| RUNNING | 窗口内采到过未完成任务，或观察到新的队列进度。即使窗口结束时任务已经完成，仍保留 RUNNING。 |
| burst | 观察到队列变化，但没有一次采中任务执行期。只能确认发生过活动，无法测出持续时间。 |
| RESERVED | 采样结束时有持有者，本窗口没看到该核执行任务。相邻核共用缓存时常见。 |
| N/A | 无进度数据或存在告警。只要组内有核无法估算，该组平均值也显示 N/A。 |

例如 `Head/Tail/Result` 从 `207/207/207` 变为 `206/206/0` 再变为 `80/80/80`，三个样本的 Pending 均为零。第二次采样时结果尚未确认，因此 NPU-Util~ 为 33.3%。只采到首尾两个完成状态时显示 `RUNNING / burst`，不把整个采样间隔计为忙碌。仅换锁、复位清零或缓存控制器有流量都不足以判定运行。

百分比估算的是任务从提交到软件确认完成的时间占比，包含排队和软件确认延迟。它无法衡量 MAC 忙周期、实际 TOPS 或峰值算力达成率。整机、芯片和核类型按核等权平均。任务在两次采样间执行完毕且指针完全相同，仍可能漏采。查看短任务可用 `sudo ./tfsmi -l --poll-ms 1`，长期巡检优先用 `-l` 保留跨窗口停滞计时。

## 逐核停滞诊断

```sh
sudo ./tfsmi --health                    # 默认观察 5.25 秒
sudo ./tfsmi --health -l                 # 每秒刷新，跨窗口计时
sudo ./tfsmi --health --json
sudo ./tfsmi --health -l --suspect-seconds 3 --stall-seconds 10
```

每个核显示队列 0 的命令头 `Head`、尾 `Tail` 和软件已经确认的结果 `Result`。全局核号每片 8 个，片内 0–3 为 Full，4–7 为 Lite。监控不访问进程私有的结果内存。执行 `--health` 时，退出码 0 表示最后一次采样未发现异常，3 表示有异常或信息不足，读取失败返回 1。普通表格、JSON 和常驻采集也包含健康信息。

| State | 依据 | 处理建议 |
|---|---|---|
| IDLE | 未观察到任务活动或持有者 | 短任务可能落在采样间隙 |
| RESERVED | 观察到持锁，没有观察到任务活动 | 查看同对另一核 |
| RUNNING | 窗口内有未完成任务或看到队列变化 | 结合 NPU-Util~ 判断繁忙程度 |
| SUSPECT | 连续 2 秒未观察到进度 | 查看 Reason 和业务日志 |
| STALLED | 待取队列连续 5 秒无进度，或驱动锁存了 SDK 超时 | 确认任务、停止向受影响核对派发新任务 |
| QUARANTINED | 驱动隔离了整个核对 | 查看同对另一核及内核日志 |
| UNKNOWN | sysfs 只有 pending 位图 | 升级驱动后再判断 |

- `queue_head` 表示有待取命令且指针持续不变。长指令也可能超过阈值。仅凭采样得出的 STALLED 不能证明硬件永久失效。
- `result_ack` 表示指令已取完，软件还没有确认结果。进程被调度出去、退出或硬件卡住都可能出现这种现象。单靠此信号最多标记 SUSPECT。
- `sdk_timeout` 来自本仓库重新编译的 NPU40T 运行时。阻塞式 `WaitForHandle` 等待 5 秒后再次检查结果，仍未完成时向驱动上报。驱动核对持有者及命令目标，锁存超时核并拒绝该核对后续的 `TF_APP_LOCK`。兄弟核显示 `pair_fault`，已有任务不会被强制终止。仅轮询 `RuntimeIsFinished` 的异步调用仍依赖被动采样。缓存维护失败也会隔离核对。隔离可能导致同片需要回收缓存的分配请求失败。
- 被动计时从本次进程首次观察到无进度开始。命令或结果指针变化、驱动报告换租或复位、采样间隔超过 0.5 秒会重新计时。单次 `--health` 默认观察到停滞阈值后再留 0.25 秒，手动指定较短的 `-i` 可能看不到告警。调整被动阈值不改变 SDK 的超时。锁存时间包含 SDK 已等待的时间，持续到维护复位成功或模块重新加载。

## 离线软复位和自检

需要加载带 `tfsmi/progress`、`reset`、`self_test` 的本仓库驱动，并在宿主机具备 `CAP_SYS_ADMIN`。只更新脚本不会替换内存中已加载的模块。`insmodTFDriver.sh insmod` 发现已加载模块时只更新工具和辅助程序。应在维护窗口构建并加载新模块，重新编译使用该 SDK 的业务才能上报阻塞等待超时。

1. 暂停节点上的新任务，检查故障核对和对应进程。停止所有持有 `/dev/thinkforce0` 的客户端，包括 device 模式采集器。sysfs 采集器可以保留。
2. 预览操作范围。确认目标后，仅执行所需的维护命令。Full 和 Lite 都按共享缓存的相邻两核恢复，选择 2 或 3 都会操作 2、3。核号从 0 开始。监控模式下 `-c` 仍表示窗口数量。
3. 复位通过自检后驱动允许再次加锁。检查健康状态和实际推理结果，再恢复调度。

```sh
sudo ./tfsmi --reset -c 2 --dry-run    # 仅读取范围和客户端数
sudo ./tfsmi --reset --core 2          # 对 2、3 软复位并自检
sudo ./tfsmi --self-test -c 2          # 独立测试 2、3，不复位
sudo ./tfsmi --self-test               # 独立测试所有核对
sudo ./tfsmi --reset-all               # 仅在需要全节点维护时使用
```

内核在禁止新客户端进入的同一临界区内复查打开文件、核锁和缓存维护状态，忙时返回 `EBUSY`。独立自检会读版本、ID 和队列状态，执行缓存全量失效并等待 ACK。它会写缓存控制寄存器，不运行 MatMul。已隔离核对需要复位才能重新准入。复位还会清空队列并验证缓存初始化。任一核失败，保留整对隔离，查看 `dmesg`。全节点操作按核对顺序执行，首个错误即停止，已成功的核对保持生效。监控服务不会触发复位，管理命令也不会回退到旧的 chip 0 整体复位 ioctl。

## 接入云平台

```sh
curl -fsS http://127.0.0.1:9835/healthz
curl -sS http://127.0.0.1:9835/v1/health
curl -fsS http://127.0.0.1:9835/v1/status
curl -fsS http://127.0.0.1:9835/metrics
```

| GET 路径 | 内容 | 启动中、读取失败或数据过期 |
|---|---|---|
| `/metrics` | Prometheus 0.0.4 文本 | HTTP 200，仅发布 `tfsmi_up 0` |
| `/v1/status` | 节点、芯片、各核的最新 JSON 和累计量 | HTTP 503，`up=false` |
| `/v1/health` | 各核状态和原因，有可疑、停滞、隔离或未知时 HTTP 503 | HTTP 503 |
| `/healthz` | HTTP 200，`ok` | HTTP 503 |

`/healthz` 和 `tfsmi_up` 只反映采集器状态。云端应根据 `/v1/health` 的核列表或以下指标告警。所有 HTTP 接口仅用于读取。普通 JSON 的 `chips[].cores[].health` 包含同一套诊断字段。

`/v1/status` 和 `--json` 在整机、芯片和核三级提供 `estimated_utilization_ratio`（0–1）。整机和芯片有 `running_cores`，每片另有 `full_estimated_utilization_ratio` 和 `lite_estimated_utilization_ratio`。逐核 `queue_change_samples` 统计窗口内观察到队列或结果指针变化且当前尾指针非零的次数，无法换算成实际完成任务数。`burst` 对应 `health.state=RUNNING` 且观测比例为 0。无有效利用率时 JSON 为 null，Prometheus 省略相应比例。

HTTP 请求共享最近一次完成的采样，抓取不会触发硬件访问。首个窗口结束后就绪。过期阈值取 3 秒和 3 倍采样间隔中的较大者。驱动读取出错后每 2 秒重试。采集器重启或重新连接驱动时累计量重新开始。HTTP 与 JSON 不含 PID、命令行和物理地址。

如果需要常驻采集，按以下步骤安装或更新服务。

```sh
sudo ./install_tools.sh
sudo install -m 0644 ./tfsmi.service /etc/systemd/system/tfsmi.service
sudo systemctl daemon-reload
sudo systemctl enable tfsmi.service
sudo systemctl restart tfsmi.service
sudo systemctl status tfsmi.service
```

服务默认供同机采集代理抓取。以下配置加入该代理的 Prometheus 配置。跨主机访问可通过已有的认证代理转发，或使用 `--listen 管理网IPv4地址:9835` 并限制访问来源。内置 HTTP 未提供鉴权或 TLS。

```yaml
scrape_configs:
  - job_name: tfsmi
    scrape_interval: 15s
    static_configs:
      - targets: ['127.0.0.1:9835']
```

### 常用 PromQL

```promql
# 最新窗口估算利用率，分别按整机、芯片、单核显示百分比
100 * tfsmi_utilization_ratio
100 * tfsmi_chip_utilization_ratio
100 * tfsmi_core_utilization_ratio

# 有活动但执行期落在采样间隙的核
(tfsmi_core_running == 1) and (tfsmi_core_utilization_ratio == 0)

# 每个芯片近 5 分钟的平均队列活跃度，百分比
100 * avg by (job, instance, chip) (rate(tfsmi_core_queue_pending_samples_total[5m]))
  / on (job, instance) group_left rate(tfsmi_queue_samples_total[5m])

# 最新窗口，各芯片按方向汇总的 AXI 估算 GB/s
sum by (job, instance, chip, direction) (tfsmi_axi_estimated_bytes_per_second) / 1e9

# 近 5 分钟，按有效采样时长折算的 AXI 估算 GB/s
sum by (job, instance, chip, direction) (rate(tfsmi_axi_counts_total[5m]))
  / on (job, instance) group_left rate(tfsmi_axi_seconds_total[5m])
  * on (job, instance) group_left tfsmi_axi_bytes_per_count / 1e9

# 监测采集器离线、设备读失败或计数不连续
(up{job="tfsmi"} == 0) or (tfsmi_up == 0) or (increase(tfsmi_axi_invalid_windows_total[5m]) > 0)

# 按实例、芯片和核号定位异常
(tfsmi_core_healthy == 0) or (tfsmi_core_health_known == 0)
tfsmi_core_stall_seconds and (tfsmi_core_stalled == 1)
tfsmi_core_quarantined == 1
increase(tfsmi_core_reset_total[1h])
```

### 指标口径

- **Pending** 对应 `tfsmi_core_queue_pending_ratio`。SDK 在队列 0 发布命令。采样时尾指针非零且与头指针低 16 位不等，计为有待取命令。芯片和节点取各核算术平均。该值适合观察排队、空闲和核间不均衡。取完指令后仍可能在计算，停滞队列也可能一直有命令。短任务可能漏采，不能据此计算 MAC 忙周期或 TOPS。
- **Lock15s** 对应 `tfsmi_core_lock_ratio`。整机 `tfsmi_lock_ratio{window=~"15s|60s|300s"}` 的三个窗口分别按驱动千分值之和除以 `1000 × 有效核数` 计算。成对租用时，相邻核可长期持锁且队列为空。原版驱动 60/300 秒统计漏掉当前未满秒的持锁时间，本目录驱动已补齐。
- **Read~ / Write~** 来自每个缓存控制器 M0、M1 的 AXI R/W 计数差。原始速率为 `tfsmi_axi_counts_per_second{chip,core,direction}`。这里的 core 是控制器对应的全局核号，交织模式下会承载相邻核流量。只加总 M 端口，不叠加 P 端口或 AR/AW 请求计数。
- **带宽估算** 使用 `计数差 × --bytes-per-count / 实际单调时钟间隔`。默认 128 B/计数是本仓库部分对齐 MatMul 的经验值。例如 Workbench 的 `batch-20261022/cache-counters.jsonl.gz` 中，4096×4096×64、batch 1 的 U8 输出 262144 B 对应 2048 个写计数。部分 uncached 场景观测到 64 B/计数，读写和访问模式均会影响换算。驱动没有提供固定字节单位或 DDR 控制器字节计数。容量规划前应对本机负载标定，不能将估算作为物理 DDR 利用率或计费依据。
- **占比** 仅配置 `--peak-gbps` 后输出 `tfsmi_axi_estimated_bandwidth_ratio`。参数单位是每芯片读写共享的十进制 GB/s。例如 `sudo ./tfsmi --bytes-per-count 128 --peak-gbps 102.4`。该值按估算读写之和除以指定基准计算，允许超过 100%。不要将 102.4 用作所有机器的默认值。
- **有效性** 每个端口按 32 位无符号差值处理回绕，约每 250 ms 累加一次。遇到超过 1 秒的读数间隔、半量程以上跳变或整组非零变全零时，当前窗口的 AXI 数据显示 `N/A`、JSON `null` 和 `tfsmi_axi_valid 0`，累计量跳过该窗口。复位与自然回绕在部分情况下无法仅靠两个读数区分。
- **内存池** `tfsmi_memory_allocated_bytes`、`tfsmi_memory_capacity_bytes` 带 `chip`、`pool="reserved"` 或 `pool="hugepage"`。用量来自驱动分配游标，包含 SDK 预留空间和对齐空洞。它与张量净大小及带宽各有不同含义。
- **客户端** `tfsmi_clients` 是驱动的已打开 PID 槽数，上限 64，排除采集器本身。表格的 TGID 是当前所有者，兼容模式只能从 500 条循环历史尽力还原。`-` 表示未观察到持有者。所有读数都是分次采样。

## 驱动兼容性与维护

默认 `--source auto` 优先使用新版驱动的 `/sys/class/thinkforce_class/thinkforce0/tfsmi/`。其 `pending` 是队列位图，`progress` 逐核提供指针和故障信息，`axi` 按核提供四个计数，`status` 版本 1 提供持锁、客户和内存统计。只读属性权限 0440，维护属性权限 0200。指定 `--source sysfs` 可以确保常驻采集器不打开设备节点，不参与驱动最后用户清理。复位计数只统计本次模块加载后通过自检的显式维护复位。旧设备模式缺少隔离和复位计数，JSON 对应值为 null，Prometheus 不发布这些序列。

原版 0.9.1 无需升级即可运行。目录不存在时自动采用 `--source device`，使用 `O_RDONLY`、查询 ioctl 和每个寄存器区一页的 `PROT_READ` 映射。程序不申请 NPU 核锁、不分配设备内存、不写寄存器、不清计数。**旧版驱动仍会把这个文件描述符计入打开者**，会延后最后用户清理，且可能阻止 HugePage 清空或模块卸载。做这些维护前停止服务及手动运行的监控进程。旧驱动在最后用户关闭时可能重置 Lite 核和缓存。长期云端部署建议采用 sysfs。

```sh
sudo systemctl stop tfsmi.service
# 按节点现有流程完成维护
sudo systemctl start tfsmi.service
```

仓库根目录运行 `python3 -m unittest discover -s Test -p 'tfsm*_test.py' -v` 可进行两套工具的离线回归测试。
