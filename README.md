# CrossTrafficDetect

基于 YOLO 的十字路口车流识别与动态配时系统。程序在计算机端处理路口录像，通过车辆检测、目标跟踪和越线计数，统计南北与东西两个方向的近期车流，并可通过华为云 IoTDA 向实验信号灯提交下一周期的配时方案。

## 项目背景

当路口车流突然增加或两个方向的需求差异较大时，固定配时容易出现一侧排队、另一侧绿灯时间闲置。地感线圈能够检测车辆，但新装线圈通常涉及路面施工。本项目使用视频识别提取车流数据，再用 Webster 公式计算绿灯时长，验证从路口感知到信号灯执行的链路。

当前用公开发布的真实路口监控录像代替现场摄像头，用一套联网实验信号灯做联调。录像保留真实车辆运动，灯态与控制反馈来自实验设备。视频推理在本地完成，当前 IoTDA 链路交换配时命令和设备状态。

## 整体流程

```mermaid
flowchart LR
    A["路口监控录像"] --> B["OpenCV 解码与 ROI 裁剪"]
    B --> C["YOLO 车辆检测与目标跟踪"]
    C --> D["四条计数线与双方向车流汇总"]
    D --> E["Webster 绿灯配时"]
    E -->|"服务端 SDK 提交命令"| F["华为云 IoTDA"]
    F -->|"MQTT 下发"| G["WS63E 实验信号灯"]
    G -->|"上报相位、倒计时、模式与周期编号"| F
    F -->|"查询设备影子"| E
    F -->|"查询设备影子"| H["独立 Web 状态监测端"]
    D --> I["本地预览、日志与标注视频"]
```

CrossTrafficDetect 负责图中的视觉、统计与配时部分。WS63E 固件负责本地灯态和倒计时，独立 Web 项目通过设备影子读取信号灯状态。

## 快速开始

### 1. 准备环境

代码语法要求 Python 3.10 或更高版本，安装时按所用 PyTorch、Ultralytics 和硬件选择兼容版本。下面以 Windows PowerShell 的独立虚拟环境为例。

```powershell
Set-Location D:\project\CrossTrafficDetect
$venv = Join-Path $env:LOCALAPPDATA 'CrossTrafficDetect\venv'
python -m venv $venv
$py = Join-Path $venv 'Scripts\python.exe'
& $py -m pip install opencv-python python-dotenv ultralytics
```

使用 NVIDIA GPU 时，请先在虚拟环境中准备与显卡驱动匹配的 PyTorch 构建。复现实验的环境记录见 [模型评测复现指南](training/yolo26_comparison/docs/REPRODUCE.md)。使用 OpenCV 窗口时需要具备 GUI 支持的 OpenCV 安装。

仓库提供 [model/best.pt](model/best.pt)，首次试跑可以直接使用。也可在 `MODEL_PATH` 中指定兼容的 TensorRT `.engine`，并核对 GPU、TensorRT 环境和输入尺寸是否匹配。

### 2. 配置模型、视频和输出路径

没有本地 `.env` 时，先从模板复制。

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
New-Item -ItemType Directory -Path output -Force | Out-Null
```

编辑 `.env` 中以下三项。这个示例指向项目工作区中的 1920×1080 归档短片，也可以把 `VIDEO_PATH` 换成自己的本地录像。

```dotenv
MODEL_PATH=model/best.pt
VIDEO_PATH=training/yolo26_comparison/datasets/video_benchmark/traffic_clip.mp4
OUTPUT_PATH=output/traffic_annotated.mp4
```

绝对路径可用 `D:/videos/crossing.mp4` 这种写法。请给输入和输出设置不同路径。输出目录需要提前创建。

### 3. 运行离线检测和计数

在 [config.py](config.py) 中设置 `ENABLE_WEBSTER_TIMING = False`，并保留 `DATA_SOURCE = "video"`。离线运行只需模型与视频，无需配置云端凭据。

```powershell
& $py main.py
```

| 操作或输出 | 行为 |
| --- | --- |
| OpenCV 窗口 | 显示车辆框、ROI、计数线、累计与近期计数和最近越线事件 |
| `p` | 在终端打印累计计数、近期计数和近期事件数 |
| `r` | 清理计数、事件及计数器的轨迹历史。YOLO 跟踪器和预热时间戳继续沿用 |
| `q` | 退出视频处理 |
| 输出视频 | `SAVE_VIDEO = True` 时以 `mp4v` 写入 `OUTPUT_PATH`，保留输入画幅和读取到的帧率 |
| 结束日志 | 打印最终累计计数。启用 `BENCHMARK_TOTAL_TIME` 时还会打印处理帧数、平均 FPS 与各阶段耗时 |

无图形环境可将 `SHOW_WINDOW` 设为 `False`，程序会在读完视频后退出。如只需要终端统计，可同时关掉 `SAVE_VIDEO`。归档短片为 240 帧、25 FPS，时长约 9.6 秒，适合检查模型加载、画框、越线和文件输出。配时联调请使用能覆盖完整统计窗口的长视频。

## 检测和计数如何工作

- **裁剪和坐标还原。** 默认 ROI 为 `(639, 263, 1500, 850)`，对应 1920×1080 示例画面。OpenCV 裁剪出 861×587 区域后调用 `model.track(persist=True, imgsz=(640, 864))`，再把计数用的车辆框坐标映射回完整画面。`COUNTING_LINES` 始终用原图坐标，原点在左上角。
- **车型口径。** 当前业务配置 `TARGET_CLASS_IDS = {0}` 对应自训练模型的机动车类。更换权重时，按新模型的类别表调整该集合。采用 COCO 权重时，汽车、公交车、卡车分别是 `2`、`5`、`7`。
- **越线判断。** 程序比较同一跟踪 ID 在连续帧的框中心。当两点严格位于直线两侧，且至少一点投影落在线段范围内、到线段距离不超过 `LINE_TOLERANCE`（默认 50 像素）时产生事件。以 `(track_id, line_id)` 去重。线名用于分组，越线本身允许从任一侧穿过。
- **滚动统计。** 四条计数线的事件归入 `north_south`（南北）和 `east_west`（东西）。界面同时显示累计计数和最近 120 秒事件数。文件模式优先使用视频时间戳，取不到有效值时用帧编号与帧率估算。录像按程序处理速度逐帧读取。

更换机位或分辨率后，先从原始画面确定 ROI 和各进口道的计数线位置，检查车辆中心轨迹会穿过对应线段。临时设 `ROI = None` 可用全画面确认车辆是否能正常检测。`DATA_SOURCE` 只切换时间戳来源，实际输入仍由 `VIDEO_PATH` 传给 OpenCV。

## Webster 动态配时

配时线程从最近 120 秒内的两个方向计数分别估计小时流量。若窗口内南北 20 辆、东西 10 辆，折算流量分别为 600 和 300 辆/小时。每个方向用 `y = q / s` 计算流量比，其中 `q` 为估计小时流量，`s` 为饱和流量参数。令 `Y = y_ns + y_ew`，理论周期为 `C₀ = (1.5 × L + 5) / (1 − Y)`。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `EVENT_KEEP_SECONDS` | 120 秒 | 保留近期越线事件，决定配时数据的预热长度 |
| `SATURATION_FLOW_NS` / `SATURATION_FLOW_EW` | 各 5300 辆/小时 | 两方向饱和流量，按路口通行能力校准 |
| `LOSS_TIME` | 10 秒 | 当前实验灯两次黄灯与两次全红的合计时长 |
| `TIMING_CHECK_INTERVAL` | 1 秒 | 后台查询设备状态的等待间隔 |
| `TIMING_DISPATCH_PHASE` | `EW_GREEN` | 在东西绿灯阶段准备下一周期方案 |
| `TIMING_DISPATCH_MIN_REMAINING` / `TIMING_DISPATCH_MAX_REMAINING` | 10 / 20 秒 | 下发窗口，包含两个端点 |

当 `Y ≥ 1` 时，本周期跳过方案下发。其余情况先把理论周期限制在 60～150 秒，再按方向流量比分配绿灯。两方向均为零时平分。随后对每个方向应用 15 秒最小绿灯并向下取整，最终周期由两段绿灯加 `L` 重算，可能超出初始限制范围。以上述 600/300 辆每小时为例，默认参数给出南北 33 秒、东西 16 秒，最终周期为 59 秒。

## 华为云 IoTDA 与实验信号灯联调

在同一个虚拟环境补装 SDK。

```powershell
& $py -m pip install huaweicloudsdkcore huaweicloudsdkiotda
```

在 IoTDA 中建立产品模型并注册实验信号灯，确认设备已通过 MQTT 连接并上报 `Base` 服务属性，再填写本地 `.env`。凭据信息仅保存在本地环境配置中。

| 环境变量 | 填写内容 |
| --- | --- |
| `HUAWEICLOUD_SDK_AK` / `HUAWEICLOUD_SDK_SK` | 应用侧 API 调用凭据 |
| `IOTDA_PROJECT_ID` | 与目标区域对应的华为云项目 ID |
| `IOTDA_REGION_ID` | IoTDA 区域标识 |
| `IOTDA_ENDPOINT` | 对应 IoTDA 实例的应用侧接入地址 |
| `TRAFFIC_LIGHT_DEVICE_ID` | IoTDA 注册的实验信号灯设备 ID |

将 `ENABLE_WEBSTER_TIMING` 设为 `True`，用长视频运行 `main.py`。应用通过 SDK 读取 `Base` 服务的设备影子，其中 `current_phase` 是当前相位，`phase_remaining` 是剩余秒数，`run_mode` 是运行模式，`current_cycle_id` 是当前周期编号。

视频时间覆盖统计窗口后，当设备影子显示 `EW_GREEN` 且剩余 10～20 秒时，程序为当前周期计算并提交一次 `SetCycleTiming`。下面是命令参数示例，`current_cycle_id` 应取自设备当前上报值。

```json
{
  "phase1": "NS_GREEN",
  "duration1": 33,
  "phase2": "EW_GREEN",
  "duration2": 16,
  "current_cycle_id": 42
}
```

算法端在发送函数返回后标记本周期已处理。实验固件对周期编号进行匹配和去重，通过校验的方案在下一周期边界应用。联调时通过 IoTDA 命令响应查看设备是否接收，再查看下一周期的设备影子与实际灯态确认执行。

## 目录导航

| 文件或目录 | 作用 |
| --- | --- |
| [main.py](main.py) | 视频读取、YOLO 跟踪、画面输出和配时线程 |
| [config.py](config.py) / [.env.example](.env.example) | 业务开关、ROI、计数线和环境变量模板 |
| [detection.py](detection.py) / [counting_line.py](counting_line.py) / [geometry.py](geometry.py) | 检测对象、计数线及几何判断 |
| [intersection_counter.py](intersection_counter.py) | 越线事件、去重、累计及窗口计数 |
| [webster.py](webster.py) / [iot_client.py](iot_client.py) | 双相位配时计算、设备影子和命令接口 |
| [drawer.py](drawer.py) | 原画面上的计数信息、计数线和调试标注 |
| [extract_frames.py](extract_frames.py) / [demo/](demo/) | ROI 抽帧与单目标越线演示 |
| [training/yolo26_comparison/](training/yolo26_comparison/) | 模型微调、精度与速度实验归档 |
| [技术文档.md](技术文档.md) | 架构、算法、接口、数据格式和联调验收细节 |

## 归档实验

在同一路口、同一机位的 44 张测试图像、1895 个机动车标注框上，YOLO26n 微调后的 mAP50 为 **97.03%**，mAP50–95 为 **48.74%**。官方预训练 n 模型分别为 **63.88%** 和 **29.02%**。在 RTX 5070 Laptop 8 GB 上，微调模型以 FP32 处理 240 帧归档视频，解码、检测、跟踪及越线计数合计约 **41.3 FPS**。速度测试范围为本地视觉链路。车流计数准确率需要人工越线事件标注，配时对排队和延误的影响需要单独做对照试验。详见 [实验结果](training/yolo26_comparison/reports/RESULTS.md)。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 模型加载失败 | 检查 `MODEL_PATH` 是否存在。首次验证可用项目自带 `model/best.pt` |
| 能打开画面但没有计数 | 检查类别 ID、跟踪 ID、计数线坐标及车辆框中心是否实际穿越线段 |
| 预览正常但文件未保存 | 检查 `SAVE_VIDEO`、输出目录和写入权限，并查看终端的 VideoWriter 提示 |
| 能计数但云端没有命令 | 检查配时开关、SDK 与凭据、`Base` 属性、120 秒预热、东西绿灯触发窗口及 `Y` |
| IoTDA 已创建命令但灯态未更新 | 检查设备响应、周期编号及下一周期的运行模式和实际灯态 |

## 许可证

项目源码使用 MIT 许可证。录像、数据和模型权重的使用范围按各自来源的许可确认。[LICENSE](LICENSE)
