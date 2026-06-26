# config.py

"""
项目配置文件。

所有敏感信息和本地路径统一在 .env 文件中配置。
"""

import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()


# ============================================================
# 1. 路径配置（从 .env 读取）
# ============================================================

# YOLO TensorRT engine 或 pt 模型路径
MODEL_PATH = os.getenv("MODEL_PATH")

# 输入视频路径
VIDEO_PATH = os.getenv("VIDEO_PATH")

# 输出视频路径
OUTPUT_PATH = os.getenv("OUTPUT_PATH")


# ============================================================
# 2. 华为云 IoTDA 配置（从 .env 读取）
# ============================================================

# IoTDA 项目 ID
IOTDA_PROJECT_ID = os.getenv("IOTDA_PROJECT_ID")

# IoTDA 区域（如 cn-south-1）
IOTDA_REGION_ID = os.getenv("IOTDA_REGION_ID")

# IoTDA 终端地址
IOTDA_ENDPOINT = os.getenv("IOTDA_ENDPOINT")

# 红绿灯设备 ID
TRAFFIC_LIGHT_DEVICE_ID = os.getenv("TRAFFIC_LIGHT_DEVICE_ID")


# ============================================================
# 3. Webster 配时参数（从 .env 读取）
# ============================================================

# 南北向饱和流量（辆/小时）
SATURATION_FLOW_NS = float(os.getenv("SATURATION_FLOW_NS", "5300"))

# 东西向饱和流量（辆/小时）
SATURATION_FLOW_EW = float(os.getenv("SATURATION_FLOW_EW", "5300"))


# ============================================================
# 4. 窗口与显示配置
# ============================================================

# 窗口名称
WINDOW_NAME = "Intersection Traffic Counter"

# 是否显示 OpenCV 窗口
SHOW_WINDOW = True

# 是否保存输出视频
SAVE_VIDEO = False

# 是否在控制台显示 YOLO 每帧推理信息
SHOW_INFERENCE_INFO = False

# 是否统计整个视频处理的总耗时（从第一帧到最后一帧）
BENCHMARK_TOTAL_TIME = True


# ============================================================
# 5. 调试信息显示控制
# ============================================================

SHOW_CENTER = True
SHOW_TRACK_ID = False
SHOW_SIDE = False


# ============================================================
# 6. 检测参数
# ============================================================

# 只统计车辆类别
# COCO:
#   0 = person
#   1 = bicycle
#   2 = car
#   3 = motorcycle
#   5 = bus
#   7 = truck
# TARGET_CLASS_IDS = {2, 3, 5, 7}

# 使用自训练的best.pt模型，0 = car
TARGET_CLASS_IDS = {0}

# 最近事件保留时间，单位：秒
EVENT_KEEP_SECONDS = 120.0

# 点到计数线的有效距离容差，单位：像素
LINE_TOLERANCE = 50


# ============================================================
# 7. ROI 与计数线配置
# ============================================================

# ROI（Region of Interest）感兴趣区域配置
# 设为 None 则不裁剪，使用完整画面
# 格式：(x1, y1, x2, y2)，其中 (x1, y1) 为左上角，(x2, y2) 为右下角
# 裁剪后，YOLO 只在 ROI 区域内检测，计数线坐标需基于 ROI 区域设置
ROI = (639, 263, 1500, 850)

# 计数线配置
#
# 注意：
#   start/end 是图像坐标。
#   图像坐标系：
#     x 向右增大
#     y 向下增大
#
#   group 用来汇总：
#     north_south 表示南北向总流量
#     east_west 表示东西向总流量
#
#   line_id 用来区分具体是哪一条线。
#
# 下面坐标只是示例，你需要根据你的视频画面实际修改。
COUNTING_LINES = [
    {
        "line_id": "north_to_south",
        "name": "北往南",
        "start": (1257, 634),
        "end": (1084, 755),
        "group": "north_south",
    },
    {
        "line_id": "south_to_north",
        "name": "南往北",
        "start": (1081, 384),
        "end": (953, 454),
        "group": "north_south",
    },
    {
        "line_id": "east_to_west",
        "name": "东往西",
        "start": (796, 555),
        "end": (903, 645),
        "group": "east_west",
    },
    {
        "line_id": "west_to_east",
        "name": "西往东",
        "start": (1249, 447),
        "end": (1370, 525),
        "group": "east_west",
    },
]

# ============================================================
# 8. 配时决策参数
# ============================================================

# 是否启用 Webster 动态配时功能
ENABLE_WEBSTER_TIMING = True

# 数据源模式："video" 使用视频文件，"camera" 使用实时摄像头推流
# video  → 时间戳来自视频内部（CAP_PROP_POS_MSEC）
# camera → 时间戳来自系统时钟（time.time()）
DATA_SOURCE = "video"

# 每周期总损失时间（秒）
# 南北黄灯 3s + 全红 2s + 东西黄灯 3s + 全红 2s = 10s
LOSS_TIME = 10.0

# 配时决策线程轮询间隔（秒）
TIMING_CHECK_INTERVAL = 1.0

# 触发下发的 phase_remaining 下限（秒）
TIMING_DISPATCH_MIN_REMAINING = 10

# 触发下发的 phase_remaining 上限（秒）
TIMING_DISPATCH_MAX_REMAINING = 20

# 只在该相位期间触发配时下发（末尾相位）
TIMING_DISPATCH_PHASE = "EW_GREEN"
