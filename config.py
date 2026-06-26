# config.py

"""
项目配置文件。

这里集中管理：
1. 模型路径
2. 视频路径
3. 输出路径
4. 车辆类别 ID
5. 计数线配置
6. 最近事件保留时间
7. 越线检测容差

所有敏感信息和本地路径统一在 .env 文件中配置。
"""

import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# YOLO TensorRT engine 或 pt 模型路径
MODEL_PATH = os.getenv("MODEL_PATH")

# 输入视频路径
VIDEO_PATH = os.getenv("VIDEO_PATH")

# 输出视频路径
OUTPUT_PATH = os.getenv("OUTPUT_PATH")

# 窗口名称
WINDOW_NAME = "Intersection Traffic Counter"

# 是否显示 OpenCV 窗口
SHOW_WINDOW = True

# 是否保存输出视频
SAVE_VIDEO = False

# 是否在控制台显示 YOLO 每帧推理信息
SHOW_INFERENCE_INFO = True

# 是否统计整个视频处理的总耗时（从第一帧到最后一帧）
BENCHMARK_TOTAL_TIME = True

# 调试信息显示控制
SHOW_CENTER = True
SHOW_TRACK_ID = False
SHOW_SIDE = False

# 只统计车辆类别
# COCO:
# 0 = person
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
# TARGET_CLASS_IDS = {2, 3, 5, 7}

# 如果你暂时还想测试 person，可以改成：
TARGET_CLASS_IDS = {0}

# 最近事件保留时间，单位：秒
EVENT_KEEP_SECONDS = 120.0

# 点到计数线的有效距离容差，单位：像素
LINE_TOLERANCE = 50

# ROI（Region of Interest）感兴趣区域配置
# 设为 None 则不裁剪，使用完整画面
# 格式：(x1, y1, x2, y2)，其中 (x1, y1) 为左上角，(x2, y2) 为右下角
# 裁剪后，YOLO 只在 ROI 区域内检测，计数线坐标需基于 ROI 区域设置
ROI = (639, 263, 1500, 850)
# ROI 示例：
# ROI = (639, 263, 1500, 850)

# 计数线配置
#
# 注意：
# start/end 是图像坐标。
# 图像坐标系：
# x 向右增大
# y 向下增大
#
# group 用来汇总：
# north_south 表示南北向总流量
# east_west 表示东西向总流量
#
# line_id 用来区分具体是哪一条线。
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
