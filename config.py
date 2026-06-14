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
"""

# YOLO TensorRT engine 或 pt 模型路径
MODEL_PATH = "PATH_TO_MODEL_ENGINE"

# 输入视频路径
VIDEO_PATH = "PATH_TO_JETSON_HOME/Videos/Embedded Net DVR_218.22.27.78_20_20161011071726_20161011075238_1477317081790.mp4"

# 输出视频路径
OUTPUT_PATH = "PATH_TO_JETSON_HOME/output/IMG_3692_output_intersection.mp4"

# 窗口名称
WINDOW_NAME = "Intersection Traffic Counter"

# 是否显示 OpenCV 窗口
SHOW_WINDOW = True

# 是否保存输出视频
SAVE_VIDEO = False

# 只统计车辆类别
# COCO:
# 0 = person
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
TARGET_CLASS_IDS = {2, 3, 5, 7}

# 如果你暂时还想测试 person，可以改成：
# TARGET_CLASS_IDS = {0}

# 最近事件保留时间，单位：秒
EVENT_KEEP_SECONDS = 60.0

# 点到计数线的有效距离容差，单位：像素
LINE_TOLERANCE = 50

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
        "start": (400, 100),
        "end": (900, 100),
        "group": "north_south",
    },
    {
        "line_id": "south_to_north",
        "name": "南往北",
        "start": (400, 600),
        "end": (900, 600),
        "group": "north_south",
    },
    {
        "line_id": "east_to_west",
        "name": "东往西",
        "start": (900, 150),
        "end": (900, 650),
        "group": "east_west",
    },
    {
        "line_id": "west_to_east",
        "name": "西往东",
        "start": (350, 150),
        "end": (350, 650),
        "group": "east_west",
    },
]
