import cv2
from cv2 import FONT_HERSHEY_SIMPLEX
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("PATH_TO_YOLO_MODEL_PT")

# Open the video file
video_path = "PATH_TO_INPUT_VIDEO"
cap = cv2.VideoCapture(video_path)

# Get the video frame size and frame rate
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define the codec and create a VideoWriter object to output the processed video
output_path = "PATH_TO_OUTPUT_VIDEO"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # You can use 'XVID' or 'mp4v' depending on your platform
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# 计数线的两个端点（将在首次运行时通过鼠标点击设置）
line_points = []  # 用于临时存储两次点击的坐标

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，用于通过点击来设置计数线的两个端点"""
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(line_points) < 2:
            line_points.append((x, y))
            # 点击时在控制台输出坐标
            point_name = "起点" if len(line_points) == 1 else "终点"
            print(f"计数线{point_name}: ({x}, {y})")

# 创建窗口并设置鼠标回调
cv2.namedWindow("YOLOv26n Tracking")
cv2.setMouseCallback("YOLOv26n Tracking", mouse_callback)

# 默认使用垂直中线作为计数线
line_start = (frame_width // 2, 50)
line_end = (frame_width // 2, frame_height - 50)

print("=== 操作说明 ===")
print("鼠标点击两个点来设置计数线")
print("按 'r' 重置计数线为默认位置")
print("按 's' 打印当前计数线坐标")
print("按 'q' 退出程序")

# 指定要统计的类别 ID
# COCO 预训练模型中：
# 0 = person, 1 = bicycle, 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
target_class_id = 0

# 保存每个（特定类型的）目标在上一帧和当前帧的所有检测信息（包括边界框坐标、类别ID、置信度等）
# 用于越线检测时追踪目标的运动轨迹和状态变化
# 字典结构：{track_id: detection_info}
#   - track_id: YOLO 跟踪算法分配的目标唯一ID（整数类型）
#   - detection_info: 字典，包含以下字段：
#       - 'class_id': 整数，COCO 数据集中的类别ID（0=person, 1=bicycle, 2=car, 3=motorcycle等）
#       - 'conf': 浮点数，检测置信度分数，范围 0-1，值越高表示模型越确信检测结果
#       - 'center': numpy数组，格式为 [x1, y1, x2, y2]，表示边界框的左上角和右下角坐标（像素值）
# 示例：
# {
#     1: {
#         'class_id': 0,
#         'conf': 0.92,
#         'center': (100, 200)
#     },
#     2: {
#         'class_id': 0,
#         'conf': 0.88,
#         'center': (100, 200)
#     }
# }
last_detections = {}
now_detections = {}

# 保存已经计数过的目标 ID
# 防止同一个目标越线后重复计数
counted_ids = set()

# 总计数
count = 0

def point_side(point, line_start, line_end):
    """
    判断一个点在有向直线的哪一侧。
    参数：
        point: 点坐标，例如 (320, 240)
        line_start: 直线起点，例如 (100, 300)
        line_end: 直线终点，例如 (800, 300)
    返回：
        > 0：点在直线的一侧
        < 0：点在直线的另一侧
        = 0：点刚好在直线上
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def is_point_in_line_range(point, line_start, line_end, tolerance=50):
    """
    判断点是否在线段的有效范围内。
    使用点到线段的垂直距离和投影位置来判断。

    参数：
        point: 要检查的点 (x, y)
        line_start: 线段起点 (x1, y1)
        line_end: 线段终点 (x2, y2)
        tolerance: 允许的最大垂直距离（像素），默认50

    返回：
        True: 点在线段有效范围内
        False: 点在线段有效范围外
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end

    # 线段向量
    dx = x2 - x1
    dy = y2 - y1

    # 线段长度的平方
    length_squared = dx * dx + dy * dy

    # 如果线段退化为一个点
    if length_squared == 0:
        dist = ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
        return dist <= tolerance

    # 计算点在线段上的投影参数 t
    # t = 0 表示投影在起点，t = 1 表示投影在终点
    t = ((px - x1) * dx + (py - y1) * dy) / length_squared

    # 投影点不在线段上（在延长线上）
    if t < 0 or t > 1:
        return False

    # 计算投影点坐标
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    # 计算点到投影点的距离（垂直距离）
    distance = ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5

    # 距离在容差范围内才认为有效
    return distance <= tolerance


def has_crossed_line(prev_point, curr_point, line_start, line_end):
    """
    判断目标是否从线段的一侧移动到了另一侧。
    参数：
        prev_point: 上一帧目标中心点
        curr_point: 当前帧目标中心点
        line_start: 线段起点
        line_end: 线段终点
    返回：
        True：越线了
        False：没有越线
    """
    # 先检查两个点是否都在线段的有效范围内
    if not is_point_in_line_range(prev_point, line_start, line_end) and \
            not is_point_in_line_range(curr_point, line_start, line_end):
        return False

    prev_side = point_side(prev_point, line_start, line_end)
    curr_side = point_side(curr_point, line_start, line_end)
    return prev_side * curr_side < 0


# 定义你的 ROI 坐标
roi_x1, roi_y1 = 639, 263
roi_x2, roi_y2 = 1500, 850

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if not success:
        break

    # frame = cv2.resize(frame, (640, 480))

    # 裁剪 ROI
    roi_frame = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    # 重新计算计数线坐标（基于当前帧的实际尺寸）
    current_height, current_width = frame.shape[:2]
    line_start_current = (current_width // 2, 50)
    line_end_current = (current_width // 2, current_height - 50)

    # 如果通过鼠标点击设置了新的计数线，使用新坐标
    if len(line_points) == 2:
        line_start_current = line_points[0]
        line_end_current = line_points[1]
    else:
        current_height, current_width = frame.shape[:2]
        line_start_current = (current_width // 2, 50)
        line_end_current = (current_width // 2, current_height - 50)

    # Run YOLO inference on the frame
    results = model.track(roi_frame, persist=True, imgsz=1024)
    result = results[0]

    # Visualize the results on the frame
    annotated_frame = result.plot()

    if result.boxes is None or result.boxes.xyxy is None or len(result.boxes.xyxy) == 0 or result.boxes.id is None:
        # 绘制计数线（绿色）和鼠标点击点（红色圆圈）
        cv2.line(annotated_frame, line_start_current, line_end_current, (0, 255, 0), 2)

        # 如果有鼠标点击点，画出来
        for pt in line_points:
            cv2.circle(annotated_frame, pt, 5, (0, 255, 255), -1)

        # 绘制count
        cv2.putText(annotated_frame,
                    f"Count: {count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                    )
        cv2.imshow("YOLOv26n Tracking", annotated_frame)

        while (True):
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q'):
                quit_flag = True
                break
            elif key == ord('r'):
                # 重置计数线，清除鼠标点击
                line_points.clear()
                counted_ids.clear()  # 需要同一个id目标测试不同计数线的时候需要重置计数
                print("计数线已重置为默认位置")
            elif key == ord('s'):
                # 打印当前计数线坐标，方便记录
                if len(line_points) == 2:
                    print(f"[ROI坐标系] 计数线坐标: line_start = {line_points[0]}, line_end = {line_points[1]}")
                    mapped_start = (line_points[0][0] + roi_x1, line_points[0][1] + roi_y1)
                    mapped_end = (line_points[1][0] + roi_x1, line_points[1][1] + roi_y1)
                    print(f"[原图坐标系] 计数线坐标: line_start = {mapped_start}, line_end = {mapped_end}")
                else:
                    print(f"当前使用默认计数线")
            else:
                break

    # 清除这一帧的所有数据
    now_detections.clear()

    # 获取所有数据
    xyxy = result.boxes.xyxy.cpu().numpy()  # 形状: (N, 4)
    track_ids = result.boxes.id.cpu().numpy()  # 形状: (N,)
    class_ids = result.boxes.cls.cpu().numpy()  # 形状: (N,)
    confs = result.boxes.conf.cpu().numpy()  # 形状: (N,)

    # 通过索引 i 同时访问第 i 个目标的所有信息
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i]
        track_id = int(track_ids[i]) if track_ids is not None else None
        class_id = int(class_ids[i])
        conf = confs[i]

        # 只保存person的目标数据
        if class_id != 2:
            continue

        # 计算目标的目标边界框的中心点
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # 保存当前帧的person类别的数据
        now_detections[track_id] = {
            'class_id': class_id, # 类别 ID，类型 int
            'conf': conf, # 检测置信度分数，类型 float
            'center': (center_x, center_y)
        }


    # 判断是否有类别为person的目标越过了计数线
    for track_id, detection in now_detections.items():
        # 跳过没有 ID 的目标
        if track_id not in last_detections or \
                track_id in counted_ids or \
                now_detections[track_id]['class_id'] != 2:
            continue
        # 获取目标在当前帧和上一帧的坐标
        prev_detection = last_detections[track_id]
        prev_center = prev_detection['center']
        curr_center = detection['center']
        if has_crossed_line(prev_center, curr_center, line_start_current, line_end_current):
            count += 1
            print(f"Count: {count}")
            counted_ids.add(track_id)
            cv2.putText(annotated_frame,
                        f"ID:{track_id} Counted",
                        (int(curr_center[0]), int(curr_center[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2)

    # 保存当前帧的目标数据
    last_detections = now_detections.copy()

    # 绘制计数线（绿色）和鼠标点击点（红色圆圈）
    cv2.line(annotated_frame, line_start_current, line_end_current, (0, 255, 0), 2)

    # 如果有鼠标点击点，画出来
    for pt in line_points:
        cv2.circle(annotated_frame, pt, 5, (0, 255, 255), -1)

    # 绘制count
    cv2.putText(annotated_frame,
                f"Count: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
                )

    # 遍历所有检测到的目标，显示调试信息
    for track_id, detection in now_detections.items():
        center = detection['center']

        cv2.circle(annotated_frame, center, 2, (0, 0, 255), -1)

        side_value = point_side(center, line_start_current, line_end_current)

        # 在目标中心点附近显示 side 值
        cv2.putText(annotated_frame,
                    f"ID:{track_id} Side:{side_value:.0f}",
                    (int(center[0]), int(center[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    1)

    cv2.imshow("YOLOv26n Tracking", annotated_frame)

    # Write the annotated frame to the output video file
    # out.write(annotated_frame)

    # key = cv2.waitKey(1) & 0xFF
    # if(key == ord('q')):
    #     break

    # 阻塞等待按键，按空格继续，按 q 退出

    quit_flag = False

    while(True):
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            quit_flag = True
            break
        elif key == ord('r'):
            # 重置计数线，清除鼠标点击
            line_points.clear()
            counted_ids.clear() # 需要同一个id目标测试不同计数线的时候需要重置计数
            print("计数线已重置为默认位置")
        elif key == ord('s'):
            # 打印当前计数线坐标，方便记录
            if len(line_points) == 2:
                print(f"[ROI坐标系] 计数线坐标: line_start = {line_points[0]}, line_end = {line_points[1]}")
                mapped_start = (line_points[0][0] + roi_x1, line_points[0][1] + roi_y1)
                mapped_end = (line_points[1][0] + roi_x1, line_points[1][1] + roi_y1)
                print(f"[原图坐标系] 计数线坐标: line_start = {mapped_start}, line_end = {mapped_end}")
            else:
                print(f"当前使用默认计数线")
        else:
            break

    if quit_flag:
        break

# Release the video capture and writer objects, and close the display window
cap.release()
out.release()
