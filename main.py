# main.py

import logging
import threading
import time

import cv2
from ultralytics import YOLO

import config
from detection import Detection
from counting_line import CountingLine
from intersection_counter import IntersectionTrafficCounter
from drawer import draw_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def build_counting_lines():
    """
    根据 config.py 中的 COUNTING_LINES 配置创建 CountingLine 对象列表。
    """

    lines = []

    for item in config.COUNTING_LINES:
        line = CountingLine(
            line_id=item["line_id"],
            name=item["name"],
            start=item["start"],
            end=item["end"],
            group=item["group"],
        )

        lines.append(line)

    return lines


def parse_yolo_result_to_detections(result, roi_offset=None):
    """
    将 YOLO tracking 的结果转换成项目内部统一使用的 Detection 列表。

    这里只保留 config.TARGET_CLASS_IDS 中指定的类别。

    参数：
        roi_offset:
            如果使用了 ROI 裁剪，传入 (x1, y1) 偏移量，
            将检测结果坐标映射回原图坐标系。
    """

    detections = []

    boxes = result.boxes

    # 如果没有检测框，直接返回空列表
    if boxes is None or len(boxes) == 0:
        return detections

    # 如果没有 track id，说明当前帧没有有效跟踪结果
    # model.track 正常情况下应该有 id，但偶尔第一帧或检测为空时可能没有
    if boxes.id is None:
        return detections

    xyxy = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy()
    confs = boxes.conf.cpu().numpy()

    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i]

        track_id = int(track_ids[i])
        class_id = int(class_ids[i])
        confidence = float(confs[i])

        # 只统计指定类别
        if class_id not in config.TARGET_CLASS_IDS:
            continue

        if roi_offset is not None:
            x1 += roi_offset[0]
            y1 += roi_offset[1]
            x2 += roi_offset[0]
            y2 += roi_offset[1]

        det = Detection.from_xyxy(
            track_id=track_id,
            class_id=class_id,
            confidence=confidence,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )

        detections.append(det)

    return detections


def timing_decision_thread(traffic_counter, stop_event):
    """
    配时决策后台线程。

    每秒查询红绿灯设备影子，判断下发窗口，
    调用 Webster 公式计算动态配时方案并下发。

    参数：
        traffic_counter: IntersectionTrafficCounter 实例，
                         用于读取最近 120s 车流量。
        stop_event:      threading.Event，主线程退出时通知本线程停止。
    """
    logger = logging.getLogger("timing")

    try:
        from iot_client import IotClient
        from webster import webster_calculate

        iot_client = IotClient()
    except Exception as e:
        logger.error("配时线程初始化失败: %s", e)
        return

    last_dispatched_cycle_id = -1

    logger.info("配时决策线程已启动")

    while not stop_event.is_set():
        try:
            shadow = iot_client.get_shadow()

            if shadow is None:
                logger.debug("设备影子查询失败，跳过本轮")
                time.sleep(config.TIMING_CHECK_INTERVAL)
                continue

            current_cycle_id = shadow.get("current_cycle_id")
            phase_remaining = shadow.get("phase_remaining")
            current_phase = shadow.get("current_phase")
            run_mode = shadow.get("run_mode")

            if current_cycle_id is None or phase_remaining is None:
                logger.debug("影子数据不完整，跳过本轮")
                time.sleep(config.TIMING_CHECK_INTERVAL)
                continue

            # 检测到新的信号周期时，重置已下发标记，允许本轮重新配时
            if current_cycle_id != last_dispatched_cycle_id:
                last_dispatched_cycle_id = -1

            # 数据预热未完成时跳过下发
            if not traffic_counter.is_data_ready():
                logger.debug("数据预热中，跳过下发")
                time.sleep(config.TIMING_CHECK_INTERVAL)
                continue

            if (
                config.TIMING_DISPATCH_MIN_REMAINING
                <= phase_remaining
                <= config.TIMING_DISPATCH_MAX_REMAINING
                and current_cycle_id != last_dispatched_cycle_id
                and current_phase == config.TIMING_DISPATCH_PHASE
            ):
                recent_counts = traffic_counter.get_recent_counts()
                q_ns = recent_counts.get("north_south", 0) / config.EVENT_KEEP_SECONDS * 3600.0
                q_ew = recent_counts.get("east_west", 0) / config.EVENT_KEEP_SECONDS * 3600.0

                result = webster_calculate(
                    q_ns=q_ns,
                    q_ew=q_ew,
                    s_ns=config.SATURATION_FLOW_NS,
                    s_ew=config.SATURATION_FLOW_EW,
                    L=config.LOSS_TIME,
                )

                if result is None:
                    logger.info(
                        "过饱和: q_ns=%.0f, q_ew=%.0f, Y>=1, 维持当前配时",
                        q_ns,
                        q_ew,
                    )
                    # 过饱和也标记本轮已处理，避免窗口期内重复计算
                    last_dispatched_cycle_id = current_cycle_id
                else:
                    green_ns = int(result["green_ns"])
                    green_ew = int(result["green_ew"])

                    logger.info(
                        "下发配时: cycle_id=%s, NS_GREEN=%ss, EW_GREEN=%ss "
                        "(q_ns=%.0f, q_ew=%.0f, 周期=%.1fs)",
                        current_cycle_id,
                        green_ns,
                        green_ew,
                        q_ns,
                        q_ew,
                        result["cycle_length"],
                    )

                    iot_client.send_set_cycle(
                        cycle_id=current_cycle_id,
                        phase1="NS_GREEN",
                        duration1=green_ns,
                        phase2="EW_GREEN",
                        duration2=green_ew,
                    )

                    last_dispatched_cycle_id = current_cycle_id
            else:
                logger.debug(
                    "不满足下发条件: cycle_id=%s, phase=%s, remaining=%s, last_dispatched=%s",
                    current_cycle_id,
                    current_phase,
                    phase_remaining,
                    last_dispatched_cycle_id,
                )

        except Exception as e:
            logger.warning("配时线程异常: %s", e)

        time.sleep(config.TIMING_CHECK_INTERVAL)

    logger.info("配时决策线程已退出")


def main():
    """
    主程序入口。
    """

    print("正在加载 YOLO 模型...")
    model = YOLO(config.MODEL_PATH)
    print("模型加载完成")

    print(f"正在打开视频: {config.VIDEO_PATH}")
    cap = cv2.VideoCapture(config.VIDEO_PATH)

    if not cap.isOpened():
        print(f"无法打开视频: {config.VIDEO_PATH}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    print(f"视频尺寸: {frame_width}x{frame_height}, FPS: {fps}")

    roi_offset = None
    roi_rect = None

    if config.ROI is not None:
        roi_x1, roi_y1, roi_x2, roi_y2 = config.ROI
        roi_rect = (roi_x1, roi_y1, roi_x2, roi_y2)
        roi_offset = (roi_x1, roi_y1)
        print(f"ROI 区域: ({roi_x1}, {roi_y1}) -> ({roi_x2}, {roi_y2})")
    else:
        print("未配置 ROI，使用完整画面")

    out = None

    if config.SAVE_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        out = cv2.VideoWriter(
            config.OUTPUT_PATH,
            fourcc,
            fps,
            (frame_width, frame_height),
        )

        if not out.isOpened():
            print(f"警告: 无法创建输出视频: {config.OUTPUT_PATH}")
            out = None
        else:
            print(f"输出视频: {config.OUTPUT_PATH}")

    # 创建四条计数线
    counting_lines = build_counting_lines()

    print("计数线配置:")
    for line in counting_lines:
        print(
            f"  {line.line_id}: "
            f"start={line.start}, end={line.end}, group={line.group}"
        )

    # 创建十字路口车流统计器
    traffic_counter = IntersectionTrafficCounter(
        counting_lines=counting_lines,
        event_keep_seconds=config.EVENT_KEEP_SECONDS,
        line_tolerance=config.LINE_TOLERANCE,
    )

    stop_event = threading.Event()
    timing_thread = None

    if config.ENABLE_WEBSTER_TIMING:
        timing_thread = threading.Thread(
            target=timing_decision_thread,
            args=(traffic_counter, stop_event),
            daemon=True,
            name="timing_decision",
        )
        timing_thread.start()

    if config.SHOW_WINDOW:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.WINDOW_NAME, frame_width, frame_height)

    print("开始处理视频...")
    print("按 q 退出")
    print("按 r 重置计数")
    print("按 p 打印当前计数")

    frame_index = 0

    if config.BENCHMARK_TOTAL_TIME:
        import time as time_module
        total_start_time = time_module.time()
        t_read = 0.0
        t_track = 0.0
        t_parse = 0.0
        t_draw = 0.0
        t_other = 0.0

    while cap.isOpened():
        if config.BENCHMARK_TOTAL_TIME:
            t0 = time.time()

        success, frame = cap.read()

        if not success:
            break

        if config.BENCHMARK_TOTAL_TIME:
            t1 = time.time()

        frame_index += 1

        # 根据数据源模式选择时间戳
        if config.DATA_SOURCE == "camera":
            timestamp = time.time()
        else:
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if timestamp <= 0:
                timestamp = frame_index / fps

        # 如果配置了 ROI，裁剪帧后送入 YOLO
        if roi_rect is not None:
            roi_x1, roi_y1, roi_x2, roi_y2 = roi_rect
            inference_frame = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        else:
            inference_frame = frame

        # YOLO tracking
        results = model.track(
            inference_frame,
            persist=True,
            verbose=config.SHOW_INFERENCE_INFO,
            imgsz = (640, 864)
        )

        result = results[0]

        if config.BENCHMARK_TOTAL_TIME:
            t2 = time.time()

        # 转换 YOLO 结果为 Detection 列表（坐标已映射回原图）
        detections = parse_yolo_result_to_detections(result, roi_offset=roi_offset)

        # 更新计数器
        new_events = traffic_counter.update(
            detections=detections,
            timestamp=timestamp,
        )

        if config.BENCHMARK_TOTAL_TIME:
            t3 = time.time()

        # 如果本帧发生了越线事件，在控制台打印
        for event in new_events:
            print(
                f"[{event.timestamp:.2f}s] "
                f"ID={event.track_id}, "
                f"line={event.line_id}, "
                f"group={event.group}, "
                f"center={event.center}"
            )

        if config.BENCHMARK_TOTAL_TIME:
            t4 = time.time()
            t_read += t1 - t0
            t_track += t2 - t1
            t_parse += t3 - t2
            t_other += t4 - t3

        # 只在需要显示或保存时才做绘制
        need_visualize = config.SHOW_WINDOW or config.SAVE_VIDEO

        if need_visualize:
            if roi_rect is not None:
                annotated_roi = result.plot()
                annotated_frame = frame.copy()
                roi_x1, roi_y1, roi_x2, roi_y2 = roi_rect
                annotated_frame[roi_y1:roi_y2, roi_x1:roi_x2] = annotated_roi
            else:
                annotated_frame = result.plot()

            total_counts = traffic_counter.get_total_counts()
            recent_counts = traffic_counter.get_recent_counts()
            recent_events = traffic_counter.get_recent_events()

            draw_all(
                frame=annotated_frame,
                counting_lines=counting_lines,
                detections=detections,
                total_counts=total_counts,
                recent_counts=recent_counts,
                new_events=new_events,
                recent_events=recent_events,
                show_center=config.SHOW_CENTER,
                show_id=config.SHOW_TRACK_ID,
                show_side=config.SHOW_SIDE,
                roi_rect=roi_rect,
                event_keep_seconds=config.EVENT_KEEP_SECONDS,
            )

            if config.SHOW_WINDOW:
                cv2.imshow(config.WINDOW_NAME, annotated_frame)

            if out is not None:
                out.write(annotated_frame)

        # 按键处理
        if config.SHOW_WINDOW:
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("用户退出")
                break

            elif key == ord("r"):
                traffic_counter.reset_counts()
                traffic_counter.reset_tracking_state()
                print("计数器已重置")

            elif key == ord("p"):
                print("当前累计计数:", traffic_counter.get_total_counts())
                print("最近计数:", traffic_counter.get_recent_counts())
                print("最近事件数量:", len(traffic_counter.get_recent_events()))

        if config.BENCHMARK_TOTAL_TIME:
            t_draw += time.time() - t4

    stop_event.set()

    if timing_thread is not None:
        timing_thread.join(timeout=3.0)

    cap.release()

    if out is not None:
        out.release()

    if config.SHOW_WINDOW:
        cv2.destroyAllWindows()

    if config.BENCHMARK_TOTAL_TIME:
        total_elapsed = time.time() - total_start_time
        print(f"总耗时: {total_elapsed:.2f}s, 共 {frame_index} 帧, 平均 {frame_index / total_elapsed:.1f} FPS")
        print(f"  视频读取: {t_read:.2f}s ({t_read/total_elapsed*100:.1f}%)")
        print(f"  YOLO推理: {t_track:.2f}s ({t_track/total_elapsed*100:.1f}%)")
        print(f"  解析计数: {t_parse:.2f}s ({t_parse/total_elapsed*100:.1f}%)")
        print(f"  绘图显示: {t_draw:.2f}s ({t_draw/total_elapsed*100:.1f}%)")
        print(f"  其他开销: {t_other:.2f}s ({t_other/total_elapsed*100:.1f}%)")

    print("处理完成")
    print("最终累计计数:", traffic_counter.get_total_counts())


if __name__ == "__main__":
    main()
