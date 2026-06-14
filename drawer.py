# drawer.py

from typing import Dict, List, Optional, Tuple

import cv2

from counting_line import CountingLine
from detection import Detection
from intersection_counter import CrossingEvent
from geometry import point_side


def draw_counting_lines(
    frame,
    counting_lines: List[CountingLine],
) -> None:
    """
    绘制所有计数线。
    """
    colors = {
        "north_south": (0, 255, 0),  # 绿色
        "east_west": (255, 0, 0),    # 蓝色
    }

    for line in counting_lines:
        color = colors.get(line.group, (0, 255, 255))

        cv2.line(
            frame,
            line.start,
            line.end,
            color,
            2,
        )

        text_pos = (
            int((line.start[0] + line.end[0]) / 2),
            int((line.start[1] + line.end[1]) / 2),
        )

        # 注意：
        # OpenCV 默认 putText 对中文支持不好。
        # 如果 line.name 是中文，可能无法正常显示。
        # 可以先用 line.line_id 显示，或者后面改成 PIL 绘制中文。
        cv2.putText(
            frame,
            line.line_id,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )


def draw_counts(
    frame,
    total_counts: Dict[str, int],
    recent_counts: Dict[str, int],
    event_keep_seconds: float = 60.0,
) -> None:
    """
    绘制累计计数和最近 N 秒计数。
    """
    ns_total = total_counts.get("north_south", 0)
    ew_total = total_counts.get("east_west", 0)

    ns_recent = recent_counts.get("north_south", 0)
    ew_recent = recent_counts.get("east_west", 0)

    recent_label = f"Recent{int(event_keep_seconds)}"

    cv2.putText(
        frame,
        f"Total NS: {ns_total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        frame,
        f"Total EW: {ew_total}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 0, 0),
        2,
    )

    cv2.putText(
        frame,
        f"{recent_label} NS: {ns_recent}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        frame,
        f"{recent_label} EW: {ew_recent}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
    )


def draw_detections_debug(
    frame,
    detections: List[Detection],
    counting_lines: List[CountingLine],
    show_center: bool = True,
    show_id: bool = False,
    show_side: bool = False,
) -> None:
    """
    绘制检测目标中心点和调试信息。

    这里不画 bbox，因为 YOLO result.plot() 已经画过框了。
    如果你不用 result.plot()，也可以在这里自己画 bbox。

    参数：
        show_center: 是否绘制中心点
        show_id: 是否显示 track_id
        show_side: 是否显示 side 值
    """

    for det in detections:
        center = det.center

        if show_center:
            cv2.circle(
                frame,
                center,
                3,
                (0, 0, 255),
                -1,
            )

        if show_id:
            cv2.putText(
                frame,
                f"ID:{det.track_id}",
                (center[0] + 5, center[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

        if show_side:
            debug_y = center[1] + 15

            for line in counting_lines:
                side_value = point_side(
                    center,
                    line.start,
                    line.end,
                )

                cv2.putText(
                    frame,
                    f"{line.line_id}:{side_value:.0f}",
                    (center[0] + 5, debug_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 0),
                    1,
                )

                debug_y += 15


def draw_crossing_events(
    frame,
    events: List[CrossingEvent],
) -> None:
    """
    绘制本帧新发生的越线事件。

    一般用于在车越线瞬间，在车辆中心点附近显示提示。
    """

    for event in events:
        x, y = event.center

        cv2.putText(
            frame,
            f"Counted {event.line_id} ID:{event.track_id}",
            (x, y - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        cv2.circle(
            frame,
            event.center,
            8,
            (0, 255, 255),
            2,
        )


def draw_recent_events_list(
    frame,
    recent_events: List[CrossingEvent],
    max_show: int = 5,
) -> None:
    """
    在画面右上角绘制最近几条越线事件。

    参数：
        frame:
            图像帧。

        recent_events:
            最近 60 秒事件列表。

        max_show:
            最多显示多少条。
    """

    height, width = frame.shape[:2]

    x = max(width - 430, 20)
    y = 40

    cv2.putText(
        frame,
        "Recent Events:",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    y += 30

    # 只显示最后 max_show 条
    events_to_show = recent_events[-max_show:]

    for event in events_to_show:
        text = (
            f"t={event.timestamp:.1f}s "
            f"ID:{event.track_id} "
            f"{event.line_id}"
        )

        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

        y += 25


def draw_roi(
    frame,
    roi_rect: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """
    绘制 ROI 区域边框。

    参数：
        frame:
            图像帧。

        roi_rect:
            ROI 矩形 (x1, y1, x2, y2)，为 None 则不绘制。
    """
    if roi_rect is None:
        return

    x1, y1, x2, y2 = roi_rect

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        "ROI",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )


def draw_all(
    frame,
    counting_lines: List[CountingLine],
    detections: List[Detection],
    total_counts: Dict[str, int],
    recent_counts: Dict[str, int],
    new_events: List[CrossingEvent],
    recent_events: List[CrossingEvent],
    show_center: bool = True,
    show_id: bool = False,
    show_side: bool = False,
    roi_rect: Optional[Tuple[int, int, int, int]] = None,
    event_keep_seconds: float = 60.0,
) -> None:
    """
    统一绘制接口。

    main.py 中可以只调用这个函数，避免 main.py 太乱。
    """

    draw_roi(
        frame=frame,
        roi_rect=roi_rect,
    )

    draw_counting_lines(
        frame=frame,
        counting_lines=counting_lines,
    )

    draw_counts(
        frame=frame,
        total_counts=total_counts,
        recent_counts=recent_counts,
        event_keep_seconds=event_keep_seconds,
    )

    draw_crossing_events(
        frame=frame,
        events=new_events,
    )

    draw_recent_events_list(
        frame=frame,
        recent_events=recent_events,
        max_show=5,
    )

    draw_detections_debug(
        frame=frame,
        detections=detections,
        counting_lines=counting_lines,
        show_center=show_center,
        show_id=show_id,
        show_side=show_side,
    )
