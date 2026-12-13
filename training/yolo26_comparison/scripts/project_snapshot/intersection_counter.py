# intersection_counter.py

from dataclasses import dataclass
from typing import Dict, List, Tuple, Set

from detection import Detection
from counting_line import CountingLine


@dataclass
class CrossingEvent:
    """
    表示一次车辆越线事件。

    字段说明：
        timestamp:
            事件发生时间，单位秒。
            可以使用视频时间，也可以使用 time.time()。

        track_id:
            车辆跟踪 ID。

        class_id:
            车辆类别 ID。

        line_id:
            越过的计数线 ID。

        line_name:
            越过的计数线名称。

        group:
            归属统计组，例如 north_south 或 east_west。

        center:
            越线时当前帧中心点坐标。
    """

    timestamp: float
    track_id: int
    class_id: int
    line_id: str
    line_name: str
    group: str
    center: Tuple[int, int]


class IntersectionTrafficCounter:
    """
    十字路口车流量统计器。

    主要功能：
        1. 接收每一帧的检测结果。
        2. 维护目标上一帧和当前帧位置。
        3. 判断目标是否越过多条计数线。
        4. 将四条计数线归并到两个统计方向：
            - north_south
            - east_west
        5. 记录最近 N 秒越线事件。
        6. 防止同一个 track_id 在同一条线重复计数。
    """

    def __init__(
        self,
        counting_lines: List[CountingLine],
        event_keep_seconds: float = 60.0,
        line_tolerance: float = 50.0,
    ):
        """
        初始化十字路口车流量统计器。

        参数：
            counting_lines:
                计数线列表。

            event_keep_seconds:
                最近事件保留时间，单位秒。

            line_tolerance:
                越线检测容差，单位像素。
        """

        self.counting_lines = counting_lines
        self.event_keep_seconds = event_keep_seconds
        self.line_tolerance = line_tolerance

        # 上一帧检测结果
        # 格式：{track_id: Detection}
        self.last_detections: Dict[int, Detection] = {}

        # 当前帧检测结果
        # 格式：{track_id: Detection}
        self.now_detections: Dict[int, Detection] = {}

        # 已经计数过的记录
        #
        # 注意：
        # 这里不用单纯的 counted_ids = set()
        # 而是使用 (track_id, line_id)
        #
        # 这样可以避免同一辆车在同一条线重复计数，
        # 同时也允许系统未来扩展不同线的独立判断。
        self.counted_records: Set[Tuple[int, str]] = set()

        # 累计计数
        self.counts: Dict[str, int] = {
            "north_south": 0,
            "east_west": 0,
        }

        # 最近 N 秒越线事件
        self.recent_events: List[CrossingEvent] = []

        # 所有历史事件，如果你不需要长期保存，可以不用这个
        self.all_events: List[CrossingEvent] = []

        # 计数器首次和末次 update 的视频/系统时间戳，用于判断数据积累时长
        self.first_update_ts: float | None = None
        self.last_update_ts: float = 0.0

    def update(
        self,
        detections: List[Detection],
        timestamp: float,
    ) -> List[CrossingEvent]:
        """
        每帧调用一次，用当前帧检测结果更新计数器。

        参数：
            detections:
                当前帧所有需要参与计数的检测目标。

            timestamp:
                当前帧时间戳，单位秒。

        返回：
            本帧新发生的越线事件列表。
        """

        # 记录计数器运行时长
        if self.first_update_ts is None:
            self.first_update_ts = timestamp
        self.last_update_ts = timestamp

        # 1. 用当前帧 detections 构造 now_detections
        self.now_detections.clear()

        for det in detections:
            if det.track_id is None:
                continue

            self.now_detections[det.track_id] = det

        # 2. 检查越线事件
        new_events: List[CrossingEvent] = []

        for track_id, curr_det in self.now_detections.items():
            if track_id not in self.last_detections:
                continue

            prev_det = self.last_detections[track_id]

            prev_center = prev_det.center
            curr_center = curr_det.center

            for line in self.counting_lines:
                record_key = (track_id, line.line_id)

                # 如果这个目标已经在这条线计数过，就跳过
                if record_key in self.counted_records:
                    continue

                crossed = line.is_crossed(
                    prev_point=prev_center,
                    curr_point=curr_center,
                    tolerance=self.line_tolerance,
                )

                if not crossed:
                    continue

                # 3. 发生越线，更新计数
                if line.group not in self.counts:
                    self.counts[line.group] = 0

                self.counts[line.group] += 1

                self.counted_records.add(record_key)

                event = CrossingEvent(
                    timestamp=timestamp,
                    track_id=track_id,
                    class_id=curr_det.class_id,
                    line_id=line.line_id,
                    line_name=line.name,
                    group=line.group,
                    center=curr_center,
                )

                new_events.append(event)
                self.recent_events.append(event)
                self.all_events.append(event)

        # 4. 清理最近事件，只保留最近 N 秒
        self._cleanup_recent_events(timestamp)

        # 5. 当前帧变成上一帧，为下一次 update 做准备
        self.last_detections = self.now_detections.copy()

        return new_events

    def _cleanup_recent_events(self, current_timestamp: float) -> None:
        """
        清理超过 event_keep_seconds 的旧事件。
        """
        min_timestamp = current_timestamp - self.event_keep_seconds

        self.recent_events = [
            event
            for event in self.recent_events
            if event.timestamp >= min_timestamp
        ]

    def get_total_counts(self) -> Dict[str, int]:
        """
        获取累计计数。
        """
        return self.counts.copy()

    def get_recent_events(self) -> List[CrossingEvent]:
        """
        获取最近 N 秒越线事件。
        """
        return list(self.recent_events)

    def get_recent_counts(self) -> Dict[str, int]:
        """
        根据最近事件统计最近 N 秒内的各方向流量。
        """
        recent_counts: Dict[str, int] = {
            "north_south": 0,
            "east_west": 0,
        }

        for event in self.recent_events:
            if event.group not in recent_counts:
                recent_counts[event.group] = 0

            recent_counts[event.group] += 1

        return recent_counts

    def get_data_span_seconds(self) -> float:
        """
        返回从首次越线事件到最近一次越线事件的时间跨度（秒）。
        若无任何越线事件则返回 0.0。
        """
        if not self.all_events:
            return 0.0
        return self.all_events[-1].timestamp - self.all_events[0].timestamp

    def is_data_ready(self) -> bool:
        """
        判断计数器是否已累积满 event_keep_seconds 的数据。

        用计数器首次 update 到末次 update 的时间跨度判断，
        而非 recent_events 内部事件跨度（后者因滑动窗口裁剪边界问题，
        几乎永远达不到 event_keep_seconds）。
        """
        if self.first_update_ts is None:
            return False
        return (self.last_update_ts - self.first_update_ts) >= self.event_keep_seconds

    def reset_counts(self) -> None:
        """
        重置计数和事件记录。
        """
        self.counts = {
            "north_south": 0,
            "east_west": 0,
        }

        self.counted_records.clear()
        self.recent_events.clear()
        self.all_events.clear()

    def reset_tracking_state(self) -> None:
        """
        只重置上下帧跟踪状态，不清空计数。
        """
        self.last_detections.clear()
        self.now_detections.clear()
