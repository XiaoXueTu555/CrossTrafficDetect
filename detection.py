# detection.py

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Detection:
    """
    表示一帧中的一个被跟踪目标。

    这个类的作用是把 YOLO 的输出结果转换成项目内部统一格式。

    字段说明：
        track_id:
            YOLO tracking 分配的目标 ID。

        class_id:
            目标类别 ID。
            COCO 中 2=car, 3=motorcycle, 5=bus, 7=truck。

        confidence:
            检测置信度。

        bbox:
            边界框坐标，格式为 (x1, y1, x2, y2)。

        center:
            目标中心点坐标，格式为 (cx, cy)。
    """

    track_id: int
    class_id: int
    confidence: float
    bbox: Tuple[float, float, float, float]
    center: Tuple[int, int]

    @staticmethod
    def from_xyxy(
        track_id: int,
        class_id: int,
        confidence: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> "Detection":
        """
        根据 YOLO 的 xyxy 边界框格式创建 Detection 对象。
        """
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        return Detection(
            track_id=track_id,
            class_id=class_id,
            confidence=float(confidence),
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            center=(center_x, center_y),
        )
