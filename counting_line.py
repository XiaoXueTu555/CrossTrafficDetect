# counting_line.py

from dataclasses import dataclass
from typing import Tuple

from geometry import has_crossed_line


Point = Tuple[int, int]


@dataclass
class CountingLine:
    """
    表示十字路口中的一条计数线。

    一条计数线包含：
        line_id:
            唯一 ID，例如 north_to_south。

        name:
            人类可读名称，例如 北往南。

        start:
            线段起点。

        end:
            线段终点。

        group:
            归属统计组。
            例如：
                north_south
                east_west
    """

    line_id: str
    name: str
    start: Point
    end: Point
    group: str

    def is_crossed(
        self,
        prev_point: Point,
        curr_point: Point,
        tolerance: float = 50,
    ) -> bool:
        """
        判断一个目标是否越过了当前计数线。
        """
        return has_crossed_line(
            prev_point=prev_point,
            curr_point=curr_point,
            line_start=self.start,
            line_end=self.end,
            tolerance=tolerance,
        )
