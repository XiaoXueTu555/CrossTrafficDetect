# geometry.py

from typing import Tuple


Point = Tuple[int, int]


def point_side(point: Point, line_start: Point, line_end: Point) -> float:
    """
    判断一个点在有向直线的哪一侧。

    返回：
        > 0：点在直线一侧
        < 0：点在直线另一侧
        = 0：点刚好在直线上
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end

    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def is_point_in_line_range(
    point: Point,
    line_start: Point,
    line_end: Point,
    tolerance: float = 50,
) -> bool:
    """
    判断点是否在线段的有效范围内。

    这里同时考虑：
    1. 点在线段投影范围内
    2. 点到线段的垂直距离小于 tolerance

    参数：
        point:
            要检查的点。

        line_start:
            线段起点。

        line_end:
            线段终点。

        tolerance:
            允许的最大垂直距离，单位像素。

    返回：
        True:
            点在线段有效范围内。

        False:
            点在线段有效范围外。
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end

    dx = x2 - x1
    dy = y2 - y1

    length_squared = dx * dx + dy * dy

    if length_squared == 0:
        dist = ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
        return dist <= tolerance

    t = ((px - x1) * dx + (py - y1) * dy) / length_squared

    if t < 0 or t > 1:
        return False

    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    distance = ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5

    return distance <= tolerance


def has_crossed_line(
    prev_point: Point,
    curr_point: Point,
    line_start: Point,
    line_end: Point,
    tolerance: float = 50,
) -> bool:
    """
    判断目标是否从线段的一侧移动到了另一侧。

    逻辑：
    1. 上一帧点和当前帧点至少有一个要在线段有效范围附近。
    2. 两个点必须位于直线两侧。
    """
    prev_in_range = is_point_in_line_range(
        prev_point,
        line_start,
        line_end,
        tolerance,
    )

    curr_in_range = is_point_in_line_range(
        curr_point,
        line_start,
        line_end,
        tolerance,
    )

    if not prev_in_range and not curr_in_range:
        return False

    prev_side = point_side(prev_point, line_start, line_end)
    curr_side = point_side(curr_point, line_start, line_end)

    return prev_side * curr_side < 0
