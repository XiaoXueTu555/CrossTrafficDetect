# webster.py

"""
Webster 信号配时公式计算模块。

Webster 最优周期公式：

    C₀ = (1.5L + 5) / (1 - Y)

其中：
    yᵢ = qᵢ / sᵢ （i 方向的流量比）
    Y  = y_ns + y_ew （关键流量比之和）
    gᵢ = (yᵢ / Y) × (C₀ - L) （i 方向绿灯时长）

参数：
    q_ns: 南北向车流量（辆/小时）
    q_ew: 东西向车流量（辆/小时）
    s_ns: 南北向饱和流量（辆/小时/车道）
    s_ew: 东西向饱和流量（辆/小时/车道）
    L:    每周期总损失时间（秒）

返回：
    dict 或 None（当 Y >= 1 时返回 None）
"""

import math
from typing import Optional, Dict


def webster_calculate(
    q_ns: float,
    q_ew: float,
    s_ns: float,
    s_ew: float,
    L: float,
) -> Optional[Dict[str, float]]:
    """
    根据 Webster 公式计算最优周期及分相绿灯时长。

    参数：
        q_ns: 南北向车流量（辆/小时）
        q_ew: 东西向车流量（辆/小时）
        s_ns: 南北向饱和流量（辆/小时/车道）
        s_ew: 东西向饱和流量（辆/小时/车道）
        L:    每周期总损失时间（秒）

    返回：
        成功时返回:
            {
                "cycle_length": 最优周期长（秒）,
                "green_ns":     南北向绿灯时长（秒）,
                "green_ew":     东西向绿灯时长（秒）,
            }
        Y >= 1（过饱和）时返回 None，表示应维持当前配时不变。
    """

    y_ns = q_ns / s_ns
    y_ew = q_ew / s_ew

    Y = y_ns + y_ew

    if Y >= 1.0:
        return None

    C0 = (1.5 * L + 5.0) / (1.0 - Y)

    # 周期上下限约束
    C0 = max(C0, 60.0)
    C0 = min(C0, 150.0)

    if Y > 0 and C0 > L:
        green_ns = (y_ns / Y) * (C0 - L)
        green_ew = (y_ew / Y) * (C0 - L)
    else:
        green_ns = (C0 - L) / 2.0
        green_ew = (C0 - L) / 2.0

    # 最小绿灯约束，保证单相位通行有意义
    green_ns = max(15.0, green_ns)
    green_ew = max(15.0, green_ew)

    green_ns = math.floor(green_ns)
    green_ew = math.floor(green_ew)

    # 由约束后的绿灯反推实际周期，保证数学一致性
    C0 = green_ns + green_ew + L

    return {
        "cycle_length": C0,
        "green_ns": green_ns,
        "green_ew": green_ew,
    }