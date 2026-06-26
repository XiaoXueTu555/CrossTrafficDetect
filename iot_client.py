# iot_client.py

"""
华为云 IoTDA SDK 封装模块。

提供两个核心接口：
    1. get_shadow() → 查询红绿灯设备影子，获取周期状态
    2. send_set_cycle() → 向红绿灯下发 SetCycleTiming 配时命令
"""

import json
import logging
import os
from typing import Optional, Dict

from huaweicloudsdkcore.auth.credentials import BasicCredentials, DerivedCredentials
from huaweicloudsdkcore.region.region import Region
from huaweicloudsdkiotda.v5 import *
from huaweicloudsdkcore.exceptions import exceptions as sdk_exceptions

import config

logger = logging.getLogger(__name__)


class IotClient:
    """
    华为云 IoTDA 客户端，封装设备影子查询与命令下发。

    使用方式：
        >>> client = IotClient()
        >>> shadow = client.get_shadow()
        >>> client.send_set_cycle(cycle_id=5, phase1="NS_GREEN", duration1=40,
        ...                       phase2="EW_GREEN", duration2=50)
    """

    def __init__(self):
        ak = os.environ.get("HUAWEICLOUD_SDK_AK")
        sk = os.environ.get("HUAWEICLOUD_SDK_SK")

        if not ak or not sk:
            raise RuntimeError(
                "请设置环境变量 HUAWEICLOUD_SDK_AK 和 HUAWEICLOUD_SDK_SK"
            )

        credentials = BasicCredentials(ak, sk, config.IOTDA_PROJECT_ID)
        credentials.with_derived_predicate(
            DerivedCredentials.get_default_derived_predicate()
        )

        region = Region(config.IOTDA_REGION_ID, config.IOTDA_ENDPOINT)

        self._client = (
            IoTDAClient.new_builder()
            .with_credentials(credentials)
            .with_region(region)
            .build()
        )

        self._device_id = config.TRAFFIC_LIGHT_DEVICE_ID

    def get_shadow(self) -> Optional[Dict]:
        """
        查询红绿灯设备影子，解析并返回周期状态。

        返回字段：
            current_cycle_id: 当前周期 ID
            phase_remaining:   当前相位剩余秒数
            current_phase:     当前相位标识（如 NS_GREEN）
            run_mode:          运行模式（static / dynamic）

        异常（网络错误、认证失败等）时返回 None。
        """
        try:
            request = ShowDeviceShadowRequest(device_id=self._device_id)
            response = self._client.show_device_shadow(request)
            return self._parse_shadow_response(response)
        except sdk_exceptions.ClientRequestException as e:
            logger.warning(
                "查询设备影子失败: status=%s, error=%s, msg=%s",
                e.status_code,
                e.error_code,
                e.error_msg,
            )
            return None
        except Exception as e:
            logger.warning("查询设备影子异常: %s", e)
            return None

    def _parse_shadow_response(self, response) -> Dict:
        shadow_list = getattr(response, "shadow", None)

        if shadow_list is None:
            return {}

        for item in shadow_list:
            service_id = getattr(item, "service_id", "")
            if service_id != "Base":
                continue

            reported = getattr(item, "reported", None)
            if reported is None:
                continue

            props = getattr(reported, "properties", None)
            if props is None:
                continue

            if isinstance(props, str):
                try:
                    props = json.loads(props)
                except json.JSONDecodeError:
                    continue

            return {
                "current_cycle_id": props.get("current_cycle_id", 0),
                "phase_remaining": props.get("phase_remaining", 0),
                "current_phase": props.get("current_phase", ""),
                "run_mode": props.get("run_mode", "static"),
            }

        return {}

    def send_set_cycle(
        self,
        cycle_id: int,
        phase1: str,
        duration1: int,
        phase2: str,
        duration2: int,
    ) -> bool:
        """
        向红绿灯下发 SetCycleTiming 配时命令。

        参数：
            cycle_id:   当前周期 ID，与设备上报的 current_cycle_id 一致
            phase1:     第一相标识（如 "NS_GREEN"）
            duration1:  第一相绿灯时长（秒）
            phase2:     第二相标识（如 "EW_GREEN"）
            duration2:  第二相绿灯时长（秒）

        返回：
            True  下发成功
            False 下发失败
        """
        try:
            request = CreateCommandRequest()
            request.device_id = self._device_id
            request.body = DeviceCommandRequest(
                service_id="Base",
                command_name="SetCycleTiming",
                paras={
                    "phase1": phase1,
                    "phase2": phase2,
                    "duration1": duration1,
                    "duration2": duration2,
                    "current_cycle_id": cycle_id,
                },
            )
            response = self._client.create_command(request)
            logger.info(
                "SetCycleTiming 下发成功: cycle_id=%s, %s=%ss, %s=%ss, status=%s",
                cycle_id,
                phase1,
                duration1,
                phase2,
                duration2,
                getattr(response, "status", "?"),
            )
            return True
        except sdk_exceptions.ClientRequestException as e:
            logger.warning(
                "SetCycleTiming 下发失败: status=%s, error=%s, msg=%s",
                e.status_code,
                e.error_code,
                e.error_msg,
            )
            return False
        except Exception as e:
            logger.warning("SetCycleTiming 下发异常: %s", e)
            return False