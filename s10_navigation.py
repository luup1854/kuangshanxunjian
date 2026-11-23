"""S10 原厂本体监控协议的 TLS 客户端。"""

from collections import deque
from datetime import datetime
import json
import math
import os
import socket
import ssl
import struct
import time

from waypoints import pose_is_stable


HEADER = struct.Struct("<4sHHBBB5x")
SYNC = b"\xeb\x91\xeb\x90"
MESSAGE_TYPE = 0x00100003
MAP_POSE = 0x00200001
NAVIGATE = 0x00100002
NAV_STATUS = 0x00100001
CANCEL_NAVIGATION = 0x00100004
NAV_CANCELLED = 0x2302
NAV_NORMAL_END = 0x2300
ACTIVE_STATUSES = (1, 2, 3, 5, 0xFF)


class NavigationError(Exception):
    pass


class NavigationTimeout(NavigationError):
    pass


class NavigationConnectionError(NavigationError):
    pass


def terminal_status(status):
    return status["Status"] in (0, 4) and status["ErrorCode"] in (0, NAV_NORMAL_END, NAV_CANCELLED)


class RobotClient:
    def __init__(self, connection):
        self.connection = connection
        self.message_id = 0
        self.receive_buffer = bytearray()
        self.usable = True

    @classmethod
    def connect(cls):
        host = os.environ.get("S10_AOS_HOST", "10.21.33.103")
        port = int(os.environ.get("S10_TLS_PORT", "30003"))
        server_name = os.environ.get("S10_TLS_SERVER_NAME", host)
        cert = os.environ.get("S10_TLS_CLIENT_CERT")
        key = os.environ.get("S10_TLS_CLIENT_KEY")
        if bool(cert) != bool(key):
            raise NavigationError("TLS 客户端证书和私钥须一起配置。")
        try:
            context = ssl.create_default_context(cafile=os.environ.get("S10_TLS_CA_FILE"))
            if cert:
                context.load_cert_chain(cert, key)
            with socket.create_connection((host, port), timeout=5) as transport:
                connection = context.wrap_socket(transport, server_hostname=server_name)
        except ssl.SSLCertVerificationError as error:
            raise NavigationError(f"AOS TLS 证书验证失败：{error.verify_message}。请核对原厂 CA 和证书名称。") from error
        except OSError as error:
            raise NavigationConnectionError(f"无法建立 AOS TLS 连接（{type(error).__name__}）。") from error
        return cls(connection)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def _fill(self, size, deadline):
        while len(self.receive_buffer) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            self.connection.settimeout(remaining)
            chunk = self.connection.recv(size - len(self.receive_buffer))
            if not chunk:
                self.usable = False
                raise NavigationConnectionError("AOS 已断开，未收到完整回包。")
            self.receive_buffer.extend(chunk)

    def request(self, command, items, timeout):
        if not self.usable:
            raise NavigationConnectionError("AOS 会话已失效，未重连发送请求。")
        identifier = self.message_id
        self.message_id = (identifier + 1) % 65536
        body = json.dumps({"PatrolDevice": {
            "Type": MESSAGE_TYPE,
            "Command": command,
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Items": items,
        }}, separators=(",", ":"), allow_nan=False).encode("utf-8")
        deadline = time.monotonic() + timeout
        try:
            try:
                self.connection.settimeout(timeout)
                self.connection.sendall(HEADER.pack(SYNC, len(body), identifier, 1, 0, 1) + body)
            except (OSError, KeyboardInterrupt):
                self.usable = False
                raise
            while True:
                self._fill(HEADER.size, deadline)
                sync, size, reply_id, fmt, part, version = HEADER.unpack_from(self.receive_buffer)
                if sync != SYNC or not 0 < size <= 1000 or version != 1:
                    self.usable = False
                    raise NavigationError("AOS 回包头与 S10 协议不符。")
                frame_size = HEADER.size + size
                self._fill(frame_size, deadline)
                response = self.receive_buffer[HEADER.size:frame_size]
                del self.receive_buffer[:frame_size]
                if reply_id != identifier:
                    continue
                if fmt != 1 or part != 0:
                    raise NavigationError("AOS 同编号回包不是受支持的单帧 JSON 格式。")
                device = json.loads(response)["PatrolDevice"]
                if device["Type"] != MESSAGE_TYPE or device["Command"] != command:
                    continue
                result = device["Items"]
                if not isinstance(result, dict):
                    raise NavigationError("AOS 回包的 Items 格式错误。")
                return result
        except TimeoutError as error:
            raise NavigationTimeout("等待 AOS 回包超时，当前请求结果未知。") from error
        except OSError as error:
            self.usable = False
            raise NavigationConnectionError(f"AOS 通信中断（{type(error).__name__}），当前请求结果未知。") from error
        except (ValueError, KeyError, TypeError) as error:
            raise NavigationError("AOS 返回了无效的协议数据。") from error

    def pose(self, timeout=5):
        result = self.request(MAP_POSE, {}, timeout)
        if type(result.get("Location")) is not int or result["Location"] != 0:
            raise NavigationError("原厂地图位姿接口未确认定位正常。")
        try:
            values = tuple(result[key] for key in ("PosX", "PosY", "PosZ", "Yaw"))
            if any(type(value) not in (float, int) or not math.isfinite(value) for value in values):
                raise ValueError
        except (KeyError, ValueError, OverflowError) as error:
            raise NavigationError("原厂地图位姿缺少有效的 X/Y/Z 或 Yaw。") from error
        return values

    def stable_pose(self, timeout):
        deadline = time.monotonic() + timeout
        samples = deque()
        while (remaining := deadline - time.monotonic()) > 0:
            pose = self.pose(min(5, remaining))
            now = time.monotonic()
            if samples and now - samples[-1][0] > 0.6:
                samples.clear()
            samples.append((now, pose))
            while len(samples) > 1 and now - samples[1][0] >= 0.6:
                samples.popleft()
            if pose_is_stable(samples):
                return pose
            time.sleep(min(0.2, max(0, deadline - time.monotonic())))
        raise NavigationError("在时限内未确认机器狗停稳。")

    def status(self, timeout=5):
        result = self.request(NAV_STATUS, {}, timeout)
        return navigation_result(result)

    def require_idle(self):
        result = self.status()
        if not terminal_status(result) or result["ErrorCode"] == NAV_CANCELLED:
            raise NavigationError(f"原厂导航状态未就绪（{result}）。")
        return result

    def cancel(self, timeout=3):
        result = self.request(CANCEL_NAVIGATION, {}, timeout)
        if type(result.get("ErrorCode")) is not int:
            raise NavigationError("取消导航未返回有效的 ErrorCode。")
        return {"ErrorCode": result["ErrorCode"]}

    def navigate(self, name, point, map_id, timeout, value=0):
        goal = {
            "Value": value,
            "MapID": map_id,
            "PosX": point["x_m"],
            "PosY": point["y_m"],
            "PosZ": point["z_m"],
            "AngleYaw": point["yaw_rad"],
            "PointInfo": 1 if name == "B" else 0,
            "Gait": 0x3002,
            "Speed": 1,
            "Manner": int(point.get("reverse", False)),
            "ObsMode": 0,
            "NavMode": 0,
            "Terrain": 0,
            "Posture": 0,
            "Waypoints": {},
        }
        result = navigation_result(self.request(NAVIGATE, {"Item": [goal]}, timeout))
        if result["Value"] != value or result["Status"] != 4 or result["ErrorCode"] not in (0, NAV_NORMAL_END):
            raise NavigationError(f"{name} 点未收到匹配的导航成功结果（{result}）。")
        return result


def navigation_result(items):
    fields = ("Value", "Status", "ErrorCode")
    if any(type(items.get(key)) is not int for key in fields):
        raise NavigationError("导航回包缺少有效的 Value、Status 或 ErrorCode。")
    return {key: items[key] for key in fields}
