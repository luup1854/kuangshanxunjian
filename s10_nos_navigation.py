"""通过 NOS 原厂规划器逐点导航。"""

# NOS 本机导航适配：查询位置和状态，向原厂规划器发送目标。

from collections import deque
from copy import copy
from datetime import datetime
import math
import os
from pathlib import Path
import re
import time
import tomllib

from s10_navigation import NavigationConnectionError, NavigationError, NavigationTimeout
from waypoints import POSE_FIELDS, WaypointError, active_map, distance_xy, odometry_pose, pose_is_stable


PARAM_SERVICE = "/set_service"
GOAL_SERVICE = "/GOAL_PLANNER"
OBSTACLE_SERVICE = "/SET_OB_DETECTION"
GAIT_SERVICE = "/NAV_GAIT"
PLANNER_IDLE = (999, 0)
STANDING_CONTROL = 0x11
NAVIGATION_GAIT = 0x3002
ALIGN_TIMEOUT_S = 12
ALIGN_MAX_SHIFT_M = .10
PLANNER_CONFIG = Path("/opt/robot/share/planner/config")
PLANNER_LOG_DIR = Path("/var/opt/robot/log")
HARDWARE_CONFIG = Path("/var/opt/robot/conf/robot_hardware_info.toml")
GOAL_LINE = re.compile(
    r"\[新目标点\].*位置\(x=(-?[\d.]+), y=(-?[\d.]+)\), 朝向\(yaw=(-?[\d.]+) deg\)"
)



# 获取原厂规划器日志路径。
def planner_log_path():
    now = datetime.now()
    return PLANNER_LOG_DIR / now.strftime("%Y_%m%d") / f"planner.{now:%Y_%m%d}.log"



# 计算出发时目标方向，供导航前的朝向处理使用。
def departure_heading(pose, point):
    heading = math.atan2(point["y_m"] - pose["y_m"], point["x_m"] - pose["x_m"])
    if point.get("reverse", False):
        heading += math.pi
    return math.remainder(heading, math.tau), math.remainder(heading - pose["yaw_rad"], math.tau)



# 记录目标下发及后续状态，用于判断任务进度。
class GoalEvidence:
    """只接收发点后出现、坐标和朝向匹配的规划器完成记录。"""

    def __init__(self, point):
        self.point = point
        self.accepted = False
        self.reached = False

    # 从规划器日志中提取与目标有关的状态。
    def observe(self, line):
        if "[新目标点]" in line:
            match = GOAL_LINE.search(line)
            if not match or self.accepted:
                raise NavigationError("NOS 规划器记录了无法关联的目标点。")
            x, y, yaw_deg = map(float, match.groups())
            yaw_error = math.remainder(math.radians(yaw_deg) - self.point["yaw_rad"], math.tau)
            if math.hypot(x - self.point["x_m"], y - self.point["y_m"]) > .002 or abs(yaw_error) > math.radians(.15):
                raise NavigationError("NOS 规划器记录的目标或朝向与本次请求不符。")
            if "导航模式: 直线导航(停障)" not in line:
                raise NavigationError("NOS 规划器没有确认本次目标使用直线停障。")
            self.accepted = True
        elif "Received cancellation mission" in line:
            raise NavigationError("NOS 规划器收到任务取消，停止巡检调度。")
        elif "[finishMission]" in line:
            if not self.accepted or "reason=reached," not in line:
                raise NavigationError("NOS 规划器没有确认本次目标成功到达。")
            self.reached = True

    # 只读取日志中新增的内容。
    def read_new_lines(self, stream, path):
        opened = os.fstat(stream.fileno())
        current = path.stat()
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino) or current.st_size < stream.tell():
            raise NavigationError("NOS 规划器日志发生切换，无法确认本次任务结果。")
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(position)
                return
            self.observe(line)



# 通过 NOS 本机 ROS 服务执行导航和状态查询。
class NosRobotClient:
    def __init__(self, ros, node, qos, types, map_info):
        self.ros = ros
        self.node = node
        self.map_info = map_info
        self.usable = True
        self.planner = self.location = self.motion = None
        self.navigation_gait_prepared = False
        self.poses = deque()
        self.last_stamp = 0
        self.param_type, self.goal_type, self.integer_service, status, location, motion, odom = types
        self.params = node.create_client(self.param_type, PARAM_SERVICE)
        self.goal = node.create_client(self.goal_type, GOAL_SERVICE)
        self.obstacle = node.create_client(self.integer_service, OBSTACLE_SERVICE)
        self.gait_service = node.create_client(self.integer_service, GAIT_SERVICE)
        node.create_subscription(status, "/PLANNER_STATUS", self._on_status, qos)
        node.create_subscription(location, "/LOCATION_STATUS", self._on_location, qos)
        node.create_subscription(motion, "/MOTION_INFO", self._on_motion, qos)
        node.create_subscription(odom, "/ODOM", self._on_pose, qos)

    # 创建 ROS 节点并连接原厂服务。
    @classmethod
    def connect(cls, map_info=None):
        try:
            import rclpy
            from drdds.msg import LocationStatus, MotionInfo, PlannerStatus
            from drdds.srv import PoseStampedToInt32, SetParam, StdSrvInt32
            from nav_msgs.msg import Odometry
            from rclpy.qos import qos_profile_sensor_data
            from rclpy.signals import SignalHandlerOptions
        except ImportError as error:
            raise NavigationError("使用 NOS 导航前请运行 source /opt/ros/jazzy/setup.bash。") from error
        rclpy.init(domain_id=0, signal_handler_options=SignalHandlerOptions.NO)
        node = None
        try:
            node = rclpy.create_node(f"s10_patrol_{os.getpid()}")
            types = SetParam, PoseStampedToInt32, StdSrvInt32, PlannerStatus, LocationStatus, MotionInfo, Odometry
            return cls(rclpy, node, qos_profile_sensor_data, types, map_info)
        except BaseException:
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.node.destroy_node()
        self.ros.try_shutdown()

    # 缓存规划器最新状态。
    def _on_status(self, message):
        self.planner = time.monotonic(), (message.data.status, message.data.warning_state)

    # 缓存定位状态。
    def _on_location(self, message):
        value = message.data.total_status
        self.location = time.monotonic(), value
        if value != 0:
            self.poses.clear()

    # 缓存机身运动状态。
    def _on_motion(self, message):
        self.motion = time.monotonic(), (message.data.motion_state.state, message.data.gait_state.gait)

    # 缓存位姿样本，用于判断是否停稳。
    def _on_pose(self, message):
        now = time.monotonic()
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if message.header.frame_id != "map" or abs(time.time_ns() - stamp) > 1_000_000_000 or self._fresh(self.location) != 0:
            self.poses.clear()
            return
        if stamp <= self.last_stamp:
            return
        try:
            values = odometry_pose(message)
        except WaypointError:
            self.poses.clear()
            return
        if self.poses and now - self.poses[-1][0] > .35:
            self.poses.clear()
        self.last_stamp = stamp
        self.poses.append((now, values))
        while self.poses and now - self.poses[0][0] > 1.2:
            self.poses.popleft()

    # 判断状态数据是否仍在有效时间内。
    @staticmethod
    def _fresh(sample, max_age=1.5):
        if sample is not None and time.monotonic() - sample[0] <= max_age:
            return sample[1]
        return None

    # 处理等待期间收到的 ROS 消息。
    def _spin(self, timeout):
        try:
            self.ros.spin_once(self.node, timeout_sec=timeout)
        except (RuntimeError, OSError) as error:
            self.usable = False
            raise NavigationConnectionError(f"NOS 导航通信中断（{type(error).__name__}）。") from error

    # 持续读取状态直到满足条件或超时。
    def _wait(self, read, timeout, error):
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            self._spin(min(.10, remaining))
            value = read()
            if value is not None:
                return value
        raise NavigationTimeout(error)

    # 读取最新规划状态与告警。
    def status(self, timeout=3):
        started = time.monotonic()
        code, warning = self._wait(
            lambda: self._fresh(self.planner) if self.planner and self.planner[0] > started else None,
            timeout, "未收到新的 NOS 规划器状态。",
        )
        return {"Value": 0, "Status": 0 if (code, warning) == PLANNER_IDLE else 3, "ErrorCode": warning,
                "planner_status": code, "planner_warning": warning}

    # 确认规划器空闲后再继续。
    def require_idle(self):
        status = self.status()
        if status["Status"] != 0:
            raise NavigationError(f"NOS 规划器未就绪（状态 {status['planner_status']}，告警 {status['planner_warning']}）。")
        return status

    # 等待新采集的定位数据表明机器狗已经停稳。
    def stable_pose(self, timeout):
        # 到点回执可能先于新位姿到达，等待本次停稳检查开始后采集的样本。
        self.poses.clear()
        self.last_stamp = max(self.last_stamp, time.time_ns())

        def stopped():
            if (self._fresh(self.location) == 0 and self.poses and time.monotonic() - self.poses[-1][0] < .35
                    and pose_is_stable(self.poses)):
                return self.poses[-1][1]
            return None

        return self._wait(stopped, timeout, "在时限内未确认 NOS 定位正常且机器狗停稳。")

    # 汇总规划器状态、服务可用性和停稳情况。
    def diagnostics(self):
        status = self.status()
        pose = dict(zip(POSE_FIELDS, self.stable_pose(4)))
        motion = self._fresh(self.motion)
        return {"backend": "nos", "planner_status": status["planner_status"], "planner_warning": status["planner_warning"],
                "goal_service_ready": self.goal.wait_for_service(timeout_sec=2),
                "parameter_service_ready": self.params.wait_for_service(timeout_sec=2),
                "obstacle_service_ready": self.obstacle.wait_for_service(timeout_sec=2),
                "navigation_gait": motion == (STANDING_CONTROL, NAVIGATION_GAIT),
                "pose": pose, "pose_stable": True}

    # 调用原厂服务并检查是否收到预期回执。
    def _call(self, client, request, field, label, expected=True):
        if not client.wait_for_service(timeout_sec=2):
            raise NavigationConnectionError(f"NOS {label}接口未就绪。")
        try:
            future = client.call_async(request)
            reply = self._wait(lambda: future.result() if future.done() else None, 5, f"NOS {label}未确认。")
        except (RuntimeError, OSError) as error:
            self.usable = False
            raise NavigationConnectionError(f"NOS {label}通信中断（{type(error).__name__}）。") from error
        actual = getattr(reply, field)
        if type(actual) is not type(expected) or actual != expected:
            raise NavigationError(f"NOS 接口拒绝{label}。")

    # 检查起立与运动状态，并准备导航步态。
    def prepare_navigation_gait(self):
        motion_state, gait = self._wait(lambda: self._fresh(self.motion), 3, "未收到机身运动状态。")
        if motion_state != STANDING_CONTROL:
            raise NavigationError("机器狗尚未起立并进入运动控制状态，请用 G12 起立后重试。")
        expected = STANDING_CONTROL, NAVIGATION_GAIT
        if gait != NAVIGATION_GAIT:
            if self.navigation_gait_prepared:
                raise NavigationError("巡检期间已退出导航平地步态，请用 G12 核实。")
            request = self.integer_service.Request(command=NAVIGATION_GAIT)
            self._call(self.gait_service, request, "result", "切换导航平地步态（请确认 G12 已在导航模式）",
                       expected=1)
            self._wait(lambda: True if self._fresh(self.motion) == expected else None, 4,
                       "机身未确认导航平地步态，请核对 G12 导航模式和机身告警。")
            print("已切换到导航平地步态。", flush=True)
        self.navigation_gait_prepared = True

    # 为目标点准备速度、前进或倒退等导航参数。
    def _parameters(self, reverse):
        try:
            import yaml
            config = yaml.safe_load((PLANNER_CONFIG / "localplanner.yaml").read_text())
            profiles = yaml.safe_load((PLANNER_CONFIG / "robot_profiles.yaml").read_text())
            hardware = tomllib.loads(HARDWARE_CONFIG.read_text()) if HARDWARE_CONFIG.is_file() else {}
            model = hardware.get("hardware", {}).get("model") or hardware.get("model")
            if isinstance(model, str) and model not in profiles:
                model = model.partition("_")[0]
            if model not in profiles:
                model = yaml.safe_load((PLANNER_CONFIG / "robot_type.yaml").read_text())["robot_type"]
            profile = profiles[model]["line_nav"]
            near_distance = float(config["r_align"])
            heading_limit = math.radians(float(config["trackxy_adjust_yaw_min_"]))
            values = {
                "max_speed_y": float(config["maxSpeedY"]),
                "max_theta": float(config["maxTheta"]),
                "barking_deceleration": float(config["barking_deceleration"]),
                "stop_distance": max(1.2, float(config["stop_distance"])),
                "xy_tolerance": float(config["xy_tolerance"]),
                "yaw_tolerance": float(config["yaw_tolerance"]),
                "dl_min_yaw": float(profile.get("dl_min_yaw", profile["dl_line_yaw_min"])),
                "dl_min_x": float(profile["dl_min_x"]),
                "dl_min_y": float(profile["dl_min_y"]),
                "dl_line_yaw_min": float(profile["dl_line_yaw_min"]),
            }
        except (ImportError, KeyError, ValueError, TypeError, OSError) as error:
            raise NavigationError("无法读取原厂 NOS 规划器参数。") from error
        if (any(not math.isfinite(v) or v <= 0 for v in (*values.values(), near_distance, heading_limit))
                or values["dl_min_x"] > .5 or heading_limit >= math.pi / 2):
            raise NavigationError("原厂 NOS 规划器参数不适用于巡检。")
        params = self.param_type.Request(
            directline_mode=True, max_speed_x=1.2, judge_close=0., backward_mode=float(reverse), **values,
        )
        return params, near_distance, heading_limit

    # 执行单个目标点的导航并等待结果。
    def navigate(self, name, point, _map_id, timeout, value=0, *, verify_origin=None):
        self.require_idle()
        stopped = dict(zip(POSE_FIELDS, self.stable_pose(4)))
        if verify_origin is not None:
            verify_origin(stopped)
        params, near_distance, heading_limit = self._parameters(point.get("reverse", False))
        if name == "E" and point.get("reverse", False):
            # 让原厂规划器统一处理出发朝向和倒退行驶。
            # 这样无需额外发送一个原地转向目标。
            print("前往 E：直接下发倒退目标，由原厂规划器处理转向和行驶。", flush=True)
            result = self._send_goal(name, point, params, timeout, value)
            return result | {"departure_alignment": {"status": "vendor_planner"}}
        departure = {"status": "near_goal"}
        if distance_xy(stopped, point) > near_distance:
            heading, error = departure_heading(stopped, point)
            departure = {"status": "already_aligned", "initial_error_deg": math.degrees(error)}
            if abs(error) >= heading_limit:
                print(f"前往 {name} 前对齐行进方向（偏差 {abs(math.degrees(error)):.1f}°）。", flush=True)
                # 让原厂规划器在当前坐标转向，保留其转向区域停障检测。
                align = stopped | {"yaw_rad": heading}
                align_params = copy(params)
                align_params.backward_mode = 0.
                align_params.yaw_tolerance = min(params.yaw_tolerance, heading_limit * 2 / 3)
                self._send_goal(f"{name} 前对齐", align, align_params, min(timeout, ALIGN_TIMEOUT_S), value)
                settled = dict(zip(POSE_FIELDS, self.stable_pose(4)))
                self.require_idle()
                if distance_xy(stopped, settled) > ALIGN_MAX_SHIFT_M:
                    raise NavigationError(f"前往 {name} 前对齐时位置偏移过大，巡检已暂停。")
                if verify_origin is not None:
                    verify_origin(settled)
                _, error = departure_heading(settled, point)
                departure["status"] = "adjusted"
                print(f"前往 {name} 前已对齐并停稳（偏差 {abs(math.degrees(error)):.1f}°）。", flush=True)
            departure["final_error_deg"] = math.degrees(error)
        result = self._send_goal(name, point, params, timeout, value)
        return result | {"departure_alignment": departure}

    # 向原厂规划器提交目标并观察执行过程。
    def _send_goal(self, name, point, params, timeout, value):
        if not self.goal.wait_for_service(timeout_sec=2):
            raise NavigationConnectionError("NOS 目标点接口未就绪。")
        path = planner_log_path()
        evidence = GoalEvidence(point)
        goal = self.goal_type.Request()
        pose = goal.pose
        pose.header.frame_id = "map"
        pose.pose.position.x = point["x_m"]
        pose.pose.position.y = point["y_m"]
        pose.pose.position.z = point["z_m"]
        pose.pose.orientation.z = math.sin(point["yaw_rad"] / 2)
        pose.pose.orientation.w = math.cos(point["yaw_rad"] / 2)
        with path.open(encoding="utf-8", errors="replace") as log:
            if self.map_info != active_map():
                raise NavigationError("准备发点时 NOS 地图或定位服务发生变化。")
            self.prepare_navigation_gait()
            self._call(self.params, params, "is_success", "设置导航参数")
            # 原厂规划器的命令 1 开启停障，并返回整数 1。
            self._call(self.obstacle, self.integer_service.Request(command=1), "result", "开启停障", expected=1)
            self.require_idle()
            self.prepare_navigation_gait()
            if self.map_info != active_map():
                raise NavigationError("发点前 NOS 地图或定位服务发生变化。")
            pose.header.stamp = self.node.get_clock().now().to_msg()
            log.seek(0, os.SEEK_END)
            self._call(self.goal, goal, "result", f"接收 {name} 点")
            next_map_check = 0.

            def finished():
                nonlocal next_map_check
                now = time.monotonic()
                if now >= next_map_check:
                    if self.map_info != active_map():
                        raise NavigationError("导航期间 NOS 地图或定位服务发生变化。")
                    next_map_check = now + 1
                evidence.read_new_lines(log, path)
                if evidence.reached and self._fresh(self.planner) == PLANNER_IDLE:
                    return {"Value": value, "Status": 4, "ErrorCode": 0,
                            "backend": "nos", "planner_result": "reached"}
                return None

            return self._wait(finished, timeout, f"未收到 NOS 对 {name} 点的明确到达记录。")
