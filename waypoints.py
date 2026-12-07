"""在 NOS 导航主机查询地图位姿，并录制和查看巡检点位。"""

# 点位管理命令：查询定位、录制点位以及列出路线。

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib


MAP_ROOT = Path("/var/opt/robot/data/maps")
POINTS_FILE = Path(__file__).resolve().with_name("waypoints.json")
POINT_NAMES = ("A", "B", "C", "D", "E")
POSE_FIELDS = ("x_m", "y_m", "z_m", "yaw_rad")
STABLE_SECONDS = 0.6
MIN_SPACING_M = 0.05
MIN_TURN_RAD = math.radians(15)



# 地图或点位操作失败时使用的异常。
class WaypointError(Exception):
    pass



# 计算两个位置在地图平面内的距离。
def distance_xy(first, second):
    return math.hypot(first["x_m"] - second["x_m"], first["y_m"] - second["y_m"])



# 计算两个朝向之间的最小角度差。
def yaw_distance(first, second):
    return abs(math.remainder(first["yaw_rad"] - second["yaw_rad"], math.tau))



# 检查路线中相邻点位是否满足基本要求。
def check_adjacent_points(points):
    for first, second in zip(POINT_NAMES, POINT_NAMES[1:]):
        if first not in points or second not in points:
            continue
        if (distance_xy(points[first], points[second]) < MIN_SPACING_M
                and yaw_distance(points[first], points[second]) < MIN_TURN_RAD):
            raise WaypointError(f"{first} 和 {second} 的位置与朝向过于接近，请核对录点。")



# 查询当前激活地图的完整名称和编号。
def active_map():
    service = subprocess.run(
        ["systemctl", "show", "localization.service", "--no-pager", "-p", "ActiveState",
         "-p", "InvocationID"],
        capture_output=True, text=True, check=True, timeout=3,
    )
    info = dict(line.split("=", 1) for line in service.stdout.splitlines())
    invocation = info.get("InvocationID")
    if info.get("ActiveState") != "active" or not invocation:
        raise WaypointError("原厂定位服务未就绪。请在手柄上确认地图和定位状态。")

    root = MAP_ROOT.resolve(strict=True)
    link = root / "active"
    if not link.is_symlink():
        raise WaypointError("找不到原厂当前地图的 active 链接。")
    target = link.resolve(strict=True)
    if target.parent != root or not (target / "occ_grid.yaml").is_file():
        raise WaypointError(f"当前地图没有可用的默认栅格配置：{target}")
    with (target / "occ_grid_id_map.toml").open("rb") as config:
        grids = tomllib.load(config).get("grids", [])
    ids = [grid.get("id") for grid in grids if grid.get("name") == "occ_grid"]
    if len(ids) != 1 or type(ids[0]) is not int or ids[0] < 0:
        raise WaypointError("无法从原厂地图配置确认 occ_grid 的编号。")
    return target.name, ids[0], invocation, link.lstat().st_mtime_ns



# 从定位消息提取位置与朝向。
def odometry_pose(message):
    position = message.pose.pose.position
    q = message.pose.pose.orientation
    length = math.hypot(q.x, q.y, q.z, q.w)
    if not math.isfinite(length) or abs(length - 1) > 0.01:
        raise WaypointError("收到的位姿朝向无效。")
    x, y, z, w = (value / length for value in (q.x, q.y, q.z, q.w))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    values = position.x, position.y, position.z, yaw
    if not all(map(math.isfinite, values)):
        raise WaypointError("收到的位姿坐标无效。")
    return values



# 根据连续位姿判断机器狗是否基本停稳。
def pose_is_stable(samples):
    first_time, first = samples[0]
    if len(samples) < 4 or samples[-1][0] - first_time < STABLE_SECONDS:
        return False
    return all(
        math.dist(first[:3], pose[:3]) <= 0.03
        and abs(math.remainder(pose[3] - first[3], math.tau)) <= math.radians(3)
        for _, pose in samples
    )



# 读取当前地图、定位状态及机器狗位姿。
def read_map_pose(timeout, require_stable):
    try:
        import rclpy
        from drdds.msg import LocationStatus
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
    except ImportError as error:
        raise WaypointError(f"ROS 2 依赖无法导入：{error}。请通过 waypoints.sh 启动。") from error

    samples = deque()
    last_location = None
    last_stamp = 0
    pose_issue = "尚未收到 /ODOM"

    def on_location(message):
        nonlocal last_location
        last_location = time.monotonic(), int(message.data.total_status)
        if last_location[1] not in (0, 2):
            samples.clear()

    def on_odometry(message):
        nonlocal last_stamp, pose_issue
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if message.header.frame_id != "map":
            pose_issue = f"/ODOM 坐标系应为 map，实际为 {message.header.frame_id!r}"
        elif stamp <= 0 or abs(time.time_ns() - stamp) > 1_000_000_000:
            pose_issue = "/ODOM 时间戳过期或与主机时钟不一致"
        elif not last_location or time.monotonic() - last_location[0] > 1.5:
            pose_issue = "正在等待新的 /LOCATION_STATUS"
        elif last_location[1] not in (0, 2):
            pose_issue = f"定位状态为 {last_location[1]}，当前不能录点"
        else:
            if stamp <= last_stamp:
                return
            try:
                pose = odometry_pose(message)
            except WaypointError as error:
                pose_issue = str(error)
            else:
                now = time.monotonic()
                if samples and now - samples[-1][0] > 0.35:
                    samples.clear()
                last_stamp = stamp
                samples.append((now, pose))
                while len(samples) > 1 and now - samples[1][0] >= STABLE_SECONDS:
                    samples.popleft()
                pose_issue = "位姿仍在变化，请松开摇杆并停稳"
                return
        samples.clear()

    rclpy.init(domain_id=0)
    node = None
    try:
        node = rclpy.create_node(f"s10_waypoint_recorder_{os.getpid()}")
        node.create_subscription(LocationStatus, "/LOCATION_STATUS", on_location, qos_profile_sensor_data)
        node.create_subscription(Odometry, "/ODOM", on_odometry, qos_profile_sensor_data)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(0.15, max(0.0, deadline - time.monotonic())))
            now = time.monotonic()
            if not last_location or now - last_location[0] > 1.5:
                samples.clear()
                continue
            if samples and now - samples[-1][0] <= 0.35:
                if not require_stable or pose_is_stable(samples):
                    return samples[-1][1], last_location[1]
        if not last_location or time.monotonic() - last_location[0] > 1.5:
            raise WaypointError("等待 /LOCATION_STATUS 超时。请检查原厂定位和 ROS 通信。")
        if last_location[1] not in (0, 2):
            raise WaypointError(f"定位状态为 {last_location[1]}，请先恢复定位。")
        raise WaypointError(f"获取位姿超时：{pose_issue}。")
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()



# 读取旧版点位文件。
def read_saved(path=POINTS_FILE):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return validate_saved(data, path)



# 检查已保存路线的基本格式。
def validate_saved(data, source):
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise WaypointError(f"无法识别录点文件格式：{source}")
    points = data.get("points")
    if not isinstance(points, dict) or any(
        name not in POINT_NAMES or not isinstance(point, dict) or type(point.get("reverse", False)) is not bool or any(
            type(point.get(field)) not in (int, float) or not math.isfinite(point[field])
            for field in POSE_FIELDS
        ) for name, point in points.items()
    ):
        raise WaypointError(f"录点文件含有无效的点位：{source}")
    return data



# 提供查询位姿、录点和查看路线的命令行入口。
def main():
    from route_store import RouteStore

    parser = argparse.ArgumentParser(description="读取和保存 S10 Pro 地图点位")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="显示当前地图的路线")
    listing.add_argument("--route", help="显示指定路线的全部点位")
    pose = commands.add_parser("pose", help="显示当前地图位姿")
    record = commands.add_parser("record", help="停稳后保存当前位置和朝向")
    for command in (pose, record):
        command.add_argument("--timeout", type=float, default=8, help="等待读数的秒数")
    record.add_argument("name", type=str.upper, choices=POINT_NAMES)
    record.add_argument("--route", required=True)
    record.add_argument("--replace", action="store_true", help="重录同名点位")
    direction = record.add_mutually_exclusive_group()
    direction.add_argument("--reverse", action="store_true", default=None, help="倒退前往此点")
    direction.add_argument("--forward", action="store_false", dest="reverse", help="前进前往此点")
    args = parser.parse_args()
    try:
        if args.command == "list":
            store, map_info = RouteStore(), active_map()
            data = store.select(map_info, args.route) if args.route else store.list_current(map_info)
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return 0
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("--timeout 必须是大于 0 的有限数字")
        map_info = active_map()
        values, status = read_map_pose(args.timeout, require_stable=args.command == "record")
        if active_map() != map_info:
            raise WaypointError("读取期间地图或定位服务发生变化，请重试。")
        point = dict(zip(POSE_FIELDS, (round(value, 6) for value in values)))
        point["yaw_deg"] = round(math.degrees(values[3]), 2)
        point["recorded_at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        result = {"map_name": map_info[0], "map_id": map_info[1], "frame": "map", "localization_status": status}
        if args.command == "record":
            if args.reverse is not None:
                point["reverse"] = args.reverse
            store = RouteStore()
            store.record(args.route, args.name, point, map_info, args.replace)
            result.update(point_name=args.name, route_name=args.route, saved_to=str(store.path))
        print(json.dumps(result | point, ensure_ascii=False, indent=2))
        return 0
    except (WaypointError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"录点程序错误：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
