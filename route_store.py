"""按原厂地图全名与 MapID 保存巡检路线。"""

# 路线存储：按地图和路线名管理点位，避免不同地图互相覆盖。

import fcntl
import json
from pathlib import Path

from inspection_media import atomic_write
from waypoints import POINT_NAMES, WaypointError, active_map, check_adjacent_points, read_saved, validate_saved


ROUTES_FILE = Path(__file__).resolve().with_name("routes.json")



# 检查路线名称是否符合存储要求。
def validate_name(name):
    if not isinstance(name, str) or not name or name != name.strip() or len(name) > 80 or not name.isprintable():
        raise WaypointError("路线名须为 1 至 80 个可显示字符，首尾不能有空格。")



# 使用地图名、地图编号和路线名唯一标识路线。
def route_key(route):
    return route["map_name"], route["map_id"], route["route_name"]



# 检查路线所属地图及点位数据是否完整有效。
def validate_route(route, source):
    validate_saved(route, source)
    name, map_id = route.get("map_name"), route.get("map_id")
    if (not isinstance(name, str) or not name or not name.isprintable()
            or type(map_id) is not int or map_id < 0 or route.get("frame") != "map"):
        raise WaypointError(f"路线缺少有效的完整地图名、MapID 或坐标系：{source}")
    validate_name(route.get("route_name"))
    check_adjacent_points(route["points"])



# 读取、写入和查询项目路线文件。
class RouteStore:
    def __init__(self, path=ROUTES_FILE):
        self.path = path

    # 读取路线文件，并以地图和路线组合检查是否重复。
    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("routes"), list):
            raise WaypointError(f"无法识别路线文件格式：{self.path}")
        routes = {}
        for route in data["routes"]:
            validate_route(route, self.path)
            key = route_key(route)
            if key in routes:
                raise WaypointError(f"路线文件内同一地图有重名路线：{key}")
            routes[key] = route
        return routes

    # 把路线列表安全写入 JSON 文件。
    def _write(self, routes):
        data = {"schema_version": 1, "routes": [routes[key] for key in sorted(routes)]}
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        atomic_write(self.path, payload.encode("utf-8"))

    # 只列出当前激活地图下的路线。
    def list_current(self, map_info):
        routes = self._read()
        return {"map_name": map_info[0], "map_id": map_info[1], "routes": [
            {"route_name": key[2], "points": [name for name in POINT_NAMES if name in routes[key]["points"]]}
            for key in sorted(routes) if key[:2] == map_info[:2]
        ]}

    # 按当前地图和路线名查找路线，禁止跨图误用。
    def select(self, map_info, name, complete=False):
        validate_name(name)
        route = self._read().get((*map_info[:2], name))
        if route is None:
            raise WaypointError(f"当前地图 {map_info[0]}（MapID {map_info[1]}）没有路线 {name!r}，拒绝跨图执行。")
        if complete and set(route["points"]) not in (set(POINT_NAMES[:4]), set(POINT_NAMES)):
            raise WaypointError(f"路线 {name!r} 需要在当前地图录齐 A、B、C、D，五点路线还需要 E。")
        return route

    # 导入旧点位文件，遇到同名不同内容时不覆盖。
    def import_legacy(self, source, name):
        legacy = read_saved(source)
        if legacy is None:
            raise WaypointError(f"找不到旧点位文件：{source}")
        route = legacy | {"route_name": name}
        validate_route(route, source)
        key = route_key(route)
        with self.path.with_name(".waypoints.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            routes = self._read()
            if key in routes:
                if routes[key] == route:
                    return route, False
                raise WaypointError(f"地图 {key[0]} 的路线 {name!r} 已存在，未覆盖。")
            routes[key] = route
            self._write(routes)
        return route, True

    # 加锁保存点位，重录已有点位时需要明确指定替换。
    def record(self, route_name, name, point, map_info, replace):
        validate_name(route_name)
        map_name, map_id = map_info[:2]
        key = map_name, map_id, route_name
        with self.path.with_name(".waypoints.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if active_map() != map_info:
                raise WaypointError("录点期间地图或定位服务发生变化，请重新录点。")
            routes = self._read()
            route = routes.get(key, {
                "schema_version": 1, "map_name": map_name, "map_id": map_id,
                "route_name": route_name, "frame": "map", "points": {},
            })
            previous = route["points"].get(name)
            if previous is not None:
                if not replace:
                    raise WaypointError(f"路线 {route_name!r} 已有 {name} 点。重录时请加 --replace。")
                if "reverse" not in point and "reverse" in previous:
                    point = point | {"reverse": previous["reverse"]}
            route = route | {"points": route["points"] | {name: point}}
            validate_route(route, self.path)
            routes[key] = route
            self._write(routes)
