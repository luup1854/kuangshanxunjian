"""Read-only ROS 2 and RTSP connectivity checks for the S10 Pro NOS."""

import argparse
import json
import os
import time


def read_robot_state(wait_seconds):
    import rclpy
    from drdds.msg import LocationStatus
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    result = {"odometry": None, "localization": None}

    def on_odometry(message):
        pos = message.pose.pose.position
        result["odometry"] = {
            "frame": message.header.frame_id,
            "x_m": round(pos.x, 3),
            "y_m": round(pos.y, 3),
        }

    def on_localization(message):
        location = message.data
        result["localization"] = {
            "total_status": location.total_status,
            "matching_error": location.loss_val.matching_error,
        }

    rclpy.init()
    node = rclpy.create_node("s10_inspection_environment_probe")
    try:
        node.create_subscription(Odometry, "/ODOM", on_odometry, qos_profile_sensor_data)
        node.create_subscription(
            LocationStatus, "/LOCATION_STATUS", on_localization, qos_profile_sensor_data
        )
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline and any(value is None for value in result.values()):
            rclpy.spin_once(node, timeout_sec=min(0.25, max(0.0, deadline - time.monotonic())))
        result["nav_status_publishers"] = node.count_publishers("/NAV_STATUS")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return result


def decode_camera_frame(url, wait_seconds):
    import av

    with av.open(
        url,
        options={"rtsp_transport": "tcp"},
        timeout=(wait_seconds, wait_seconds),
    ) as capture:
        frame = next(capture.decode(video=0), None)
        if frame is None:
            raise RuntimeError("RTSP video returned no decodable frame")
        return {
            "codec": capture.streams.video[0].codec_context.name,
            "width": frame.width,
            "height": frame.height,
            "decoded_frames": 1,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.wait_seconds <= 0:
        parser.error("--wait-seconds must be positive")

    url = os.environ.get("S10_RTSP_URL", "rtsp://10.21.33.103:8554/video4")
    try:
        robot = read_robot_state(args.wait_seconds)
    except Exception as exc:
        robot = {"error": str(exc)}
    try:
        camera = decode_camera_frame(url, args.wait_seconds)
    except Exception as exc:
        # Keep authentication data in RTSP URLs out of test logs.
        camera = {"error": type(exc).__name__}

    print(json.dumps({"ros2": robot, "rtsp": camera}, ensure_ascii=False, indent=2))
    ok = bool(robot.get("odometry") and robot.get("localization") and camera.get("decoded_frames"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
