#!/usr/bin/env bash
set -e

ros_setup=/opt/ros/jazzy/setup.bash
if [[ ! -r "$ros_setup" ]]; then
    printf '录点程序错误：找不到 ROS 2 环境 %s\n' "$ros_setup" >&2
    exit 1
fi

source "$ros_setup"
exec /usr/bin/python3 -B "$(dirname -- "$(realpath -- "$0")")/waypoints.py" "$@"
