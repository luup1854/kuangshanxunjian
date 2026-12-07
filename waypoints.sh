#!/usr/bin/env bash
# 遇到错误立即退出，避免在环境没有准备好时继续录点。
set -e

ros_setup=/opt/ros/jazzy/setup.bash
if [[ ! -r "$ros_setup" ]]; then
    printf '录点程序错误：找不到 ROS 2 环境 %s\n' "$ros_setup" >&2
    exit 1
fi

# 加载机器人使用的 ROS 环境，再把输入的参数原样交给录点程序。
source "$ros_setup"
exec /usr/bin/python3 -B "$(dirname -- "$(realpath -- "$0")")/waypoints.py" "$@"
