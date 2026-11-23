# S10 Pro 矿山巡检压力表识别

开发主机是 S10 Pro 的 NOS `10.21.33.106`。这一步用 ROS 2 Jazzy 和 ARM64 环境验证导航状态与 AOS 视频，项目路径为 `/userdata/s10-gauge-inspection`。

- `/ODOM` 验证标准 ROS 2 消息可读取。
- `/LOCATION_STATUS` 验证容器能读取实机的 drdds 消息。消息类型从 NOS 已安装的 `drdds-ros2-msgs` 导出。
- `/NAV_STATUS` 在静止时可检查发布者是否存在。逐点到达联调需要另行验证。
- 前视 RTSP 地址为 `rtsp://10.21.33.103:8554/video4`，通过 TCP 解码一帧。其他相机可用 `S10_RTSP_URL` 指定。

## 准备镜像和依赖

通过联网电脑获取官方 `ros:jazzy-ros-base-noble` 的 `linux/arm64` 镜像归档，在 NOS 上用 `sudo docker load -i` 导入。将 Python 3.12 的 ARM64 PyAV wheel 放入 `runtime/wheels/`，在 NOS 项目目录运行：

```bash
bash prepare-runtime.sh
sudo docker build --network=none --pull=false -t s10-gauge-inspection:jazzy-v0.1 .
```

## 联通测试

```bash
sudo docker run --rm --network=host --ipc=host \
  --user "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  s10-gauge-inspection:jazzy-v0.1
```

检查 JSON 中的 `odometry` 和 `localization` 均有数据，`decoded_frames` 等于 1。定位状态值用于观察实机定位，通信验收以能收到消息为准。读表和播报接在这个通讯环境的后续开发阶段。
