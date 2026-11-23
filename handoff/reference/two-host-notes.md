# S10 Pro 双主机代码清单

本次通过 SSH 只读检查了导航主机 `10.21.33.106` 和运动主机 `10.21.33.103`。报告记录了实际读到的代码和接口字段。原厂程序、配置和地图保留在机器人上。

## NOS 导航主机 `10.21.33.106`

已下载项目的源码副本，存放在同目录的 `s10-gauge-inspection-source`。

| 文件或接口 | 用途 | 本次确认 |
|---|---|---|
| `s10-gauge-inspection-source/README.md` | 说明 ROS 2 Jazzy、ARM64 和 PyAV 环境 | 记录了当前验证目标及前摄地址。 |
| `s10-gauge-inspection-source/probe.py` | 读取 `/ODOM`、`/LOCATION_STATUS`，从 AOS 解码一帧前摄图像 | `/ODOM` 目前只输出坐标系名称和 X/Y 位置，未提取朝向。`/NAV_STATUS` 目前只检查发布者数量。视频部分只返回分辨率和编码格式。 |
| `s10-gauge-inspection-source/Dockerfile`、`prepare-runtime.sh` | 打包原厂 DDS 消息和 ARM64 视频依赖 | 适合在后续部署阶段查看。本次未构建或启动容器。 |
| `/opt/ros/jazzy/share/drdds/msg/LocationStatus.msg`、`LocationStatusValue.msg` | 定位状态接口 | 消息包含定位总状态、执行状态、匹配误差相关状态和输入状态。 |
| `/opt/ros/jazzy/share/drdds/msg/NavParam.msg` | 导航参数接口 | 已读到下方字段。接口定义本身无法证明遥控器里保存的路线已经使用这些字段。 |
| `/opt/robot/share/localization/README.md`、`/opt/robot/share/slam/README.md` | 原厂定位和建图说明 | 已确认文件存在，适合按需查阅。 |

`NavParam.msg` 中与读表点位最相关的字段如下。字段和单位来自设备上安装的消息定义。

| 字段 | 含义 |
|---|---|
| `target_pose` | `geometry_msgs/PoseStamped` 类型，记录目标位置、姿态和参考坐标系。 |
| `xy_tolerance` | 到点位置容差。 |
| `yaw_tolerance` | 到点朝向容差。 |
| `point_mode` | `0` 为过渡点，`1` 为任务点。 |
| `parking_time` | 到点暂停时长，单位为毫秒。应在当前固件和巡检入口实测。 |

`NavCmdValue.msg` 记录的是前后、横向和转向速度。读表项目需要的是原厂多点巡检的到点事件，或者官方单点导航的完成状态。`NavSat.msg` 是卫星定位数据。先用 `probe.py` 的定位和视频部分验证拍摄条件。

## AOS 运动主机 `10.21.33.103`

当前可访问的 SSH 环境中找到了以下原厂配置路径，暂未发现适用于本项目的相机服务或机身播报源码。已确认 `ffmpeg` 和 `aplay` 程序存在，尚未验证该环境能访问机身扬声器。

| 文件或接口 | 对项目的用途 |
|---|---|
| `/var/opt/robot/conf/usb_cam_multi_node/multi_camera_params.yaml` | 相机配置，遇到视频画质和分辨率问题时优先核对。 |
| `/var/opt/robot/conf/usb_cam_multi_node/mediamtx.yml` | 视频服务配置，遇到 RTSP 端口或流路径问题时按需核对。 |
| `rtsp://10.21.33.103:8554/video4` | 前摄默认 RTSP 地址。现有 `probe.py` 已包含读取代码，可以在 `decode_camera_frame()` 里增加停稳后取帧和保存 JPG。 |

原厂资料列出的默认四路路径为前摄 `/video4`、后摄 `/video0`、左摄 `/video2`、右摄 `/video6`。适用版本和设备实际配置见[官方四路取流说明](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676037)。`.103` 的 SSH 22 端口是原厂文档描述的容器入口。机身音频接口还需在支持的部署环境实测。[S10 常用问答](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676043)

## 建议按这个顺序接代码

1. 在 NOS 用 `probe.py` 验证 ROS 状态能读取、AOS 前摄能取图。先扩展取帧函数，保存一张实机停靠位置的表盘图。
2. 用原厂多点路线实际跑两个任务点，检查收到的信息能否区分各点，并观察停多久。`parking_time` 是固定暂停时长，能否等待外部程序播报结束要另外验证。若多点任务无法联动，再接原厂单点导航。[S10 软件开发指南](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676015)
3. 在机载环境验证音频播放入口和结束状态。取图、读表、播报均可用以后，断开调试电脑验收整轮巡检。

本次两台主机的后续 SSH 连接均超时。导航接口字段已通过终端读取并整理到本文件。设备上的原始接口文件和 AOS 相机配置没有完成文件传输。
