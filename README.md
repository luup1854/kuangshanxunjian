# S10 Pro 矿山巡检

首次接线、建图、录点和现场试跑请参照 [S10 Pro 矿山巡检操作手册](docs/操作手册.md)。

在 NOS 导航主机 `10.21.33.106` 的 `/home/user/kuangshanxunjian` 运行。Python 3.12 负责录点、调度和保存结果，AOS `10.21.33.103` 提供本体监控协议和相机。取图需要 `ffmpeg`。

当前现场使用五点路线：A 为起点；B、D 用 D435i 相机和 OpenCV 试验性读取电接点压力表；C 试验性读取防爆电接点压力表；E 按点位设置倒退。当前路线示例为 `GaugeNew1130`，启动时仍须核对实际激活地图和完整路线。B/C/D 读数尚未完成现场校准，**不能作为压力安全判断依据**。下文保留了旧四点巡检和单图工具的说明，它们与当前五点流程是不同模式。

项目根目录保留操作入口 `patrol.py`、`waypoints.sh` 和运行模块；`tests/` 存放自动化测试，`field_media/` 存放现场拍摄的图片和视频，`runs/` 存放巡检记录。`routes.json`、`waypoints.json`、`gauge_calibration*.json`、`gauge_calibration/` 和 `audio_cache/` 是现有路线、表盘参考资料或播报缓存，请保留。原先放在根目录的现场图片和视频已移到 `field_media/`，文件名不变。未接入实机的旧实验代码归档于 `/home/user/kuangshanxunjian-retired-20261130/`。

## 代码分工

- `patrol.py` 和 `three_gauge_patrol.py` 负责入口、现场检查和 A～E 巡检顺序。
- `waypoints.py`、`route_store.py` 和 `s10_nos_navigation.py` 负责录点、路线和 NOS 导航。
- `g12_android/`、`g12_voice.py`、`g12_audio.py` 负责 G12 按 A 键录音、传输和本地口令识别。
- `d435_camera.py`、`d435_inspection.py`、`gauge_cv_runtime.py`、`gauge_needle.py` 负责取图、裁剪和表盘指针分析。
- `speech_cache.py`、`play_on_aos.py` 负责本地固定语音和运动主机播放；`qwen_omni.py` 用于按需生成语音及可选画面描述。

G12 语音启动使用 `--voice-trigger`；旧命令中附带的 `--voice-g12-a-key` 仍可使用。默认不带语音参数时保留终端输入 `START` 的方式。

## 先在 NOS 跑模拟

```bash
cd /home/user/kuangshanxunjian
python3 -B patrol.py run
python3 -B -m unittest -v
```

默认模拟是旧四点模式：从 A 起步，B 是观察点。模拟使用交接图、模拟千问流和模拟播放回执，执行流解析和音频转换；`run --gate manual` 可模拟在 B 等 `continue`。五点模拟命令见下方“D435i 五点读表联调”。每轮结果保存在 `runs/`。

## 建图和定位

先用 `drmap map list` 查看激活地图。已有可用地图时可直接录点。需要新图时，在现场准备好手柄和建图区域，运行以下命令。启动建图后由操作员按原厂流程手动走一圈，停稳后结束建图。

```bash
drmap map list
drmap map disk
drmap mapping start gauge_room_demo --no-rviz
```

```bash
drmap mapping stop
drmap map list
systemctl is-active localization.service
```

等地图加载后，在 G12 或 RViz 核对当前定位及朝向。需要初始化时使用 `localization.rviz` 的 `2D Pose Estimate` 按原厂指引操作。 [软件使用指南](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676041)

## 按地图选择路线与录点

已有 A、B、C、D 已从旧 `waypoints.json` 迁移为 `room_abc_test-20261120-120803`（MapID 0）的 `Task3`。路线名沿用项目原先记录的 G12 对应关系。程序按完整地图名及 MapID 筛选 `routes.json`；各地图可有同名路线。请先用原厂方式激活地图，确认定位，就可列出并选择对应路线。导入保留原文件，同名且内容冲突时拒绝覆盖。

```bash
python3 -B patrol.py routes list
python3 -B patrol.py routes list --route Task3
python3 -B patrol.py routes import --route Task3 --file waypoints.json
```

在新地图或新增路线时，现场人员逐个把狗摆到各站位，停稳后运行对应录点。B、D 点应对准各自的表盘。两个相邻点可以在原地转向，末点可回到起点。向目标点倒退时，在该目标点录入命令中加 `--reverse`。重录点位用 `--replace`，原来已设定的方向会保留，可用 `--forward` 或 `--reverse` 改向。以下为旧四点路线示例；当前五点路线还需录入 E 点，并按现场返航方向设置 `--reverse`。

```bash
./waypoints.sh pose
./waypoints.sh record A --route 巡检线一
./waypoints.sh record B --route 巡检线一
./waypoints.sh record C --route 巡检线一
./waypoints.sh record D --route 巡检线一 --reverse
./waypoints.sh list --route 巡检线一
```

## 验证原厂 TLS 接口

本体监控协议默认连接 AOS 的 TLS `30003`，验证服务端证书。按厂家提供的 CA 和证书名称配置。`S10_AOS_HOST`、`S10_TLS_PORT` 可覆盖连接地址，`S10_TLS_SERVER_NAME` 可指定证书验证名称。若交付配置要求客户端证书，设置 `S10_TLS_CLIENT_CERT` 和 `S10_TLS_CLIENT_KEY`。 [软件开发指南](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676015)

```bash
export S10_TLS_CA_FILE=/path/to/vendor-ca.pem
export S10_TLS_SERVER_NAME=localhost
python3 -B patrol.py pose
python3 -B patrol.py nav-status
```

上例的 `localhost` 来自本机 AOS 出示的证书 SAN，TCP 仍连接 `10.21.33.103`。更换证书后以厂家确认的名称为准。拿到 CA 后也可用下列原厂协议命令替代 ROS 2 录点命令，仍然是在各点停稳后逐条录入。

```bash
python3 -B patrol.py record A --route 巡检线一
python3 -B patrol.py record B --route 巡检线一
python3 -B patrol.py record C --route 巡检线一
python3 -B patrol.py record D --route 巡检线一 --reverse
./waypoints.sh list
```

`patrol.py pose` 和 `record` 使用开发指南 §1.4.2 读取地图位姿。两种录点入口都写 `routes.json`，检查地图、定位和站位一致性。

## 在 B 单独验收取图、识别和语音

先将狗放在 B 的观察姿态并停稳。相机默认左摄 `/video2`，NOS 已实测能取到 JPG。需要前摄时设置 `S10_RTSP_URL=rtsp://10.21.33.103:8554/video4`，单独验证取图。核对图里能看见要观察的对象。 [四路 RTSP 说明](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676037)

```bash
python3 -B patrol.py capture b-camera-check.jpg
```

自动观察使用 `qwen3.5-omni-plus`，默认音色 `Tina`。程序自动读取项目内权限为 `600` 的 `.env`。当前使用千问 AI 平台按量付费入口，`.env` 中的 `QWEN_API_KEY` 和 `QWEN_API_URL` 应配套更换。终端中的千问配置优先于 `.env`，旧的 `.qwen-api-key` 仍可作为密钥后备。程序沿用当前终端的 HTTPS 代理配置，或读取项目现有 `.ark-https-proxy`。 [千问 AI 平台全模态接口](https://platform.qianwenai.com/docs/developer-guides/speech/multimodal-speech)

```bash
python3 -B patrol.py omni b-camera-check.jpg
python3 -B play_on_aos.py --check
python3 -B patrol.py aos-play voice-samples/zf_001.wav
python3 -B patrol.py omni b-camera-check.jpg --play
```

播放沿用 NOS 到 AOS `user@10.21.33.103` 的已授权 SSH 会话和 ALSA `plughw:CARD=rockchipes8388,DEV=0`。适配器等待 `aplay` 成功退出，再返回本次请求的完成回执。

现场需要重建授权会话时，可以使用一个新的控制套接字路径。在之后运行播放和巡检的同一终端保留该环境变量。

```bash
export S10_AUDIO_SSH_CONTROL_PATH="$HOME/.ssh/s10-audio-$(date +%s-%N)-%C"
ssh -MNf -o StrictHostKeyChecking=yes -o ControlPath="$S10_AUDIO_SSH_CONTROL_PATH" user@10.21.33.103
python3 -B play_on_aos.py --check
```

## 压力表结构化读数和原有单图命令

豆包视觉调用默认使用方舟北京区 Chat Completions，模型为 `doubao-seed-2-1-lite-260915`。如需覆盖，设置 `ARK_MODEL` 或完整的 `ARK_API_URL`。程序自动读取项目的私有 `.ark-api-key` 文件，当前 Shell 设置了 `ARK_API_KEY` 时，以环境变量为准。识别命令会发送指定 JPG，并给出可直接播报的简短中文画面描述。 [方舟视觉接口](https://docs.volcengine.com/docs/ark/image-understanding?lang=zh) · [方舟模型列表](https://docs.volcengine.com/docs/ark/model-list?lang=zh)

```bash
python3 -B patrol.py recognize observation-test.jpg
```

### 试听原厂音色

设备当前配置的原厂音色为 `lanxiaoyang`。已安装的音频接口按编号播放预置 WAV。可以复用已登录的 AOS SSH 连接，通过硬件扬声器试听原厂文件。

```bash
export S10_AUDIO_SSH_CONTROL_PATH="$HOME/.ssh/s10-audio-%C"
ssh -T -o ControlPath="$S10_AUDIO_SSH_CONTROL_PATH" user@10.21.33.103 \
  "aplay -q -D 'plughw:CARD=rockchipes8388,DEV=0'" \
  < '/opt/robot/share/robot_drivers/audio_node_assets/wav/lanxiaoyang/连接成功.wav'
```

如已配置原厂动态文字适配器，压力表模式可通过 `S10_PLAY_COMMAND` 传入含 `request_id` 和 `text` 的 JSON。适配器须在播完后返回同一 `request_id` 和 `{"status":"completed"}`。压力表模式默认用本地 Kokoro 把已校验读数生成语音。

### 一条命令识别图片并播报

此命令在 NOS 用豆包识别指定图片，再用 `.offline-tts/` 中的 Kokoro 模型离线读出图中主要物体的名称。已建立的 AOS SSH 连接把音频送到机身声卡，播完后终端输出 `completed`。豆包图片识别仍需要网络。 [Kokoro 中文模型和音色](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html)

```bash
python3 -B patrol.py announce observation-test.jpg
```

默认音色 `zf_001`，语速 `0.85` 倍。可通过 `--voice` 选择 `zf_001`、`zf_006`、`zm_010`、`zm_020` 或 `melo`。`--speed` 可以单独调整语速。用 `speech` 试听固定文本，无需调用豆包。四段相同文案的音色样例在 `voice-samples/`。

```bash
python3 -B patrol.py speech '识别到办公椅、背包和纸箱。' --play --voice zm_010 --speed 0.8
python3 -B patrol.py announce observation-test.jpg --voice zf_006 --speed 0.85
```

如已取得微软授权，可配置 `S10_MS_VOICE_DIR`、微软发放的完整音色名 `S10_MS_VOICE_NAME` 和 `EMBEDDED_SPEECH_MODEL_LICENSE`，再加 `--voice microsoft` 使用已安装的嵌入式 SDK。识别文字可单独用 `patrol.py recognize` 查看。 [微软嵌入式语音文档](https://learn.microsoft.com/zh-cn/azure/ai-services/speech-service/embedded-speech)

## 现场运行

### D435i 五点读表联调

`--live-gauges` 使用 D435i 彩色相机：A 停稳后播报“开始矿山巡检”；B、C、D 停稳后播报“开始识别”，取图、截取表盘并用 OpenCV 估算黑针压力。程序在终端打印候选值并播报正常、异常或无法确认；异常时播完三秒警报再继续。D 完成后播报“巡检完毕，准备返航”，E 按路线设置倒退。取图或识别未确认时可能补拍一次，仍失败则播报原因；确认播完并复核位置后继续。导航、播放或位置复核失败时停止。

B/D 表的设定范围为 0.2～0.8 MPa，边界包含在内；当前试验模式对距边界不超过 0.10 MPa 的候选值保留无法确认判断。**OpenCV 使用的角度与参考图尚未完成现场校准，候选值和正常、异常播报不能作为正式压力或安全判断。** 应由操作员用多组现场真实读数核验。`--alarm-at-d` 和 `--paper-gauge-at-c` 的固定内容仅供模拟，实机已禁用。

固定语音存于 `audio_cache/fixed`；`python3 -B speech_cache.py check` 可离线校验。准备或更新缓存使用 `python3 -B speech_cache.py prepare`，需要可用的千问配置。巡检播放已缓存的固定语音不会每次重新生成。C 点默认读取防爆电接点压力表，正常范围为 0.02～0.08 MPa（含边界），终端显示读数，播报正常或异常，异常后报警。C 表需要独立的刻度和量程配置，实机运行前会检查配置。路线配置使用 `"reading_mode": "direct"` 时，B/C/D 从本次截取的表盘读针。默认参考图模式还会检查参考图及其对齐结果。若要切回 C 点千问自由描述和语音播报，实机命令加 `--enable-c-scene`。

无运动模拟：

```bash
python3 -B patrol.py run --live-gauges --nav-backend nos --scene-provider qwen
```

现场评估需要正确地图和完整路线、定位状态 0、D435i 彩色设备可读写及 AOS 音频 SSH 会话。仅在启用 C 点识别时才需可用的千问服务。确认狗已起立、处于导航模式、到 A 和整条路线通畅；D 点转向及 E 点倒退需有足够空间。

开机后在同一 NOS 终端先建立新的 AOS 音频会话，输入运动主机密码：

```bash
cd /home/user/kuangshanxunjian
source /opt/ros/jazzy/setup.bash
export S10_AUDIO_SSH_CONTROL_PATH="$HOME/.ssh/s10-patrol-$(date +%s-%N)-%C"
ssh -MNf -o StrictHostKeyChecking=yes \
  -o ControlPath="$S10_AUDIO_SSH_CONTROL_PATH" user@10.21.33.103
```

在同一终端检查播放、相机、地图、定位和路线：

```bash
python3 -B play_on_aos.py --check
python3 -B -c 'from d435_camera import color_device; print("相机检查通过：", color_device())'
drmap map list
./waypoints.sh pose
./waypoints.sh list --route GaugeNew1130
```

相机权限可能在重启或重新插拔后失效，设备编号也可能变化。若检查报某个 `/dev/videoN` 无读写权限，在确认它是报错所指的 D435i 彩色设备后，给予当前用户临时权限。例如报的是 `/dev/video15` 时：

```bash
sudo setfacl -m u:user:rw /dev/video15
python3 -B -c 'from d435_camera import color_device; print("相机检查通过：", color_device())'
```

各项检查通过后，使用同一终端启动；程序显示地图和路线后，现场确认条件并输入 `START`：

```bash
python3 -u -B patrol.py run --live --route GaugeNew1130 \
  --nav-backend nos --scene-provider qwen --live-gauges
```

没有 D435i 时可使用历史照片联调运动和读表流程。此模式 B/C/D 的读数、播报和警报来自指定旧图，不能代表实时现场压力；运动仍是真机运动。历史目录须包含 `observation_b/original.jpg`、`observation_c/original.jpg` 和 `observation_d/original.jpg`，结果记录和每个观察结果会标记历史图片来源。将照片目录传给 `--historical-images DIR`，前置检查将检查照片和音频，不检查相机。例如使用 `runs/historical-fivepoint-z9_1gze_`。若启用 G12 语音启动，仍需先完成下方静止识别测试，确认地图、定位和路径。

G12 语音启动使用手柄上的「G12 巡检录音」应用。应用保持前台并允许麦克风后，在 NOS 加载 ROS 环境，执行下面的静止测试；看到手柄连接就绪后按实体 A 键，再对手柄说“开始矿山巡检”或“开始巡检”。该命令只识别，不会启动巡检：

```bash
cd /home/user/kuangshanxunjian
source /opt/ros/jazzy/setup.bash
python3 -u -B g12_voice.py --a-key
```

识别在 NOS 本地完成。手柄连接依赖本机 `~/.local/state/s10-g12-voice/` 的既有证书和设备配对信息、G12 上已安装的对应应用，以及 `/GAMEPAD_KEY` 话题。机身播放确认音仍需有效 AOS SSH 连接。确认静止测试通过、D435i、地图和路线准备好后，实机命令在原五点巡检参数后加 `--voice-trigger --voice-g12-a-key`。程序展示路线后须输入 `ARM` 进入待命，按 A 键说出口令，识别成功后复核地图和路线，播放本地千问缓存“能源小矿收到”，确认播完后去 A 点，再播报“开始矿山巡检”。测试应用 APK 放在本机 `.voice/g12_android/`，包含设备配对信息，不应上传到 Git。

### NOS 本机导航联调

本机导航用原厂规划器接收目标点，按录点设置前进或倒退。请用 G12 切到导航模式，确认机器人已起立停稳、当前位置到 A 的直线路径通畅，再输入一次 `START`。程序在首次发点前自动设置导航平地步态，并核对机身回报。机器人偏离 A 的位置或朝向时，程序先发 A 点并确认到达停稳，再发 B。已经满足 A 点条件时，程序直接发 B。首次现场联调用 `--stop-at-b` 验证到 B 后结束。

沿直线去下一个点时，程序根据停稳后的实际位置计算出发朝向。偏差达到原厂的低速转向阈值（当前为 3°）时，先通过原厂规划器在当前位置对齐，确认停稳后记录剩余偏差并发目标。倒退返航 E 点直接发送倒退目标，由原厂规划器处理转向和行驶；需在现场留出转向和倒退空间。已进入目标附近的微调区域时直接由原厂规划器对位。B 点仍在播完且复核位置后才开始对齐去 C 的朝向。

```bash
cd /home/user/kuangshanxunjian
source /opt/ros/jazzy/setup.bash
python3 -B patrol.py nav-status --nav-backend nos
python3 -B patrol.py run --live --route Scene01 --nav-backend nos --stop-at-b
```

单点测试通过后，用已授权的 AOS SSH 会话运行 `python3 -B play_on_aos.py --check` 确认播放可用，再验证自动识别、播报和回程。完整流程同样会在需要时先导航到 A。

```bash
python3 -B patrol.py run --live --route Scene01 --nav-backend nos --scene-provider ark
```

NOS 规划器使用 `/set_service` 设置当段参数，`/SET_OB_DETECTION` 确认停障已开启，`/GOAL_PLANNER` 接收目标。本机模式会核对规划器日志里的目标和完成原因，并等待新的位姿确认停稳。出现取消、目标变更或到点证据缺失时冻结后续调度。接口无可核验的任务编号，无法确认停稳时请用 G12 接管。豆包画面播报的离线语音使用单线程和用户级 35% CPU 限额，现场实测生成短句约需一至两分钟，生成结束后等待 AOS 实际播完再继续。

### AOS 导航

每轮核对激活地图、定位、当前位置到 A 的直线路径和 G12 接管方式。在路线显示后输入一次 `START`。正式命令会在需要时先导航到 A，并在 B 自动描述和播报。

```bash
python3 -B patrol.py run --live --route Task3
```

如现场使用单图联调通过的豆包识别和 Kokoro 离线播报，可指定 `--scene-provider ark`。例如新地图的 `Scene01` 路线在确认 AOS 导航连接可用后执行：

```bash
python3 -B patrol.py run --live --route Scene01 --scene-provider ark
```

此选项沿用 `announce` 的豆包物体描述和默认离线音色。B 点会保存本次新图、识别文字和播报 WAV，等待 AOS 播完并复核 B 点后再去 C。

预期关键日志为 `stopped_at_b → capturing → recognizing → qwen_received → audio_ready → playing → playback_completed → b_release_confirmed → navigating_c → stopped_at_c → navigating_d → stopped_at_d → completed`。程序保存相机 JPG、`qwen.json` 中的文字和音频流结束状态、原始 Base64 分段、转换后的 WAV 及 `result.json` 中的回执、失败阶段和耗时。`timings_s` 的首段和末段音频以千问请求发起为起点，`b_stop_to_release` 包括机身播放完成后的 B 点复核。

人工等待在 B 停稳后需要输入 `continue`。压力表模式读取校验后的数值和 MPa 单位，保存结构化结果，并用保存的同一份读数生成播报。

```bash
python3 -B patrol.py run --live --route Task3 --gate manual
python3 -B patrol.py run --live --route Task3 --vision gauge --max-mpa 1
```

NOS 实机使用直线导航，纵向速度上限为 1.2 米/秒，并开启原厂停障。遇到 `Ctrl+C`、超时、断线或媒体失败，程序冻结调度，记录取消回执与停稳核验结果。停稳核验使用连续地图位姿和原厂状态。在归属不明、断线或无法核实停稳时，终端提示「停止状态未知，请用 G12 核实或接管」。

原厂 §1.4.5 取消的是当前导航任务，接口无目标参数。§1.4.6 回显目标编号 `Value`。常规命令使用原厂默认 `Value=0`，运动中的任务无法据此区分归属。仅在云深处确认该固件接受并原样回显专用非零目标编号、确认可使用 `0x40000000–0x7FFFFFFF` 范围且现场由本程序独立发起导航时，可加 `--verified-nav-values`。此模式要求原 TLS 会话的状态报告匹配该次目标，才尝试一次取消；随后独立核验停稳。  [原厂软件开发指南 §§1.4.4–1.4.6](https://support.deeprobotics.cn/docs/?lang=zh-CN#/259676015)
# kuangshanxunjian
