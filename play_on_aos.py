"""通过已有 SSH 权限把 NOS 的 WAV 送到 AOS 播放。"""

# 机身播放适配：通过已有 SSH 会话让运动主机播放音频。

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


DEFAULT_DEVICE = "plughw:CARD=rockchipes8388,DEV=0"



# 构造复用已有 SSH 会话的运动主机命令。
def aos_ssh_command():
    control_path = os.environ.get("S10_AUDIO_SSH_CONTROL_PATH", str(Path.home() / ".ssh" / "s10-audio-%C"))
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=yes",
            "-o", f"ControlPath={control_path}", "user@10.21.33.103"]



# 将 WAV 音频通过 SSH 送到运动主机声卡播放。
def play_wav(wav, device=DEFAULT_DEVICE):
    command = aos_ssh_command() + [shlex.join(["aplay", "-q", "-D", device])]
    with wav.open("rb") as audio:
        subprocess.run(command, stdin=audio, stdout=subprocess.DEVNULL, check=True, timeout=100)



# 查询运动主机是否列出可播放的声卡。
def check_audio():
    checked = subprocess.run(aos_ssh_command() + ["LC_ALL=C aplay -l"], capture_output=True, text=True, timeout=10)
    if checked.returncode:
        raise RuntimeError(checked.stderr.strip() or "无法查询 AOS 声卡。")
    if "card " not in checked.stdout:
        raise RuntimeError("当前 AOS SSH 运行环境未列出可播放声卡。")
    return checked.stdout



# 提供声卡检查和单独播放的命令行入口。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="查询 AOS 可用的播放声卡")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="AOS ALSA 播放设备")
    args = parser.parse_args()

    try:
        if args.check:
            print(check_audio(), end="")
            return 0

        payload = json.load(sys.stdin)
        request_id = payload["request_id"]
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("缺少播放请求 ID。")
        play_wav(Path(payload["wav_path"]), args.device)
        print(json.dumps({"request_id": request_id, "status": "completed"}))
        return 0
    except subprocess.TimeoutExpired:
        print("AOS 音频连接或播放超时。", file=sys.stderr)
    except subprocess.CalledProcessError as exc:
        print(f"AOS 播放失败（SSH 或 aplay 退出码 {exc.returncode}）。", file=sys.stderr)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
        print(f"AOS 播放适配错误：{exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
