"""从运动主机经已有 SSH 通道读取候选录音接口的音频，不控制机器人。"""

import argparse
import array
import math
import shlex
import subprocess
import sys

from play_on_aos import aos_ssh_command


DEFAULT_CAPTURE_DEVICE = 'plughw:CARD=rockchipes8388,DEV=0'
SAMPLE_RATE = 16000
SAMPLE_BYTES = 2


def capture_command(device=DEFAULT_CAPTURE_DEVICE, duration=None):
    """SSH command emits only mono S16LE samples at 16 kHz on stdout."""
    if device != DEFAULT_CAPTURE_DEVICE:
        raise ValueError('仅允许已配置的 AOS 候选录音接口')
    remote = ['arecord', '-q', '-N', '-D', device, '-f', 'S16_LE',
              '-r', str(SAMPLE_RATE), '-c', '1', '-t', 'raw']
    if duration is not None:
        if type(duration) is not int or not 1 <= duration <= 30:
            raise ValueError('录音检查时长须为 1 至 30 秒')
        remote.extend(['-d', str(duration)])
    return aos_ssh_command() + [shlex.join(remote)]


def open_capture(device=DEFAULT_CAPTURE_DEVICE):
    """Caller consumes stdout and terminates the returned SSH on exit.

    stderr remains inherited to avoid blocking on an undrained stderr pipe.
    This never stops or takes over any other audio process.
    """
    return subprocess.Popen(capture_command(device), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, bufsize=0)


def check_audio():
    result = subprocess.run(aos_ssh_command() + ['LC_ALL=C arecord -l'],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or '无法查询 AOS 录音接口')
    return result.stdout


def probe(device=DEFAULT_CAPTURE_DEVICE, duration=3):
    """In-memory test; report level, never save or print recorded audio."""
    result = subprocess.run(capture_command(device, duration), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=duration + 10, check=True)
    raw = result.stdout
    if len(raw) != SAMPLE_RATE * SAMPLE_BYTES * duration:
        raise RuntimeError('录音数据不完整')
    samples = array.array('h')
    samples.frombytes(raw)
    if sys.byteorder != 'little':
        samples.byteswap()
    rms = math.sqrt(sum(v * v for v in samples) / len(samples))
    return {'sample_rate': SAMPLE_RATE, 'channels': 1, 'seconds': duration,
            'rms': round(rms, 2), 'peak': max(map(abs, samples), default=0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default=DEFAULT_CAPTURE_DEVICE)
    parser.add_argument('--check', action='store_true', help='只查询录音硬件，不录音')
    parser.add_argument('--probe', action='store_true', help='短录音，只输出声级并丢弃数据')
    args = parser.parse_args()
    try:
        if args.check:
            print(check_audio(), end='')
        elif args.probe:
            print(probe(args.device))
        else:
            parser.error('请指定 --check 或 --probe；实时输入请调用 open_capture')
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'AOS 录音检查失败：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
