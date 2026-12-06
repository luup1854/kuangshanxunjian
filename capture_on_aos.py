"""从运动主机经已有 SSH 通道读取候选录音接口的音频，不控制机器人。"""

import argparse
import array
import math
import os
import selectors
import shlex
import subprocess
import sys
import time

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


def shared_capture_command(duration=8):
    """Read the vendor GStreamer shared stream without opening the ALSA device."""
    if type(duration) is not int or not 1 <= duration <= 30:
        raise ValueError('共享音频检查时长须为 1 至 30 秒')
    # A multiplexed SSH client can exit while its remote process remains alive.
    # Bound the remote lifetime independently even when no buffers arrive.
    remote = ['timeout', '-k', '2s', f'{duration + 1}s', 'gst-launch-1.0', '-q', 'shmsrc',
              'socket-path=/dev/shm/media/shm_audio_sock', 'is-live=true',
              'do-timestamp=true', '!', 'fdsink', 'fd=1', 'sync=false']
    return aos_ssh_command() + [shlex.join(remote)]


def open_shared_capture(duration=30):
    """Open a time-limited vendor shared stream for a no-motion audio test."""
    return subprocess.Popen(shared_capture_command(duration), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, bufsize=0)


def probe_shared(duration=8, *, command=None):
    """Count shared-stream bytes only; do not save or interpret microphone audio."""
    if type(duration) is not int or not 1 <= duration <= 30:
        raise ValueError('共享音频检查时长须为 1 至 30 秒')
    process = subprocess.Popen(command or shared_capture_command(duration), stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, bufsize=0)
    count = 0
    try:
        deadline = time.monotonic() + duration
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if selector.select(timeout=min(0.5, remaining)):
                    data = os.read(process.stdout.fileno(), 65536)
                    if not data:
                        raise RuntimeError('原厂共享音频连接已结束，请检查 AOS SSH 或音频服务')
                    count += len(data)
                elif process.poll() is not None:
                    raise RuntimeError('原厂共享音频连接已结束，请检查 AOS SSH 或音频服务')
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        if process.stdout is not None:
            process.stdout.close()
    return {'seconds': duration, 'received_bytes': count}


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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='只查询录音硬件，不录音')
    mode.add_argument('--probe', action='store_true', help='短录音，只输出声级并丢弃数据')
    mode.add_argument('--probe-shared', action='store_true', help='检查原厂共享音频是否有数据，不保存声音')
    args = parser.parse_args()
    try:
        if args.check:
            print(check_audio(), end='')
        elif args.probe:
            print(probe(args.device))
        elif args.probe_shared:
            print('正在检查原厂共享音频，约 8 秒，不会启动巡航。', flush=True)
            result = probe_shared()
            print(result)
            if result['received_bytes'] == 0:
                raise RuntimeError('原厂共享音频未返回数据；暂不能识别语音')
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'AOS 录音检查失败：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
