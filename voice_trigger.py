"""Offline one-shot spoken patrol trigger; never commands the robot itself."""

import argparse
import math
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time

import numpy as np

from capture_on_aos import SAMPLE_RATE, open_capture

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / '.voice' / 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'
KEYWORDS_FILE = ROOT / '.voice' / 'keywords.txt'
KEYWORD = '开始矿山巡检'
KEYWORD_LINE = 'k āi sh ǐ k uàng sh ān x ún j iǎn @开始矿山巡检'
DEFAULT_GAIN = 4.0


class VoiceTriggerError(RuntimeError):
    """The microphone or offline keyword detector cannot be used."""


def make_spotter():
    """Create the offline model only for the configured one-shot phrase."""
    try:
        if KEYWORDS_FILE.read_text(encoding='utf-8').strip() != KEYWORD_LINE:
            raise VoiceTriggerError('口令配置与指定启动口令不一致')
        sdk = str(ROOT / '.offline-tts' / 'sdk')
        if sdk not in sys.path:
            sys.path.insert(0, sdk)
        import sherpa_onnx
        files = {'tokens': MODEL_DIR/'tokens.txt',
                 'encoder': MODEL_DIR/'encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx',
                 'decoder': MODEL_DIR/'decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx',
                 'joiner': MODEL_DIR/'joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx',
                 'keywords_file': KEYWORDS_FILE}
        if any(not p.is_file() for p in files.values()):
            raise VoiceTriggerError('离线口令识别模型不完整')
        return sherpa_onnx.KeywordSpotter(**{k: str(v) for k, v in files.items()},
                                         sample_rate=SAMPLE_RATE, num_threads=2,
                                         keywords_threshold=0.30, provider='cpu')
    except VoiceTriggerError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        raise VoiceTriggerError('无法启动离线口令识别') from exc


def _close_capture(process):
    """Always close our own recording process and reap it, including Ctrl+C."""
    try:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    finally:
        if process.stdout is not None:
            process.stdout.close()


def wait_for_start(*, spotter_factory=None, capture_factory=None, stall_timeout=8.0,
                   gain=DEFAULT_GAIN, on_ready=None):
    """Listen once and return True only for the exact configured keyword.

    Audio is decoded from the AOS SSH stream in memory, never saved. No audio
    before this process starts is read, and the recorder is stopped before a
    successful return. A stalled or disconnected recorder raises an error.
    """
    if stall_timeout <= 0:
        raise VoiceTriggerError('录音超时配置无效')
    if not isinstance(gain, (int, float)) or not math.isfinite(gain) or not 1 <= gain <= 8:
        raise VoiceTriggerError('录音数字增益必须在 1 到 8 倍之间')
    spotter = (spotter_factory or make_spotter)()
    stream = spotter.create_stream()
    process = (capture_factory or open_capture)()
    try:
        if process.stdout is None:
            raise VoiceTriggerError('未取得 AOS 录音流')
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            last_data = time.monotonic()
            pending = b''
            ready_announced = False
            while True:
                if not selector.select(timeout=0.5):
                    if process.poll() is not None:
                        raise VoiceTriggerError('AOS 录音连接已断开')
                    if time.monotonic() - last_data >= stall_timeout:
                        raise VoiceTriggerError('AOS 录音流超时')
                    continue
                chunk = os.read(process.stdout.fileno(), 6400)
                if not chunk:
                    raise VoiceTriggerError('AOS 录音流已结束')
                last_data = time.monotonic()
                data = pending + chunk
                usable = len(data) & ~1
                pending = data[usable:]
                if not usable:
                    continue
                if not ready_announced:
                    if on_ready is not None:
                        on_ready()
                    ready_announced = True
                samples = np.frombuffer(data[:usable], dtype='<i2').astype(np.float32) / 32768.0
                # Software gain only; no mixer, AOS, or microphone settings are changed.
                samples = np.clip(samples * gain, -1.0, 1.0)
                stream.accept_waveform(SAMPLE_RATE, samples)
                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)
                    keyword = spotter.get_result(stream)
                    if keyword == KEYWORD:
                        return True
                    if keyword:
                        spotter.reset_stream(stream)
    finally:
        _close_capture(process)


def main(argv=None):
    parser = argparse.ArgumentParser(description='只测试语音口令识别，不发送运动指令')
    parser.add_argument('--test', action='store_true', required=True,
                        help='监听指定口令，识别到后退出；Ctrl+C 停止')
    parser.add_argument('--gain', type=float, default=DEFAULT_GAIN,
                        help='音频数字增益，1 到 8 倍，默认 4 倍')
    args = parser.parse_args(argv)
    try:
        print('仅测试录音识别，不会启动巡检。正在准备模型和录音设备……', flush=True)
        def announce_ready():
            print('正在监听：开始矿山巡检；Ctrl+C 退出。', flush=True)
        if wait_for_start(gain=args.gain, on_ready=announce_ready):
            print('已识别口令，录音已停止。', flush=True)
            return 0
        return 1
    except KeyboardInterrupt:
        print('\n已停止监听。', file=sys.stderr)
        return 130
    except (VoiceTriggerError, OSError, RuntimeError) as exc:
        print(f'语音测试失败：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
