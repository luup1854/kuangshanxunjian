"""Decode G12 recordings and recognize complete patrol commands locally."""

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / '.voice' / 'sherpa-onnx-paraformer-zh-small-2024-03-09'
SAMPLE_RATE = 16000
MAX_BYTES = 1024 * 1024
PATROL_START_PHRASES = ('开始巡检', '开始矿山巡检')


def is_start_transcript(transcript):
    return transcript.strip().rstrip('。！？!?').strip() in PATROL_START_PHRASES


def make_recognizer():
    model, tokens = MODEL_DIR / 'model.int8.onnx', MODEL_DIR / 'tokens.txt'
    if not model.is_file() or not tokens.is_file():
        raise RuntimeError('离线 Paraformer 语音模型不完整。')
    sdk = str(ROOT / '.offline-tts' / 'sdk')
    if sdk not in sys.path:
        sys.path.insert(0, sdk)
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(model), tokens=str(tokens), sample_rate=SAMPLE_RATE, num_threads=2)


def transcribe(samples, recognizer):
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return stream.result.text


def decode_audio(payload):
    if payload[:4] == b'RIFF' and payload[8:12] == b'WAVE':
        container = 'wav'
    elif payload[4:8] == b'ftyp':
        container = 'mov'
    elif payload.startswith(b'#!AMR'):
        container = 'amr'
    else:
        raise ValueError('录音格式无效。')
    with os.fdopen(os.memfd_create('g12-audio'), 'w+b') as audio:
        audio.write(payload)
        audio.flush()
        audio.seek(0)
        fd = audio.fileno()
        command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                   '-protocol_whitelist', 'file,pipe', '-f', container]
        if container == 'mov':
            command.extend(['-enable_drefs', '0'])
        command += ['-i', f'/proc/self/fd/{fd}', '-map', '0:a:0', '-vn',
                    '-ar', str(SAMPLE_RATE), '-ac', '1', '-t', '6.1', '-f', 's16le', 'pipe:1']
        result = subprocess.run(command, pass_fds=(fd,), capture_output=True, timeout=7)
    frames = len(result.stdout) // 2
    if result.returncode or frames < SAMPLE_RATE // 2 or frames > SAMPLE_RATE * 6:
        raise ValueError('录音无法解码，或长度不在 0.5 至 6 秒之间。')
    return np.frombuffer(result.stdout, dtype='<i2').astype(np.float32) / 32768


class AudioHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(6)
        super().setup()

    def log_message(self, _format, *_args):
        pass

    def send_json(self, code, **payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)
