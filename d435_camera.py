"""Find the D435i color camera and capture a verified full-resolution frame."""

import os
from pathlib import Path
import re
import subprocess

import cv2

D435I_VENDOR_ID = '8086'
D435I_PRODUCT_ID = '0b3a'
# by-id index numbers can collide between the D435i depth and colour interfaces.
DEFAULT_DEVICE = None

# On-site comparisons showed that automatic white balance gave the white dial
# a green cast. Use the measured neutral setting and keep exposure automatic.
REFERENCE_CONTROLS = {
    'exposure_auto': 3,
    'white_balance_temperature_auto': 0,
    'white_balance_temperature': 5800,
    'brightness': 0,
    'contrast': 58,
    'saturation': 62,
    'gamma': 300,
    'sharpness': 85,
}


def read_camera_controls(device):
    names = (*REFERENCE_CONTROLS, 'gain', 'exposure_absolute')
    try:
        response = subprocess.run(['v4l2-ctl', '-d', device, '--get-ctrl=' + ','.join(names)],
                                  capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('无法读取 D435i 彩色相机参数。') from exc
    values = {}
    for line in response.stdout.splitlines():
        match = re.fullmatch(r'\s*([a-z_]+):\s*(-?\d+)(?:\s+\(.*\))?\s*', line)
        if match:
            values[match.group(1)] = int(match.group(2))
    if any(name not in values for name in names):
        raise RuntimeError('D435i 彩色相机参数回执不完整。')
    if any(values[name] != expected for name, expected in REFERENCE_CONTROLS.items()):
        raise RuntimeError('D435i 彩色相机参数与配置不一致。')
    return values


def configure_camera(device):
    """Apply reference settings to the previously verified D435i RGB node."""
    controls = ','.join(f'{key}={value}' for key, value in REFERENCE_CONTROLS.items())
    try:
        subprocess.run(['v4l2-ctl', '-d', device, '--set-ctrl=' + controls],
                       capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('无法设置 D435i 彩色相机参数。') from exc
    return read_camera_controls(device)


def capture_frame_rate(device):
    """Choose the fastest available 1080p YUYV mode up to 30 fps."""
    try:
        formats = subprocess.run(['v4l2-ctl', '-d', str(device), '--list-formats-ext'],
                                 capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('无法检查 D435i 彩色设备格式。') from exc

    format_match = re.search(r"\[\d+\]: 'YUYV'[^\n]*\n(.*?)(?=\n\s*\[\d+\]:|\Z)", formats, re.S)
    size_match = re.search(
        r'Size: Discrete 1920x1080\s*\n(.*?)(?=\n\s*Size:|\Z)',
        format_match.group(1), re.S,
    ) if format_match else None
    rates = []
    if size_match:
        rates = [float(value) for value in re.findall(r'\(([0-9]+(?:\.[0-9]+)?) fps\)', size_match.group(1))]
    supported = [rate for rate in rates if 0 < rate <= 30]
    if not supported:
        raise RuntimeError('D435i 彩色设备不支持 YUYV 1920×1080 采集。')
    return max(supported)


def color_device(device=None):
    """Find one D435i RGB capture node, checking identity, permissions and format."""
    nodes = [Path(device).resolve()] if device else sorted(Path('/sys/class/video4linux').glob('video*'))
    candidates = []
    for node in nodes:
        path = Path('/dev') / node.name
        try:
            info = subprocess.run(['udevadm', 'info', '-q', 'property', '-n', str(path)],
                                  capture_output=True, text=True, timeout=5, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        props = dict(line.split('=', 1) for line in info.splitlines() if '=' in line)
        if (props.get('ID_VENDOR_ID', '').lower() == D435I_VENDOR_ID and
                props.get('ID_MODEL_ID', '').lower() == D435I_PRODUCT_ID and
                props.get('ID_USB_INTERFACE_NUM') == '03' and
                ':capture:' in props.get('ID_V4L_CAPABILITIES', '')):
            candidates.append(path)
    if not candidates:
        raise RuntimeError('未找到唯一的 D435i 彩色采集设备，请检查相机连接。')
    if len(candidates) > 1:
        raise RuntimeError('发现多个 D435i 彩色采集设备，请只连接需要使用的相机。')
    path = candidates[0]
    if not os.access(path, os.R_OK | os.W_OK):
        raise RuntimeError(f'D435i 彩色设备 {path} 无读写权限，请检查设备权限。')
    capture_frame_rate(path)
    return str(path)


def capture(output, device=DEFAULT_DEVICE):
    device = color_device(device)
    frame_rate = capture_frame_rate(device)
    controls_before = configure_camera(device)
    warmup_frame = round(frame_rate * 3)
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'info', '-f', 'v4l2',
           '-input_format', 'yuyv422', '-video_size', '1920x1080', '-framerate', f'{frame_rate:g}',
           '-i', str(device), '-vf', f'select=eq(n\\,{warmup_frame})', '-frames:v', '1',
           '-threads', '1', '-c:v', 'mjpeg', '-q:v', '2', '-f', 'image2pipe', 'pipe:1']
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('D435i 取图失败；检查设备权限、连接或是否被占用。') from exc
    if len(result.stdout) < 4 or not result.stdout.startswith(b'\xff\xd8\xff'):
        raise RuntimeError('D435i 未返回有效 JPG')
    actual = re.search(rb'Stream #0:0[^\n]*yuyv422[^\n]*1920x1080[^\n]*?([\d.]+) fps', result.stderr)
    if not actual or abs(float(actual.group(1)) - frame_rate) > .1:
        raise RuntimeError('D435i 实际采集格式或分辨率不符，拒绝使用照片。')
    import numpy as np
    image = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (1080, 1920):
        raise RuntimeError('D435i 照片分辨率不符，拒绝使用照片。')
    output.write_bytes(result.stdout)
    return {'device': device, 'frame_rate_fps': frame_rate, 'before_capture': controls_before,
            'after_capture': read_camera_controls(device)}
