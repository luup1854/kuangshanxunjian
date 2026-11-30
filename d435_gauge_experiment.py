"""Experimental single-gauge capture and unverified Qwen black-needle reading.

No navigation or playback.  Each run retains the original photograph even if
the crop or recognition fails.  The selected circle and numeric candidate must
be reviewed by a person; colour-contact setpoints are not operating limits.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import cv2

from gauge_color_views import color_views
from gauge_qwen_experiment import query_one
from qwen_omni import QwenOmni

CAMERA_SERIAL = '263423068123'
# by-id index numbers can collide between the D435i depth and colour interfaces.
DEFAULT_DEVICE = None

# The morning reference photo used the camera's automatic exposure and white
# balance with these colour controls. Gain is controlled by automatic exposure
# and must only be observed, not set in that mode.
REFERENCE_CONTROLS = {
    'exposure_auto': 3,
    'white_balance_temperature_auto': 1,
    'brightness': 0,
    'contrast': 50,
    'saturation': 64,
    'gamma': 300,
    'sharpness': 50,
}


def read_camera_controls(device):
    names = (*REFERENCE_CONTROLS, 'gain', 'exposure_absolute', 'white_balance_temperature')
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


def color_device(device=None):
    """Find the D435i RGB capture node, checking identity, permissions and format."""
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
        if (props.get('ID_SERIAL_SHORT') == CAMERA_SERIAL and
                props.get('ID_USB_INTERFACE_NUM') == '03' and
                ':capture:' in props.get('ID_V4L_CAPABILITIES', '')):
            candidates.append(path)
    if len(candidates) != 1:
        raise RuntimeError('未找到唯一的 D435i 彩色采集设备，请检查相机连接。')
    path = candidates[0]
    if not os.access(path, os.R_OK | os.W_OK):
        raise RuntimeError(f'D435i 彩色设备 {path} 无读写权限，请检查设备权限。')
    try:
        formats = subprocess.run(['v4l2-ctl', '-d', str(path), '--list-formats-ext'],
                                 capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('无法检查 D435i 彩色设备格式。') from exc
    match = re.search(r"\[\d+\]: 'YUYV'[^\n]*\n(.*?)(?=\n\s*\[\d+\]:|\Z)", formats, re.S)
    if not match or not re.search(r'Size: Discrete 1920x1080\s*\n\s*Interval: Discrete [^\n]*\(30\.000 fps\)', match.group(1)):
        raise RuntimeError('D435i 彩色设备不支持 YUYV 1920×1080 30fps。')
    return str(path)


def capture(output, device=DEFAULT_DEVICE):
    device = color_device(device)
    controls_before = configure_camera(device)
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'info', '-f', 'v4l2',
           '-input_format', 'yuyv422', '-video_size', '1920x1080', '-framerate', '30',
           '-i', str(device), '-vf', 'select=eq(n\\,90)', '-frames:v', '1',
           '-threads', '1', '-c:v', 'mjpeg', '-q:v', '2', '-f', 'image2pipe', 'pipe:1']
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('D435i 取图失败；检查设备权限、连接或是否被占用。') from exc
    if len(result.stdout) < 4 or not result.stdout.startswith(b'\xff\xd8\xff'):
        raise RuntimeError('D435i 未返回有效 JPG')
    if not re.search(rb'Stream #0:0[^\n]*yuyv422[^\n]*1920x1080', result.stderr):
        raise RuntimeError('D435i 实际采集格式或分辨率不符，拒绝使用照片。')
    import numpy as np
    image = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (1080, 1920):
        raise RuntimeError('D435i 照片分辨率不符，拒绝使用照片。')
    output.write_bytes(result.stdout)
    return {'device': device, 'before_capture': controls_before,
            'after_capture': read_camera_controls(device)}


def left_gauge(image):
    """Select left of strongest matching pair; a heuristic, never a confirmation."""
    if image is None or image.ndim != 3:
        raise ValueError('无法读取彩色原图')
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.3, minDist=100,
                             param1=100, param2=55, minRadius=40, maxRadius=200)
    if found is None or len(found[0]) < 2:
        raise ValueError('无法找到两块完整表盘，请检查图像')
    # Do not search for a convenient pair among weak detections: if the two
    # strongest circles do not resemble the two gauges, fail closed.
    circles = [tuple(int(round(v)) for v in c) for c in found[0][:2]]
    (x1, y1, r1), (x2, y2, r2) = circles
    if not (0.7 <= r1 / r2 <= 1.4 and abs(y1-y2) <= max(r1,r2)
            and abs(x1-x2) >= max(r1,r2)):
        raise ValueError('前两个圆形目标不符合双表布局，无法选择左表')
    for x0, y0, radius in circles:
        if x0-radius < 0 or y0-radius < 0 or x0+radius > width or y0+radius > height:
            raise ValueError('候选表盘不完整，无法安全区分左右表')
    x, y, r = min(circles, key=lambda c: c[0])
    margin = int(r * 1.12)
    if x-margin < 0 or y-margin < 0 or x+margin > width or y+margin > height:
        raise ValueError('左侧候选表盘贴近画面边缘或不完整')
    crop = image[y-margin:y+margin, x-margin:x+margin]
    return crop, {'center_x': x, 'center_y': y, 'radius_px': r, 'crop_margin_px': margin,
                  'warning': '自动圆形定位为启发式，需人工确认选中正确完整的压力表'}


def main():
    parser = argparse.ArgumentParser(description='D435i 黑针读数试验，不确认读数、不驱动机器狗。')
    parser.add_argument('output_dir', type=Path, help='保存结果的新目录')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--capture', action='store_true', help='从 D435i 彩色设备抓一张新图')
    source.add_argument('--image', type=Path, help='使用已有的测试照片')
    parser.add_argument('--device', default=DEFAULT_DEVICE, help='D435i 彩色 V4L2 设备')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    result = {'status': 'failed', 'confirmed': False, 'stage': 'capture' if args.capture else 'load',
              'notice': '实验候选，模型和表盘定位均未验证，不可作为实际压力或正常状态。'}
    try:
        photo = args.output_dir / 'original.jpg'
        if args.capture:
            capture(photo, args.device)
        else:
            photo.write_bytes(args.image.read_bytes())
        result['original'] = photo.name
        result['stage'] = 'crop'
        image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
        crop, geometry = left_gauge(image)
        result['crop_geometry'] = geometry
        crop_path, black_path = args.output_dir/'left.jpg', args.output_dir/'black.jpg'
        if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise RuntimeError('无法保存左表图片')
        views, _ = color_views(crop)
        if not cv2.imwrite(str(black_path), views['black'], [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise RuntimeError('无法保存黑针辅助图')
        result['stage'] = 'recognition'
        observation = query_one(QwenOmni.from_environment(), crop_path, black_path, 'black', fixed_contacts=True)
        result['model'] = observation
        result['status'] = 'candidate_unverified' if observation['status'] == 'candidate' else 'unreadable'
        result['stage'] = 'completed'
    except Exception as exc:
        result['error'] = str(exc)
    finally:
        (args.output_dir/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'candidate_unverified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
