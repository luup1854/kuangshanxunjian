"""Conservative experimental OpenCV gauge reading, not a verified measurement."""
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

from gauge_needle import NeedleUncertain, _steps, estimate

CALIBRATION_FILE = Path(__file__).resolve().parent / 'gauge_calibration.json'
# Experimental visual similarity cutoff, not a probability or accuracy rate.
MIN_TEMPLATE_SIMILARITY = 0.51


class CandidateUncertain(NeedleUncertain):
    """A candidate was computed, but cannot be reported as a pressure state."""

    def __init__(self, message, candidate):
        super().__init__(message)
        self.candidate = candidate


def _reading_mode(config):
    mode = config.get('reading_mode', 'reference')
    if mode not in ('reference', 'direct'):
        raise NeedleUncertain('读表方式须为 reference 或 direct')
    return mode


def validate_c_calibration(context):
    """Require C's scale and, in reference mode, its reference image."""
    files = [CALIBRATION_FILE, *sorted(CALIBRATION_FILE.parent.glob('gauge_calibration_*.json'))]
    matches = []
    for path in files:
        try:
            config = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise NeedleUncertain('无法读取表盘配置') from exc
        if all(context.get(key) == config.get(key) for key in ('map_name', 'map_id', 'route_name')):
            matches.append((path, config))
    if len(matches) != 1:
        raise NeedleUncertain('当前地图和路线缺少唯一的表盘配置')
    path, config = matches[0]
    mode = _reading_mode(config)
    spec = config.get('gauges', {}).get('C')
    if not isinstance(spec, dict) or spec.get('verified') is not False:
        raise NeedleUncertain('C 点防爆表缺少刻度配置')
    try:
        minimum, maximum = Decimal(str(spec['minimum'])), Decimal(str(spec['maximum']))
        ticks = spec['ticks_deg']
        if (not minimum.is_finite() or not maximum.is_finite() or minimum != 0 or maximum != Decimal('0.1')
                or spec['unit'] != 'MPa' or len(ticks) != 6
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 360 for v in ticks)):
            raise ValueError('invalid scale')
        _steps(ticks)
        if mode == 'reference':
            reference = (path.parent / spec['reference']).resolve()
            if hashlib.sha256(reference.read_bytes()).hexdigest() != spec['reference_sha256']:
                raise ValueError('reference mismatch')
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
        raise NeedleUncertain('C 点防爆表量程、刻度或参考图配置无效') from exc


def _align_gauge(reference, image):
    """Align the photographed outer ring to the fixed calibration image.

    Registration is constrained to small affine corrections and does not
    validate the calibration or prove that the target is the correct gauge.
    """
    if reference is None or image is None or reference.ndim != 3 or image.ndim != 3:
        raise NeedleUncertain('表盘参考图无效')
    size = 180
    reference_color = cv2.resize(reference, (size, size))
    input_color = cv2.resize(image, (size, size))
    ref = cv2.cvtColor(reference_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    cur = cv2.cvtColor(input_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    center = (size-1)/2
    radius = size/(2*1.12)
    y, x = np.ogrid[:size, :size]
    distance = (x-center)**2+(y-center)**2
    mask = ((distance > (0.68*radius)**2) & (distance < radius**2)).astype(np.uint8)*255
    transform = np.eye(2, 3, dtype=np.float32)
    try:
        score, transform = cv2.findTransformECC(
            ref, cur, transform, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6), mask, 5)
    except cv2.error as exc:
        raise NeedleUncertain('表盘外观或刻度朝向与参考图不一致：无法对齐') from exc
    matrix = transform[:, :2].astype(np.float64)
    if not math.isfinite(score) or not np.isfinite(transform).all() or np.linalg.det(matrix) <= 0:
        raise NeedleUncertain('表盘外观或刻度朝向与参考图不一致：对齐结果无效')
    u, singular, vh = np.linalg.svd(matrix)
    rotation_matrix = u @ vh
    rotation = math.degrees(math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
    shifted_center = transform @ np.array([center, center, 1.0])
    displacement = float(np.linalg.norm(shifted_center - np.array([center, center])))
    a, b = matrix[:, 0], matrix[:, 1]
    shear = abs(float(np.dot(a, b))) / (float(np.linalg.norm(a))*float(np.linalg.norm(b)))
    if (score < 0.80 or abs(rotation) > 6 or displacement > 14 or
            min(singular) < 0.85 or max(singular) > 1.10 or
            max(singular)/min(singular) > 1.10 or shear > 0.09):
        raise NeedleUncertain('表盘外观或刻度朝向与参考图不一致：对齐偏差过大')
    aligned = cv2.warpAffine(input_color, transform, (size, size),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return aligned, {'method': 'ecc_affine', 'ecc': round(float(score), 4),
                     'rotation_deg': round(rotation, 2),
                     'center_shift_px': round(displacement, 2),
                     'singular_values': [round(float(s), 4) for s in singular],
                     'shear': round(shear, 4), 'matrix': transform.tolist(),
                     'warning': '对齐仅为图像几何修正，不验证读数和标定'}


def _template_pose(reference, image):
    """Compare the marked outer dial ring over a full rotation.

    This rejects obviously different or rotated images, but is not a proof of
    gauge identity, optical alignment, or reading accuracy.
    """
    if reference is None or image is None or reference.ndim != 3 or image.ndim != 3:
        raise NeedleUncertain('表盘参考图无效')
    width = 180
    ref_color = cv2.resize(reference, (width, width))
    curr_color = cv2.resize(image, (width, width))
    ref = cv2.cvtColor(ref_color, cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(curr_color, cv2.COLOR_BGR2GRAY)
    center = (width - 1) / 2
    radius = width / (2 * 1.12)
    y, x = np.ogrid[:width, :width]
    distance = (x-center)**2 + (y-center)**2
    center_mask = distance < (0.22*radius)**2
    def red_fraction(color):
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        red = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) &
               (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 80))
        return float(np.mean(red[center_mask]))
    reference_red, current_red = red_fraction(ref_color), red_fraction(curr_color)
    if abs(reference_red - current_red) > 0.15:
        raise NeedleUncertain('表盘外观或刻度朝向与参考图不一致：中心颜色差异过大，无法可靠计算')
    mask = (distance > (0.78*radius)**2) & (distance < (0.96*radius)**2)
    a = ref[mask].astype(np.float32)
    a -= a.mean()
    norm_a = np.linalg.norm(a)
    if norm_a < 1:
        raise NeedleUncertain('表盘参考刻度缺乏可核对的纹理')
    scores = []
    for angle in range(-180, 180, 2):
        matrix = cv2.getRotationMatrix2D((center, center), angle, 1)
        rotated = cv2.warpAffine(curr, matrix, (width, width), flags=cv2.INTER_LINEAR)
        b = rotated[mask].astype(np.float32)
        b -= b.mean()
        denominator = norm_a * np.linalg.norm(b)
        scores.append((float(np.dot(a, b) / denominator) if denominator else -1, angle))
    score, rotation = max(scores)
    def angular_distance(a, b):
        return abs((a-b+180) % 360 - 180)
    alternatives = [value for value, angle in scores if angular_distance(angle, rotation) > 8]
    runner_up = max(alternatives, default=-1.0)
    if (not math.isfinite(score) or score < MIN_TEMPLATE_SIMILARITY or abs(rotation) > 6 or
            score - runner_up < 0.025):
        raise NeedleUncertain(f'表盘外观或刻度朝向与参考图不一致，无法可靠计算'
                              f'（相似度 {score:.3f}，最低 {MIN_TEMPLATE_SIMILARITY:.2f}，'
                              f'旋转 {rotation} 度，候选差 {score-runner_up:.3f}）')
    return {'similarity': round(score, 3), 'rotation_deg': rotation,
            'alternate_similarity': round(runner_up, 3),
            'reference_center_red_fraction': round(reference_red, 3),
            'current_center_red_fraction': round(current_red, 3),
            'warning': '仅启发式图像比对，并非表型或量程验证'}


def evaluate(point, image, context, calibration_file=CALIBRATION_FILE, *, aligned_output=None):
    """Estimate a black needle using explicit per-route experimental settings."""
    base_file = Path(calibration_file)
    files = [base_file]
    # Keep the original file untouched and retain its schema. Additional routes
    # get separate files; explicit custom paths remain single-file lookups.
    if base_file.resolve() == CALIBRATION_FILE.resolve():
        files.extend(sorted(base_file.parent.glob('gauge_calibration_*.json')))
    if (not isinstance(context, dict) or not isinstance(context.get('map_name'), str)
            or not context['map_name'] or type(context.get('map_id')) is not int
            or not isinstance(context.get('route_name'), str) or not context['route_name']):
        raise NeedleUncertain('当前地图或路线不匹配表盘参考配置')
    matches = []
    for path in files:
        try:
            loaded = json.loads(path.read_text(encoding='utf-8'))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeError) as exc:
            raise NeedleUncertain('未找到有效的表盘角度配置') from exc
        if (not isinstance(loaded, dict) or not isinstance(loaded.get('map_name'), str)
                or not loaded['map_name'] or type(loaded.get('map_id')) is not int
                or not isinstance(loaded.get('route_name'), str) or not loaded['route_name']):
            raise NeedleUncertain('未找到有效的表盘角度配置')
        if all(context.get(key) == loaded.get(key) for key in ('map_name', 'map_id', 'route_name')):
            matches.append((path, loaded))
    if len(matches) != 1:
        raise NeedleUncertain('当前地图或路线不匹配表盘参考配置，或存在重复配置')
    selected_file, config = matches[0]
    mode = _reading_mode(config)
    spec = config.get('gauges', {}).get(point)
    if not isinstance(spec, dict) or spec.get('verified') is not False:
        raise NeedleUncertain('缺少未验证试验配置，无法读取')
    ticks = spec.get('ticks_deg')
    if not isinstance(ticks, list) or any(type(t) not in (int, float) for t in ticks):
        raise NeedleUncertain('缺少表盘刻度角度')
    details = {'reading_mode': mode}
    options = {'scale_only': True} if point == 'C' else {}
    if mode == 'direct':
        options['direct_crop'] = True
    else:
        reference_path = (selected_file.parent / spec.get('reference', '')).resolve()
        try:
            reference_bytes = reference_path.read_bytes()
        except FileNotFoundError as exc:
            raise NeedleUncertain('缺少表盘参考图片') from exc
        if hashlib.sha256(reference_bytes).hexdigest() != spec.get('reference_sha256'):
            raise NeedleUncertain('表盘参考图片与配置不一致')
        ref = cv2.imdecode(np.frombuffer(reference_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        image, alignment = _align_gauge(ref, image)
        details.update(alignment=alignment, template_check=_template_pose(ref, image))
        if aligned_output is not None:
            if not cv2.imwrite(str(aligned_output), image):
                raise OSError('对齐后的表盘图保存失败')
            alignment['aligned_image_path'] = str(Path(aligned_output).resolve())
    try:
        reading = estimate(image, ticks, **options)
    except NeedleUncertain as exc:
        if mode == 'reference':
            exc.alignment = alignment
        raise
    value = Decimal(str(reading['value_mpa_estimate']))
    if point == 'C':
        try:
            minimum = Decimal(str(spec['minimum']))
            maximum = Decimal(str(spec['maximum']))
            unit = spec['unit']
            if not minimum.is_finite() or not maximum.is_finite() or minimum != 0 or maximum != Decimal('0.1') or unit != 'MPa':
                raise ValueError('invalid range')
        except (KeyError, ValueError, ArithmeticError) as exc:
            raise NeedleUncertain('C 点防爆表缺少有效量程和单位') from exc
        value = minimum + value * (maximum - minimum)
        return {'status': 'candidate_unverified', 'confirmed': False, 'checks_passed': True,
                'source': 'opencv_estimate', 'value': float(value), 'unit': unit,
                'pressure_state': 'normal' if Decimal('0.02') <= value <= Decimal('0.08') else 'abnormal',
                'gauge_type': '防爆压力表', 'opencv': reading, 'calibration_verified': False,
                'calibration_file': str(selected_file.resolve()), **details}
    candidate = {'value': float(value), 'unit': 'MPa',
                 'angle_deg': reading.get('angle_deg'), 'confirmed': False,
                 'source': 'opencv_estimate', 'opencv': reading, **details}
    # Explicit demonstration margin; not an experimentally established error bound.
    guard = Decimal(str(config.get('guard_mpa', '0.1')))
    if not Decimal('0.1') <= guard < Decimal('0.3'):
        raise CandidateUncertain('试验保护区无效', candidate)
    if abs(value - Decimal('0.2')) <= guard or abs(value - Decimal('0.8')) <= guard:
        raise CandidateUncertain('读数接近正常范围边界，无法确认', candidate)
    return {'status':'candidate_unverified', 'confirmed':False, 'checks_passed':True,
            'source':'opencv_estimate', 'value':float(value), 'unit':'MPa',
            'pressure_state':'normal' if Decimal('0.2') <= value <= Decimal('0.8') else 'abnormal',
            'opencv':reading, **details,
            'calibration_verified':False, 'guard_mpa':float(guard),
            'calibration_file': str(selected_file.resolve()),
            'warning':'刻度角为未经验证的试验假设，保护区并非误差上限，结果不能用于安全判断'}
