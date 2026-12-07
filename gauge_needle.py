"""OpenCV pressure-gauge research only: unverified candidate, never controls patrol.

Angles are clockwise from 12 o'clock. Supply six tick angles separately for
each gauge. For a direct crop the angles assume a nearly upright dial.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


class NeedleUncertain(ValueError):
    pass


DIRECT_END_TOLERANCE_DEG = 4


def _steps(ticks):
    if len(ticks) != 6 or any(not math.isfinite(t) or not 0 <= t < 360 for t in ticks):
        raise NeedleUncertain('需要提供 0 到 1 MPa 共六个已标定刻度方向')
    steps = [(t-ticks[0]) % 360 for t in ticks]
    if steps[0] != 0 or any(b-a < 8 for a,b in zip(steps,steps[1:])) or steps[-1] > 345:
        raise NeedleUncertain('六个刻度方向必须按顺时针递增且各自分离')
    return steps


def estimate(image, ticks, *, contact_pointers=True, scale_only=False, direct_crop=False):
    steps = _steps(ticks)

    def scale_position(angle):
        position = (angle - ticks[0]) % 360
        if direct_crop:
            if position >= 360 - DIRECT_END_TOLERANCE_DEG:
                return 0
            if steps[-1] < position <= steps[-1] + DIRECT_END_TOLERANCE_DEG:
                return steps[-1]
        return position

    if image is None or image.ndim != 3 or min(image.shape[:2]) < 120:
        raise NeedleUncertain('表盘照片过小或无效')
    height,width = image.shape[:2]
    # Existing crop has 1.12 times margin around detected circular dial.
    if abs(width-height) > 2:
        raise NeedleUncertain('需要未经缩放的正方形表盘裁剪图')
    radius = min(height,width)/(2*1.12)
    cx,cy = width/2,height/2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(3,3),0).astype(np.float32)
    if gray.mean() < 20 or gray.mean() > 240:
        raise NeedleUncertain('图像亮度异常')
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 12:
        raise NeedleUncertain('图像过于模糊')
    if scale_only:
        gray = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8)).apply(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    rr=np.arange(.35*radius,.75*radius,1)
    scores=[]
    for angle in range(360):
        samples=[]
        for a in (angle-7,angle,angle+7):
            rad=np.radians(a)
            xx=np.clip(np.rint(cx+np.sin(rad)*rr).astype(int),0,width-1)
            yy=np.clip(np.rint(cy-np.cos(rad)*rr).astype(int),0,height-1)
            samples.append(gray[yy,xx])
        delta=(samples[0]+samples[2])/2-samples[1]
        scores.append(float(np.mean(np.clip(delta,0,150))))
    peaks=[(v,i) for i,v in enumerate(scores) if v>=scores[(i-1)%360] and v>scores[(i+1)%360]]
    peaks.sort(reverse=True)
    if scale_only or direct_crop:
        # Exclude the fixed mechanism below the scale from the needle search.
        peaks = [(score, angle) for score, angle in peaks
                 if scale_position(angle) <= steps[-1]]
    if not peaks or peaks[0][0] < 30:
        raise NeedleUncertain('未找到足够清晰的黑色指针候选')
    score,angle=peaks[0]
    diagnostics = {'ranked_peaks': [{'angle_deg': int(a), 'contrast_score': round(float(s), 2)}
                                    for s, a in peaks[:6]],
                   'green_contact_angle_deg': ticks[1], 'red_contact_angle_deg': ticks[4],
                   'warning': '峰值包含刻度和设定针，不能直接视为已确认黑针'}
    distance=lambda a,b: abs((a-b+180)%360-180)
    # A non-contact line is only a diagnostic hypothesis. The measured needle
    # may coincide with a contact, and ticks or mechanisms can create other
    # strong radial lines; this must never become a pressure-state candidate.
    for diagnostic_score, diagnostic_angle in peaks:
        if diagnostic_score < 30:
            break
        if any(distance(diagnostic_angle, tick) <= 12 for tick in (ticks[1], ticks[4])):
            continue
        diagnostic_pos = scale_position(diagnostic_angle)
        index = next((i for i in range(5) if steps[i] <= diagnostic_pos <= steps[i+1]), None)
        if index is None:
            continue
        diagnostic_value = .2 * (index + (diagnostic_pos - steps[index]) / (steps[index+1] - steps[index]))
        diagnostics['non_contact_hypothesis'] = {
            'angle_deg': diagnostic_angle, 'contrast_score': round(float(diagnostic_score), 2),
            'value_mpa_estimate': round(diagnostic_value, 3), 'unit': 'MPa',
            'confirmed': False, 'usable_for_status': False,
            'warning': '未经确认，可能是刻度或机构，不能判正常或异常，也不能用于播报',
        }
        break
    def uncertain(reason):
        error = NeedleUncertain(reason)
        error.needle_diagnostics = diagnostics
        return error
    # Never silently throw away a candidate near the contacts: the measured
    # needle may be superimposed there, including exactly at a boundary.
    if contact_pointers and any(distance(angle,t) <= 12 for t in (ticks[1],ticks[4])):
        raise uncertain('指针候选靠近设定针，可能重合，不能排除')
    eligible=[(s,a) for s,a in peaks[1:] if distance(a,angle)>14 and
              (not contact_pointers or all(distance(a,t)>12 for t in (ticks[1],ticks[4])))]
    if eligible and eligible[0][0] >= score*.85:
        raise uncertain('多个指针候选强度接近，无法确认黑针')
    position=scale_position(angle)
    if position>steps[-1]:
        raise uncertain('指针候选超出已标定的量程弧线')
    i=next((i for i in range(5) if steps[i] <= position <= steps[i+1]),None)
    if i is None:
        raise uncertain('候选方向无法落在标定刻度之间')
    value=.2*(i+(position-steps[i])/(steps[i+1]-steps[i]))
    return {'status':'candidate_unverified', 'confirmed':False, 'angle_deg':angle,
            'value_mpa_estimate':round(value,3), 'contrast_score':round(score,1),
            'calibration_ticks_deg':ticks,
            'warning':'仅实验候选；人工标定与现场核对，不能用于压力安全判断。'}


def main():
    p=argparse.ArgumentParser(description='试验 OpenCV 黑针，不驱动机器狗，不用于安全决策。')
    p.add_argument('image',type=Path)
    p.add_argument('--ticks-deg',required=True,help='人工标定 0,0.2,0.4,0.6,0.8,1 六个刻度的角度：从 12 点开始顺时针')
    args=p.parse_args()
    try:
        ticks=[float(x) for x in args.ticks_deg.split(',')]
        result=estimate(cv2.imread(str(args.image)),ticks)
    except (NeedleUncertain,ValueError) as exc:
        result={'status':'uncertain','confirmed':False,'reason':str(exc)}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='candidate_unverified' else 1


if __name__=='__main__':
    raise SystemExit(main())
