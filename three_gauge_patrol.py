"""Dependency-injected five-point camera inspection; no live client is created.

OpenCV and Qwen outputs are estimates, not verified pressure measurements.
The calling application must validate map, route, E reverse, and robot ownership.
"""

from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import sleep
from uuid import uuid4
from inspection_media import MediaError


class InspectionHalted(Exception):
    def __init__(self, point, stage, reason):
        self.point, self.stage, self.reason = point, stage, reason
        super().__init__(f"{point}点{stage}：{reason}")


class SceneSpeechGenerationError(MediaError):
    """Scene TTS could not be generated; no playback was attempted."""


class ObservationRejected(ValueError):
    """An observation was received but did not pass validation."""


def _decimal(value):
    if isinstance(value, bool):
        raise ValueError("无效数值")
    try:
        value = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("无效数值") from exc
    if not value.is_finite():
        raise ValueError("读数必须为有限数值")
    return value


def _check_receipt(receipt, request_id, label):
    if not isinstance(receipt, dict) or receipt.get("request_id") != request_id or receipt.get("status") != "completed":
        raise ValueError(f"{label}未确认本次播放完成")


def run_three_gauge_patrol(robot, observe, speak_fixed, speak_scene, speak_issue, alarm, record, *, ensure_start, guard_band, enable_c_scene=False, c_gauge=False, wait=sleep):
    """Execute A-B-C-D-E using injected adapters, without creating robot clients.

    ensure_start() must ensure A is reached and stable, including go-to-A if
    appropriate. robot.go/check_at handle actual navigation and stable poses.
    observe(point) must retain the original photograph and return an object:
      B/D model candidate: {status:'candidate_unverified', confirmed:False,
            checks_passed:True, source:'qwen_estimate', pressure_state:<state>,
            image_path:<file>}. It is an unverified model judgment, not a measured fact.
      B/D OpenCV candidate: {status:'candidate_unverified', confirmed:False,
            checks_passed:True, source:'opencv_estimate', value:<number>, unit:'MPa',
            calibration_verified:False, guard_mpa:<margin>, pressure_state:<state>}.
      B/D independently verified: {status:'verified', confirmed:True,
            checks_passed:True, source:'human'|'validated_instrument',
            verification_evidence:<nonempty str>, pressure_state:'normal'|'abnormal',
            image_path:<file>}, or value:<number> and unit:'MPa'. The adapter must independently
            establish this provenance; model self-assertions do not qualify.
      C gauge: {status:'candidate_unverified', confirmed:False, checks_passed:True,
            source:'opencv_estimate', value:<number>, unit:'MPa', calibration_verified:False}.
      C scene: {status:'scene', checks_passed:True, description:<text>, image_path:<file>}
    checks_passed only covers adapter checks and never implies independent
    validation of accuracy. speak_fixed(point,key,id), speak_scene(point,text,id), speak_issue(point,reason,id)
    and alarm(point,id,3) return matching completion receipts. Fixed keys are
    start, identify, normal, abnormal, finish. record persists events.

    guard_band is an explicit optional margin in MPa. It is not a measured
    error bound; if positive, values within it of either setpoint halt for review.
    Zero applies the operator's inclusive 0.2--0.8 rule to verified readings.
    """
    from d435_inspection import ObservationError
    band = _decimal(guard_band)
    if not Decimal("0") <= band < Decimal("0.3"):
        raise ValueError("边界缓冲必须大于等于零且小于0.3 MPa")
    current, stage = "A", "起点检查"
    observations = {}
    observation_failures = []
    def play_fixed(point, key):
        request_id = uuid4().hex
        record("playing_fixed", point=point, phrase_key=key, request_id=request_id)
        receipt = speak_fixed(point, key, request_id)
        _check_receipt(receipt, request_id, "固定语音")
        record("playback_completed", point=point, phrase_key=key, request_id=request_id, receipt=receipt)

    def check_observation(point):
        result = observe(point)
        if not isinstance(result, dict):
            raise ObservationRejected('取图或识别未通过检查')
        if result.get('checks_passed') is not True:
            raise ObservationRejected(str(result.get('error') or '取图或识别未通过检查'))
        try:
            image = Path(result['image_path'])
            if not image.is_file() or image.stat().st_size == 0:
                raise ObservationRejected('原图不存在或为空')
        except (KeyError, TypeError) as exc:
            raise ObservationRejected('缺少原图') from exc
        if point == 'C':
            if c_gauge:
                if (result.get('status') != 'candidate_unverified' or result.get('confirmed') is not False
                        or result.get('source') != 'opencv_estimate' or result.get('unit') != 'MPa'
                        or result.get('calibration_verified') is not False):
                    raise ObservationRejected('防爆压力表读数无效')
                try:
                    value = _decimal(result['value'])
                except (KeyError, ValueError) as exc:
                    raise ObservationRejected('防爆压力表读数无效') from exc
                if not Decimal('0') <= value <= Decimal('0.1'):
                    raise ObservationRejected('防爆压力表读数超出量程')
                normal = Decimal('0.02') <= value <= Decimal('0.08')
                expected = 'normal' if normal else 'abnormal'
                if result.get('pressure_state') != expected:
                    raise ObservationRejected('防爆压力表状态与读数不一致')
                print(f'C 点防爆压力表 OpenCV 候选压力：{value} MPa；判断：'
                      f'{"正常" if normal else "异常"}（未经校准）', flush=True)
                return result, None, normal
            text = result.get('description')
            if result.get('status') != 'scene' or not isinstance(text, str) or not text.strip() or len(text) > 500:
                raise ObservationRejected('画面描述无效')
            if any(p in text for p in ('无法识别', '无法辨认', '无法描述', '看不清', '无法获取画面', '无法确认画面')):
                raise ObservationRejected('画面描述无法识别')
            return result, text.strip(), None
        candidate = (result.get('status') == 'candidate_unverified' and result.get('confirmed') is False
                     and result.get('source') in ('qwen_estimate', 'opencv_estimate'))
        verified = (result.get('status') == 'verified' and result.get('confirmed') is True
                    and result.get('source') in ('human', 'validated_instrument')
                    and isinstance(result.get('verification_evidence'), str)
                    and bool(result['verification_evidence'].strip()))
        if not (candidate or verified):
            raise ObservationRejected('压力状态来源或确认状态无效')
        state = result.get('pressure_state')
        if candidate and state not in ('normal', 'abnormal'):
            raise ObservationRejected('模型无法确认压力状态')
        if state is not None and state not in ('normal', 'abnormal'):
            raise ObservationRejected('压力状态无效')
        normal = (state == 'normal') if state is not None else None
        if candidate and result.get('source') == 'opencv_estimate':
            if result.get('unit') != 'MPa' or result.get('calibration_verified') is not False:
                raise ObservationRejected('OpenCV 读数单位或试验标记无效')
            try:
                value = _decimal(result.get('value'))
                cv_guard = _decimal(result.get('guard_mpa'))
            except ValueError as exc:
                raise ObservationRejected(str(exc)) from exc
            if not Decimal('0') <= value <= Decimal('1') or not Decimal('0.1') <= cv_guard < Decimal('0.3'):
                raise ObservationRejected('OpenCV 读数或保护区无效')
            if abs(value - Decimal('0.2')) <= cv_guard or abs(value - Decimal('0.8')) <= cv_guard:
                raise ObservationRejected('读数接近设定边界，无法确认')
            if normal != (Decimal('0.2') <= value <= Decimal('0.8')):
                raise ObservationRejected('压力状态与 OpenCV 估计不一致')
        if verified and (state is None or result.get('value') is not None):
            if result.get('unit') != 'MPa':
                raise ObservationRejected('读数单位无效')
            try:
                value = _decimal(result.get('value'))
            except ValueError as exc:
                raise ObservationRejected(str(exc)) from exc
            if not Decimal('0') <= value <= Decimal('1'):
                raise ObservationRejected('读数超出量程')
            if band > 0 and (abs(value - Decimal('0.2')) <= band or abs(value - Decimal('0.8')) <= band):
                raise ObservationRejected('读数接近设定边界')
            value_normal = Decimal('0.2') <= value <= Decimal('0.8')
            if normal is not None and normal != value_normal:
                raise ObservationRejected('压力状态与读数不一致')
            normal = value_normal
        return result, None, normal

    try:
        record("checking_start", point="A")
        ensure_start()
        stage = "起点播报"
        play_fixed("A", "start")
        stage = "起点播报后位置复核"
        robot.check_at("A")
        for current in ("B", "C", "D"):
            stage = "导航"
            record("navigating", point=current)
            robot.go(current)
            stage = "确认停稳"
            pose = robot.check_at(current)
            record("stopped", point=current, pose=pose)
            if current == "C" and not enable_c_scene and not c_gauge:
                stage = "C点停留"
                record("waiting", point=current, duration_s=2, observation_skipped=True)
                wait(2)
                stage = "C点停留后位置复核"
                pose = robot.check_at(current)
                record("release_confirmed", point=current, pose=pose, observation_skipped=True)
                continue
            stage = "识别前播报"
            play_fixed(current, "identify")
            stage = "识别前位置复核"
            robot.check_at(current)
            stage = "取图和识别"
            record("observing", point=current)
            failure = None
            try:
                result, text, normal = check_observation(current)
            except (MediaError, ObservationRejected) as error:
                failure = error
            if (isinstance(failure, ObservationError) and (current in ("B", "D") or c_gauge and current == "C") and
                    getattr(failure, 'retryable_image', False) is True):
                record("observation_retry", point=current, reason=str(failure), attempt=2)
                print(f"{current} 点取图或识别未确认，停稳后补拍一次。", flush=True)
                stage = "补拍前位置复核"
                robot.check_at(current)
                stage = "补拍和识别"
                try:
                    result, text, normal = check_observation(current)
                    failure = None
                except (MediaError, ObservationRejected) as error:
                    failure = error
                stage = "补拍后位置复核"
                robot.check_at(current)
            if failure is not None:
                error = failure
                reason = str(error) or type(error).__name__
                if current in ("B", "D") or (current == "C" and c_gauge):
                    candidate = getattr(error, 'candidate', None)
                    try:
                        value = _decimal(candidate.get('value')) if isinstance(candidate, dict) and candidate.get('unit') == 'MPa' else None
                        if value is not None and not Decimal('0') <= value <= Decimal('1'):
                            value = None
                    except ValueError:
                        value = None
                    if value is None:
                        print(f"{current} 点 OpenCV 未得到候选压力；无法确认：{reason}", flush=True)
                    else:
                        print(f"{current} 点 OpenCV 候选压力：{value} MPa（未经校准）；无法确认：{reason}", flush=True)
                    diagnostics = getattr(error, 'needle_diagnostics', None)
                    if isinstance(diagnostics, dict):
                        peaks = diagnostics.get('ranked_peaks')
                        if isinstance(peaks, list):
                            display = [f"{p['angle_deg']}°(强度{p['contrast_score']})" for p in peaks[:3]
                                       if isinstance(p, dict) and 'angle_deg' in p and 'contrast_score' in p]
                            if display:
                                print(f"{current} 点可能的线条方向：{'、'.join(display)}；这些不是已确认的黑针或压力值。", flush=True)
                        hypothesis = diagnostics.get('non_contact_hypothesis')
                        if (isinstance(hypothesis, dict) and hypothesis.get('unit') == 'MPa' and
                                hypothesis.get('confirmed') is False and
                                hypothesis.get('usable_for_status') is False):
                            try:
                                trial_value = _decimal(hypothesis.get('value_mpa_estimate'))
                            except ValueError:
                                trial_value = None
                            if trial_value is not None and Decimal('0') <= trial_value <= Decimal('1'):
                                print(f"{current} 点排除设定方向的试验候选 {trial_value} MPa，未经确认，不能用于判断。", flush=True)
                observation_failures.append({"point": current, "reason": reason})
                record("observation_failed", point=current, reason=reason)
                stage = "识别失败播报"
                rid = uuid4().hex
                record("playing_issue", point=current, request_id=rid, reason=reason)
                receipt = speak_issue(current, reason, rid)
                _check_receipt(receipt, rid, "识别失败播报")
                record("playback_completed", point=current, request_id=rid, receipt=receipt)
                stage = "失败播报后位置复核"
                pose = robot.check_at(current)
                record("release_confirmed", point=current, pose=pose, recognition_failed=True)
                continue
            observations[current] = result
            if result.get("source") == "opencv_estimate" and current != "C":
                label = "正常" if normal else "异常"
                print(f"{current} 点 OpenCV 候选压力：{result['value']} MPa；判断：{label}（未经校准）", flush=True)
            record("observation_ready", point=current, observation=result, estimated_normal=normal)
            stage = "播报"
            if current == "C" and not c_gauge:
                rid = uuid4().hex
                record("playing", point=current, request_id=rid, text=text)
                try:
                    receipt = speak_scene(current, text, rid)
                except SceneSpeechGenerationError as error:
                    reason = str(error) or "画面语音生成失败"
                    observation_failures.append({"point": current, "reason": reason})
                    record("scene_speech_failed", point=current, reason=reason)
                    stage = "画面语音失败播报"
                    issue_id = uuid4().hex
                    record("playing_issue", point=current, request_id=issue_id, reason=reason)
                    receipt = speak_issue(current, reason, issue_id)
                    _check_receipt(receipt, issue_id, "画面语音失败播报")
                    record("playback_completed", point=current, request_id=issue_id, receipt=receipt)
                else:
                    _check_receipt(receipt, rid, "画面描述")
                    record("playback_completed", point=current, request_id=rid, receipt=receipt)
            else:
                if result.get("source") != "opencv_estimate" and result.get("status") == "candidate_unverified":
                    play_fixed(current, "model_estimate")
                key = "normal" if normal else "abnormal"
                if current == "C" and c_gauge:
                    key = "c_" + key
                play_fixed(current, key)
            if normal is False:
                stage = "警报"
                aid = uuid4().hex
                record("alarming", point=current, request_id=aid, duration_s=3)
                receipt = alarm(current, aid, 3)
                _check_receipt(receipt, aid, "警报")
                record("alarm_completed", point=current, request_id=aid, receipt=receipt)
            stage = "播报后位置复核"
            pose = robot.check_at(current)
            record("release_confirmed", point=current, pose=pose)
        stage = "返航前播报"
        play_fixed("D", "finish")
        stage = "返航前位置复核"
        robot.check_at("D")
        current, stage = "E", "导航"
        record("navigating", point=current)
        robot.go(current)
        stage = "确认停稳"
        pose = robot.check_at(current)
        record("completed", point=current, pose=pose,
               completion_status="completed_with_observation_failures" if observation_failures else "completed",
               observation_failures=observation_failures)
        return observations
    except Exception as exc:
        record("scheduling_frozen", point=current, failed_stage=stage, reason=str(exc))
        raise InspectionHalted(current, stage, str(exc)) from exc
