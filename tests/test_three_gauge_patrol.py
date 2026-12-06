"""No-motion coverage of the operator's test workflow and failure gates."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from three_gauge_patrol import InspectionHalted, SceneSpeechGenerationError, run_three_gauge_patrol
from inspection_media import MediaError


class Robot:
    def __init__(self, actions): self.current, self.actions = 'A', actions
    def check_at(self, point):
        self.actions.append(('check', point))
        if self.current != point: raise ValueError('位置不符')
        return {'point': point}
    def go(self, point): self.actions.append(('go', point)); self.current = point


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.image = Path(self.tmp.name) / 'frame.jpg'; self.image.write_bytes(b'frame')
        self.actions, self.events = [], []
        self.robot = Robot(self.actions)
        self.states = {'B': 'normal', 'D': 'abnormal'}
    def record(self, stage, **fields): self.events.append((stage, fields.get('point'), fields))
    def observe(self, point):
        self.actions.append(('observe', point))
        if point == 'C': return {'status':'scene','checks_passed':True,'description':'看到黄色箱子。','image_path':str(self.image)}
        return {'status':'candidate_unverified','confirmed':False,'checks_passed':True,'source':'qwen_estimate',
                'pressure_state':self.states[point],'image_path':str(self.image)}
    def fixed(self, point, key, rid): self.actions.append(('fixed',point,key)); return {'request_id':rid,'status':'completed'}
    def scene(self, point, text, rid): self.actions.append(('scene',point,text)); return {'request_id':rid,'status':'completed'}
    def issue(self, point, reason, rid): self.actions.append(('issue',point,reason)); return {'request_id':rid,'status':'completed'}
    def alarm(self, point, rid, duration): self.actions.append(('alarm',point,duration)); return {'request_id':rid,'status':'completed'}
    def run_route(self, observe=None, fixed=None, scene=None, issue=None, alarm=None, *, enable_c_scene=True, wait=lambda _seconds: None):
        return run_three_gauge_patrol(self.robot, observe or self.observe, fixed or self.fixed,
            scene or self.scene, issue or self.issue, alarm or self.alarm, self.record,
            ensure_start=lambda:self.robot.check_at('A'), guard_band=0,
            enable_c_scene=enable_c_scene, wait=wait)

    def test_disabled_c_waits_rechecks_and_never_observes_or_plays(self):
        def wait(seconds): self.actions.append(('wait', seconds))
        self.run_route(enable_c_scene=False, wait=wait)
        self.assertIn(('wait', 2), self.actions)
        self.assertNotIn(('observe', 'C'), self.actions)
        self.assertFalse(any(action[0] in ('fixed', 'scene', 'issue') and action[1] == 'C' for action in self.actions))
        c = self.actions.index(('go', 'C'))
        wait_at = self.actions.index(('wait', 2))
        d = self.actions.index(('go', 'D'))
        self.assertLess(c, wait_at)
        self.assertLess(wait_at, d)
        self.assertIn(('check', 'C'), self.actions[wait_at+1:d])
        self.assertTrue(any(stage == 'release_confirmed' and point == 'C' and f.get('observation_skipped') is True
                            for stage, point, f in self.events))

    def test_c_gauge_announces_status_and_waits_before_d(self):
        def observe(point):
            if point == 'C':
                self.actions.append(('observe', point))
                return {'status': 'candidate_unverified', 'confirmed': False, 'checks_passed': True,
                        'source': 'opencv_estimate', 'value': 0.04, 'unit': 'MPa', 'pressure_state': 'normal',
                        'calibration_verified': False, 'image_path': str(self.image)}
            return self.observe(point)
        run_three_gauge_patrol(self.robot, observe, self.fixed, self.scene, self.issue, self.alarm,
                               self.record, ensure_start=lambda: self.robot.check_at('A'),
                               guard_band=0, c_gauge=True, wait=lambda _: None)
        self.assertLess(self.actions.index(('observe', 'C')),
                        self.actions.index(('fixed', 'C', 'c_normal')))
        self.assertLess(self.actions.index(('fixed', 'C', 'c_normal')),
                        self.actions.index(('go', 'D')))
        self.assertFalse(any(a[0] == 'alarm' and a[1] == 'C' for a in self.actions))

    def test_c_gauge_boundaries_and_alarm(self):
        for value, expected in [(0, 'abnormal'), (0.02, 'normal'), (0.08, 'normal'), (0.1, 'abnormal')]:
            with self.subTest(value=value):
                self.actions.clear()
                self.robot = Robot(self.actions)
                def observe(point):
                    if point != 'C':
                        return self.observe(point)
                    return {'status': 'candidate_unverified', 'confirmed': False, 'checks_passed': True,
                            'source': 'opencv_estimate', 'value': value, 'unit': 'MPa',
                            'pressure_state': expected, 'calibration_verified': False,
                            'image_path': str(self.image)}
                run_three_gauge_patrol(self.robot, observe, self.fixed, self.scene, self.issue, self.alarm,
                                       self.record, ensure_start=lambda: self.robot.check_at('A'),
                                       guard_band=0, c_gauge=True, wait=lambda _: None)
                self.assertIn(('fixed', 'C', 'c_' + expected), self.actions)
                self.assertEqual(('alarm', 'C', 3) in self.actions, expected == 'abnormal')
                if expected == 'abnormal':
                    self.assertLess(self.actions.index(('alarm', 'C', 3)), self.actions.index(('go', 'D')))

    def test_disabled_c_does_not_continue_if_position_changed_while_waiting(self):
        def wait(_seconds): self.robot.current='elsewhere'
        with self.assertRaisesRegex(InspectionHalted, '位置不符'):
            self.run_route(enable_c_scene=False, wait=wait)
        self.assertNotIn(('go', 'D'), self.actions)
    def test_full_order_model_normal_and_abnormal(self):
        result = self.run_route()
        self.assertFalse(result['B']['confirmed']); self.assertEqual(result['B']['source'],'qwen_estimate')
        selected = [a for a in self.actions if a[0] in ('go','fixed','scene','observe','alarm')]
        self.assertEqual(selected,[('fixed','A','start'),('go','B'),('fixed','B','identify'),('observe','B'),
           ('fixed','B','model_estimate'),('fixed','B','normal'),('go','C'),('fixed','C','identify'),('observe','C'),('scene','C','看到黄色箱子。'),
           ('go','D'),('fixed','D','identify'),('observe','D'),('fixed','D','model_estimate'),('fixed','D','abnormal'),('alarm','D',3),
           ('fixed','D','finish'),('go','E')])
    def test_uncertain_at_each_point_announces_and_continues(self):
        for point,nxt in [('B','C'),('C','D'),('D','E')]:
            with self.subTest(point=point):
                self.actions.clear(); self.robot=Robot(self.actions)
                def observe(p):
                    if p == point: raise MediaError('表盘模糊，无法识别')
                    return self.observe(p)
                self.run_route(observe=observe)
                issue=next(i for i,a in enumerate(self.actions) if a[:2]==('issue',point))
                self.assertIn('模糊',self.actions[issue][2]);self.assertLess(issue,self.actions.index(('go',nxt)))
                self.assertTrue(any(e[0]=='observation_failed' and e[1]==point for e in self.events))
    def test_uncertain_state_is_not_misreported_normal(self):
        self.states['B']='uncertain';self.run_route()
        self.assertTrue(any(a[:2]==('issue','B') for a in self.actions))
        self.assertNotIn(('fixed','B','normal'),self.actions)
        self.assertNotIn(('fixed','B','abnormal'),self.actions)
        self.assertIn(('go','C'),self.actions)

    def test_retryable_image_failure_rechecks_position_and_retries_once(self):
        from d435_inspection import ObservationError
        calls = []
        def observe(point):
            calls.append(point)
            if point == 'B' and calls.count('B') == 1:
                error = ObservationError('画面模糊')
                error.retryable_image = True
                raise error
            return self.observe(point)
        self.run_route(observe=observe)
        self.assertEqual(calls.count('B'), 2)
        self.assertEqual(sum(a == ('check', 'B') for a in self.actions), 5)
        self.assertFalse(any(a[:2] == ('issue','B') for a in self.actions))
        self.assertTrue(any(e[0] == 'observation_retry' and e[1] == 'B' for e in self.events))
        self.assertIn(('go','C'), self.actions)

    def test_retry_fails_twice_announces_once_and_continues(self):
        from d435_inspection import ObservationError
        calls = []
        def observe(point):
            calls.append(point)
            if point == 'B':
                error = ObservationError('画面模糊')
                error.retryable_image = True
                raise error
            return self.observe(point)
        self.run_route(observe=observe)
        self.assertEqual(calls.count('B'), 2)
        self.assertEqual(sum(a[:2] == ('issue','B') for a in self.actions), 1)
        self.assertIn(('go','C'), self.actions)

    def test_retry_failure_prints_only_final_unconfirmed_hypothesis(self):
        from d435_inspection import ObservationError
        calls = []
        def observe(point):
            calls.append(point)
            if point == 'B':
                value = 0.015 if calls.count('B') == 1 else 0.022
                error = ObservationError('黑针未确认', needle_diagnostics={
                    'non_contact_hypothesis': {'value_mpa_estimate':value, 'unit':'MPa',
                                               'confirmed':False, 'usable_for_status':False}})
                error.retryable_image = True
                raise error
            return self.observe(point)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            self.run_route(observe=observe)
        self.assertIn('试验候选 0.022 MPa，未经确认，不能用于判断', captured.getvalue())
        self.assertNotIn('试验候选 0.015 MPa', captured.getvalue())
        self.assertNotIn(('fixed','B','normal'), self.actions)
        self.assertNotIn(('fixed','B','abnormal'), self.actions)
        self.assertEqual(calls.count('B'),2)

    def test_retry_check_at_failure_never_continues_or_announces(self):
        from d435_inspection import ObservationError
        calls = []
        def observe(point):
            calls.append(point)
            if point == 'B':
                if calls.count('B') == 1:
                    error = ObservationError('画面模糊')
                    error.retryable_image = True
                    raise error
                self.robot.current = 'elsewhere'
                return self.observe(point)
            return self.observe(point)
        with self.assertRaisesRegex(InspectionHalted, '位置不符'):
            self.run_route(observe=observe)
        self.assertEqual(calls.count('B'), 2)
        self.assertNotIn(('go','C'), self.actions)
        self.assertFalse(any(a[:2] == ('issue','B') for a in self.actions))

    def test_retry_precheck_failure_does_not_take_second_image(self):
        from d435_inspection import ObservationError
        calls = []
        def observe(point):
            calls.append(point)
            if point == 'B':
                self.robot.current = 'elsewhere'
                error = ObservationError('画面模糊')
                error.retryable_image = True
                raise error
            return self.observe(point)
        with self.assertRaisesRegex(InspectionHalted, '位置不符'):
            self.run_route(observe=observe)
        self.assertEqual(calls.count('B'),1)
        self.assertNotIn(('go','C'),self.actions)

    def test_unconfirmed_needle_directions_are_printed_but_not_classified(self):
        from d435_inspection import ObservationError
        def observe(p):
            if p == 'B':
                raise ObservationError('黑针未确认', needle_diagnostics={
                    'ranked_peaks': [{'angle_deg':282,'contrast_score':37.3},
                                     {'angle_deg':229,'contrast_score':31.9}],
                    'non_contact_hypothesis': {'value_mpa_estimate':0.015,'unit':'MPa',
                                               'confirmed':False,'usable_for_status':False}})
            return self.observe(p)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            self.run_route(observe=observe)
        self.assertIn('282°', captured.getvalue())
        self.assertIn('不是已确认的黑针或压力值', captured.getvalue())
        self.assertIn('试验候选 0.015 MPa，未经确认，不能用于判断', captured.getvalue())
        self.assertNotIn(('fixed','B','normal'),self.actions)
        self.assertNotIn(('fixed','B','abnormal'),self.actions)
        self.assertIn(('go','C'),self.actions)
    def test_scene_unreadable_announces_and_continues(self):
        def observe(p):
            result=self.observe(p)
            if p=='C':result['description']='无法识别画面'
            return result
        self.run_route(observe=observe)
        self.assertTrue(any(a[:2]==('issue','C') for a in self.actions));self.assertIn(('go','D'),self.actions)
    def test_scene_generation_failure_announces_and_continues(self):
        def scene(*_): raise SceneSpeechGenerationError('画面语音生成失败')
        self.run_route(scene=scene)
        self.assertTrue(any(a[:2]==('issue','C') for a in self.actions)); self.assertIn(('go','D'),self.actions)
        self.assertTrue(any(e[0]=='scene_speech_failed' and e[1]=='C' for e in self.events))
        completed = next(fields for stage, _, fields in self.events if stage == 'completed')
        self.assertEqual(completed['completion_status'], 'completed_with_observation_failures')
        self.assertEqual(completed['observation_failures'][0]['point'], 'C')
    def test_storage_and_unexpected_error_freeze_before_next_point(self):
        for error in (OSError('保存照片失败'), RuntimeError('程序错误')):
            with self.subTest(error=error):
                self.actions.clear(); self.robot = Robot(self.actions)
                def observe(p):
                    if p == 'B': raise error
                    return self.observe(p)
                with self.assertRaises(InspectionHalted): self.run_route(observe=observe)
                self.assertNotIn(('go', 'C'), self.actions)
    def test_scene_playback_hardware_failure_stops(self):
        def scene(*_): raise RuntimeError('扬声器播放失败')
        with self.assertRaisesRegex(InspectionHalted,'扬声器播放失败'): self.run_route(scene=scene)
        self.assertNotIn(('go','D'),self.actions)
    def test_issue_audio_failure_freezes_before_next_point(self):
        def observe(p):
            if p=='B':raise MediaError('相机断线')
            return self.observe(p)
        with self.assertRaisesRegex(InspectionHalted,'播放完成'):
            self.run_route(observe=observe,issue=lambda *_:{'request_id':'wrong','status':'completed'})
        self.assertNotIn(('go','C'),self.actions)
    def test_fixed_or_alarm_audio_failure_freezes(self):
        with self.assertRaises(InspectionHalted):
            self.run_route(alarm=lambda *_:{'request_id':'bad','status':'completed'})
        self.assertNotIn(('go','E'),self.actions)
    def test_model_disclosure_must_finish_before_status_broadcast(self):
        def fixed(point,key,rid):
            if (point,key)==('B','model_estimate'):
                return {'request_id':'wrong','status':'completed'}
            return self.fixed(point,key,rid)
        with self.assertRaises(InspectionHalted): self.run_route(fixed=fixed)
        self.assertNotIn(('fixed','B','normal'),self.actions)
        self.assertNotIn(('go','C'),self.actions)
    def test_position_changed_during_issue_stops(self):
        def observe(p):
            if p=='B':raise MediaError('模糊')
            return self.observe(p)
        def issue(p,reason,rid):
            self.robot.current='elsewhere';return {'request_id':rid,'status':'completed'}
        with self.assertRaisesRegex(InspectionHalted,'位置不符'):self.run_route(observe=observe,issue=issue)
        self.assertNotIn(('go','C'),self.actions)
    def test_missing_image_announces_reason_and_continues(self):
        def observe(p):
            result=self.observe(p)
            if p=='B':result['image_path']='/missing'
            return result
        self.run_route(observe=observe);self.assertTrue(any(a[:2]==('issue','B') for a in self.actions));self.assertIn(('go','C'),self.actions)
    def test_unknown_model_state_announces_not_normal(self):
        self.states['D']='maybe';self.run_route()
        self.assertTrue(any(a[:2]==('issue','D') for a in self.actions));self.assertNotIn(('fixed','D','normal'),self.actions);self.assertIn(('go','E'),self.actions)
    def test_invalid_guard_fails_before_motion(self):
        with self.assertRaises(ValueError):
            run_three_gauge_patrol(self.robot,self.observe,self.fixed,self.scene,self.issue,self.alarm,self.record,ensure_start=lambda:None,guard_band=-1)
        self.assertEqual(self.actions,[])

    def test_opencv_candidate_prints_values_without_image_estimate_audio(self):
        def observe(p):
            if p == 'C': return self.observe(p)
            self.actions.append(('observe',p))
            value = 0.0 if p == 'B' else 0.5
            return {'status':'candidate_unverified', 'confirmed':False, 'checks_passed':True,
                    'source':'opencv_estimate', 'value':value, 'unit':'MPa',
                    'pressure_state':'abnormal' if p == 'B' else 'normal',
                    'calibration_verified':False, 'guard_mpa':0.1, 'image_path':str(self.image)}
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            result=self.run_route(observe=observe)
        self.assertEqual(result['B']['value'],0.0)
        self.assertNotIn(('fixed','B','image_estimate'),self.actions)
        self.assertNotIn(('fixed','D','image_estimate'),self.actions)
        self.assertIn('B 点 OpenCV 候选压力：0.0 MPa；判断：异常（未经校准）', output.getvalue())
        self.assertIn('D 点 OpenCV 候选压力：0.5 MPa；判断：正常（未经校准）', output.getvalue())
        self.assertIn(('fixed','B','abnormal'),self.actions)
        self.assertIn(('alarm','B',3),self.actions)
        self.assertIn(('fixed','D','normal'),self.actions)
        self.assertNotIn(('fixed','B','model_estimate'),self.actions)

    def test_opencv_uncertainty_prints_reason_and_continues(self):
        def observe(p):
            if p == 'B': raise MediaError('表盘方向不一致')
            return self.observe(p)
        output=io.StringIO()
        with contextlib.redirect_stdout(output): self.run_route(observe=observe)
        self.assertIn('B 点 OpenCV 未得到候选压力；无法确认：表盘方向不一致', output.getvalue())
        self.assertIn(('go','C'), self.actions)

    def test_uncertain_opencv_candidate_printed_without_normal_or_abnormal(self):
        def observe(p):
            if p == 'B':
                error=MediaError('读数接近正常范围边界，无法确认')
                error.candidate={'value':0.22,'unit':'MPa','confirmed':False}
                raise error
            return self.observe(p)
        output=io.StringIO()
        with contextlib.redirect_stdout(output): self.run_route(observe=observe)
        self.assertIn('B 点 OpenCV 候选压力：0.22 MPa（未经校准）；无法确认：读数接近正常范围边界', output.getvalue())
        self.assertNotIn(('fixed','B','normal'),self.actions)
        self.assertNotIn(('fixed','B','abnormal'),self.actions)
        self.assertIn(('go','C'),self.actions)

    def test_opencv_contradiction_and_boundary_are_not_broadcast(self):
        for value,state in ((0.5,'abnormal'),(0.2,'normal'),(0.8,'normal')):
            with self.subTest(value=value,state=state):
                self.actions.clear(); self.robot=Robot(self.actions)
                def observe(p):
                    if p != 'B': return self.observe(p)
                    return {'status':'candidate_unverified','confirmed':False,'checks_passed':True,
                            'source':'opencv_estimate','value':value,'unit':'MPa',
                            'pressure_state':state,'calibration_verified':False,
                            'guard_mpa':0.1,'image_path':str(self.image)}
                self.run_route(observe=observe)
                self.assertTrue(any(a[:2]==('issue','B') for a in self.actions))
                self.assertNotIn(('fixed','B','normal'),self.actions)
                self.assertNotIn(('fixed','B','abnormal'),self.actions)

if __name__ == '__main__': unittest.main()
