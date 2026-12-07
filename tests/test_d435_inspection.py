import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from d435_inspection import ObservationError, observe, single_gauge
from inspection_media import MediaError


class D435InspectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = np.full((300, 300, 3), 200, dtype=np.uint8)
        ok, encoded = cv2.imencode('.jpg', self.image)
        self.assertTrue(ok)
        self.image_bytes = encoded.tobytes()
        self.client = Mock()
        self.text_query = self.enterContext(patch('d435_inspection.describe_image', side_effect=self.identity))

    @staticmethod
    def identity(client, image, prompt, response, **kwargs):
        response.text = json.dumps({'gauge_type': '电接点压力表', 'complete': True,
                                    'unambiguous': True, 'minimum': 0, 'maximum': 1, 'unit': 'MPa'})
        response.done, response.finish_reason, response.request_s = True, 'stop', 1.2
        return response

    def capture(self, path, device):
        path.write_bytes(self.image_bytes)

    @staticmethod
    def binary_response(decision):
        def respond(client, image, prompt, response, **kwargs):
            response.text = json.dumps({'classification': decision, 'complete': True,
                                        'black_visible': True,
                                        'black_hour': 6 if decision == 'abnormal' else 0,
                                        'green_hour': 9, 'red_hour': 3,
                                        'scale_direction': 'clockwise', 'reason': '指针清晰'})
            response.done, response.finish_reason = True, 'stop'
            return response
        return respond

    def test_one_complete_circle_is_cropped(self):
        with patch('d435_inspection._yellow_boxes', return_value=[(20, 240, 260, 50)]), \
             patch('d435_inspection._circle_quality', return_value=True), \
             patch('d435_inspection.cv2.HoughCircles', return_value=np.array([[[150, 150, 90]]], dtype=float)):
            crop, info = single_gauge(self.image)
        self.assertGreater(crop.shape[0], 180)
        self.assertEqual(info['center_x'], 150)

    def test_multiple_or_edge_circles_are_refused(self):
        for circles in (np.array([[[100, 180, 60], [220, 180, 55]]], dtype=float),
                        np.array([[[20, 180, 60]]], dtype=float), None):
            with self.subTest(circles=repr(circles)), \
                 patch('d435_inspection._yellow_boxes', return_value=[(20, 240, 260, 50)]), \
                 patch('d435_inspection._circle_quality', return_value=True), \
                 patch('d435_inspection.cv2.HoughCircles', return_value=circles):
                with self.assertRaises(ObservationError):
                    single_gauge(self.image)

    def test_complete_circle_at_top_can_use_padding_outside_its_rim(self):
        with patch('d435_inspection._yellow_boxes', return_value=[(20, 128, 260, 150)]), \
             patch('d435_inspection._circle_quality', return_value=True), \
             patch('d435_inspection.cv2.HoughCircles', return_value=np.array([[[150, 66, 62]]])):
            crop, info = single_gauge(self.image)
        self.assertEqual(crop.shape, (138, 138, 3))
        self.assertEqual(info['edge_padding_px']['top'], 3)

    def test_gauge_is_local_opencv_without_qwen_and_retains_photo(self):
        candidate = {'status':'candidate_unverified', 'confirmed':False, 'checks_passed':True,
                     'source':'opencv_estimate', 'value':0.45, 'unit':'MPa',
                     'pressure_state':'normal', 'calibration_verified':False, 'guard_mpa':0.1}
        with patch('d435_inspection.capture', side_effect=self.capture), \
             patch('d435_inspection.single_gauge', return_value=(self.image, {})), \
             patch('d435_inspection.evaluate', return_value=candidate), \
             patch('d435_inspection.QwenOmni.from_environment', side_effect=AssertionError('gauge must not use Qwen')):
            data = observe('B', self.root, calibration_context={'route_name':'GaugeTest'})
        self.assertEqual(data['source'], 'opencv_estimate')
        self.assertFalse(data['confirmed'])
        self.assertEqual(data['value'], 0.45)
        self.assertTrue((self.root/'original.jpg').exists())
        self.assertTrue((self.root/'gauge.jpg').exists())
        self.text_query.assert_not_called()

    def test_historical_photo_is_preserved_without_using_camera(self):
        source = self.root / 'source.jpg'
        source.write_bytes(self.image_bytes)
        target = self.root / 'output'
        candidate = {'status': 'candidate_unverified', 'confirmed': False, 'checks_passed': True,
                     'source': 'opencv_estimate', 'value': 0.45, 'unit': 'MPa',
                     'pressure_state': 'normal', 'calibration_verified': False, 'guard_mpa': 0.1}
        with patch('d435_inspection.capture', side_effect=AssertionError('camera must not be opened')), \
             patch('d435_inspection.single_gauge', return_value=(self.image, {})), \
             patch('d435_inspection.evaluate', return_value=candidate):
            result = observe('B', target, historical_image=source)
        self.assertEqual((target / 'original.jpg').read_bytes(), self.image_bytes)
        self.assertEqual(result['image_source'], 'historical_photo')
        self.assertEqual(result['historical_image_path'], str(source.resolve()))
        self.assertEqual(json.loads((target / 'observation.json').read_text())['image_source'], 'historical_photo')

    def test_uncertain_opencv_retains_image_and_no_qwen(self):
        from gauge_needle import NeedleUncertain
        with patch('d435_inspection.capture', side_effect=self.capture), \
             patch('d435_inspection.single_gauge', return_value=(self.image, {})), \
             patch('d435_inspection.evaluate', side_effect=NeedleUncertain('指针重合')):
            with self.assertRaisesRegex(ObservationError, '指针重合'):
                observe('D', self.root, calibration_context={'route_name':'GaugeTest'})
        self.assertTrue((self.root/'original.jpg').exists())
        self.assertTrue((self.root/'gauge.jpg').exists())
        self.text_query.assert_not_called()

    def test_rejected_boundary_candidate_remains_in_exception_and_record(self):
        from gauge_cv_runtime import CandidateUncertain
        candidate = {'value': 0.22, 'unit': 'MPa', 'angle_deg': 280,
                     'confirmed': False, 'source': 'opencv_estimate'}
        with patch('d435_inspection.capture', side_effect=self.capture), \
             patch('d435_inspection.single_gauge', return_value=(self.image, {})), \
             patch('d435_inspection.evaluate', side_effect=CandidateUncertain('接近边界', candidate)):
            with self.assertRaises(ObservationError) as caught:
                observe('D', self.root, calibration_context={'route_name': 'GaugeTest'})
        self.assertEqual(caught.exception.candidate, candidate)
        saved = json.loads((self.root/'observation.json').read_text())
        self.assertEqual(saved['opencv_candidate'], candidate)
        self.assertEqual(saved['status'], 'failed')
        self.assertFalse(saved['confirmed'])

    def test_no_yellow_box_fails_instead_of_choosing_a_circle(self):
        with self.assertRaisesRegex(ObservationError, '黄色箱'):
            single_gauge(self.image)

    def test_synthetic_one_dial_selected_but_two_dials_rejected(self):
        image = np.full((800, 1200, 3), 80, dtype=np.uint8)
        cv2.rectangle(image, (250, 500), (950, 750), (0, 220, 255), -1)
        for x in (450,):
            cv2.circle(image, (x, 440), 60, (245, 245, 245), -1)
            cv2.circle(image, (x, 440), 60, (0, 0, 0), 4)
        _, info = single_gauge(image)
        self.assertLess(abs(info['center_x'] - 450), 10)
        cv2.circle(image, (750, 440), 60, (245, 245, 245), -1)
        cv2.circle(image, (750, 440), 60, (0, 0, 0), 4)
        with self.assertRaisesRegex(ObservationError, '不唯一'):
            single_gauge(image)

    def test_two_boxes_require_only_one_usable_dial(self):
        image = np.full((800, 1200, 3), 80, dtype=np.uint8)
        for left, right in ((140, 480), (700, 1040)):
            cv2.rectangle(image, (left, 500), (right, 750), (0, 220, 255), -1)

        cv2.circle(image, (330, 435), 65, (245, 245, 245), -1)
        cv2.circle(image, (330, 435), 65, (0, 0, 0), 4)
        _, info = single_gauge(image)
        self.assertLess(abs(info['center_x'] - 330), 10)
        self.assertLess(abs(info['yellow_box']['x'] - 140), 10)
        self.assertEqual(info['yellow_box_count'], 2)

        cv2.circle(image, (870, 435), 65, (245, 245, 245), -1)
        cv2.circle(image, (870, 435), 65, (0, 0, 0), 4)
        with self.assertRaisesRegex(ObservationError, '表盘不唯一'):
            single_gauge(image)

    def test_dial_in_shade_is_cropped_when_its_rim_is_complete(self):
        image = np.full((800, 1200, 3), 80, dtype=np.uint8)
        cv2.rectangle(image, (250, 500), (950, 750), (0, 220, 255), -1)
        cv2.circle(image, (600, 431), 69, (123, 123, 123), -1)
        cv2.circle(image, (600, 431), 69, (20, 20, 20), 4)
        crop, geometry = single_gauge(image)
        self.assertLess(abs(geometry['center_x'] - 600), 5)
        self.assertLess(abs(geometry['center_y'] - 431), 5)
        self.assertGreater(crop.shape[0], 140)

    def test_real_run_boxes_select_correct_gauge_if_images_are_available(self):
        root = Path(__file__).parent.parent / 'runs/20261127-173226-0eosx9yk'
        if not (root/'observation_b/original.jpg').exists():
            self.skipTest('optional local reference photographs not present')
        for name, expected_x in (('b', 1285), ('d', 1154)):
            with self.subTest(point=name):
                image = cv2.imread(str(root/f'observation_{name}/original.jpg'))
                crop, info = single_gauge(image)
                self.assertLess(abs(info['center_x']-expected_x), 30)
                self.assertGreater(crop.shape[0], 180)

    def test_real_two_dials_above_same_box_are_rejected(self):
        image_path = Path(__file__).parent.parent / 'field_media/d435i-warm-auto.jpg'
        if not image_path.exists():
            self.skipTest('optional local two-dial reference not present')
        with self.assertRaisesRegex(ObservationError, '不唯一'):
            single_gauge(cv2.imread(str(image_path)))

    def test_last_d_hough_circle_is_refined_and_crop_is_usable(self):
        path = Path(__file__).parent.parent / 'runs/20261127-201953-kgqdaglf/observation_d/original.jpg'
        if not path.exists():
            self.skipTest('optional field image not present')
        crop, info = single_gauge(cv2.imread(str(path)))
        self.assertTrue(info['refined'])
        self.assertLess(abs(info['center_x'] - 1345), 15)
        self.assertLess(abs(info['center_y'] - 392), 15)
        self.assertGreater(crop.shape[0], 180)
        from gauge_cv_runtime import evaluate
        ctx = {'map_name':'roll_test-20261126-092516', 'map_id':0, 'route_name':'GaugeTest'}
        candidate = evaluate('D', crop, ctx)
        self.assertEqual(candidate['source'], 'opencv_estimate')
        self.assertFalse(candidate['confirmed'])

    def test_wall_and_non_target_gauge_are_not_selected(self):
        paths = ('runs/d435-no-gauge-check/original.jpg',
                 'runs/20261127-181339-70lde5ky/observation_c/original.jpg')
        for name in paths:
            path = Path(__file__).parent.parent / name
            if path.exists():
                with self.subTest(path=name), self.assertRaises(ObservationError):
                    single_gauge(cv2.imread(str(path)))

    def test_c_uses_text_only_and_saves_complete_response(self):
        def describe(client, image, prompt, response, **kwargs):
            response.text = '画面中有设备。'
            response.request_s = 2.3
            response.done, response.finish_reason = True, 'stop'
            return response
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            data = observe('C', self.root, client=self.client)
        self.assertEqual(data['kind'], 'scene')
        self.assertEqual(data['description'], '画面中有设备。')
        self.assertTrue(data['checks_passed'])
        self.assertEqual(data['timings_s']['qwen_request'], 2.3)
        self.assertIsNotNone(data['timings_s']['capture'])
        self.assertIsNone(data['timings_s']['audio_conversion'])
        self.assertNotIn('wav_path', data)
        response = json.loads((self.root/'qwen-text.json').read_text())
        self.assertEqual(response['text'], data['description'])
        self.assertTrue(response['stream_done'])
        self.client.describe.assert_not_called()

    def test_c_keeps_full_model_response_but_speaks_first_short_sentence(self):
        raw = '画面中有一个黄色控制箱。箱体上贴着蓝色标签，周围有许多管道。'
        def describe(client, image, prompt, response, **kwargs):
            self.assertIn('一句', prompt)
            self.assertIn('30字以内', prompt)
            response.text = raw
            response.done, response.finish_reason = True, 'stop'
            return response
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            data = observe('C', self.root, client=self.client)
        self.assertEqual(data['description'], '画面中有一个黄色控制箱。')
        self.assertEqual(json.loads((self.root/'qwen-text.json').read_text())['text'], raw)

    def test_c_long_answer_uses_intact_clause_and_decimal(self):
        def describe(client, image, prompt, response, **kwargs):
            response.text = '画面里有0.7米高的黄色箱子，箱子的右边有许多颜色不同的管道和阀门以及墙壁。'
            response.done, response.finish_reason = True, 'stop'
            return response
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            data = observe('C', self.root, client=self.client)
        self.assertEqual(data['description'], '画面里有0.7米高的黄色箱子。')

    def test_c_overlong_unbroken_description_is_unreadable_not_cut(self):
        def describe(client, image, prompt, response, **kwargs):
            response.text = '画面中' + '黄色设备' * 12
            response.done, response.finish_reason = True, 'stop'
            return response
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            with self.assertRaisesRegex(ObservationError, '过长'):
                observe('C', self.root, client=self.client)
        self.assertTrue((self.root/'original.jpg').is_file())
        self.assertTrue((self.root/'qwen-text.json').is_file())

    def test_c_stream_failure_retains_partial_response_and_timing(self):
        def describe(client, image, prompt, response, **kwargs):
            response.text = '部分描述'
            response.request_s = 3.5
            raise ObservationError('文本流中断')
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            with self.assertRaisesRegex(ObservationError, '文本流中断'):
                observe('C', self.root, client=self.client)
        saved = json.loads((self.root/'observation.json').read_text())
        self.assertEqual(saved['stage'], 'recognition')
        self.assertEqual(saved['timings_s']['qwen_request'], 3.5)
        self.assertFalse(saved['checks_passed'])
        self.assertTrue((self.root/'original.jpg').is_file())
        response = json.loads((self.root/'qwen-text.json').read_text())
        self.assertEqual(response['text'], '部分描述')
        self.assertFalse(response['stream_done'])

    def test_c_timeout_retries_once_with_same_image_and_preserves_each_attempt(self):
        calls = []
        def describe(client, image, prompt, response, **kwargs):
            data = Path(image).read_bytes()
            calls.append(data)
            response.image_bytes = data
            response.image_path = str(image)
            response.image_sha256 = hashlib.sha256(data).hexdigest()
            response.request_s = 1.25
            if len(calls) == 1:
                response.text = '部分输出'
                try:
                    raise TimeoutError('socket timeout')
                except TimeoutError as exc:
                    raise MediaError('千问文本请求超时') from exc
            response.text = '墙上有黄色箱子。'
            response.done, response.finish_reason = True, 'stop'
            return response
        self.text_query.side_effect = describe
        with patch('d435_inspection.capture', side_effect=self.capture):
            data = observe('C', self.root, client=self.client)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(data['description'], '墙上有黄色箱子。')
        self.assertEqual(data['timings_s']['qwen_request'], 2.5)
        self.assertTrue(data['qwen_attempts'][0]['network_timeout'])
        self.assertEqual(data['qwen_attempts'][1]['status'], 'completed')
        for index in (1, 2):
            path = self.root / f'qwen-attempt-{index}'
            self.assertEqual((path / 'qwen-input.jpg').read_bytes(), calls[0])
            self.assertTrue((path / 'qwen-text.json').is_file())
            self.assertTrue((path / 'attempt.json').is_file())

    def test_c_non_timeout_and_second_timeout_do_not_retry_again(self):
        for actual_timeout in (False, True):
            with self.subTest(actual_timeout=actual_timeout), tempfile.TemporaryDirectory() as d:
                directory = Path(d)
                calls = []
                def describe(client, image, prompt, response, **kwargs):
                    calls.append(1)
                    response.request_s = 1.5
                    if actual_timeout:
                        try:
                            raise TimeoutError('socket timeout')
                        except TimeoutError as exc:
                            raise MediaError('千问文本请求超时') from exc
                    raise MediaError('千问文本请求返回 HTTP 401；超时字样不代表超时')
                self.text_query.side_effect = describe
                with patch('d435_inspection.capture', side_effect=self.capture):
                    with self.assertRaises(ObservationError):
                        observe('C', directory, client=self.client)
                self.assertEqual(len(calls), 2 if actual_timeout else 1)
                self.assertEqual(len(list(directory.glob('qwen-attempt-*'))), len(calls))
                self.assertTrue((directory/'qwen-text.json').exists())

    def test_c_explicitly_unreadable_preserves_image_and_response(self):
        for description in ('画面被遮挡，无法识别。', '看不清画面里的内容。', '画面全黑，无法描述。'):
            with self.subTest(description=description), tempfile.TemporaryDirectory() as d:
                directory = Path(d)
                def describe(client, image, prompt, response, **kwargs):
                    response.text = description
                    response.done, response.finish_reason = True, 'stop'
                    return response
                self.text_query.side_effect = describe
                with patch('d435_inspection.capture', side_effect=self.capture):
                    with self.assertRaisesRegex(ObservationError, '看清或描述'):
                        observe('C', directory, client=self.client)
                self.assertTrue((directory/'original.jpg').is_file())
                response = json.loads((directory/'qwen-text.json').read_text())
                self.assertEqual(response['text'], description)
                status = json.loads((directory/'observation.json').read_text())
                self.assertEqual(status['stage'], 'recognition')
                self.assertEqual(status['status'], 'failed')
                self.assertFalse(status['checks_passed'])

    def test_capture_failure_writes_failed_stage(self):
        with patch('d435_inspection.capture', side_effect=RuntimeError('设备忙')):
            with self.assertRaisesRegex(ObservationError, '设备忙'):
                observe('B', self.root, client=Mock())
        data = json.loads((self.root/'observation.json').read_text())
        self.assertEqual(data['stage'], 'capture')
        self.assertEqual(data['status'], 'failed')

    def test_extreme_exposure_retains_image_and_never_queries_model(self):
        for point in ('B', 'C', 'D'):
            for level, expected in ((4, '过暗'), (253, '过亮')):
                with self.subTest(point=point, level=level), tempfile.TemporaryDirectory() as d:
                    image = np.full((300, 300, 3), level, dtype=np.uint8)
                    ok, encoded = cv2.imencode('.jpg', image)
                    self.assertTrue(ok)
                    def capture(path, _device):
                        path.write_bytes(encoded.tobytes())
                    self.text_query.reset_mock()
                    with patch('d435_inspection.capture', side_effect=capture), \
                         patch('d435_inspection.single_gauge') as circle:
                        with self.assertRaisesRegex(ObservationError, expected):
                            observe(point, Path(d), client=self.client)
                    circle.assert_not_called()
                    self.text_query.assert_not_called()
                    self.assertTrue((Path(d)/'original.jpg').is_file())
                    saved = json.loads((Path(d)/'observation.json').read_text())
                    self.assertEqual(saved['stage'], 'image_quality')
                    self.assertEqual(saved['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
