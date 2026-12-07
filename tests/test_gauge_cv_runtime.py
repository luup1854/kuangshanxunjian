import unittest
import json
import hashlib
import tempfile
from unittest.mock import patch
from pathlib import Path

import cv2

from gauge_cv_runtime import CandidateUncertain, NeedleUncertain, _align_gauge, _template_pose, evaluate, validate_c_calibration
from gauge_needle import estimate

CTX = {'map_name':'roll_test-20261126-092516', 'map_id':0, 'route_name':'GaugeTest'}
NEW_CTX = {'map_name':'mine_rebuild_1130-20261130-150242', 'map_id':0, 'route_name':'GaugeNew1130'}


class OpenCVRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = cv2.imread('gauge_calibration/b-reference.jpg')
        cls.d = cv2.imread('gauge_calibration/d-reference.jpg')
        if cls.b is None or cls.d is None:
            raise unittest.SkipTest('reference images not present')

    def test_actual_images_are_unverified_candidates(self):
        for point, image in [('B', self.b), ('D', self.d)]:
            with self.subTest(point=point):
                out = evaluate(point, image, CTX)
                self.assertEqual(out['source'], 'opencv_estimate')
                self.assertFalse(out['confirmed'])
                self.assertFalse(out['calibration_verified'])
                self.assertEqual(out['unit'], 'MPa')

    def test_c_uses_its_own_scale_and_contact_pointer_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / 'c.jpg'
            self.assertTrue(cv2.imwrite(str(reference), self.b))
            spec = {'verified': False, 'ticks_deg': [225, 279, 333, 27, 81, 135],
                    'minimum': 0, 'maximum': 0.1, 'unit': 'MPa', 'reference': 'c.jpg',
                    'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest()}
            config = root / 'calibration.json'
            config.write_text(json.dumps({**CTX, 'gauges': {'C': spec}}), encoding='utf-8')
            with patch('gauge_cv_runtime._align_gauge', return_value=(self.b, {})), \
                 patch('gauge_cv_runtime._template_pose', return_value={}), \
                 patch('gauge_cv_runtime.estimate', return_value={'value_mpa_estimate': 0.42}) as needle:
                result = evaluate('C', self.b, CTX, calibration_file=config)
            self.assertAlmostEqual(result['value'], 0.042)
            self.assertEqual(result['unit'], 'MPa')
            self.assertEqual(result['pressure_state'], 'normal')
            self.assertFalse(result['confirmed'])
            self.assertEqual(needle.call_args.kwargs, {'scale_only': True})

    def test_direct_route_reads_a_c_crop_without_any_reference_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / 'gauge_calibration.json'
            spec = {'verified': False, 'ticks_deg': [220, 275, 330, 25, 80, 135],
                    'minimum': 0, 'maximum': 0.1, 'unit': 'MPa'}
            config.write_text(json.dumps({**CTX, 'reading_mode': 'direct', 'gauges': {'C': spec}}), encoding='utf-8')
            with patch('gauge_cv_runtime.CALIBRATION_FILE', config):
                validate_c_calibration(CTX)
            crop = cv2.imread('gauge_calibration/c-reference-new1130.png')
            output = root / 'aligned.png'
            result = evaluate('C', crop, CTX, calibration_file=config, aligned_output=output)
        self.assertEqual(result['reading_mode'], 'direct')
        self.assertAlmostEqual(result['value'], 0.0, delta=.004)
        self.assertFalse(result['confirmed'])
        self.assertNotIn('alignment', result)
        self.assertNotIn('template_check', result)

    def test_other_gauge_and_rotated_gauge_are_rejected(self):
        with self.assertRaises(NeedleUncertain):
            _template_pose(self.d, self.b)
        h,w = self.d.shape[:2]
        rotated = cv2.warpAffine(self.d, cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2), 40, 1), (w,h))
        with self.assertRaises(NeedleUncertain):
            _template_pose(self.d, rotated)

    def test_recent_b_photos_are_accepted_and_agree_near_zero(self):
        from d435_inspection import single_gauge
        root = Path('runs/20261130-133851-hkyk9tsh/observation_b')
        sources = (root/'original.jpg', root/'attempt-2'/'original.jpg')
        if not all(p.is_file() for p in sources):
            self.skipTest('field images not present')
        values = []
        for source in sources:
            crop, _ = single_gauge(cv2.imread(str(source)))
            result = evaluate('B', crop, CTX)
            self.assertFalse(result['confirmed'])
            values.append(result['value'])
        self.assertTrue(all(0 <= value < 0.05 for value in values))
        self.assertLess(abs(values[0]-values[1]), 0.02)

    def test_reference_cross_gauges_and_mirrors_are_rejected(self):
        ctx = CTX
        for point, image in (('B', self.d), ('D', self.b),
                             ('B', cv2.flip(self.b, 1)), ('D', cv2.flip(self.d, 1))):
            with self.subTest(point=point), self.assertRaises(NeedleUncertain):
                evaluate(point, image, ctx)

    def test_recent_real_crops_are_aligned_before_needle_estimate(self):
        for point in ('B', 'D'):
            image_path = Path('runs/20261127-200430-o1c2alyk') / f'observation_{point.lower()}' / 'gauge.jpg'
            if not image_path.is_file():
                self.skipTest('latest field crops not present')
            with self.subTest(point=point):
                image = cv2.imread(str(image_path))
                out = evaluate(point, image, CTX)
                self.assertEqual(out['alignment']['method'], 'ecc_affine')
                self.assertGreaterEqual(out['alignment']['ecc'], 0.92)
                self.assertLessEqual(out['alignment']['center_shift_px'], 12)
                self.assertFalse(out['confirmed'])
                self.assertEqual(out['source'], 'opencv_estimate')

    def test_nov30_originals_use_real_uncropped_pipeline(self):
        from d435_inspection import single_gauge
        root = Path('runs/20261130-125601-r96gctit')
        if not (root/'observation_b'/'original.jpg').is_file() or not (root/'observation_d'/'original.jpg').is_file():
            self.skipTest('field images not present')
        b, _ = single_gauge(cv2.imread(str(root/'observation_b'/'original.jpg')))
        with self.assertRaisesRegex(NeedleUncertain, '设定针') as caught:
            evaluate('B', b, CTX)
        self.assertTrue(caught.exception.needle_diagnostics['ranked_peaks'])
        d, _ = single_gauge(cv2.imread(str(root/'observation_d'/'original.jpg')))
        result = evaluate('D', d, CTX)
        self.assertFalse(result['confirmed'])
        self.assertEqual(result['pressure_state'], 'normal')
        self.assertAlmostEqual(result['value'], 0.607, delta=0.02)

    def test_registration_rejects_wrong_gauge_rotated_mirrored_and_sheared(self):
        size = 180
        reference = cv2.resize(self.d, (size, size))
        center = ((size-1)/2, (size-1)/2)
        rotated = cv2.warpAffine(reference, cv2.getRotationMatrix2D(center, 40, 1), (size, size))
        mirrored = cv2.flip(reference, 1)
        import numpy as np
        warped = cv2.warpAffine(reference, np.array([[1., .25, 0.], [0., 1., 0.]], dtype=np.float32), (size, size))
        for image in (self.b, rotated, mirrored, warped):
            with self.subTest(shape=image.shape), self.assertRaises(NeedleUncertain):
                aligned, _ = _align_gauge(self.d, image)
                _template_pose(self.d, aligned)

    def test_aligned_output_is_saved_and_matches_input_used_for_estimate(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'aligned.png'
            with patch('gauge_cv_runtime.estimate', return_value={'value_mpa_estimate': .5}) as detect:
                result = evaluate('D', self.d, CTX, aligned_output=output)
            self.assertTrue(output.is_file())
            self.assertEqual(result['alignment']['aligned_image_path'], str(output.resolve()))
            self.assertEqual(detect.call_args.args[0].shape, (180, 180, 3))
            import numpy as np
            np.testing.assert_array_equal(cv2.imread(str(output)), detect.call_args.args[0])

    def test_cannot_save_alignment_is_fatal(self):
        with patch('gauge_cv_runtime.cv2.imwrite', return_value=False):
            with self.assertRaisesRegex(OSError, '保存失败'):
                evaluate('D', self.d, CTX, aligned_output='nowhere.jpg')

    def test_wrong_d_gauge_from_other_run_is_rejected_for_b(self):
        wrong = Path('runs/gauge-crop-d-ap7kxmvo/gauge.jpg')
        if not wrong.is_file():
            self.skipTest('cross-gauge field image not present')
        with self.assertRaisesRegex(NeedleUncertain, '中心颜色'):
            _template_pose(self.b, cv2.imread(str(wrong)))

    def test_recent_d_is_accepted_but_known_cross_gauge_still_rejected(self):
        recent = Path('runs/20261127-194625-4gn4spup/observation_d/gauge.jpg')
        wrong = Path('runs/20261127-170134-1ytvmkvr/observation_d/gauge.jpg')
        if not recent.is_file() or not wrong.is_file():
            self.skipTest('recent field images not present')
        result = _template_pose(self.d, cv2.imread(str(recent)))
        self.assertGreaterEqual(result['similarity'], 0.62)
        self.assertEqual(result['rotation_deg'], 0)
        with self.assertRaises(NeedleUncertain):
            _template_pose(self.b, cv2.imread(str(wrong)))

    def test_cross_map_is_rejected(self):
        with self.assertRaises(NeedleUncertain):
            evaluate('B', self.b, {**CTX, 'map_name':'another-map'})

    def test_each_map_and_route_has_independent_unverified_settings(self):
        for context, expected in ((CTX, 'gauge_calibration.json'),
                                  (NEW_CTX, 'gauge_calibration_new1130.json')):
            for point, image in (('B', self.b), ('D', self.d)):
                with self.subTest(context=context, point=point):
                    result = evaluate(point, image, context)
                    self.assertEqual(Path(result['calibration_file']).name, expected)
                    self.assertFalse(result['confirmed'])
                    self.assertFalse(result['calibration_verified'])

    def test_mixed_map_route_or_id_is_rejected(self):
        for context in ({**CTX, 'route_name': NEW_CTX['route_name']},
                        {**NEW_CTX, 'route_name': CTX['route_name']},
                        {**NEW_CTX, 'map_id': 1}):
            with self.subTest(context=context), self.assertRaises(NeedleUncertain):
                evaluate('B', self.b, context)

    def test_duplicate_route_configuration_is_rejected(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / 'gauge_calibration.json'
            sample = {'map_name':'m','map_id':0,'route_name':'r','gauges':{}}
            base.write_text(json.dumps(sample))
            (base.parent / 'gauge_calibration_duplicate.json').write_text(json.dumps(sample))
            with patch('gauge_cv_runtime.CALIBRATION_FILE', base):
                with self.assertRaisesRegex(NeedleUncertain, '重复'):
                    evaluate('B', self.b, {'map_name':'m','map_id':0,'route_name':'r'}, calibration_file=base)

    def test_cross_gauge_end_to_end_is_rejected(self):
        for point,image in (('B',self.d),('D',self.b)):
            with self.subTest(point=point), self.assertRaises(NeedleUncertain):
                evaluate(point,image,CTX)

    def test_ambiguous_near_either_boundary_is_rejected(self):
        for value in (0.1,0.2,0.3,0.7,0.8,0.9):
            with self.subTest(value=value), patch('gauge_cv_runtime._template_pose', return_value={}), \
                 patch('gauge_cv_runtime.estimate', return_value={'value_mpa_estimate':value}):
                with self.assertRaises(NeedleUncertain):
                    evaluate('D', self.d, CTX)

    def test_demo_threshold_away_from_guard(self):
        for value,expected in ((0.0,'abnormal'),(0.5,'normal'),(1.0,'abnormal')):
            with self.subTest(value=value), patch('gauge_cv_runtime._template_pose', return_value={}), \
                 patch('gauge_cv_runtime.estimate', return_value={'value_mpa_estimate':value}):
                self.assertEqual(evaluate('D', self.d, CTX)['pressure_state'], expected)

    def test_near_boundary_retains_unconfirmed_candidate(self):
        reading = {'value_mpa_estimate': 0.22, 'angle_deg': 280}
        with patch('gauge_cv_runtime._template_pose', return_value={'rotation_deg': 0}), \
             patch('gauge_cv_runtime.estimate', return_value=reading):
            with self.assertRaises(CandidateUncertain) as caught:
                evaluate('D', self.d, CTX)
        candidate = caught.exception.candidate
        self.assertEqual(candidate['value'], 0.22)
        self.assertEqual(candidate['unit'], 'MPa')
        self.assertEqual(candidate['angle_deg'], 280)
        self.assertFalse(candidate['confirmed'])
        self.assertNotIn('pressure_state', candidate)


if __name__ == '__main__':
    unittest.main()
