"""Sanity checks of the offline prototype; not measurement validation."""
import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from gauge_needle import NeedleUncertain, estimate

TICKS = [225, 279, 333, 27, 81, 135]


def synthetic(needle):
    image = np.full((224, 224, 3), 235, dtype=np.uint8)
    center = (112, 112)
    lines = [(279, (90, 130, 90)), (81, (90, 90, 150))]
    if needle is not None:
        lines.append((needle, (0, 0, 0)))
    for angle, color in lines:
        rad = math.radians(angle)
        end = (round(center[0] + 78 * math.sin(rad)), round(center[1] - 78 * math.cos(rad)))
        cv2.line(image, center, end, color, 2)
    return image


class OpenCVNeedleExperimentTests(unittest.TestCase):
    def test_direct_crop_can_read_the_zero_needle_next_to_the_scale_start(self):
        image = synthetic(223)
        cv2.line(image, (112, 112), (112, 194), (0, 0, 0), 8)
        result = estimate(image, TICKS, direct_crop=True)
        self.assertAlmostEqual(result['value_mpa_estimate'], 0, delta=.01)
        self.assertFalse(result['confirmed'])

    def test_c_ignores_mechanism_outside_scale(self):
        for angle in (225, 315, 357, 27, 120):
            with self.subTest(angle=angle):
                image = synthetic(angle)
                cv2.line(image, (112, 112), (112, 194), (0, 0, 0), 8)
                result = estimate(image, TICKS, scale_only=True)
                self.assertLessEqual(abs((result['angle_deg'] - angle + 180) % 360 - 180), 3)
                self.assertFalse(result['confirmed'])

    def test_c_mechanism_without_needle_is_not_a_reading(self):
        image = synthetic(None)
        cv2.line(image, (112, 112), (112, 194), (0, 0, 0), 8)
        with self.assertRaises(NeedleUncertain):
            estimate(image, TICKS, scale_only=True)

    def test_c_mechanism_does_not_hide_contact_overlap(self):
        for angle in (279, 81):
            with self.subTest(angle=angle):
                image = synthetic(angle)
                cv2.line(image, (112, 112), (112, 194), (0, 0, 0), 8)
                with self.assertRaisesRegex(NeedleUncertain, '重合'):
                    estimate(image, TICKS, scale_only=True)

    def test_central_needle_returns_unverified_candidate(self):
        data = estimate(synthetic(357), TICKS)
        self.assertFalse(data['confirmed'])
        self.assertEqual(data['status'], 'candidate_unverified')
        self.assertAlmostEqual(data['value_mpa_estimate'], .489, places=2)

    def test_contact_overlap_is_not_silently_removed(self):
        for angle in (279, 81):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(NeedleUncertain, '重合') as caught:
                    estimate(synthetic(angle), TICKS)
                diag = caught.exception.needle_diagnostics
                self.assertTrue(diag['ranked_peaks'])
                self.assertNotIn('value_mpa_estimate', diag)

    def test_different_angles_are_candidates_with_calibration(self):
        for angle, expected in ((225,0), (315,.333), (27,.6), (120,.944)):
            with self.subTest(angle=angle):
                result = estimate(synthetic(angle), TICKS)
                self.assertFalse(result['confirmed'])
                self.assertAlmostEqual(result['value_mpa_estimate'], expected, delta=.01)

    def test_no_measuring_needle_rejected(self):
        with self.assertRaises(NeedleUncertain):
            estimate(synthetic(None), TICKS)

    def test_overlap_with_spurious_zero_line_is_only_a_diagnostic(self):
        image = synthetic(279)  # true black needle overlaps the green contact
        center = (112, 112)
        angle = math.radians(225)
        end = (round(center[0] + 78 * math.sin(angle)), round(center[1] - 78 * math.cos(angle)))
        cv2.line(image, center, end, (25, 25, 25), 2)  # misleading dark marking
        with self.assertRaisesRegex(NeedleUncertain, '重合') as caught:
            estimate(image, TICKS)
        candidate = caught.exception.needle_diagnostics['non_contact_hypothesis']
        self.assertAlmostEqual(candidate['value_mpa_estimate'], 0, delta=.01)
        self.assertFalse(candidate['confirmed'])
        self.assertFalse(candidate['usable_for_status'])
        self.assertFalse(hasattr(caught.exception, 'candidate'))

    def test_real_ambiguous_b_reports_diagnostic_without_confirming(self):
        image = Path('runs/field1130-b-r8thgbig/gauge-aligned.png')
        if not image.is_file():
            self.skipTest('现场对齐图不在工作区')
        with self.assertRaises(NeedleUncertain) as caught:
            estimate(cv2.imread(str(image)), TICKS)
        candidate = caught.exception.needle_diagnostics['non_contact_hypothesis']
        self.assertAlmostEqual(candidate['value_mpa_estimate'], .015, delta=.01)
        self.assertFalse(candidate['confirmed'])
        self.assertFalse(candidate['usable_for_status'])

    def test_two_real_images_are_only_unverified_regressions(self):
        # Operator-reported values are B=0 and D=0.42 MPa. Calibration angles
        # below are assumptions; these checks do not establish accuracy.
        root = Path('runs/20261127-181339-70lde5ky')
        for point, expected_candidate in (('b', .022), ('d', .489)):
            path = root / f'observation_{point}' / 'gauge.jpg'
            if not path.is_file():
                self.skipTest('实景图片不在工作区，跳过不验证')
            result = estimate(cv2.imread(str(path)), TICKS)
            self.assertFalse(result['confirmed'])
            self.assertAlmostEqual(result['value_mpa_estimate'], expected_candidate, delta=.005)

    def test_blank_and_heavy_blur_are_uncertain(self):
        for image in (np.full((224, 224, 3), 200, dtype=np.uint8),
                      cv2.GaussianBlur(synthetic(357), (61, 61), 30)):
            with self.subTest(image_mean=image.mean()):
                with self.assertRaises(NeedleUncertain):
                    estimate(image, TICKS)

    def test_tick_calibration_is_required_and_ordered(self):
        for ticks in ([], [225, 279, 333, 27, 81], [225, 225, 333, 27, 81, 135]):
            with self.subTest(ticks=ticks):
                with self.assertRaises(NeedleUncertain):
                    estimate(synthetic(357), ticks)


if __name__ == '__main__':
    unittest.main()
