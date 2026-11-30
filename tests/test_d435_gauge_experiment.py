import unittest
from unittest.mock import patch

import numpy as np

from d435_gauge_experiment import left_gauge


class LeftGaugeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def test_two_circles_select_left_even_if_detected_second(self):
        circles = np.array([[[1100, 380, 100], [850, 350, 95]]], dtype=np.float32)
        with patch('d435_gauge_experiment.cv2.HoughCircles', return_value=circles):
            crop, geometry = left_gauge(self.image)
        self.assertEqual(geometry['center_x'], 850)
        self.assertTrue(crop.size)
        self.assertIn('人工确认', geometry['warning'])

    def test_one_circle_or_mismatched_layout_is_rejected(self):
        for circles in (np.array([[[500, 300, 80]]], dtype=np.float32),
                        np.array([[[500, 300, 80], [900, 700, 80]]], dtype=np.float32)):
            with self.subTest(circles=circles.tolist()):
                with patch('d435_gauge_experiment.cv2.HoughCircles', return_value=circles):
                    with self.assertRaises(ValueError):
                        left_gauge(self.image)

    def test_clipped_left_gauge_is_rejected(self):
        circles = np.array([[[1000, 100, 100], [810, 30, 95]]], dtype=np.float32)
        with patch('d435_gauge_experiment.cv2.HoughCircles', return_value=circles):
            with self.assertRaisesRegex(ValueError, '不完整'):
                left_gauge(self.image)


if __name__ == '__main__':
    unittest.main()
