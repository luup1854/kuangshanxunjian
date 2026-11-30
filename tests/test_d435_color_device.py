import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from d435_gauge_experiment import capture, color_device, configure_camera


SERIAL = '263423068123'
FORMATS = """[0]: 'YUYV' (YUYV 4:2:2)
    Size: Discrete 1920x1080
        Interval: Discrete 0.033s (30.000 fps)
[1]: 'Z16 ' (16-bit Depth)
"""


class ColorDeviceTests(unittest.TestCase):
    def udev(self, args, **kwargs):
        if args[0] == 'v4l2-ctl':
            return subprocess.CompletedProcess(args, 0, FORMATS, '')
        path = args[-1]
        interface = '03' if path in ('/dev/video15', '/dev/video16') else '00'
        caps = ':capture:' if path in ('/dev/video11', '/dev/video15') else ':'
        props = f'ID_SERIAL_SHORT={SERIAL}\nID_USB_INTERFACE_NUM={interface}\nID_V4L_CAPABILITIES={caps}\n'
        return subprocess.CompletedProcess(args, 0, props, '')

    def test_detects_color_capture_not_depth_or_metadata(self):
        nodes = [Path(f'/sys/class/video4linux/video{i}') for i in (11, 15, 16)]
        with patch('pathlib.Path.glob', return_value=nodes), patch('os.access', return_value=True), \
             patch('d435_gauge_experiment.subprocess.run', side_effect=self.udev):
            self.assertEqual(color_device(), '/dev/video15')

    def test_wrong_depth_device_and_permission_denied_fail(self):
        with patch('d435_gauge_experiment.subprocess.run', side_effect=self.udev), patch('os.access', return_value=True):
            with self.assertRaisesRegex(RuntimeError, '彩色采集设备'):
                color_device('/dev/video11')
        with patch('d435_gauge_experiment.subprocess.run', side_effect=self.udev), patch('os.access', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '无读写权限'):
                color_device('/dev/video15')

    def test_missing_color_format_is_rejected(self):
        def run(args, **kwargs):
            if args[0] == 'v4l2-ctl':
                return subprocess.CompletedProcess(args, 0, "[0]: 'Z16 ' (16-bit Depth)\n", '')
            return self.udev(args, **kwargs)
        with patch('d435_gauge_experiment.subprocess.run', side_effect=run), patch('os.access', return_value=True):
            with self.assertRaisesRegex(RuntimeError, '不支持 YUYV'):
                color_device('/dev/video15')

    def test_rejects_silent_ffmpeg_format_fallback(self):
        encoded, jpg = cv2.imencode('.jpg', np.zeros((1080, 1920, 3), dtype=np.uint8))
        self.assertTrue(encoded)
        run_result = subprocess.CompletedProcess([], 0, jpg.tobytes(), b'Stream #0:0: Video: rawvideo, gray16le, 1280x720')
        with tempfile.TemporaryDirectory() as directory, \
             patch('d435_gauge_experiment.color_device', return_value='/dev/video15'), \
             patch('d435_gauge_experiment.configure_camera', return_value={}), \
             patch('d435_gauge_experiment.subprocess.run', return_value=run_result):
            with self.assertRaisesRegex(RuntimeError, '实际采集格式'):
                capture(Path(directory) / 'photo.jpg')
            self.assertFalse((Path(directory) / 'photo.jpg').exists())

    def test_reference_controls_are_applied_to_the_selected_color_node_and_read_back(self):
        controls = {'exposure_auto': 3, 'white_balance_temperature_auto': 1, 'brightness': 0,
                    'contrast': 50, 'saturation': 64, 'gamma': 300, 'sharpness': 50,
                    'gain': 42, 'exposure_absolute': 166, 'white_balance_temperature': 4600}
        reply = ''.join(f'{key}: {value}\n' for key, value in controls.items())
        def run(args, **kwargs):
            self.assertEqual(args[2], '/dev/video15')
            if args[3].startswith('--set-ctrl='):
                self.assertNotIn('gain=', args[3])
                self.assertIn('exposure_auto=3', args[3])
            return subprocess.CompletedProcess(args, 0, reply, '')
        with patch('d435_gauge_experiment.subprocess.run', side_effect=run):
            self.assertEqual(configure_camera('/dev/video15'), controls)

    def test_missing_or_mismatched_control_receipt_stops_before_capture(self):
        for reply in ('exposure_auto: 3\n',
                      'exposure_auto: 1\nwhite_balance_temperature_auto: 1\nbrightness: 0\n'
                      'contrast: 50\nsaturation: 64\ngamma: 300\nsharpness: 50\n'
                      'gain: 42\nexposure_absolute: 166\nwhite_balance_temperature: 4600\n'):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory, \
                 patch('d435_gauge_experiment.color_device', return_value='/dev/video15'), \
                 patch('d435_gauge_experiment.subprocess.run', return_value=subprocess.CompletedProcess([], 0, reply, '')) as run:
                with self.assertRaises(RuntimeError):
                    capture(Path(directory) / 'photo.jpg')
                self.assertEqual(run.call_count, 2)
                self.assertFalse((Path(directory) / 'photo.jpg').exists())


if __name__ == '__main__':
    unittest.main()
