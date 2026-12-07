import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from d435_camera import capture, capture_frame_rate, color_device, configure_camera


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
        props = (f'ID_VENDOR_ID=8086\nID_MODEL_ID=0b3a\nID_SERIAL_SHORT={SERIAL}\n'
                 f'ID_USB_INTERFACE_NUM={interface}\nID_V4L_CAPABILITIES={caps}\n')
        return subprocess.CompletedProcess(args, 0, props, '')

    def test_detects_color_capture_not_depth_or_metadata(self):
        nodes = [Path(f'/sys/class/video4linux/video{i}') for i in (11, 15, 16)]
        with patch('pathlib.Path.glob', return_value=nodes), patch('os.access', return_value=True), \
             patch('d435_camera.subprocess.run', side_effect=self.udev):
            self.assertEqual(color_device(), '/dev/video15')

    def test_detects_a_new_camera_without_usb_serial(self):
        def udev_without_serial(args, **kwargs):
            result = self.udev(args, **kwargs)
            if args[0] != 'v4l2-ctl':
                result.stdout = result.stdout.replace(f'ID_SERIAL_SHORT={SERIAL}\n', '')
            return result

        nodes = [Path('/sys/class/video4linux/video15')]
        with patch('pathlib.Path.glob', return_value=nodes), patch('os.access', return_value=True), \
             patch('d435_camera.subprocess.run', side_effect=udev_without_serial):
            self.assertEqual(color_device(), '/dev/video15')

    def test_multiple_cameras_are_not_selected_automatically(self):
        def two_cameras(args, **kwargs):
            if args[-1] == '/dev/video17':
                return subprocess.CompletedProcess(args, 0,
                    'ID_VENDOR_ID=8086\nID_MODEL_ID=0b3a\nID_USB_INTERFACE_NUM=03\n'
                    'ID_V4L_CAPABILITIES=:capture:\n', '')
            return self.udev(args, **kwargs)

        nodes = [Path(f'/sys/class/video4linux/video{i}') for i in (15, 17)]
        with patch('pathlib.Path.glob', return_value=nodes), patch('os.access', return_value=True), \
             patch('d435_camera.subprocess.run', side_effect=two_cameras):
            with self.assertRaisesRegex(RuntimeError, '多个 D435i'):
                color_device()

    def test_other_usb_camera_is_not_selected(self):
        def other_camera(args, **kwargs):
            result = self.udev(args, **kwargs)
            if args[0] != 'v4l2-ctl':
                result.stdout = result.stdout.replace('ID_MODEL_ID=0b3a', 'ID_MODEL_ID=1234')
            return result

        with patch('d435_camera.subprocess.run', side_effect=other_camera), patch('os.access', return_value=True):
            with self.assertRaisesRegex(RuntimeError, '彩色采集设备'):
                color_device('/dev/video15')

    def test_1080p_frame_rate_prefers_30_and_accepts_usb2_rate(self):
        for intervals, expected in (
            ('Interval: Discrete 0.125s (8.000 fps)', 8),
            ('Interval: Discrete 0.125s (8.000 fps)\n'
             'Interval: Discrete 0.033s (30.000 fps)', 30),
        ):
            output = "[0]: 'YUYV' (YUYV 4:2:2)\nSize: Discrete 1920x1080\n" + intervals + '\n'
            with self.subTest(intervals=intervals), \
                 patch('d435_camera.subprocess.run', return_value=subprocess.CompletedProcess([], 0, output, '')):
                self.assertEqual(capture_frame_rate('/dev/video15'), expected)

    def test_wrong_depth_device_and_permission_denied_fail(self):
        with patch('d435_camera.subprocess.run', side_effect=self.udev), patch('os.access', return_value=True):
            with self.assertRaisesRegex(RuntimeError, '彩色采集设备'):
                color_device('/dev/video11')
        with patch('d435_camera.subprocess.run', side_effect=self.udev), patch('os.access', return_value=False):
            with self.assertRaisesRegex(RuntimeError, '无读写权限'):
                color_device('/dev/video15')

    def test_missing_color_format_is_rejected(self):
        def run(args, **kwargs):
            if args[0] == 'v4l2-ctl':
                return subprocess.CompletedProcess(args, 0, "[0]: 'Z16 ' (16-bit Depth)\n", '')
            return self.udev(args, **kwargs)
        with patch('d435_camera.subprocess.run', side_effect=run), patch('os.access', return_value=True):
            with self.assertRaisesRegex(RuntimeError, '不支持 YUYV'):
                color_device('/dev/video15')

    def test_rejects_silent_ffmpeg_format_fallback(self):
        encoded, jpg = cv2.imencode('.jpg', np.zeros((1080, 1920, 3), dtype=np.uint8))
        self.assertTrue(encoded)
        run_result = subprocess.CompletedProcess([], 0, jpg.tobytes(), b'Stream #0:0: Video: rawvideo, gray16le, 1280x720')
        with tempfile.TemporaryDirectory() as directory, \
             patch('d435_camera.color_device', return_value='/dev/video15'), \
             patch('d435_camera.capture_frame_rate', return_value=30), \
             patch('d435_camera.configure_camera', return_value={}), \
             patch('d435_camera.subprocess.run', return_value=run_result):
            with self.assertRaisesRegex(RuntimeError, '实际采集格式'):
                capture(Path(directory) / 'photo.jpg')
            self.assertFalse((Path(directory) / 'photo.jpg').exists())

    def test_capture_uses_eight_fps_and_keeps_full_resolution(self):
        encoded, jpg = cv2.imencode('.jpg', np.zeros((1080, 1920, 3), dtype=np.uint8))
        self.assertTrue(encoded)
        result = subprocess.CompletedProcess([], 0, jpg.tobytes(),
            b'Stream #0:0: Video: rawvideo, yuyv422, 1920x1080, 8 fps, 8 tbr')
        with tempfile.TemporaryDirectory() as directory, \
             patch('d435_camera.color_device', return_value='/dev/video15'), \
             patch('d435_camera.capture_frame_rate', return_value=8), \
             patch('d435_camera.configure_camera', return_value={}), \
             patch('d435_camera.read_camera_controls', return_value={}), \
             patch('d435_camera.subprocess.run', return_value=result) as run:
            photo = Path(directory) / 'photo.jpg'
            metadata = capture(photo)
            self.assertTrue(photo.is_file())
        args = run.call_args.args[0]
        self.assertEqual(args[args.index('-framerate') + 1], '8')
        self.assertEqual(args[args.index('-vf') + 1], r'select=eq(n\,24)')
        self.assertEqual(metadata['frame_rate_fps'], 8)

    def test_reference_controls_are_applied_to_the_selected_color_node_and_read_back(self):
        controls = {'exposure_auto': 3, 'white_balance_temperature_auto': 0, 'brightness': 0,
                    'contrast': 58, 'saturation': 62, 'gamma': 300, 'sharpness': 85,
                    'gain': 42, 'exposure_absolute': 166, 'white_balance_temperature': 5800}
        reply = ''.join(f'{key}: {value}\n' for key, value in controls.items())
        def run(args, **kwargs):
            self.assertEqual(args[2], '/dev/video15')
            if args[3].startswith('--set-ctrl='):
                self.assertNotIn('gain=', args[3])
                self.assertIn('exposure_auto=3', args[3])
                self.assertIn('white_balance_temperature_auto=0', args[3])
                self.assertIn('white_balance_temperature=5800', args[3])
            return subprocess.CompletedProcess(args, 0, reply, '')
        with patch('d435_camera.subprocess.run', side_effect=run):
            self.assertEqual(configure_camera('/dev/video15'), controls)

    def test_missing_or_mismatched_control_receipt_stops_before_capture(self):
        for reply in ('exposure_auto: 3\n',
                      'exposure_auto: 3\nwhite_balance_temperature_auto: 0\nbrightness: 0\n'
                      'contrast: 58\nsaturation: 62\ngamma: 300\nsharpness: 85\n'
                      'gain: 42\nexposure_absolute: 166\nwhite_balance_temperature: 4600\n'):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory, \
                 patch('d435_camera.color_device', return_value='/dev/video15'), \
                 patch('d435_camera.capture_frame_rate', return_value=30), \
                 patch('d435_camera.subprocess.run', return_value=subprocess.CompletedProcess([], 0, reply, '')) as run:
                with self.assertRaises(RuntimeError):
                    capture(Path(directory) / 'photo.jpg')
                self.assertEqual(run.call_count, 2)
                self.assertFalse((Path(directory) / 'photo.jpg').exists())


if __name__ == '__main__':
    unittest.main()
