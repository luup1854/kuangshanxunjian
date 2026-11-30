import subprocess
import unittest
from unittest.mock import patch

import capture_on_aos


class CaptureOnAosTests(unittest.TestCase):
    def test_pcm_command_is_safe_and_requests_expected_format(self):
        cmd = capture_on_aos.capture_command(duration=2)
        self.assertIn('-N', cmd[-1])
        self.assertIn('plughw:CARD=rockchipes8388,DEV=0', cmd[-1])
        for part in ('-f S16_LE', '-r 16000', '-c 1', '-t raw', '-d 2'):
            self.assertIn(part, cmd[-1])

    def test_does_not_open_the_occupied_usb_interface(self):
        with self.assertRaises(ValueError):
            capture_on_aos.capture_command('plughw:CARD=Speaker,DEV=0')

    def test_probe_returns_only_level_and_does_not_persist_audio(self):
        raw = b'\x00\x00' * 16000
        result = subprocess.CompletedProcess([], 0, stdout=raw, stderr=b'')
        with patch('capture_on_aos.subprocess.run', return_value=result):
            result = capture_on_aos.probe(duration=1)
        self.assertEqual(result, {'sample_rate':16000, 'channels':1, 'seconds':1,
                                  'rms':0.0, 'peak':0})

    def test_short_audio_is_not_accepted(self):
        result = subprocess.CompletedProcess([], 0, stdout=b'\x00\x00', stderr=b'')
        with patch('capture_on_aos.subprocess.run', return_value=result):
            with self.assertRaisesRegex(RuntimeError, '不完整'):
                capture_on_aos.probe(duration=1)

    def test_open_stream_uses_pipe(self):
        with patch('capture_on_aos.subprocess.Popen') as popen:
            capture_on_aos.open_capture()
        self.assertIs(popen.call_args.kwargs['stdout'], subprocess.PIPE)
        self.assertIs(popen.call_args.kwargs['stdin'], subprocess.DEVNULL)


if __name__ == '__main__':
    unittest.main()
