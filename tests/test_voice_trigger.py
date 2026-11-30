"""No-motion tests of the one-shot keyword trigger and recorder lifecycle."""
import subprocess
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from voice_trigger import KEYWORD, KEYWORDS_FILE, MODEL_DIR, VoiceTriggerError, main, wait_for_start


def process(code):
    return subprocess.Popen([sys.executable, '-u', '-c', code], stdout=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class FakeStream:
    def __init__(self): self.ready = False
    def accept_waveform(self, rate, samples):
        assert rate == 16000 and len(samples) > 0
        self.ready = True


class FakeSpotter:
    def __init__(self, values): self.values, self.resets = iter(values), 0
    def create_stream(self): return FakeStream()
    def is_ready(self, stream): return stream.ready
    def decode_stream(self, stream): stream.ready = False
    def get_result(self, stream): return next(self.values, '')
    def reset_stream(self, stream): self.resets += 1


class VoiceTriggerTests(unittest.TestCase):
    def test_gain_amplifies_and_clips_input(self):
        recorder = process("import os,time; os.write(1,bytes([0,16,0,64,0,192])); time.sleep(30)")
        detector = FakeSpotter([KEYWORD])
        stream = FakeStream()
        captured = []
        stream.accept_waveform = lambda rate, samples: (captured.extend(samples), setattr(stream, 'ready', True))
        detector.create_stream = lambda: stream
        self.assertTrue(wait_for_start(spotter_factory=lambda: detector,
                                       capture_factory=lambda: recorder, gain=4))
        self.assertEqual(captured, [0.5, 1.0, -1.0])

    def test_invalid_gain_does_not_start_capture(self):
        with self.assertRaises(VoiceTriggerError):
            wait_for_start(gain=float('nan'), capture_factory=lambda: self.fail('started'))

    def test_cli_is_listen_only(self):
        def fake_listen(*, gain, on_ready):
            self.assertEqual(gain, 6.0)
            on_ready()
            return True
        with patch('voice_trigger.wait_for_start', side_effect=fake_listen) as listen, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--test', '--gain', '6']), 0)
        listen.assert_called_once()
        self.assertIn('不会启动巡检', output.getvalue())
        self.assertIn('正在监听', output.getvalue())
        self.assertIn('录音已停止', output.getvalue())

    def test_ready_is_announced_after_audio_arrives(self):
        recorder = process("import os,time; time.sleep(.1); os.write(1,b'\\0\\0'*800); time.sleep(30)")
        events = []
        detector = FakeSpotter([KEYWORD])
        self.assertTrue(wait_for_start(spotter_factory=lambda: detector,
                                       capture_factory=lambda: recorder,
                                       on_ready=lambda: events.append('ready')))
        self.assertEqual(events, ['ready'])

    @unittest.skipUnless(KEYWORDS_FILE.exists() and MODEL_DIR.exists() and
                         (Path(__file__).parent.parent / 'audio_cache/fixed/start.wav').exists(),
                         'offline model or local speech sample unavailable')
    def test_installed_model_detects_synthetic_phrase_from_stream(self):
        sample = str(Path(__file__).parent.parent / 'audio_cache/fixed/start.wav')
        recorder = process("import os,sys,time,wave; "
                           "w=wave.open(sys.argv[1], 'rb'); "
                           "assert (w.getframerate(),w.getnchannels(),w.getsampwidth()) == (16000,1,2); "
                           "os.write(1,w.readframes(w.getnframes()) + bytes(32000)); time.sleep(30)"
                           .replace('sys.argv[1]', repr(sample)))
        self.assertIs(wait_for_start(capture_factory=lambda: recorder), True)
        self.assertIsNotNone(recorder.poll())
        self.assertTrue(recorder.stdout.closed)

    def test_exact_phrase_returns_true_and_stops_recorder(self):
        recorder = process("import os,time; os.write(1,b'\\0\\0'*800); time.sleep(30)")
        detector = FakeSpotter([KEYWORD])
        self.assertIs(wait_for_start(spotter_factory=lambda: detector,
                                     capture_factory=lambda: recorder), True)
        self.assertIsNotNone(recorder.poll())
        self.assertTrue(recorder.stdout.closed)

    def test_wrong_phrase_does_not_trigger_and_eof_fails(self):
        recorder = process("import os; os.write(1,b'\\0\\0'*800)")
        detector = FakeSpotter(['开始矿山'])
        with self.assertRaises(VoiceTriggerError):
            wait_for_start(spotter_factory=lambda: detector, capture_factory=lambda: recorder)
        self.assertEqual(detector.resets, 1)
        self.assertIsNotNone(recorder.poll())
        self.assertTrue(recorder.stdout.closed)

    def test_silent_stream_eof_does_not_trigger(self):
        recorder = process("import os; os.write(1,b'\\0\\0'*1600)")
        with self.assertRaisesRegex(VoiceTriggerError, '结束|断开'):
            wait_for_start(spotter_factory=lambda: FakeSpotter(['']), capture_factory=lambda: recorder)
        self.assertIsNotNone(recorder.poll())

    def test_stalled_stream_is_terminated(self):
        recorder = process('import time; time.sleep(30)')
        with self.assertRaisesRegex(VoiceTriggerError, '超时'):
            wait_for_start(spotter_factory=lambda: FakeSpotter([]), capture_factory=lambda: recorder,
                           stall_timeout=0.1)
        self.assertIsNotNone(recorder.poll())

    def test_interrupt_terminates_and_reaps_recorder(self):
        recorder = process("import os,time; os.write(1,b'\\0\\0'*800); time.sleep(30)")
        detector = FakeSpotter([])
        with patch.object(detector, 'decode_stream', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                wait_for_start(spotter_factory=lambda: detector, capture_factory=lambda: recorder)
        self.assertIsNotNone(recorder.poll())
        self.assertTrue(recorder.stdout.closed)


if __name__ == '__main__':
    unittest.main()
