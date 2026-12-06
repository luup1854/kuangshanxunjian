import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import wave

from inspection_media import MediaError
from speech_cache import SPEECH_TEXTS, ensure_phrase, get_cached


def wav_file(path):
    with wave.open(str(path), 'wb') as target:
        target.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        target.writeframes(b'\x00\x00' * 1600)
    return path


class FakeClient:
    voice = 'Tina'

    def __init__(self, description=None):
        self.description = description
        self.calls = 0

    def describe(self, _image, response, *, prompt):
        self.calls += 1
        response.text = self.description if self.description is not None else prompt.split('：', 1)[1]
        response.done, response.finish_reason, response.audio_chunks = True, 'stop', ['AA==']


def fake_convert(_response, directory):
    return wav_file(directory / 'announcement.wav')


class SpeechCacheTests(unittest.TestCase):
    def test_generate_once_and_reuse_without_cloud_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            with patch('speech_cache.convert_audio', side_effect=fake_convert):
                path = ensure_phrase('start', directory, client=client)
            self.assertEqual(client.calls, 1)
            self.assertTrue(path.is_file())
            with patch('speech_cache.QwenOmni.from_environment', side_effect=AssertionError('must not call cloud')):
                self.assertEqual(ensure_phrase('start', directory), path)

    def test_generated_incorrect_text_never_becomes_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient('电接点压力表显示压力正常。')
            with self.assertRaisesRegex(MediaError, '不匹配'):
                ensure_phrase('abnormal', directory, client=client)
            self.assertFalse((Path(directory) / 'abnormal.wav').exists())
            self.assertFalse((Path(directory) / 'abnormal.json').exists())

    def test_modified_valid_wav_is_detected_by_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('speech_cache.convert_audio', side_effect=fake_convert):
                path = ensure_phrase('normal', directory, client=FakeClient())
            with wave.open(str(path), 'wb') as target:
                target.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                target.writeframes(b'\x01\x00' * 1600)
            with self.assertRaisesRegex(MediaError, '校验失败'):
                get_cached('normal', directory)

    def test_wrong_voice_invalidates_cache_when_client_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            with patch('speech_cache.convert_audio', side_effect=fake_convert):
                ensure_phrase('identify', directory, client=client)
            with self.assertRaises(MediaError):
                get_cached('identify', directory, voice='other')

    def test_known_sentences_are_distinct(self):
        self.assertEqual(len(set(SPEECH_TEXTS.values())), len(SPEECH_TEXTS))
        self.assertIn('c_normal', SPEECH_TEXTS)
        self.assertIn('c_abnormal', SPEECH_TEXTS)
        self.assertEqual(SPEECH_TEXTS['voice_ack'], '能源小矿收到。')

    def test_failure_messages_are_cached_and_reused_without_network(self):
        keys = ('camera_failed', 'gauge_unclear', 'cloud_failed', 'scene_failed')
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            with patch('speech_cache.convert_audio', side_effect=fake_convert):
                paths = {key: ensure_phrase(key, directory, client=client) for key in keys}
            self.assertEqual(client.calls, len(keys))
            with patch('speech_cache.QwenOmni.from_environment', side_effect=AssertionError('unexpected network')):
                for key, path in paths.items():
                    self.assertEqual(ensure_phrase(key, directory), path)


if __name__ == '__main__':
    unittest.main()
