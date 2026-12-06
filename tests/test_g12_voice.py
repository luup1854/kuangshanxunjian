"""G12 interactions are tested with loopback only; no navigation or hardware."""
import http.client
from http.server import HTTPServer
import json
import threading
import time
import unittest
from unittest.mock import patch

from g12_audio import is_start_transcript
from g12_voice import G12Server, PairedAudioHandler


class G12VoiceTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(('127.0.0.1', 0), PairedAudioHandler)
        self.server.a_key = True
        self.server.device_key = b'test-device-key'
        self.server.test_mode = False
        self.server.consumed = False
        self.server.wrong_codes = 0
        self.server.ready = True
        self.server.last_poll = time.monotonic()
        self.server.key_enabled_after = 0
        self.server.record_id = None
        self.server.record_until = 0
        self.server.recognizer = object()
        self.server.active_record = lambda: G12Server.active_record(self.server)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.worker.join(2)
        self.server.server_close()

    def request(self, method, path, headers=None, body=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            conn.close()

    def test_exact_command_only(self):
        for phrase in ('开始巡检', '开始矿山巡检。'):
            self.assertTrue(is_start_transcript(phrase))
        for phrase in ('不要开始巡检', '开始矿山巡检了吗', '', '停止巡检'):
            self.assertFalse(is_start_transcript(phrase))

    def test_a_key_authentication_and_single_use_recording(self):
        valid = {'X-G12-Device': 'test-device-key'}
        self.assertEqual(self.request('GET', '/ready')[0], 403)
        G12Server.on_gamepad_key(self.server, 'OTHER')
        self.assertIsNone(self.server.record_id)
        G12Server.on_gamepad_key(self.server, 'G12_KEY_A')
        status, response = self.request('GET', '/ready', valid)
        self.assertEqual(status, 200)
        record = response['record']
        self.assertEqual(len(record), 32)
        self.assertEqual(self.request('POST', '/audio', valid | {'X-G12-Record': 'wrong'}, b'fake')[0], 409)
        with patch('g12_voice.decode_audio', return_value=object()), \
             patch('g12_voice.transcribe', return_value='开始矿山巡检'):
            status, response = self.request('POST', '/audio', valid | {'X-G12-Record': record}, b'fake')
        self.assertEqual(status, 200)
        self.assertTrue(response['matched'])
        self.assertTrue(self.server.consumed)
        self.assertEqual(self.request('POST', '/audio', valid | {'X-G12-Record': record}, b'fake')[0], 403)

    def test_unmatched_speech_does_not_trigger(self):
        valid = {'X-G12-Device': 'test-device-key'}
        G12Server.on_gamepad_key(self.server, 'G12_KEY_A')
        record = self.server.record_id
        with patch('g12_voice.decode_audio', return_value=object()), \
             patch('g12_voice.transcribe', return_value='不要开始巡检'):
            status, response = self.request('POST', '/audio', valid | {'X-G12-Record': record}, b'fake')
        self.assertEqual(status, 200)
        self.assertFalse(response['matched'])
        self.assertFalse(self.server.consumed)
        self.assertIsNone(self.server.record_id)


if __name__ == '__main__':
    unittest.main()
