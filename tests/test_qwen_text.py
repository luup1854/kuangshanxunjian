import io
import base64
import hashlib
import json
from email.message import Message
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from inspection_media import MediaError
from qwen_omni import QwenOmni
from qwen_text import TextResponse, check_service, describe_image


def stream(events, done=True):
    body = b"".join(b"data: " + json.dumps(e, ensure_ascii=False).encode() + b"\n\n" for e in events)
    obj = io.BytesIO(body + (b"data: [DONE]\n\n" if done else b""))
    obj.headers = Message()
    obj.headers["Content-Type"] = "text/event-stream"
    return obj


def evt(text="", finish=None, response_id="r1"):
    return {"id": response_id, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}


class QwenTextTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.image = Path(self.temp) / "input.jpg"
        self.image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
        self.client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")

    def test_success_is_text_only_and_preserves_order(self):
        with patch("qwen_text.request.build_opener") as opener:
            opener.return_value.open.return_value = stream([evt("红"), evt("色", "stop")])
            result = describe_image(self.client, self.image, "描述")
            sent = json.loads(opener.return_value.open.call_args.args[0].data)
        self.assertEqual(result.text, "红色")
        self.assertTrue(result.done)
        self.assertEqual(sent["modalities"], ["text"])
        self.assertNotIn("audio", sent)
        result.save(self.temp)
        saved = json.loads((Path(self.temp) / "qwen-text.json").read_text())
        self.assertEqual(saved["text"], "红色")
        image_url = sent['messages'][0]['content'][0]['image_url']['url']
        transmitted = base64.b64decode(image_url.split(',', 1)[1])
        self.assertEqual((Path(self.temp) / saved['saved_input']).read_bytes(), transmitted)
        self.assertEqual(saved['image_sha256'], hashlib.sha256(transmitted).hexdigest())
        self.assertEqual(saved['image_source'], str(self.image.resolve()))

    def test_missing_done_rejects_but_retains_partial(self):
        result = TextResponse()
        with patch("qwen_text.request.build_opener") as opener:
            opener.return_value.open.return_value = stream([evt("部分", "stop")], done=False)
            with self.assertRaisesRegex(MediaError, "中断"):
                describe_image(self.client, self.image, "描述", result)
        self.assertEqual(result.text, "部分")
        self.assertFalse(result.done)
        result.save(self.temp)
        self.assertEqual((Path(self.temp) / 'qwen-input.jpg').read_bytes(), self.image.read_bytes())

    def test_preflight_is_text_only_without_an_image(self):
        with patch("qwen_text.request.build_opener") as opener:
            opener.return_value.open.return_value = stream([evt("就绪", "stop")])
            self.assertEqual(check_service(self.client).text, "就绪")
            sent = json.loads(opener.return_value.open.call_args.args[0].data)
        self.assertEqual(sent["modalities"], ["text"])
        self.assertEqual(len(sent["messages"][0]["content"]), 1)
        self.assertEqual(sent["messages"][0]["content"][0]["type"], "text")

    def test_mismatched_response_id_and_nonstop_are_rejected(self):
        for events in ([evt("一"), evt("二", "stop", "r2")], [evt("一", "length")]):
            with self.subTest(events=events), patch("qwen_text.request.build_opener") as opener:
                opener.return_value.open.return_value = stream(events)
                with self.assertRaises(MediaError):
                    describe_image(self.client, self.image, "描述")

    def test_large_event_and_total_deadline_are_rejected(self):
        with patch("qwen_text.request.build_opener") as opener:
            too_large = stream([])
            too_large.seek(0)
            too_large.truncate(0)
            too_large.write(b"data: " + b"x" * 65537 + b"\n\n")
            too_large.seek(0)
            opener.return_value.open.return_value = too_large
            with self.assertRaisesRegex(MediaError, "过大"):
                describe_image(self.client, self.image, "描述")
        with patch("qwen_text.request.build_opener") as opener:
            opener.return_value.open.return_value = stream([evt("就绪", "stop")])
            with self.assertRaisesRegex(MediaError, "时限"):
                describe_image(self.client, self.image, "描述", total_timeout=0)

    def test_arrearage_reported_without_echoing_secret(self):
        failure = HTTPError(self.client.url, 400, "bad", {}, io.BytesIO(b'{"error":{"code":"Arrearage"}}'))
        with patch("qwen_text.request.build_opener") as opener:
            opener.return_value.open.side_effect = failure
            with self.assertRaisesRegex(MediaError, "Arrearage"):
                describe_image(self.client, self.image, "描述")


if __name__ == "__main__":
    unittest.main()
