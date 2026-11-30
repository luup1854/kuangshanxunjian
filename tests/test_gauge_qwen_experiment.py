"""Tests guard against accidental confirmation and malformed model output."""

from email.message import Message
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from gauge_qwen_experiment import find_direction_conflicts, query_one
from qwen_omni import QwenOmni


def response(data):
    event = {"choices": [{"delta": {"content": json.dumps(data, ensure_ascii=False)}, "index": 0,
                          "finish_reason": "stop"}]}
    stream = io.BytesIO(b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n")
    stream.headers = Message()
    stream.headers["Content-Type"] = "text/event-stream"
    return stream


class GaugeExperimentTest(unittest.TestCase):
    def test_arrearage_is_reported_without_claiming_a_reading(self):
        from inspection_media import MediaError
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "x.jpg"
            image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
            client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
            failure = HTTPError(client.url, 400, "bad request", {}, io.BytesIO(b'{"error":{"code":"Arrearage"}}'))
            with patch("gauge_qwen_experiment.request.build_opener") as opener:
                opener.return_value.open.side_effect = failure
                with self.assertRaisesRegex(MediaError, "Arrearage"):
                    query_one(client, image, image, "black")

    def test_black_only_prompt_includes_contact_settings_without_confirming_reading(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "x.jpg"
            image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
            client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
            with patch("gauge_qwen_experiment.request.build_opener") as opener:
                opener.return_value.open.return_value = response({"visible": True, "direction": "约11点方向",
                                                                 "value": 0.45, "unit": "MPa", "reason": "可见"})
                result = query_one(client, image, image, "black", fixed_contacts=True)
                request = opener.return_value.open.call_args.args[0]
                prompt = json.loads(request.data)["messages"][0]["content"][-1]["text"]
        self.assertIn("绿色设定针0.2 MPa", prompt)
        self.assertIn("红色设定针0.8 MPa", prompt)
        self.assertFalse(result["confirmed"])

    def test_candidate_is_never_confirmed(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "x.jpg"
            image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
            client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
            with patch("gauge_qwen_experiment.request.build_opener") as opener:
                opener.return_value.open.return_value = response({"visible": True, "direction": "约4点方向",
                                                                 "value": 0.8, "unit": "MPa", "reason": "可见"})
                result = query_one(client, image, image, "red")
                payload = json.loads(opener.return_value.open.call_args.args[0].data)
                prompt = payload["messages"][0]["content"][-1]["text"]
                self.assertIn("电接点压力表", prompt)
                self.assertIn("0至1 MPa", prompt)
                self.assertIn("须以原图为准", prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertFalse(result["confirmed"])

    def test_out_of_range_candidate_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "x.jpg"
            image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
            client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
            for value in (-0.01, 1.01):
                with self.subTest(value=value), patch("gauge_qwen_experiment.request.build_opener") as opener:
                    opener.return_value.open.return_value = response({"visible": True, "direction": "4点方向",
                                                                     "value": value, "unit": "MPa", "reason": "可见"})
                    result = query_one(client, image, image, "red")
                    self.assertEqual(result["status"], "invalid")
                    self.assertFalse(result["confirmed"])

    def test_contradictory_model_visibility_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "x.jpg"
            image.write_bytes(b"\xff\xd8\xff\x00\xff\xd9")
            client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
            with patch("gauge_qwen_experiment.request.build_opener") as opener:
                opener.return_value.open.return_value = response({"visible": False, "direction": "无法确认",
                                                                 "value": 0.8, "unit": "MPa", "reason": "不清"})
                result = query_one(client, image, image, "red")
        self.assertEqual(result["status"], "invalid")
        self.assertFalse(result["confirmed"])

    def test_same_direction_is_flagged_not_assumed_invalid(self):
        items = {"black": {"status": "candidate", "candidate": {"direction": "约8点方向"}},
                 "green": {"status": "candidate", "candidate": {"direction": "8点钟"}},
                 "red": {"status": "candidate", "candidate": {"direction": "4点"}}}
        conflicts = find_direction_conflicts(items)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(set(conflicts[0]["colors"]), {"green", "black"})


if __name__ == "__main__":
    unittest.main()
