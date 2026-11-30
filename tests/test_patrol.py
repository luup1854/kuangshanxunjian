import contextlib
import io
import json
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from inspection_media import DEFAULT_ARK_MODEL, ArkVision, BodySpeaker, MediaError, capture_frame
from microsoft_offline_speech import MicrosoftOfflineSpeaker
from offline_speech import DEFAULT_SPEED, DEFAULT_VOICE, ThrottledOfflineSpeaker
import patrol
from patrol import PatrolError, RunJournal, SIMULATION_IMAGE, SimulatedRobot, execute_patrol, simulation_route
from s10_navigation import HEADER, MAP_POSE, MESSAGE_TYPE, NAVIGATE, SYNC, NavigationError, RobotClient
from waypoints import WaypointError, check_adjacent_points


class FakeConnection:
    def __init__(self, *responses):
        self.response = io.BytesIO(b"".join(responses))
        self.sent = b""

    def settimeout(self, _timeout):
        pass

    def sendall(self, data):
        self.sent += data

    def recv(self, size):
        return self.response.read(min(7, size))


def reply(identifier, command, **items):
    data = json.dumps({"PatrolDevice": {"Type": MESSAGE_TYPE, "Command": command, "Items": items}}).encode()
    return HEADER.pack(SYNC, len(data), identifier, 1, 0, 1) + data


class ProtocolTests(unittest.TestCase):
    def test_map_pose_matches_frame_id_and_reads_partial_packets(self):
        connection = FakeConnection(reply(21, MAP_POSE, Location=1),
                                    reply(0, MAP_POSE, Location=0, PosX=1, PosY=2, PosZ=3, Yaw=0.4))
        self.assertEqual(RobotClient(connection).pose(), (1, 2, 3, 0.4))
        packet, data = connection.sent[:16], connection.sent[16:]
        self.assertEqual(HEADER.unpack(packet), (SYNC, len(data), 0, 1, 0, 1))
        wire = json.loads(data)["PatrolDevice"]
        self.assertEqual((wire["Type"], wire["Command"], wire["Items"]), (1048579, 2097153, {}))

    def test_pose_rejects_lost_localization(self):
        with self.assertRaisesRegex(NavigationError, "定位正常"):
            RobotClient(FakeConnection(reply(0, MAP_POSE, Location=1))).pose()

    def test_navigation_rejects_failed_or_wrong_target(self):
        for value, status, error in [(0, 4, 0x2302), (1, 4, 0), (0, 3, 0)]:
            with self.subTest(value=value, status=status, error=error):
                connection = FakeConnection(reply(0, NAVIGATE, Value=value, Status=status, ErrorCode=error))
                with self.assertRaisesRegex(NavigationError, "导航成功"):
                    RobotClient(connection).navigate("B", simulation_route()["points"]["B"], 0, 1)
                goal = json.loads(connection.sent[16:])["PatrolDevice"]["Items"]["Item"]
                self.assertEqual(len(goal), 1)
                self.assertEqual((goal[0]["PointInfo"], goal[0]["Speed"], goal[0]["ObsMode"]), (1, 1, 0))


class PatrolGateTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        self.route = simulation_route()
        self.robot = SimulatedRobot(self.route)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_route(self, gate, recognize=None, play=None, vision="gauge"):
        journal = RunJournal(self.directory, True, gate, "一号压力表", self.route, vision)

        def capture(path):
            path.write_bytes(b"fixture")

        execute_patrol(self.robot, journal, gate, capture, recognize, play)
        return [event["stage"] for event in journal.data["events"]]

    def test_c_and_d_follow_scene_playback_completion(self):
        def play(_text, _directory):
            self.assertEqual(self.robot.current_point, "B")
            return {"status": "completed"}

        events = self.run_route("speech", lambda _: {"confirmed": True, "description": "画面里有一块表。"}, play, "scene")
        self.assertLess(events.index("playback_completed"), events.index("navigating_c"))
        self.assertLess(events.index("stopped_at_c"), events.index("navigating_d"))
        self.assertEqual(self.robot.current_point, "D")
        journal = json.loads((self.directory / "result.json").read_text())
        self.assertEqual(journal["observation"]["description"], "画面里有一块表。")
        self.assertTrue((self.directory / "observation.jpg").is_file())

    def test_d_waits_for_c_to_succeed(self):
        go = self.robot.go

        def fail_c(name):
            if name == "C":
                raise NavigationError("C 导航失败")
            return go(name)

        with patch.object(self.robot, "go", side_effect=fail_c) as navigate, patch("builtins.input", return_value="continue"):
            with self.assertRaisesRegex(NavigationError, "C 导航失败"):
                self.run_route("manual")
        self.assertEqual([call.args[0] for call in navigate.call_args_list], ["B", "C"])

    def test_playback_missing_receipt_holds_at_b_and_retains_image(self):
        speaker = BodySpeaker(["fake"])
        with patch("inspection_media.run_process", return_value=b'{"status":"completed","request_id":"other"}'):
            with self.assertRaisesRegex(MediaError, "播完"):
                self.run_route("speech", lambda _: {"confirmed": True, "value": 0.42}, speaker.play)
        self.assertEqual(self.robot.current_point, "B")
        self.assertTrue((self.directory / "gauge.jpg").is_file())

    def test_previous_espeak_mode_is_disabled(self):
        with patch.dict("os.environ", {"S10_AUDIO_MODE": "wav"}):
            with self.assertRaisesRegex(MediaError, "已停用"):
                BodySpeaker.from_environment()

    def test_no_continue_holds_at_b(self):
        with patch("builtins.input", side_effect=EOFError):
            with self.assertRaisesRegex(PatrolError, "继续确认"):
                self.run_route("manual")
        self.assertEqual(self.robot.current_point, "B")

    def test_unconfirmed_reading_holds_even_after_playback(self):
        with self.assertRaisesRegex(PatrolError, "识别结果未确认"):
            self.run_route("speech", lambda _: {"confirmed": False}, lambda *_: {"status": "completed"})
        self.assertEqual(self.robot.current_point, "B")

    def test_recognition_failure_retains_image_without_leaving_b(self):
        def unavailable(_):
            raise MediaError("方舟识别超时")

        with self.assertRaisesRegex(MediaError, "超时"):
            self.run_route("speech", unavailable, None)
        self.assertEqual(self.robot.current_point, "B")
        self.assertTrue((self.directory / "gauge.jpg").is_file())


class CameraRetryTests(unittest.TestCase):
    def test_timeout_reconnects_once_and_saves_new_image(self):
        timeout = MediaError("RTSP 取图超时。")
        timeout.__cause__ = subprocess.TimeoutExpired("ffmpeg", 15)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "frame.jpg"
            image = SIMULATION_IMAGE.read_bytes()
            with patch("inspection_media.run_process", side_effect=[timeout, image]) as run:
                capture_frame("rtsp://example.invalid/video2", path)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(path.read_bytes(), image)

    def test_non_timeout_error_does_not_retry(self):
        with tempfile.TemporaryDirectory() as directory, patch("inspection_media.run_process", side_effect=MediaError("取图失败")) as run:
            with self.assertRaisesRegex(MediaError, "取图失败"):
                capture_frame("rtsp://example.invalid/video2", Path(directory) / "frame.jpg")
            self.assertEqual(run.call_count, 1)


class ArkTests(unittest.TestCase):
    def test_ark_sends_image_and_validates_the_result(self):
        client = ArkVision("https://example.invalid/chat/completions", "example-model", "mock-token")
        response = {"choices": [{"finish_reason": "stop", "message": {
            "content": '```json\n{"confirmed": true, "value": 0.42, "unit": "MPa"}\n```',
        }}]}
        with patch("inspection_media.request.build_opener") as opener:
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(response).encode())
            self.assertEqual(client.recognize(SIMULATION_IMAGE, 1)["value"], 0.42)
        sent = send.call_args.args[0]
        body = json.loads(sent.data)
        self.assertEqual(body["model"], "example-model")
        self.assertTrue(body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_scene_uses_requested_model(self):
        with patch.dict("os.environ", {"ARK_API_KEY": "mock-token", "ARK_MODEL": ""}):
            client = ArkVision.from_environment()
        response = {"choices": [{"finish_reason": "stop", "message": {
            "content": '{"confirmed": true, "description": "画面里有一块圆表。"}',
        }}]}
        with patch("inspection_media.request.build_opener") as opener:
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(response).encode())
            self.assertEqual(client.recognize_scene(SIMULATION_IMAGE)["description"], "画面里有一块圆表。")
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["model"], DEFAULT_ARK_MODEL)
        self.assertEqual(body["thinking"], {"type": "disabled"})


class AnnouncementTests(unittest.TestCase):
    def test_throttled_speech_runs_in_a_cpu_limited_worker(self):
        with patch("offline_speech.run_process") as runner:
            ThrottledOfflineSpeaker("zf_001", 0.85).synthesize_wav("水杯。", Path("/tmp/output.wav"))
        command, timeout, label, payload = runner.call_args.args
        self.assertEqual(command[:6], ["systemd-run", "--user", "--scope", "--quiet", "-p", "CPUQuota=35%"])
        self.assertEqual(timeout, 420)
        self.assertEqual(label, "限速语音合成")
        self.assertEqual(payload.decode(), "水杯。")

    def test_announce_reads_the_recognized_description(self):
        argv = ["patrol.py", "announce", str(SIMULATION_IMAGE)]
        with (patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()),
              patch.object(patrol.ArkVision, "from_environment") as ark,
              patch.object(patrol.OfflineSpeaker, "from_installation") as speaker):
            ark.return_value.recognize_scene.return_value = {
                "confirmed": True, "description": "桌上有一个水杯。",
            }
            speaker.return_value.play.return_value = {"status": "completed"}
            self.assertEqual(patrol.main(), 0)
        speaker.return_value.play.assert_called_once_with("桌上有一个水杯。")
        speaker.assert_called_once_with(DEFAULT_VOICE, DEFAULT_SPEED)

    def test_speech_plays_selected_voice_at_requested_speed(self):
        argv = ["patrol.py", "speech", "水杯。", "--play", "--voice", "zm_010", "--speed", "0.8"]
        with (patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()),
              patch.object(patrol.OfflineSpeaker, "from_installation") as speaker):
            speaker.return_value.play.return_value = {"status": "completed"}
            self.assertEqual(patrol.main(), 0)
        speaker.assert_called_once_with("zm_010", 0.8)
        speaker.return_value.play.assert_called_once_with("水杯。")

    def test_microsoft_voice_sends_supported_wav_to_aos(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00")
        audio_data = buf.getvalue()
        sdk = SimpleNamespace(ResultReason=SimpleNamespace(SynthesizingAudioCompleted=1))
        synthesizer = Mock()
        synthesizer.speak_text_async.return_value.get.return_value = SimpleNamespace(reason=1, audio_data=audio_data)

        def check_audio(path):
            self.assertEqual(path.read_bytes(), audio_data)

        with patch("microsoft_offline_speech.play_wav", side_effect=check_audio) as output:
            result = MicrosoftOfflineSpeaker(sdk, synthesizer).play("水杯。")
        output.assert_called_once()
        self.assertEqual(result["status"], "completed")


class RouteTests(unittest.TestCase):
    def test_route_allows_turn_in_place_and_return_to_start(self):
        points = simulation_route()["points"]
        points["B"] = points["A"] | {"yaw_rad": 1.5}
        points["D"] = points["A"].copy()
        check_adjacent_points(points)
        points["B"]["yaw_rad"] = 0.0
        with self.assertRaises(WaypointError):
            check_adjacent_points(points)


if __name__ == "__main__":
    unittest.main()
