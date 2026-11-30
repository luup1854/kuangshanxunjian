"""从巡检入口验证媒体门控、取消和地图隔离。"""

import base64
import contextlib
from email.message import Message
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError

import patrol
from inspection_media import MediaError
from qwen_omni import MODEL, QwenOmni, check_wav, decode_audio
from route_store import RouteStore
from s10_navigation import CANCEL_NAVIGATION, HEADER, NAVIGATE, NAV_STATUS, RobotClient, NavigationConnectionError, NavigationError, NavigationTimeout
from tests.test_patrol import FakeConnection, reply
from waypoints import WaypointError


def sse(*deltas, done=True, reason="stop"):
    events = [{"delta": delta, "finish_reason": None} for delta in deltas]
    if reason is not None:
        events.append({"delta": {}, "finish_reason": reason})
    stream = io.BytesIO(b"".join(b"data: " + json.dumps({"id": "response", "choices": [event]}).encode()
                                + b"\n\n" for event in events) + (b"data: [DONE]\n\n" if done else b""))
    stream.headers = Message()
    stream.headers["Content-Type"] = "text/event-stream"
    return stream


PCM = b"\x00\x11" * 2403
AUDIO = base64.b64encode(PCM).decode()
DESCRIPTION = {"content": "画面中有一块圆形压力表。"}
MAP = ("地图旧-完整名", 0, "定位会话", 12)
OTHER_MAP = ("地图新-完整名", 0, "另一会话", 13)
GOAL_VALUE = 0x40000000 + 123
IDLE = {"Value": 0, "Status": 0, "ErrorCode": 0}
NAVIGATING = {"Value": GOAL_VALUE, "Status": 3, "ErrorCode": 0}
CANCELLED = {"Value": GOAL_VALUE, "Status": 4, "ErrorCode": 0x2302}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def read_run(self):
        (result,) = self.root.glob("runs/*/result.json")
        return result.parent, json.loads(result.read_text())


class QwenPatrolTests(Fixture):
    def test_qwen_arrearage_is_explained(self):
        client = QwenOmni("https://example.invalid/chat/completions", "Tina", "test")
        failure = HTTPError(client.url, 400, "bad request", {}, io.BytesIO(b'{"error":{"code":"Arrearage"}}'))
        with patch("qwen_omni.request.build_opener") as opener:
            opener.return_value.open.side_effect = failure
            with self.assertRaisesRegex(MediaError, "Arrearage"):
                client.describe(None, patrol.OmniResponse())

    def test_text_and_audio_transcript_are_both_preserved(self):
        result = patrol.OmniResponse(text="第一块表，", transcript="黑色指针约零点二兆帕。")
        self.assertEqual(result.description, "第一块表，黑色指针约零点二兆帕。")

    def test_interleaved_text_and_transcript_keep_stream_order(self):
        stream = sse({"content": "红针"}, {"audio": {"transcript": "无法"}},
                     {"content": "确认。"}, {"audio": {"data": AUDIO}})
        result = patrol.OmniResponse()
        patrol.receive_stream(stream, result, time.monotonic(), time.monotonic() + 10)
        self.assertEqual(result.description, "红针无法确认。")

    def run_scene(self, response, play, robot=None):
        route = patrol.simulation_route()
        robot = robot or patrol.SimulatedRobot(route)
        args = SimpleNamespace(live=False, verified_nav_values=False, route=None, gate="speech",
                               vision="scene", gauge_name="一号压力表")
        client = QwenOmni("https://example.invalid/compatible-mode/v1/chat/completions", "Tina", "test")
        with (patch("patrol.RUNS", self.root / "runs"),
              patch("patrol.SimulatedRobot", return_value=robot),
              patch("patrol.observation_handlers", return_value=(
                  lambda path: path.write_bytes(patrol.SIMULATION_IMAGE.read_bytes()), None, play, client.describe)),
              patch("qwen_omni.request.build_opener") as opener):
            opener.return_value.open.return_value = response
            try:
                patrol.run_patrol(args)
            finally:
                request = opener.return_value.open.call_args.args[0]
                body = json.loads(request.data)
                self.assertEqual(body["model"], MODEL)
                self.assertEqual(body["modalities"], ["text", "audio"])
                self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        return self.read_run()

    def test_full_stream_and_same_playback_receipt_release_b(self):
        def play(wav, request_id):
            self.assertEqual(robot.current_point, "B")
            check_wav(wav, 16000)
            return {"request_id": request_id, "status": "completed"}

        robot = patrol.SimulatedRobot(patrol.simulation_route())
        with patch.object(robot, "go", wraps=robot.go) as go:
            directory, result = self.run_scene(
                sse(DESCRIPTION, {"audio": {"data": AUDIO[:181]}}, {"audio": {"data": AUDIO[181:]}}), play, robot)
        self.assertEqual([r.args[0] for r in go.call_args_list], ["B", "C", "D"])
        stages = [event["stage"] for event in result["events"]]
        required = ["checking_start", "stopped_at_b", "capturing", "qwen_received", "audio_ready",
                    "playback_completed", "b_release_confirmed", "navigating_c", "stopped_at_c", "navigating_d", "completed"]
        self.assertEqual([stage for stage in stages if stage in required], required)
        self.assertTrue(all(value is not None for value in result["timings_s"].values()))
        self.assertEqual(result["observation"]["description"], DESCRIPTION["content"])
        check_wav(directory / "qwen-source.wav", 24000)

    def test_missing_done_never_plays_partial_and_preserves_artifacts(self):
        play = Mock()
        with self.assertRaisesRegex(MediaError, "DONE"):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": AUDIO}}, done=False), play)
        directory, result = self.read_run()
        play.assert_not_called()
        self.assertEqual(result["failed_stage"], "receiving_audio")
        self.assertTrue((directory / "observation.jpg").is_file())
        self.assertEqual(json.loads((directory / "qwen.json").read_text())["text"], DESCRIPTION["content"])
        self.assertEqual((directory / "qwen-audio.b64").read_text(), AUDIO)
        self.assertNotIn("navigating_c", [event["stage"] for event in result["events"]])

    def test_invalid_audio_never_plays(self):
        play = Mock()
        with self.assertRaisesRegex(MediaError, "PCM"):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": "AQ=="}}), play)
        self.assertEqual(self.read_run()[1]["failed_stage"], "converting_audio")
        play.assert_not_called()

    def test_playback_interrupt_keeps_wav_and_freezes(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": AUDIO}}), Mock(side_effect=KeyboardInterrupt))
        directory, result = self.read_run()
        self.assertEqual((result["stage"], result["failed_stage"]), ("interrupted", "playing"))
        self.assertEqual(result["playback"]["status"], "unconfirmed")
        self.assertIsNone(result["timings_s"]["b_stop_to_release"])
        check_wav(directory / "announcement.wav", 16000)
        self.assertNotIn("navigating_c", [event["stage"] for event in result["events"]])

    def test_wrong_receipt_freezes(self):
        with self.assertRaisesRegex(MediaError, "本次音频"):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": AUDIO}}),
                           Mock(return_value={"status": "completed", "request_id": "old"}))
        self.assertEqual(self.read_run()[1]["failed_stage"], "playing")

    def test_b_rechecked_after_playback(self):
        robot = patrol.SimulatedRobot(patrol.simulation_route())

        def play(_wav, request_id):
            robot.current_point = "A"
            return {"status": "completed", "request_id": request_id}

        with self.assertRaisesRegex(patrol.PatrolError, "尚未到达 B"):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": AUDIO}}), play, robot)
        self.assertEqual(self.read_run()[1]["failed_stage"], "rechecking_b")

    def test_independently_padded_audio_chunks(self):
        self.assertEqual(decode_audio(["AQI=", "AwQ="]), b"\x01\x02\x03\x04")

    def test_padding_split_across_transport_chunks(self):
        self.assertEqual(decode_audio(["AQ=", "="]), b"\x01")

    def test_non_normal_finish_holds_even_with_audio(self):
        play = Mock()
        with self.assertRaisesRegex(MediaError, "未正常结束"):
            self.run_scene(sse(DESCRIPTION, {"audio": {"data": AUDIO}}, reason="length"), play)
        play.assert_not_called()
        self.assertEqual(self.read_run()[1]["failed_stage"], "receiving_audio")


class RecoveryTests(Fixture):
    def interrupted_run(self, nav_exception, states, cancel_result=None, stop_pose=None, verified=True,
                        map_sequence=None):
        client = MagicMock()
        client.__enter__.return_value = client
        client.usable = not isinstance(nav_exception, NavigationConnectionError)
        client.status.side_effect = states
        client.cancel.side_effect = cancel_result if isinstance(cancel_result, Exception) else None
        client.cancel.return_value = cancel_result
        route = patrol.simulation_route() | {"map_name": MAP[0], "map_id": MAP[1], "route_name": "Task3"}
        at_a = tuple(route["points"]["A"][field] for field in patrol.POSE_FIELDS)
        client.stable_pose.side_effect = [at_a, at_a if stop_pose is None else stop_pose]
        client.navigate.side_effect = nav_exception
        args = SimpleNamespace(live=True, verified_nav_values=verified, route="Task3", gate="manual",
                               vision="scene", gauge_name="一号压力表", nav_timeout=0.5)
        with (patch("patrol.active_map", return_value=MAP, side_effect=map_sequence),
              patch("patrol.confirm_route"), patch("patrol.RobotClient.connect", return_value=client),
              patch("patrol.RouteStore.select", return_value=route),
              patch("patrol.secrets.randbelow", return_value=123), patch("patrol.RUNS", self.root / "runs")):
            with self.assertRaises(type(nav_exception)):
                patrol.run_patrol(args)
        self.assertEqual([call.args[0] for call in client.navigate.call_args_list], ["B"])
        _, result = self.read_run()
        self.assertEqual(result["failed_stage"], "navigating_b")
        self.assertNotIn("navigating_c", [event["stage"] for event in result["events"]])
        self.assertEqual(result["navigation_goals"][0]["value"], GOAL_VALUE if verified else 0)
        return client, result["stop"]

    def test_ctrl_c_cancels_owned_target_and_verifies_stop(self):
        client, stop = self.interrupted_run(KeyboardInterrupt(), [NAVIGATING, CANCELLED, CANCELLED], {"ErrorCode": 0})
        client.cancel.assert_called_once()
        self.assertEqual(stop["cancel_ack"], {"ErrorCode": 0})
        self.assertTrue(stop["stop_verified"])

    def test_cancel_timeout_ack_unknown_even_if_stop_verified(self):
        client, stop = self.interrupted_run(NavigationTimeout("导航超时"), [NAVIGATING, CANCELLED, CANCELLED],
                                            NavigationTimeout("取消超时"))
        client.cancel.assert_called_once()
        self.assertEqual(stop["cancel_outcome"], "timeout")
        self.assertIsNone(stop["cancel_ack"])
        self.assertTrue(stop["stop_verified"])

    def test_connection_failure_does_not_query_or_cancel_on_new_session(self):
        client, stop = self.interrupted_run(NavigationConnectionError("断线"), [])
        client.status.assert_not_called()
        client.cancel.assert_not_called()
        self.assertEqual(stop["message"], patrol.STOP_UNKNOWN)

    def test_other_target_is_never_cancelled(self):
        client, stop = self.interrupted_run(NavigationTimeout("导航超时"), [NAVIGATING | {"Value": 19}])
        client.cancel.assert_not_called()
        self.assertEqual(stop["message"], patrol.STOP_UNKNOWN)

    def test_default_zero_cannot_prove_ownership(self):
        client, stop = self.interrupted_run(KeyboardInterrupt(), [NAVIGATING | {"Value": 0}], verified=False)
        client.cancel.assert_not_called()
        self.assertFalse(stop["stop_verified"])

    def test_accepted_cancel_with_unverified_pose_reports_unknown(self):
        client, stop = self.interrupted_run(NavigationTimeout("导航超时"), [NAVIGATING, CANCELLED],
                                            {"ErrorCode": 0}, NavigationError("未确认停稳"))
        client.cancel.assert_called_once()
        self.assertEqual(stop["cancel_outcome"], "accepted")
        self.assertEqual(stop["message"], patrol.STOP_UNKNOWN)

    def test_nav_timeout_with_already_idle_robot_only_verifies(self):
        client, stop = self.interrupted_run(NavigationTimeout("导航超时"), [IDLE, IDLE, IDLE])
        client.cancel.assert_not_called()
        self.assertTrue(stop["stop_verified"])

    def test_switch_during_navigation_forbids_cancel_and_next_point(self):
        client, stop = self.interrupted_run(NavigationTimeout("导航超时"), [], map_sequence=[MAP] * 5 + [OTHER_MAP])
        client.cancel.assert_not_called()
        client.status.assert_not_called()
        self.assertEqual(stop["message"], patrol.STOP_UNKNOWN)


class RouteStoreTests(Fixture):
    def legacy(self, path, map_info):
        route = patrol.simulation_route() | {"schema_version": 1, "map_name": map_info[0], "map_id": map_info[1]}
        route["points"]["C"]["reverse"] = True
        path.write_text(json.dumps(route, ensure_ascii=False))
        return route

    def test_two_maps_and_multiple_named_routes_preserve_original(self):
        store = RouteStore(self.root / "routes.json")
        old, new = self.root / "waypoints.json", self.root / "waypoints-new.json"
        old_data = self.legacy(old, MAP)
        self.legacy(new, OTHER_MAP)
        original = old.read_bytes()
        store.import_legacy(old, "Task3")
        store.import_legacy(old, "回程")
        store.import_legacy(new, "Task3")
        self.assertFalse(store.import_legacy(old, "Task3")[1])
        self.assertEqual(old.read_bytes(), original)
        self.assertEqual(store.select(MAP, "Task3")["points"], old_data["points"])
        self.assertEqual(store.select(OTHER_MAP, "Task3")["map_name"], OTHER_MAP[0])
        self.assertEqual([r["route_name"] for r in store.list_current(MAP)["routes"]], ["Task3", "回程"])
        self.assertEqual([r["route_name"] for r in store.list_current(OTHER_MAP)["routes"]], ["Task3"])
        with self.assertRaisesRegex(WaypointError, "拒绝跨图"):
            store.select(OTHER_MAP, "回程", complete=True)
        with self.assertRaisesRegex(WaypointError, "拒绝跨图"):
            store.select((MAP[0], 1), "Task3", complete=True)
        old_data["points"]["C"]["reverse"] = False
        old.write_text(json.dumps(old_data))
        with self.assertRaisesRegex(WaypointError, "未覆盖"):
            store.import_legacy(old, "Task3")
        self.assertTrue(store.select(MAP, "Task3")["points"]["C"]["reverse"])

    def test_record_explicit_route_preserves_reverse_and_rejects_map_switch(self):
        store = RouteStore(self.root / "routes.json")
        point = patrol.simulation_route()["points"]["C"]
        with patch("route_store.active_map", return_value=MAP):
            store.record("新路线", "C", point | {"reverse": True}, MAP, replace=False)
            store.record("新路线", "C", point, MAP, replace=True)
            self.assertTrue(store.select(MAP, "新路线")["points"]["C"]["reverse"])
            store.record("新路线", "C", point | {"reverse": False}, MAP, replace=True)
            self.assertFalse(store.select(MAP, "新路线")["points"]["C"]["reverse"])
        with patch("route_store.active_map", return_value=OTHER_MAP):
            with self.assertRaisesRegex(WaypointError, "发生变化"):
                store.record("新路线", "D", point, MAP, replace=False)
        self.assertEqual(set(store.select(MAP, "新路线")["points"]), {"C"})
        self.assertEqual(store.list_current(OTHER_MAP)["routes"], [])


class CancelProtocolTests(unittest.TestCase):
    def test_cancel_uses_empty_items_and_preserves_late_nav_reply_after_partial_timeout(self):
        late = reply(0, NAVIGATE, **CANCELLED)
        connection = FakeConnection()
        frames = io.BytesIO(late[7:] + reply(1, NAV_STATUS, **NAVIGATING) + reply(2, CANCEL_NAVIGATION, ErrorCode=0))
        receives = iter([late[:7], TimeoutError()])

        def receive(size):
            result = next(receives, None)
            if isinstance(result, Exception):
                raise result
            return result if result is not None else frames.read(size)

        connection.recv = receive
        client = RobotClient(connection)
        with self.assertRaises(NavigationTimeout):
            client.navigate("B", patrol.simulation_route()["points"]["B"], 0, 1, value=GOAL_VALUE)
        self.assertEqual(client.status(), NAVIGATING)
        self.assertEqual(client.cancel(), {"ErrorCode": 0})
        _, length, *_ = HEADER.unpack_from(connection.sent)
        offset = HEADER.size + length
        _, length, *_ = HEADER.unpack_from(connection.sent, offset)
        offset += HEADER.size + length
        message = json.loads(connection.sent[offset + HEADER.size:])["PatrolDevice"]
        self.assertEqual((message["Command"], message["Items"]), (CANCEL_NAVIGATION, {}))
