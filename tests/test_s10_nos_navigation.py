"""NOS 到点判据与单点联调的回归测试。"""

from collections import deque
import contextlib
import io
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
import wave
from unittest.mock import Mock, patch

import patrol
from s10_navigation import NavigationError
from s10_nos_navigation import NAVIGATION_GAIT, STANDING_CONTROL, GoalEvidence, NosRobotClient


GOAL = "[新目标点] 接收到新目标 - 位置(x=-0.329, y=-0.001), 朝向(yaw=-11.6 deg), 导航模式: 直线导航(停障)\n"
REACHED = "[finishMission] reason=reached, planner_status=999, has_goal_flag cleared\n"
IDLE = "| Planner Status : Code = 999 (空闲/到点状态) | Warning Code: 0\n"
POINT = {"x_m": -.328832, "y_m": -.001294, "yaw_rad": math.radians(-11.647)}


class NosEvidenceTests(unittest.TestCase):
    def test_fixed_five_point_preflight_does_not_check_camera(self):
        args = SimpleNamespace(gate="speech", vision="scene", scene_provider="qwen", live=True, alarm_at_d=True)
        with tempfile.TemporaryDirectory() as directory:
            journal = patrol.RunJournal(Path(directory), False, "speech", None, patrol.simulation_route(), "scene")
            omni = SimpleNamespace(url="https://example.invalid", voice="example", describe=Mock())
            with patch("patrol.checked_camera_url", side_effect=AssertionError("camera not needed")) as camera, \
                 patch("patrol.QwenOmni.from_environment", return_value=omni), patch("patrol.check_aos_audio"):
                capture, _, _, describe = patrol.observation_handlers(args, journal)
            camera.assert_not_called()
            self.assertIsNone(capture)
            self.assertIs(describe, omni.describe)

    def test_five_point_fixed_b_never_uses_camera_and_waits_for_playback(self):
        route = patrol.simulation_route()
        route["points"]["E"] = {"x_m": 4., "y_m": 0., "z_m": 0., "yaw_rad": 0., "reverse": True}
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                robot = patrol.SimulatedRobot(route)
                journal = patrol.RunJournal(Path(directory), True, "speech", None, route, "scene")
                capture = Mock(side_effect=AssertionError("five-point fixed B must not use camera"))
                def play(path, request_id):
                    if fail and robot.current_point == "B":
                        raise patrol.MediaError("B 播放失败")
                    return {"request_id": request_id, "status": "completed"}
                if fail:
                    with self.assertRaisesRegex(patrol.MediaError, "B 播放失败"):
                        patrol.execute_patrol(robot, journal, "speech", capture, None, play, patrol.simulate_omni,
                                              paper_gauge=True, alarm_at_d=True)
                    self.assertEqual(robot.current_point, "B")
                    self.assertNotIn("navigating_c", [event["stage"] for event in journal.data["events"]])
                else:
                    patrol.execute_patrol(robot, journal, "speech", capture, None, play, patrol.simulate_omni,
                                          paper_gauge=True, alarm_at_d=True)
                    stages = [event["stage"] for event in journal.data["events"]]
                    self.assertLess(stages.index("playback_completed"), stages.index("b_release_confirmed"))
                    self.assertLess(stages.index("b_release_confirmed"), stages.index("navigating_c"))
                    self.assertEqual(journal.data["announcement"], patrol.FIXED_B_TEXT)
                    self.assertEqual(journal.data["announcement_source"], "fixed_test")
                    self.assertEqual(robot.current_point, "E")
                capture.assert_not_called()

    def test_d_alarm_completion_releases_e_and_alarm_failure_does_not(self):
        route = patrol.simulation_route()
        route["points"]["E"] = {"x_m": 4., "y_m": 0., "z_m": 0., "yaw_rad": 0., "reverse": True}
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                robot = patrol.SimulatedRobot(route)
                journal = patrol.RunJournal(Path(directory), True, "speech", None, route, "scene")
                capture = lambda path: path.write_bytes(b"image")
                def play(path, request_id):
                    if path.name == "alarm.wav":
                        with wave.open(str(path), "rb") as audio:
                            self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getnframes()), (16000, 1, 48000))
                        if fail:
                            raise patrol.MediaError("警报播放失败")
                    return {"request_id": request_id, "status": "completed"}
                if fail:
                    with self.assertRaisesRegex(patrol.MediaError, "警报播放失败"):
                        patrol.execute_patrol(robot, journal, "speech", capture, None, play, patrol.simulate_omni,
                                              paper_gauge=True, alarm_at_d=True)
                    self.assertEqual(robot.current_point, "D")
                    self.assertNotIn("navigating_e", [e["stage"] for e in journal.data["events"]])
                else:
                    patrol.execute_patrol(robot, journal, "speech", capture, None, play, patrol.simulate_omni,
                                          paper_gauge=True, alarm_at_d=True)
                    stages = [e["stage"] for e in journal.data["events"]]
                    self.assertLess(stages.index("d_release_confirmed"), stages.index("navigating_e"))
                    self.assertEqual(robot.current_point, "E")

    def test_c_observation_completes_before_d_and_failure_stops_at_c(self):
        route = patrol.simulation_route()
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                robot = patrol.SimulatedRobot(route)
                journal = patrol.RunJournal(Path(directory), True, "speech", None, route, "scene")
                capture = Mock(side_effect=lambda path: path.write_bytes(b"image"))
                def observe(_image, result, *, prompt):
                    if fail and prompt == patrol.PAPER_GAUGE_PROMPT:
                        raise patrol.MediaError("C 识别失败")
                    patrol.simulate_omni(_image, result, prompt=prompt)
                play = lambda _wav, request_id: {"request_id": request_id, "status": "completed"}
                if fail:
                    with self.assertRaisesRegex(patrol.MediaError, "C 识别失败"):
                        patrol.execute_patrol(robot, journal, "speech", capture, None, play, observe, paper_gauge=True)
                    self.assertEqual(robot.current_point, "C")
                else:
                    patrol.execute_patrol(robot, journal, "speech", capture, None, play, observe, paper_gauge=True)
                    stages = [event["stage"] for event in journal.data["events"]]
                    self.assertLess(stages.index("c_release_confirmed"), stages.index("navigating_d"))
                    self.assertEqual(robot.current_point, "D")
                self.assertTrue((Path(directory) / "observation.jpg").exists())
                self.assertFalse((Path(directory) / "c_observation" / "observation.jpg").exists())

    def test_c_wrong_fixed_text_stops_without_playback(self):
        route = patrol.simulation_route()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            journal = patrol.RunJournal(Path(directory), True, "speech", None, route, "scene")
            def wrong(_image, result):
                result.text = "压力值为0.8兆帕，压力正常。"
                result.done = True
                result.finish_reason = "stop"
            player = Mock()
            with self.assertRaisesRegex(patrol.MediaError, "设定内容不一致"):
                patrol.qwen_observation(journal, None, wrong, player, expected_text=patrol.FIXED_C_TEXT)
            player.assert_not_called()

    def test_idle_status_alone_does_not_release_a_goal(self):
        evidence = GoalEvidence(POINT)
        evidence.observe(GOAL)
        evidence.observe(IDLE)
        self.assertFalse(evidence.reached)
        evidence.observe(REACHED)
        self.assertTrue(evidence.reached)

    def test_completion_without_matching_new_goal_is_rejected(self):
        with self.assertRaisesRegex(NavigationError, "没有确认"):
            GoalEvidence(POINT).observe(REACHED)

    def test_goal_requires_confirmed_stop_on_obstacle_mode(self):
        with self.assertRaisesRegex(NavigationError, "直线停障"):
            GoalEvidence(POINT).observe(GOAL.replace("直线导航(停障)", "直线导航"))

    def test_foreign_goal_or_cancellation_does_not_release_a_goal(self):
        with self.assertRaisesRegex(NavigationError, "与本次请求不符"):
            GoalEvidence(POINT).observe(GOAL.replace("x=-0.329", "x=-0.229"))
        evidence = GoalEvidence(POINT)
        evidence.observe(GOAL)
        with self.assertRaisesRegex(NavigationError, "任务取消"):
            evidence.observe("Received cancellation mission!!\n")
        self.assertFalse(evidence.reached)

    def test_preexisting_log_content_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "planner.log"
            path.write_text(GOAL + REACHED)
            evidence = GoalEvidence(POINT)
            with path.open() as log:
                log.seek(0, io.SEEK_END)
                evidence.read_new_lines(log, path)
                self.assertFalse(evidence.reached)
                with path.open("a") as writer:
                    writer.write(GOAL + REACHED)
                evidence.read_new_lines(log, path)
                self.assertTrue(evidence.reached)

    def test_stop_check_samples_again_after_quick_arrival(self):
        client = NosRobotClient.__new__(NosRobotClient)
        now = time.monotonic()
        old = (0., 0., 0., 0.)
        new = (1., 0., 0., 0.)
        client.poses = deque((now - offset, old) for offset in (.65, .43, .22, .01))
        client.location = now, 0
        client.last_stamp = 1

        def collect(read, _timeout, _error):
            self.assertIsNone(read())
            self.assertGreater(client.last_stamp, 1)
            client.poses.extend((now - offset, new) for offset in (.65, .43, .22, .01))
            return read()

        client._wait = collect
        self.assertEqual(client.stable_pose(4), new)

    def test_single_point_mode_finishes_before_observation_and_c(self):
        route = patrol.simulation_route()
        robot = patrol.SimulatedRobot(route)
        capture = Mock()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            journal = patrol.RunJournal(Path(directory), True, "speech", None, route, "scene")
            patrol.execute_patrol(robot, journal, "speech", capture, None, None, stop_at_b=True)
        capture.assert_not_called()
        self.assertEqual(robot.current_point, "B")
        self.assertEqual(journal.data["test_end_point"], "B")
        self.assertEqual(journal.data["stage"], "completed")


class StartPointTests(unittest.TestCase):
    def setUp(self):
        self.route = patrol.simulation_route()
        self.map_info = "模拟地图", 0, "定位会话", 0
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.journal = patrol.RunJournal(directory, True, "speech", None, self.route, "scene")
        self.client = Mock()
        self.client.navigate.return_value = {"Status": 4}
        self.robot = patrol.LiveRobot(self.client, self.route, 5, self.journal, self.map_info)
        self.enterContext(patch("patrol.active_map", return_value=self.map_info))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_to_b(self, *poses):
        self.client.stable_pose.side_effect = poses
        patrol.execute_patrol(self.robot, self.journal, "speech", None, None, None, stop_at_b=True)

    def targets(self):
        return [call.args[0] for call in self.client.navigate.call_args_list]

    def test_off_start_goes_to_a_then_b(self):
        self.run_to_b((-.32, 0., 0., 0.), (0., 0., 0., 0.), (1., 0., 0., math.pi / 2))
        self.assertEqual(self.targets(), ["A", "B"])
        self.assertEqual(self.journal.data["initial_pose"]["x_m"], -.32)
        self.assertEqual(self.journal.data["stage"], "completed")

    def test_wrong_heading_at_start_corrects_a_first(self):
        self.run_to_b((0., 0., 0., math.pi / 2), (0., 0., 0., 0.), (1., 0., 0., math.pi / 2))
        self.assertEqual(self.targets(), ["A", "B"])

    def test_unconfirmed_a_after_navigation_holds_before_b(self):
        with self.assertRaisesRegex(patrol.PointMismatch, "A 点不符"):
            self.run_to_b((-.32, 0., 0., 0.), (-.32, 0., 0., 0.))
        self.assertEqual(self.targets(), ["A"])

    def test_initial_localization_error_sends_no_target(self):
        with self.assertRaisesRegex(NavigationError, "定位"):
            self.run_to_b(NavigationError("未确认定位"))
        self.assertEqual(self.targets(), [])

    def test_return_point_near_a_does_not_shrink_a_tolerance(self):
        self.route["points"]["D"] = self.route["points"]["A"] | {"x_m": .13}
        self.client.stable_pose.return_value = (-.12, 0., 0., 0.)
        self.assertAlmostEqual(self.robot.check_at("A")["x_m"], -.12)

    def test_start_more_than_20cm_from_a_is_rejected_with_nearby_return(self):
        self.route["points"]["D"] = self.route["points"]["A"] | {"x_m": .13}
        self.client.stable_pose.return_value = (-.21, 0., 0., 0.)
        with self.assertRaisesRegex(patrol.PointMismatch, "A 点不符"):
            self.robot.check_at("A")


class NavigationGaitTests(unittest.TestCase):
    def setUp(self):
        self.client = NosRobotClient.__new__(NosRobotClient)
        self.client.motion = time.monotonic(), (STANDING_CONTROL, 0x1001)
        self.client.navigation_gait_prepared = False
        self.client.integer_service = Mock()
        self.client.gait_service = Mock()
        self.client._spin = Mock()
        self.client._call = Mock()

    def test_first_goal_switches_gait_and_checks_telemetry(self):
        def accept_switch(*_args, **_kwargs):
            self.client.motion = time.monotonic(), (STANDING_CONTROL, NAVIGATION_GAIT)

        self.client._call.side_effect = accept_switch
        with contextlib.redirect_stdout(io.StringIO()):
            self.client.prepare_navigation_gait()
            self.client.prepare_navigation_gait()
        self.client.integer_service.Request.assert_called_once_with(command=NAVIGATION_GAIT)
        self.client._call.assert_called_once()
        self.assertTrue(self.client.navigation_gait_prepared)

    def test_lost_gait_during_patrol_does_not_switch_again(self):
        self.client.navigation_gait_prepared = True
        with self.assertRaisesRegex(NavigationError, "已退出导航平地步态"):
            self.client.prepare_navigation_gait()
        self.client._call.assert_not_called()

    def test_robot_that_is_not_standing_does_not_switch_gait(self):
        self.client.motion = time.monotonic(), (0, 0)
        with self.assertRaisesRegex(NavigationError, "尚未起立"):
            self.client.prepare_navigation_gait()
        self.client._call.assert_not_called()


class DepartureAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.client = NosRobotClient.__new__(NosRobotClient)
        self.client.require_idle = Mock()
        self.client.stable_pose = Mock()
        self.params = SimpleNamespace(backward_mode=0., yaw_tolerance=.1)
        self.client._parameters = Mock(return_value=(self.params, .3, math.radians(3)))
        self.client._send_goal = Mock(return_value={"Status": 4})
        self.destination = {"x_m": 2., "y_m": 0., "z_m": 0., "yaw_rad": .1}
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_aligns_at_its_current_coordinates_then_sends_original_destination(self):
        self.client.stable_pose.side_effect = [(0., 0., .02, math.radians(-7)), (0., 0., .02, .01)]
        result = self.client.navigate("C", self.destination, 0, 20)
        align, move = [call.args for call in self.client._send_goal.call_args_list]
        self.assertEqual(align[1], {"x_m": 0., "y_m": 0., "z_m": .02, "yaw_rad": 0.})
        self.assertAlmostEqual(align[2].yaw_tolerance, math.radians(2))
        self.assertEqual(align[3], 12)
        self.assertEqual(move, ("C", self.destination, self.params, 20, 0))
        self.assertEqual(self.params.yaw_tolerance, .1)
        self.assertEqual(result["departure_alignment"]["status"], "adjusted")

    def test_already_aligned_reverse_uses_backwards_without_a_turn(self):
        self.params.backward_mode = 1.
        self.client.stable_pose.return_value = (2., 0., 0., .01)
        goal = self.destination | {"x_m": 0., "reverse": True}
        outcome = self.client.navigate("D", goal, 0, 20)
        self.client._send_goal.assert_called_once_with("D", goal, self.params, 20, 0)
        self.assertEqual(outcome["departure_alignment"]["status"], "already_aligned")

    def test_reverse_alignment_faces_away_from_target_and_preserves_reverse_for_travel(self):
        self.params.backward_mode = 1.
        self.client.stable_pose.side_effect = [(2., 0., 0., .2), (2., 0., 0., 0.)]
        goal = self.destination | {"x_m": 0., "reverse": True}
        self.client.navigate("D", goal, 0, 20)
        align, move = [call.args for call in self.client._send_goal.call_args_list]
        self.assertAlmostEqual(align[1]["yaw_rad"], 0.)
        self.assertEqual(align[2].backward_mode, 0.)
        self.assertEqual(move[2].backward_mode, 1.)

    def test_reverse_e_sends_one_reverse_goal_even_with_large_heading_difference(self):
        self.params.backward_mode = 1.
        self.client.stable_pose.return_value = (2., 0., 0., math.pi / 2)
        goal = self.destination | {"x_m": 0., "reverse": True}
        verify = Mock()
        result = self.client.navigate("E", goal, 0, 20, verify_origin=verify)
        verify.assert_called_once()
        self.client._send_goal.assert_called_once_with("E", goal, self.params, 20, 0)
        self.assertEqual(self.params.backward_mode, 1.)
        self.assertEqual(result["departure_alignment"]["status"], "vendor_planner")

    def test_reverse_e_still_refuses_if_origin_verification_fails(self):
        self.client.stable_pose.return_value = (2., 0., 0., math.pi / 2)
        goal = self.destination | {"x_m": 0., "reverse": True}
        with self.assertRaisesRegex(NavigationError, "起点不符"):
            self.client.navigate("E", goal, 0, 20,
                                 verify_origin=Mock(side_effect=NavigationError("起点不符")))
        self.client._send_goal.assert_not_called()

    def test_nearby_target_can_use_vendor_final_position_adjustment_directly(self):
        self.client.stable_pose.return_value = (1.8, 0., 0., math.pi / 2)
        outcome = self.client.navigate("A", self.destination, 0, 20)
        self.client._send_goal.assert_called_once_with("A", self.destination, self.params, 20, 0)
        self.assertEqual(outcome["departure_alignment"]["status"], "near_goal")

    def test_residual_heading_is_recorded_and_destination_is_sent(self):
        self.client.stable_pose.side_effect = [(0., 0., 0., .13), (0., 0., 0., .089)]
        result = self.client.navigate("C", self.destination, 0, 20)
        self.assertEqual([c.args[0] for c in self.client._send_goal.call_args_list], ["C 前对齐", "C"])
        self.assertAlmostEqual(result["departure_alignment"]["final_error_deg"], math.degrees(-.089))

    def test_excessive_shift_prevents_destination_from_being_sent(self):
        self.client.stable_pose.side_effect = [(0., 0., 0., .2), (0., .12, 0., 0.)]
        with self.assertRaisesRegex(NavigationError, "位置偏移过大"):
            self.client.navigate("C", self.destination, 0, 20)
        self.assertEqual([c.args[0] for c in self.client._send_goal.call_args_list], ["C 前对齐"])

    def test_b_is_checked_again_after_alignment_and_before_sending_c(self):
        route = patrol.simulation_route()
        route["points"]["B"]["yaw_rad"] = .2
        map_info = "模拟地图", 0, "定位会话", 0
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        journal = patrol.RunJournal(directory, False, "speech", None, route, "scene")
        robot = patrol.LiveRobot(self.client, route, 20, journal, map_info)
        self.client.stable_pose.side_effect = [(1.15, 0., 0., .2), (1.15, 0., 0., .2), (1.21, 0., 0., 0.)]

        def play_then_return(*_):
            self.client._send_goal.assert_not_called()
            journal.update("playback_completed")

        with (patch("patrol.active_map", return_value=map_info),
              patch("patrol.observe_at_b", side_effect=play_then_return)):
            with self.assertRaisesRegex(patrol.PointMismatch, "B 点不符"):
                patrol.finish_from_b(robot, journal, "speech", None, None, None, None, time.monotonic())
        self.assertEqual([c.args[0] for c in self.client._send_goal.call_args_list], ["C 前对齐"])
        stages = [event["stage"] for event in journal.data["events"]]
        self.assertEqual(stages, ["playback_completed", "rechecking_b", "b_release_confirmed", "navigating_c"])
