"""No-motion checks for the real-observation patrol entry point."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import patrol
from inspection_media import MediaError


def args(**changes):
    values = dict(live=False, nav_backend="nos", stop_at_b=False, alarm_at_d=False,
                  live_gauges=True, paper_gauge_at_c=False, gate="speech", vision="scene",
                  scene_provider="qwen", route=None, verified_nav_values=False,
                  nav_timeout=90, gauge_name="表", max_mpa=1)
    values.update(changes)
    return SimpleNamespace(**values)


class LiveGaugeEntryTests(unittest.TestCase):
    def test_historical_mode_requires_explicit_live_gauge_and_valid_images(self):
        with tempfile.TemporaryDirectory() as root:
            for update in ({'live': False}, {'live': True, 'nav_backend': 'aos'},
                           {'live': True, 'enable_c_scene': True}, {'live': True, 'live_gauges': False}):
                with self.subTest(update=update), self.assertRaisesRegex(patrol.PatrolError, '历史照片测试需'):
                    patrol.run_patrol(args(historical_images=Path(root), **update))
            with self.assertRaisesRegex(patrol.PatrolError, '历史照片无法读取'):
                patrol.historical_image_paths(root)

    def test_simulation_reads_c_and_sends_no_cloud_requests(self):
        with tempfile.TemporaryDirectory() as root, patch("patrol.RUNS", Path(root)), contextlib.redirect_stdout(io.StringIO()):
            with patch("patrol.QwenOmni.from_environment", side_effect=AssertionError("unexpected Qwen request")):
                patrol.run_patrol(args())
            (path,) = Path(root).glob("*/result.json")
            events = json.loads(path.read_text())["events"]
        selected = [(e["stage"], e.get("point")) for e in events]
        fixed = [(e.get("point"), e.get("phrase_key")) for e in events if e["stage"] == "playing_fixed"]
        self.assertEqual(fixed, [("A", "start"), ("B", "identify"), ("B", "normal"), ("C", "identify"), ("C", "c_normal"),
                                 ("D", "identify"), ("D", "abnormal"), ("D", "finish")])
        self.assertIn(("observing", "C"), selected)
        self.assertIn(("playing_fixed", "C"), selected)
        self.assertLess(selected.index(("release_confirmed", "B")), selected.index(("navigating", "C")))
        self.assertLess(selected.index(("release_confirmed", "C")), selected.index(("navigating", "D")))
        self.assertLess(selected.index(("alarm_completed", "D")), selected.index(("navigating", "E")))

    def test_enabled_c_simulation_keeps_scene_flow(self):
        with tempfile.TemporaryDirectory() as root, patch("patrol.RUNS", Path(root)), contextlib.redirect_stdout(io.StringIO()):
            patrol.run_patrol(args(enable_c_scene=True))
            (path,) = Path(root).glob("*/result.json")
            events = json.loads(path.read_text())["events"]
        self.assertTrue(any(e["stage"] == "observing" and e.get("point") == "C" for e in events))
        self.assertTrue(any(e["stage"] == "playing" and e.get("point") == "C" for e in events))

    def test_default_live_handlers_run_no_qwen_or_c_capture(self):
        from three_gauge_patrol import run_three_gauge_patrol
        class FakeRobot:
            point = 'A'
            def go(self, point): self.point = point
            def check_at(self, point):
                if self.point != point: raise AssertionError('position mismatch')
                return {'point': point}
        def observe(point, directory, *, client, calibration_context):
            if point == 'C': raise AssertionError('unexpected C capture')
            self.assertIsNone(client)
            directory.mkdir(mode=0o700)
            image = directory / 'original.jpg'
            image.write_bytes(b'frame')
            return {'status':'candidate_unverified', 'confirmed':False, 'checks_passed':True,
                    'source':'opencv_estimate', 'value':0.45, 'unit':'MPa',
                    'pressure_state':'normal', 'guard_mpa':0.1, 'calibration_verified':False,
                    'image_path':str(image)}
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)
            route={'map_name':'map', 'map_id':0, 'route_name':'route'}
            journal=patrol.RunJournal(directory, False, 'speech', None, route, 'scene')
            qwen_guard=patch('patrol.QwenOmni.from_environment', side_effect=AssertionError('unexpected Qwen call'))
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('speech_cache.get_cached', return_value=Path('cached.wav')),
                  patch('patrol.play_aos', side_effect=lambda _wav, rid: {'request_id':rid, 'status':'completed'}),
                  patch('d435_inspection.observe', side_effect=observe) as observe_mock, qwen_guard as qwen):
                handlers=patrol.dynamic_inspection_handlers(journal, True)
                robot=FakeRobot()
                run_three_gauge_patrol(robot, *handlers, lambda *_a, **_k:None,
                                       ensure_start=lambda:robot.check_at('A'), guard_band=0,
                                       wait=lambda _seconds:None)
                self.assertEqual([call.args[0] for call in observe_mock.call_args_list], ['B', 'D'])
                qwen.assert_not_called()

    def test_retry_preserves_separate_observation_directories(self):
        from d435_inspection import ObservationError
        seen = []
        def fake_observe(point, directory, **_kwargs):
            directory.mkdir(parents=True, exist_ok=False)
            (directory / 'original.jpg').write_bytes(b'image')
            seen.append(directory)
            if len(seen) == 1:
                (directory / 'observation.json').write_text('{"stage":"crop"}', encoding='utf-8')
                raise ObservationError('黄色箱子上方表盘不唯一或无法定位')
            return {'image_path':str(directory/'original.jpg'), 'status':'candidate_unverified'}
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)
            journal=patrol.RunJournal(directory, False, 'speech', None, {}, 'scene')
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('speech_cache.get_cached'), patch('d435_inspection.observe',side_effect=fake_observe),
                  patch('patrol.QwenOmni.from_environment',side_effect=AssertionError('unexpected cloud'))):
                observe,*_=patrol.dynamic_inspection_handlers(journal,True)
                with self.assertRaises(ObservationError) as caught:
                    observe('B')
                self.assertTrue(caught.exception.retryable_image)
                observe('B')
        self.assertEqual(seen[1], seen[0]/'attempt-2')

    def test_non_image_configuration_error_is_not_retryable(self):
        from d435_inspection import ObservationError
        def fake_observe(_point, directory, **_kwargs):
            directory.mkdir(parents=True, exist_ok=False)
            (directory/'observation.json').write_text('{"stage":"recognition"}', encoding='utf-8')
            raise ObservationError('当前地图或路线不匹配表盘参考配置')
        with tempfile.TemporaryDirectory() as root:
            journal=patrol.RunJournal(Path(root), False, 'speech', None, {}, 'scene')
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('speech_cache.get_cached'), patch('d435_inspection.observe',side_effect=fake_observe)):
                observe,*_=patrol.dynamic_inspection_handlers(journal,True)
                with self.assertRaises(ObservationError) as caught:
                    observe('B')
                self.assertFalse(caught.exception.retryable_image)

    def test_unexpected_crop_error_is_not_retryable(self):
        from d435_inspection import ObservationError
        def fake_observe(_point, directory, **_kwargs):
            directory.mkdir(parents=True, exist_ok=False)
            (directory/'observation.json').write_text('{"stage":"crop"}', encoding='utf-8')
            raise ObservationError('unexpected internal error')
        with tempfile.TemporaryDirectory() as root:
            journal=patrol.RunJournal(Path(root), False, 'speech', None, {}, 'scene')
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('speech_cache.get_cached'), patch('d435_inspection.observe',side_effect=fake_observe)):
                observe,*_=patrol.dynamic_inspection_handlers(journal,True)
                with self.assertRaises(ObservationError) as caught:
                    observe('B')
                self.assertFalse(caught.exception.retryable_image)

    def test_failed_observation_is_spoken_and_next_point_dispatched(self):
        def handlers(_journal, _live, **_kwargs):
            def observe(_point):
                raise MediaError("相机失败")
            def speak_fixed(_point, _key, request_id):
                return {"request_id": request_id, "status": "completed"}
            def speak_issue(_point, _reason, request_id):
                return {"request_id": request_id, "status": "completed"}
            return observe, speak_fixed, None, speak_issue, None
        with tempfile.TemporaryDirectory() as root, patch("patrol.RUNS", Path(root)), patch("patrol.dynamic_inspection_handlers", handlers), contextlib.redirect_stdout(io.StringIO()):
            patrol.run_patrol(args())
            (path,) = Path(root).glob("*/result.json")
            saved = json.loads(path.read_text())
            events = saved["events"]
        stages = [(e["stage"], e.get("point")) for e in events]
        self.assertIn(("observation_failed", "B"), stages)
        self.assertIn(("navigating", "C"), stages)
        self.assertIn(("completed", "E"), stages)

    def test_unverified_candidate_announces_model_source_before_status(self):
        def handlers(_journal, _live, **_kwargs):
            def observe(point):
                if point == "C":
                    return {"status": "scene", "checks_passed": True, "description": "黄色箱子。",
                            "image_path": str(patrol.SIMULATION_IMAGE)}
                return {"status": "candidate_unverified", "confirmed": False, "checks_passed": True,
                        "source": "qwen_estimate", "pressure_state": "normal",
                        "image_path": str(patrol.SIMULATION_IMAGE)}
            def speak(_point, key, request_id):
                return {"request_id": request_id, "status": "completed"}
            def speak_scene(_point, _text, request_id):
                return {"request_id": request_id, "status": "completed"}
            return observe, speak, speak_scene, None, None
        with tempfile.TemporaryDirectory() as root, patch("patrol.RUNS", Path(root)), patch("patrol.dynamic_inspection_handlers", handlers), contextlib.redirect_stdout(io.StringIO()):
            patrol.run_patrol(args(enable_c_scene=True))
            (path,) = Path(root).glob("*/result.json")
            saved = json.loads(path.read_text())
        events = [(e["stage"], e.get("point")) for e in saved["events"]]
        self.assertIn(("navigating", "C"), events)
        fixed = [(e.get("point"), e.get("phrase_key")) for e in saved["events"] if e["stage"] == "playing_fixed"]
        self.assertLess(fixed.index(("B", "model_estimate")), fixed.index(("B", "normal")))

    def test_live_fixed_demo_is_rejected_before_robot_connection(self):
        with self.assertRaisesRegex(patrol.PatrolError, "固定读数演示不再用于实机"):
            patrol.run_patrol(args(live=True, alarm_at_d=True, live_gauges=False))

    def test_cloud_is_not_used_until_c_and_b_d_are_offline(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            route = {"map_name": "map", "map_id": 0, "route_name": "route"}
            journal = patrol.RunJournal(directory, False, "speech", None, route, "scene")
            with (patch("d435_camera.color_device"), patch("patrol.check_aos_audio"),
                  patch("patrol.QwenOmni.from_environment", side_effect=MediaError("Arrearage")) as qwen,
                  patch("speech_cache.get_cached"), patch("d435_inspection.observe", return_value={}) as observe):
                get_observation, _, _, _, _ = patrol.dynamic_inspection_handlers(journal, True)
                get_observation("B")
                get_observation("D")
                qwen.assert_not_called()
                for call in observe.call_args_list:
                    self.assertIsNone(call.kwargs["client"])
                    self.assertEqual(call.kwargs["calibration_context"], route)
                with self.assertRaisesRegex(MediaError, "Arrearage"):
                    get_observation("C")

    def test_gauge_failures_use_single_local_audio_while_scene_remains_specific(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = patrol.RunJournal(directory, False, "speech", None, {}, "scene")
            with (patch("d435_camera.color_device"), patch("patrol.check_aos_audio"),
                  patch("speech_cache.get_cached", side_effect=lambda key: Path(key)),
                  patch("patrol.play_aos", return_value={"request_id":"id","status":"completed"}) as play):
                _, _, _, speak_issue, _ = patrol.dynamic_inspection_handlers(journal, True)
                for point in ("B", "D"):
                    for reason in ("表盘外观或刻度朝向与参考图不一致", "指针接近或重合", "黄色箱子无法定位"):
                        speak_issue(point, reason, "id")
                        self.assertEqual(play.call_args.args[0], Path("scene_failed"))
                    speak_issue(point, "相机取图失败", "id")
                    self.assertEqual(play.call_args.args[0], Path("camera_failed"))
                speak_issue("C", "千问网络超时", "id")
                self.assertEqual(play.call_args.args[0], Path("cloud_failed"))
                speak_issue("C", "画面看不清", "id")
                self.assertEqual(play.call_args.args[0], Path("scene_failed"))

    def test_scene_speech_uses_current_description_and_matching_receipt(self):
        class FakeQwen:
            def describe(self, _image, result, *, prompt):
                result.text = prompt.removeprefix("请只朗读以下文字，不要增加内容：")
                result.done, result.finish_reason = True, "stop"

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "observation_c").mkdir()
            journal = patrol.RunJournal(directory, False, "speech", None, {}, "scene")
            with (patch("d435_camera.color_device"), patch("patrol.check_aos_audio"),
                  patch("patrol.QwenOmni.from_environment", return_value=FakeQwen()),
                  patch("speech_cache.get_cached"),
                  patch("patrol.convert_audio", return_value=directory / "audio.wav"),
                  patch("patrol.check_wav"), patch("patrol.play_aos") as play):
                play.return_value = {"request_id": "same-id", "status": "completed"}
                _, _, speak, _, _ = patrol.dynamic_inspection_handlers(journal, True)
                text = "画面中有黄色箱子。"
                receipt = speak("C", text, "same-id")
                self.assertEqual(receipt["request_id"], "same-id")
                saved = json.loads((directory / "observation_c" / "speech" / "qwen.json").read_text())
                self.assertEqual(saved["description"], text)

    def test_speech_rejects_lost_decimal_point_before_playback(self):
        class FakeQwen:
            def describe(self, _image, result, *, prompt):
                result.text = prompt.removeprefix("请只朗读以下文字，不要增加内容：").replace("0.48", "048")
                result.done, result.finish_reason = True, "stop"

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "observation_c").mkdir()
            journal = patrol.RunJournal(directory, False, "speech", None, {}, "scene")
            with (patch("d435_camera.color_device"), patch("patrol.check_aos_audio"),
                  patch("patrol.QwenOmni.from_environment", return_value=FakeQwen()),
                  patch("speech_cache.get_cached"),
                  patch("patrol.convert_audio", return_value=directory / "audio.wav"),
                  patch("patrol.check_wav"), patch("patrol.play_aos") as play):
                _, _, speak, _, _ = patrol.dynamic_inspection_handlers(journal, True)
                with self.assertRaisesRegex(MediaError, "不一致"):
                    speak("C", "画面中的数字是0.48。", "same-id")
                play.assert_not_called()

    def test_scene_speech_retries_timeout_before_single_playback(self):
        class FakeQwen:
            calls = 0
            def describe(self, _image, result, *, prompt):
                self.calls += 1
                if self.calls == 1:
                    try:
                        raise TimeoutError('timed out')
                    except TimeoutError as exc:
                        raise MediaError('request timed out') from exc
                result.text = prompt.removeprefix('请只朗读以下文字，不要增加内容：')
                result.done, result.finish_reason = True, 'stop'

        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / 'observation_c').mkdir()
            journal = patrol.RunJournal(directory, False, 'speech', None, {}, 'scene')
            client = FakeQwen()
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('patrol.QwenOmni.from_environment', return_value=client),
                  patch('speech_cache.get_cached'), patch('patrol.convert_audio', return_value=directory/'audio.wav'),
                  patch('patrol.check_wav'), patch('patrol.play_aos', return_value={'request_id':'id','status':'completed'}) as play):
                _, _, speak, _, _ = patrol.dynamic_inspection_handlers(journal, True)
                speak('C', '画面中有黄色箱子。', 'id')
            self.assertEqual(client.calls, 2)
            play.assert_called_once()
            attempts = json.loads((directory/'observation_c'/'speech'/'attempts.json').read_text())
            self.assertTrue(attempts[0]['network_timeout'])
            self.assertIsNone(attempts[1]['error'])

    def test_scene_speech_does_not_retry_non_timeout(self):
        class FakeQwen:
            calls = 0
            def describe(self, *_args, **_kwargs):
                self.calls += 1
                raise MediaError('HTTP 401')
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / 'observation_c').mkdir()
            journal = patrol.RunJournal(directory, False, 'speech', None, {}, 'scene')
            client = FakeQwen()
            with (patch('d435_camera.color_device'), patch('patrol.check_aos_audio'),
                  patch('patrol.QwenOmni.from_environment', return_value=client),
                  patch('speech_cache.get_cached'), patch('patrol.play_aos') as play):
                _, _, speak, _, _ = patrol.dynamic_inspection_handlers(journal, True)
                with self.assertRaisesRegex(MediaError, 'HTTP 401'):
                    speak('C', '黄色箱子。', 'id')
            self.assertEqual(client.calls, 1)
            play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
