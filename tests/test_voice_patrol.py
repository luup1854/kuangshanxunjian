"""No-motion tests for the optional voice-triggered patrol entry point."""
import contextlib
import copy
import fcntl
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import patrol

PLAY_VOICE_ACKNOWLEDGEMENT = patrol.play_voice_acknowledgement


def args(**overrides):
    data = dict(live=True, nav_backend='nos', stop_at_b=False, alarm_at_d=False,
                live_gauges=True, paper_gauge_at_c=False, gate='speech', vision='scene',
                scene_provider='qwen', route='voice-route', verified_nav_values=False,
                nav_timeout=90, gauge_name='表', max_mpa=1, voice_trigger=True,
                enable_c_scene=False)
    data.update(overrides)
    return SimpleNamespace(**data)


def route():
    points = {name: {'x_m': index * 2., 'y_m': 0., 'z_m': 0., 'yaw_rad': 0., 'reverse': name == 'E'}
              for index, name in enumerate('ABCDE')}
    return {'map_name': 'test-map', 'map_id': 0, 'route_name': 'voice-route', 'points': points, 'frame': 'map'}


class VoicePatrolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.map_info = ('test-map', 0)
        self.original = route()
        self.patches = [patch('patrol.RUNS', self.root),
                        patch('patrol.active_map', return_value=self.map_info),
                        patch('patrol.RouteStore'),
                        patch('patrol.dynamic_inspection_handlers', return_value=(None,)*5),
                        patch('patrol.NosRobotClient.connect'),
                        patch('patrol.LiveRobot'),
                        patch('three_gauge_patrol.run_three_gauge_patrol'),
                        patch('gauge_cv_runtime.validate_c_calibration'),
                        patch('patrol.play_voice_acknowledgement'),
                        patch('speech_cache.get_cached', return_value=Path('voice-ack.wav'))]
        self.mocks = [p.start() for p in self.patches]
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        self.store = self.mocks[2].return_value
        self.store.select.side_effect = lambda *_a, **_kw: copy.deepcopy(self.original)
        self.connect = self.mocks[4]
        self.execute = self.mocks[6]
        self.stdout = io.StringIO()
        self.addCleanup(self.stdout.close)

    def call(self):
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(io.StringIO()):
            return patrol.run_patrol(args())

    def test_only_true_runs_once_and_rechecks_route_and_hardware(self):
        with patch('patrol.confirm_g12_voice') as voice:
            self.call()
        voice.assert_called_once_with(self.original)
        self.assertEqual(self.store.select.call_count, 2)
        self.assertEqual(self.mocks[3].call_count, 2)
        self.connect.assert_called_once_with(self.map_info)
        self.execute.assert_called_once()

    def test_false_or_listener_error_never_connects_robot(self):
        for outcome in (False, 1, RuntimeError('microphone EOF')):
            with self.subTest(outcome=outcome):
                self.connect.reset_mock()
                with patch('builtins.input', return_value='ARM'), \
                     patch('g12_voice.wait_for_g12', side_effect=outcome if isinstance(outcome, Exception) else None,
                           return_value=outcome), self.assertRaises(patrol.PatrolError):
                    self.call()
                self.connect.assert_not_called()
                self.execute.assert_not_called()

    def test_changed_map_after_trigger_refuses_before_connection(self):
        self.mocks[1].side_effect = [self.map_info, ('another-map', 0)]
        with patch('patrol.confirm_g12_voice'), self.assertRaisesRegex(patrol.PatrolError, '地图发生变化'):
            self.call()
        self.connect.assert_not_called()
        self.execute.assert_not_called()

    def test_changed_route_after_trigger_refuses_before_connection(self):
        changed = copy.deepcopy(self.original)
        changed['points']['B']['x_m'] += 1
        self.store.select.side_effect = [self.original, changed]
        with patch('patrol.confirm_g12_voice'), self.assertRaisesRegex(patrol.PatrolError, '路线发生变化'):
            self.call()
        self.connect.assert_not_called()
        self.execute.assert_not_called()

    def test_preflight_fails_after_trigger_before_connection(self):
        self.mocks[3].side_effect = [(None,)*5, patrol.MediaError('音频断开')]
        with patch('patrol.confirm_g12_voice'), self.assertRaisesRegex(patrol.MediaError, '音频断开'):
            self.call()
        self.connect.assert_not_called()
        self.execute.assert_not_called()

    def test_interrupt_releases_lock_and_does_not_connect(self):
        with patch('patrol.confirm_g12_voice', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.call()
        self.connect.assert_not_called()
        self.execute.assert_not_called()
        with (self.root/'.live.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)

    def test_lock_is_held_while_waiting_for_voice(self):
        def check_lock(_route):
            with (self.root/'.live.lock').open('a') as handle:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise patrol.PatrolError('未收到口令')

        with patch('patrol.confirm_g12_voice', side_effect=check_lock), self.assertRaises(patrol.PatrolError):
            self.call()
        self.connect.assert_not_called()

    def test_manual_start_still_requires_confirmation(self):
        with patch('builtins.input', return_value='NO'), contextlib.redirect_stdout(self.stdout):
            with self.assertRaisesRegex(patrol.PatrolError, '未收到实机启动确认'):
                patrol.run_patrol(args(voice_trigger=False))
        self.connect.assert_not_called()
        self.execute.assert_not_called()

    def test_live_flag_and_nos_are_required(self):
        for update in ({'live': False}, {'nav_backend': 'aos'}, {'live_gauges': False}):
            with self.subTest(update=update), self.assertRaises(patrol.PatrolError):
                patrol.run_patrol(args(**update))
            self.connect.assert_not_called()

    def test_g12_trigger_checks_route_and_acknowledges_before_navigation(self):
        order = []
        self.connect.side_effect = lambda *_a: (order.append('connect') or __import__('contextlib').nullcontext())
        with patch('patrol.confirm_g12_voice', side_effect=lambda *_a: order.append('g12')), \
             patch('patrol.play_voice_acknowledgement', side_effect=lambda *_a: order.append('ack')):
            with contextlib.redirect_stdout(self.stdout):
                patrol.run_patrol(args(voice_g12_a_key=True))
        self.assertEqual(order, ['g12', 'ack', 'connect'])
        self.execute.assert_called_once()
        self.assertEqual(self.mocks[3].call_count, 2)

    def test_g12_must_be_armed_and_failures_do_not_navigate(self):
        for outcome in (False, RuntimeError('G12 已断开')):
            with self.subTest(outcome=outcome), patch('builtins.input', return_value='ARM'), \
                 patch('g12_voice.wait_for_g12', side_effect=outcome if isinstance(outcome, Exception) else None,
                       return_value=outcome), self.assertRaises(patrol.PatrolError):
                with contextlib.redirect_stdout(self.stdout):
                    patrol.run_patrol(args(voice_g12_a_key=True))
            self.connect.assert_not_called()
            self.execute.assert_not_called()
        with patch('builtins.input', return_value='NO'), self.assertRaises(patrol.PatrolError):
            patrol.confirm_g12_voice(self.original)

    def test_g12_ack_failure_or_changed_route_does_not_navigate(self):
        with patch('patrol.confirm_g12_voice'), \
             patch('patrol.play_voice_acknowledgement', side_effect=patrol.MediaError('播报失败')), \
             self.assertRaises(patrol.MediaError), contextlib.redirect_stdout(self.stdout):
            patrol.run_patrol(args(voice_g12_a_key=True))
        self.connect.assert_not_called()
        self.execute.assert_not_called()
        self.mocks[1].side_effect = [self.map_info, ('different-map', 0)]
        with patch('patrol.confirm_g12_voice'), patch('patrol.play_voice_acknowledgement') as ack, \
             self.assertRaises(patrol.PatrolError), contextlib.redirect_stdout(self.stdout):
            patrol.run_patrol(args(voice_g12_a_key=True))
        ack.assert_not_called()
        self.connect.assert_not_called()

    def test_g12_option_requires_voice_trigger(self):
        with self.assertRaisesRegex(patrol.PatrolError, '需要同时启用'):
            patrol.run_patrol(args(voice_trigger=False, voice_g12_a_key=True))
        self.connect.assert_not_called()

    def test_g12_ack_plays_the_validated_cached_phrase(self):
        from unittest.mock import Mock
        journal = Mock()
        with patch('patrol.play_voice_acknowledgement', new=PLAY_VOICE_ACKNOWLEDGEMENT), \
             patch('patrol.play_recorded') as play:
            patrol.play_voice_acknowledgement(journal)
        self.mocks[-1].assert_called_once_with('voice_ack')
        play.assert_called_once_with(journal, Path('voice-ack.wav'), patrol.play_aos)


if __name__ == '__main__':
    unittest.main()
