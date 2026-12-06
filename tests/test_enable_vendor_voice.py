"""No-motion checks for the audio-only startup recovery."""

import sys
import types
import unittest
from unittest.mock import Mock, patch

from enable_vendor_voice import enable_voice, voice_enabled


class AudioSwitchTests(unittest.TestCase):
    def test_voice_status_bit(self):
        self.assertFalse(voice_enabled(0))
        self.assertFalse(voice_enabled(2))
        self.assertTrue(voice_enabled(1))
        self.assertTrue(voice_enabled(3))

    def test_sends_only_audio_enable_and_waits_for_ack(self):
        class Message:
            def __init__(self):
                self.data = []

        node = Mock()
        publisher = Mock()
        publisher.get_subscription_count.return_value = 1
        node.create_publisher.return_value = publisher
        callback = {}
        node.create_subscription.side_effect = lambda _type, _topic, cb, _qos: callback.update(cb=cb)
        ros = types.ModuleType('rclpy')
        ros.init = Mock()
        ros.create_node = Mock(return_value=node)
        ros.shutdown = Mock()
        ros.spin_once = Mock(side_effect=lambda *_a, **_k: callback['cb'](types.SimpleNamespace(value=3)))
        drdds = types.ModuleType('drdds')
        drdds_msg = types.ModuleType('drdds.msg')
        drdds_msg.StdMsgInt32 = object
        std = types.ModuleType('std_msgs')
        std_msg = types.ModuleType('std_msgs.msg')
        std_msg.Float64MultiArray = Message
        with patch.dict(sys.modules, {'rclpy': ros, 'drdds': drdds, 'drdds.msg': drdds_msg,
                                     'std_msgs': std, 'std_msgs.msg': std_msg}):
            enable_voice(1)
        self.assertEqual(publisher.publish.call_args.args[0].data, [1.0, 1.0])
        self.assertEqual(node.create_publisher.call_args.args[1], '/AUDIO/CONFIG')
        self.assertEqual(node.create_subscription.call_args.args[1], '/AUDIO/CONFIG_STATUS')
        node.destroy_node.assert_called_once()
        ros.shutdown.assert_called_once()


if __name__ == '__main__':
    unittest.main()
