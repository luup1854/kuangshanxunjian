"""Re-enable the vendor's audio input after boot; never control navigation."""

import argparse
import sys
import time


def voice_enabled(status):
    """The vendor documents bit zero as the Voice input switch."""
    return isinstance(status, int) and bool(status & 1)


def enable_voice(timeout):
    # ROS imports are delayed so an ordinary Python installation can import this
    # module without changing the environment or attempting device access.
    import rclpy
    from drdds.msg import StdMsgInt32
    from std_msgs.msg import Float64MultiArray

    rclpy.init(args=[])
    node = rclpy.create_node('s10_project_voice_boot_enable')
    state = {'acknowledged': False, 'published': False}

    def status_callback(msg):
        if state['published'] and voice_enabled(msg.value):
            state['acknowledged'] = True

    node.create_subscription(StdMsgInt32, '/AUDIO/CONFIG_STATUS', status_callback, 10)
    publisher = node.create_publisher(Float64MultiArray, '/AUDIO/CONFIG', 10)
    deadline = time.monotonic() + timeout
    next_publish = 0.0
    try:
        while time.monotonic() < deadline and not state['acknowledged']:
            now = time.monotonic()
            if publisher.get_subscription_count() and now >= next_publish:
                message = Float64MultiArray()
                message.data = [1.0, 1.0]  # Vendor Voice input switch = on.
                state['published'] = True
                publisher.publish(message)
                next_publish = now + 3.0
            rclpy.spin_once(node, timeout_sec=0.25)
        if not state['acknowledged']:
            raise RuntimeError('未收到原厂语音开启回执；音频服务可能尚未启动或通信异常。')
        print('原厂语音输入已开启（已收到状态回执）。', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args(argv)
    if not 1 <= args.timeout <= 120:
        parser.error('超时须为 1 到 120 秒。')
    try:
        enable_voice(args.timeout)
    except Exception as exc:
        print(f'原厂语音输入开启失败：{exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
