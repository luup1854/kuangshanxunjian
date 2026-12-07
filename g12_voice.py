"""通过加密连接接收已配对 G12 的录音，等待手柄按键和巡检口令。"""

# G12 语音入口：等待手柄 A 键、接收录音并验证设备。

import argparse
from contextlib import contextmanager
from http.server import HTTPServer
from pathlib import Path
import secrets
import ssl
import subprocess
import time

from g12_audio import AudioHandler, MAX_BYTES, decode_audio, make_recognizer, transcribe, is_start_transcript


ADDRESS = ('10.21.33.106', 18766)
TLS_DIR = Path.home() / '.local/state/s10-g12-voice'
A_KEY = 'G12_KEY_A'
RECORD_WINDOW = 15



# 订阅原厂手柄按键消息，等待 G12 实体 A 键。
@contextmanager
def gamepad_input(on_key):
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    context = Context()
    rclpy.init(args=[], context=context)
    node = rclpy.create_node('s10_g12_mic_key', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        subscription = node.create_subscription(String, '/GAMEPAD_KEY', lambda msg: on_key(msg.data), qos)
        deadline = time.monotonic() + 6
        while subscription.get_publisher_count() == 0 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.2)
        if subscription.get_publisher_count() == 0:
            raise RuntimeError('未发现 /GAMEPAD_KEY 手柄发布端。')
        yield lambda: executor.spin_once(timeout_sec=0)
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()



# 校验已配对设备并接收 G12 录音。
class PairedAudioHandler(AudioHandler):
    # 处理手柄对录音窗口状态的查询。
    def do_GET(self):
        server = self.server
        if self.path == '/ready':
            if not self.verify_device():
                return
            server.last_poll = time.monotonic()
            self.send_json(200, record=server.active_record())
            return
        self.send_json(404, error='请使用 G12 巡检录音应用。')

    # 检查请求是否来自已配对的 G12 应用。
    def verify_device(self):
        authenticated = secrets.compare_digest(self.headers.get('X-G12-Device', '').encode(),
                                               self.server.device_key)
        if not authenticated:
            self.send_json(403, error='当前应用未获授权，请安装这台机器狗提供的新版 APK。')
        return authenticated

    # 接收录音并返回识别结果。
    def do_POST(self):
        server = self.server
        if self.path != '/audio':
            self.send_json(404, error='录音接口不存在。')
            return
        if server.consumed:
            self.send_json(403, error='本次配对已结束，请重新进入巡检待命。')
            return
        if not self.verify_device():
            return
        active = server.active_record()
        if not active or not secrets.compare_digest(self.headers.get('X-G12-Record', '').encode(), active.encode()):
            self.send_json(409, error='本次录音窗口已关闭，请重新按 A。')
            return
        server.record_id = None
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BYTES:
                raise ValueError('录音长度无效。')
            payload = self.rfile.read(length)
            if len(payload) != length:
                raise ValueError('录音传输不完整。')
            transcript = transcribe(decode_audio(payload), server.recognizer)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            self.send_json(400, error=str(error))
            return
        finally:
            server.key_enabled_after = time.monotonic() + .3
        matched = is_start_transcript(transcript)
        print(f'G12 整句转写：{transcript or "（空）"}，匹配：{matched}', flush=True)
        server.consumed = matched and not server.test_mode
        self.send_json(200, transcript=transcript, matched=matched, test_mode=server.test_mode)



# 保存当前录音窗口与语音识别所需状态。
class G12Server(HTTPServer):
    def __init__(self):
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls.minimum_version = ssl.TLSVersion.TLSv1_2
        self.tls.load_cert_chain(TLS_DIR / 'server.pem', TLS_DIR / 'server.key')
        super().__init__(ADDRESS, PairedAudioHandler)

    # 返回当前有效的录音窗口标识。
    def active_record(self):
        if self.record_id and time.monotonic() < self.record_until:
            return self.record_id
        return None

    # 收到 A 键后开启一次录音窗口。
    def on_gamepad_key(self, key):
        if (key != A_KEY or not self.ready or self.consumed or self.active_record()
                or time.monotonic() < self.key_enabled_after):
            return
        if time.monotonic() - self.last_poll > 3:
            print('已收到 A 键，请先在 G12 前台打开「巡检录音」。', flush=True)
            return
        self.record_id = secrets.token_hex(16)
        self.record_until = time.monotonic() + RECORD_WINDOW
        print('已收到 A 键，G12 录音窗口已打开。', flush=True)

    def get_request(self):
        socket, address = super().get_request()
        try:
            return self.tls.wrap_socket(socket, server_side=True, do_handshake_on_connect=False), address
        except OSError:
            socket.close()
            raise



# 等待按键和完整口令，识别匹配后才返回成功。
def wait_for_g12(*, test_mode=False, wait_minutes=15, a_key=True):
    if not a_key:
        raise ValueError('G12 仅支持按 A 键录音。')
    with G12Server() as server:
        server.recognizer = make_recognizer()
        server.test_mode = test_mode
        server.consumed = False
        server.ready = False
        server.record_id = None
        server.record_until = server.last_poll = server.key_enabled_after = 0.
        server.timeout = .15
        server.device_key = (TLS_DIR / 'g12_device.key').read_bytes().strip()
        if len(server.device_key) != 64:
            raise RuntimeError('G12 应用密钥格式错误。')
        with gamepad_input(server.on_gamepad_key) as spin:
            server.ready = True
            deadline = time.monotonic() + 60 * wait_minutes
            print(f'G12 A 键待命 {wait_minutes} 分钟。打开 G12 应用，等待就绪后按 A。', flush=True)
            while not server.consumed and time.monotonic() < deadline:
                spin()
                server.handle_request()
        return server.consumed



# 提供独立的 G12 语音监听测试入口。
def main():
    parser = argparse.ArgumentParser(description='静止测试 G12 新版应用和本机语音识别。')
    parser.add_argument('--wait-minutes', type=int, default=15)
    parser.add_argument('--a-key', action='store_true', help='兼容旧命令：用实体 A 键打开 G12 录音')
    args = parser.parse_args()
    if args.wait_minutes < 1:
        parser.error('--wait-minutes 至少为 1')
    try:
        wait_for_g12(test_mode=True, wait_minutes=args.wait_minutes)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f'G12 待命失败：{error}\n')


if __name__ == '__main__':
    main()
