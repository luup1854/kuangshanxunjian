"""在 NOS 使用已获授权的 Microsoft Embedded Speech 音色。"""

# 微软离线语音适配：加载本机语音组件并生成播报。

from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4
import wave

from inspection_media import MediaError
from play_on_aos import play_wav


SDK_PATH = Path(__file__).resolve().with_name(".microsoft-speech-sdk")



# 查找并加载本机的微软语音 SDK。
def load_speech_sdk():
    sdk_path = str(SDK_PATH)
    if SDK_PATH.is_dir() and sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)
    try:
        import azure.cognitiveservices.speech as sdk
    except (ImportError, OSError) as exc:
        raise MediaError("无法加载 Microsoft Embedded Speech SDK。") from exc
    if not hasattr(sdk, "EmbeddedSpeechConfig"):
        raise MediaError("当前 Python 环境缺少 Microsoft Embedded Speech SDK。")
    return sdk



# 使用已安装的离线语音资源合成语音。
class MicrosoftOfflineSpeaker:
    def __init__(self, sdk, synthesizer):
        self.sdk = sdk
        self.synthesizer = synthesizer

    @classmethod
    def from_environment(cls):
        directory = os.environ.get("S10_MS_VOICE_DIR", "").strip()
        voice = os.environ.get("S10_MS_VOICE_NAME", "").strip()
        license_key = os.environ.get("EMBEDDED_SPEECH_MODEL_LICENSE", "").strip()
        if not directory or not voice or not license_key:
            raise MediaError("等待微软离线中文语音包、音色名称和授权。")
        if not Path(directory).is_dir():
            raise MediaError("S10_MS_VOICE_DIR 指向的微软离线语音目录不存在。")
        sdk = load_speech_sdk()
        try:
            config = sdk.EmbeddedSpeechConfig.from_path(directory)
            config.set_speech_synthesis_voice(voice, license_key)
            config.set_speech_synthesis_output_format(sdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
            synthesizer = sdk.SpeechSynthesizer(speech_config=config, audio_config=None)
        except (OSError, RuntimeError, ValueError) as exc:
            raise MediaError("微软离线音色初始化失败，请核对语音包、音色名称及授权。") from exc
        return cls(sdk, synthesizer)

    def play(self, text):
        try:
            result = self.synthesizer.speak_text_async(text).get()
            if result.reason != self.sdk.ResultReason.SynthesizingAudioCompleted:
                raise MediaError("微软离线语音生成失败，请核对音色和授权。")
            with wave.open(BytesIO(result.audio_data)) as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2) or not wav.getnframes():
                    raise MediaError("微软离线语音未返回有效的 16 kHz 单声道 WAV。")
        except (wave.Error, EOFError, OSError, RuntimeError, ValueError) as exc:
            raise MediaError("微软离线语音生成失败。") from exc

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "announcement.wav"
            output.write_bytes(result.audio_data)
            try:
                play_wav(output)
            except subprocess.TimeoutExpired as exc:
                raise MediaError("AOS 播放超时。") from exc
            except subprocess.CalledProcessError as exc:
                raise MediaError(f"AOS 播放未完成（退出码 {exc.returncode}），请检查 SSH 和机身声卡。") from exc
        return {"request_id": uuid4().hex, "status": "completed", "voice_provider": "microsoft_embedded"}
