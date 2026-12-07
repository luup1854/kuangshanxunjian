"""在 NOS 用本地模型生成普通话，经 AOS 播放。"""

# 本地语音适配：将文字转换为音频，供旧流程使用。

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from inspection_media import MediaError, require_program, run_process
from play_on_aos import play_wav


INSTALLATION = Path(__file__).resolve().with_name(".offline-tts")
KOKORO_VOICES = {"zf_001": 3, "zf_006": 8, "zm_010": 59, "zm_020": 66}
OFFLINE_VOICES = (*KOKORO_VOICES, "melo")
DEFAULT_VOICE = "zf_001"
DEFAULT_SPEED = 0.85



# 使用本地语音资源生成播报音频。
class OfflineSpeaker:
    def __init__(self, sdk, engine, voice, speed):
        self.sdk = sdk
        self.engine = engine
        self.voice = voice
        self.speed = speed

    @classmethod
    def from_installation(cls, voice=DEFAULT_VOICE, speed=DEFAULT_SPEED, threads=4):
        require_program("ffmpeg")
        if voice not in OFFLINE_VOICES:
            raise MediaError(f"未知离线音色 {voice}。")
        provider = "melo" if voice == "melo" else "kokoro"
        model_path = INSTALLATION / provider
        common = ("model.int8.onnx", "tokens.txt")
        required = (*common, "lexicon.txt") if provider == "melo" else (
            *common, "voices.bin", "lexicon-us-en.txt", "lexicon-zh.txt",
        )
        rules = tuple(model_path / f"{name}{'-zh' if provider == 'kokoro' else ''}.fst"
                      for name in ("date", "phone", "number"))
        assets = tuple(model_path / name for name in required)
        if any(not path.is_file() for path in (*assets, *rules)):
            raise MediaError(f"NOS 上的 {provider} 离线语音模型尚未安装完整。")
        sdk_path = str(INSTALLATION / "sdk")
        if sdk_path not in sys.path:
            sys.path.insert(0, sdk_path)
        try:
            import sherpa_onnx as sdk
        except (ImportError, OSError) as exc:
            raise MediaError("无法加载 sherpa-onnx 离线语音运行库。") from exc
        try:
            files = {"model": str(model_path / "model.int8.onnx"), "tokens": str(model_path / "tokens.txt")}
            if provider == "melo":
                vits = sdk.OfflineTtsVitsModelConfig(**files, lexicon=str(model_path / "lexicon.txt"))
                model = sdk.OfflineTtsModelConfig(vits=vits, num_threads=threads, provider="cpu")
            else:
                lexicons = ",".join(str(model_path / name) for name in ("lexicon-us-en.txt", "lexicon-zh.txt"))
                kokoro = sdk.OfflineTtsKokoroModelConfig(
                    **files, voices=str(model_path / "voices.bin"), lexicon=lexicons,
                )
                model = sdk.OfflineTtsModelConfig(kokoro=kokoro, num_threads=threads, provider="cpu")
            config = sdk.OfflineTtsConfig(
                model=model,
                rule_fsts=",".join(map(str, rules)),
                max_num_sentences=2 if provider == "melo" else 1,
            )
            if not config.validate():
                raise MediaError(f"{provider} 离线音色配置校验失败。")
            engine = sdk.OfflineTts(config)
        except (RuntimeError, ValueError) as exc:
            raise MediaError(f"{provider} 离线语音初始化失败。") from exc
        return cls(sdk, engine, voice, speed)

    def synthesize_wav(self, text, output):
        try:
            spoken = text.replace("、", "，")
            audio = self.engine.generate(spoken, sid=KOKORO_VOICES.get(self.voice, 0), speed=self.speed)
        except RuntimeError as exc:
            raise MediaError(f"离线音色 {self.voice} 生成语音失败。") from exc
        if not len(audio.samples) or audio.sample_rate <= 0:
            raise MediaError("离线语音未生成可播放的音频。")

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "speech.wav"
            if not self.sdk.write_wave(str(source), audio.samples, audio.sample_rate):
                raise MediaError("无法保存生成的离线语音 WAV。")
            run_process([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(output),
            ], 15, "语音格式转换")

    def play(self, text):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "announcement.wav"
            self.synthesize_wav(text, output)
            try:
                play_wav(output)
            except subprocess.TimeoutExpired as exc:
                raise MediaError("AOS 播放超时。") from exc
            except subprocess.CalledProcessError as exc:
                raise MediaError(f"AOS 播放未完成（退出码 {exc.returncode}），请检查 SSH 连接和机身声卡。") from exc
        return {"request_id": uuid4().hex, "status": "completed", "voice": self.voice, "speed": self.speed,
                "voice_provider": "melo_offline" if self.voice == "melo" else "kokoro_offline"}



# 限制连续合成任务，管理本地语音运行资源。
class ThrottledOfflineSpeaker(OfflineSpeaker):
    """在限速的独立进程中合成，避免占满导航主机的 CPU 核心。"""

    def __init__(self, voice, speed):
        self.voice = voice
        self.speed = speed

    @classmethod
    def from_installation(cls, voice=DEFAULT_VOICE, speed=DEFAULT_SPEED):
        require_program("ffmpeg")
        require_program("systemd-run")
        if voice not in OFFLINE_VOICES:
            raise MediaError(f"未知离线音色 {voice}。")
        provider = "melo" if voice == "melo" else "kokoro"
        model = INSTALLATION / provider
        names = ("model.int8.onnx", "tokens.txt", "lexicon.txt") if provider == "melo" else (
            "model.int8.onnx", "tokens.txt", "voices.bin", "lexicon-us-en.txt", "lexicon-zh.txt",
        )
        rules = [f"{name}{'-zh' if provider == 'kokoro' else ''}.fst"
                 for name in ("date", "phone", "number")]
        if not (INSTALLATION / "sdk" / "sherpa_onnx").is_dir() or any(
            not (model / name).is_file() for name in (*names, *rules)
        ):
            raise MediaError(f"NOS 上的 {provider} 离线语音模型尚未安装完整。")
        run_process(["systemd-run", "--user", "--scope", "--quiet", "-p", "CPUQuota=35%", "/usr/bin/true"],
                    8, "语音限速前置检查")
        return cls(voice, speed)

    def synthesize_wav(self, text, output):
        command = ["systemd-run", "--user", "--scope", "--quiet", "-p", "CPUQuota=35%",
                   sys.executable, "-B", str(Path(__file__).resolve()), "--synthesize", str(output),
                   "--voice", self.voice, "--speed", str(self.speed)]
        run_process(command, 420, "限速语音合成", text.encode("utf-8"))



# 提供本地语音合成的命令行入口。
def main():
    parser = argparse.ArgumentParser(description="生成限速离线语音")
    parser.add_argument("--synthesize", required=True, type=Path)
    parser.add_argument("--voice", choices=OFFLINE_VOICES, default=DEFAULT_VOICE)
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    args = parser.parse_args()
    try:
        text = sys.stdin.read()
        if not text.strip():
            raise MediaError("播报文本为空。")
        speaker = OfflineSpeaker.from_installation(args.voice, args.speed, threads=1)
        speaker.synthesize_wav(text, args.synthesize)
    except (MediaError, OSError, ValueError) as error:
        print(f"语音合成失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
