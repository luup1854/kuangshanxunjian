"""Verified local cache for the finite set of patrol announcements.

No navigation, playback, or hardware access occurs here. Cache hits require no
cloud connection or credentials. Only complete audio with matching generated
text, a valid 16 kHz WAV, and matching metadata/digest can be used.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

from inspection_media import MediaError, atomic_write
from qwen_omni import MODEL, OmniResponse, QwenOmni, check_wav, convert_audio


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "audio_cache" / "fixed"
SPEECH_TEXTS = {
    "voice_ack": "能源小矿收到。",
    "start": "开始矿山巡检。",
    "identify": "开始识别。",
    "normal": "电接点压力表显示压力正常。",
    "abnormal": "电接点压力表压力异常。",
    "c_normal": "防爆电接点压力表显示压力正常。",
    "c_abnormal": "防爆电接点压力表压力异常。",
    "finish": "巡检完毕，准备返航。",
    "camera_failed": "相机取图失败。",
    "gauge_unclear": "表盘不清晰，无法识别。",
    "cloud_failed": "模型或网络请求失败。",
    "scene_failed": "画面识别失败。",
    "model_estimate": "模型判断。",
}


def _text_key(text):
    """Ignore spacing and sentence punctuation while preserving decimal points."""
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)
    return re.sub(r"[\s，。,！!：:、；;]", "", text)


def get_cached(key, cache_dir=DEFAULT_CACHE_DIR, *, voice=None):
    """Return a valid cache path or raise; no network access is performed."""
    if key not in SPEECH_TEXTS:
        raise MediaError("未知固定播报类型。")
    root = Path(cache_dir)
    wav = root / f"{key}.wav"
    metadata = root / f"{key}.json"
    try:
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("version") != 1
                or record.get("key") != key or record.get("text") != SPEECH_TEXTS[key]
                or record.get("model") != MODEL or not isinstance(record.get("voice"), str)
                or not record["voice"] or (voice is not None and record["voice"] != voice)):
            raise ValueError("元数据不匹配")
        check_wav(wav, 16000)
        digest = hashlib.sha256(wav.read_bytes()).hexdigest()
        if digest != record.get("sha256"):
            raise ValueError("文件校验失败")
    except (OSError, ValueError, TypeError, KeyError, MediaError) as exc:
        raise MediaError(f"固定语音 {key} 不存在或校验失败，请重新生成。") from exc
    return wav


def ensure_phrase(key, cache_dir=DEFAULT_CACHE_DIR, *, client=None):
    """Reuse a valid cache, otherwise generate and validate a new announcement."""
    if key not in SPEECH_TEXTS:
        raise MediaError("未知固定播报类型。")
    desired_voice = client.voice if client is not None else None
    try:
        return get_cached(key, cache_dir, voice=desired_voice)
    except MediaError:
        pass

    client = client or QwenOmni.from_environment()
    root = Path(cache_dir)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".speech-", dir=root) as temp:
        staging = Path(temp)
        result = OmniResponse()
        client.describe(None, result, prompt="请只朗读以下文字，不要增加内容：" + SPEECH_TEXTS[key])
        if (not result.done or result.finish_reason != "stop" or not result.audio_chunks
                or _text_key(result.description) != _text_key(SPEECH_TEXTS[key])):
            raise MediaError(f"固定语音 {key} 未完整返回或文字不匹配，未缓存。")
        rendered = convert_audio(result, staging)
        check_wav(rendered, 16000)
        data = rendered.read_bytes()
        record = {"version": 1, "key": key, "text": SPEECH_TEXTS[key],
                  "model": MODEL, "voice": client.voice,
                  "sha256": hashlib.sha256(data).hexdigest()}
        # If interrupted between these writes, the digest check rejects a
        # mismatched WAV/manifest pair rather than playing the wrong clip.
        atomic_write(root / f"{key}.wav", data)
        atomic_write(root / f"{key}.json", (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())
    return get_cached(key, root, voice=client.voice)


def ensure_all(cache_dir=DEFAULT_CACHE_DIR, *, client=None):
    """Return all cache paths, generating only missing or invalid clips."""
    return {key: ensure_phrase(key, cache_dir, client=client) for key in SPEECH_TEXTS}


def main():
    parser = argparse.ArgumentParser(description="生成或检查固定巡检语音；不会播放或驱动机器狗。")
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    try:
        files = ensure_all(args.cache_dir) if args.action == "prepare" else {
            key: get_cached(key, args.cache_dir) for key in SPEECH_TEXTS}
    except MediaError as exc:
        parser.exit(1, f"固定语音错误：{exc}\n")
    for key, path in files.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
