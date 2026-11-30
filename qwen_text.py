"""Image-to-text Qwen streaming client; never requests or generates audio."""

import base64
from dataclasses import dataclass, field
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import time
from urllib import error, request

from inspection_media import MAX_IMAGE_BYTES, MediaError, NoRedirect, atomic_write, check_jpeg, network_error_detail
from qwen_omni import MODEL

MAX_TEXT = 8192
MAX_EVENT_BYTES = 65536


@dataclass
class TextResponse:
    text: str = ""
    response_id: str | None = None
    finish_reason: str | None = None
    done: bool = False
    request_s: float | None = None
    image_path: str | None = None
    image_sha256: str | None = None
    image_bytes: bytes | None = field(default=None, repr=False)

    def save(self, directory):
        """Persist raw model text, including partial output on a failed stream."""
        directory = Path(directory)
        if self.image_bytes is not None:
            atomic_write(directory / "qwen-input.jpg", self.image_bytes)
        data = {"model": MODEL, "response_id": self.response_id, "text": self.text,
                "finish_reason": self.finish_reason, "stream_done": self.done,
                "request_s": self.request_s, "image_source": self.image_path,
                "saved_input": "qwen-input.jpg" if self.image_bytes is not None else None,
                "image_sha256": self.image_sha256}
        atomic_write(directory / "qwen-text.json", json.dumps(data, ensure_ascii=False, indent=2).encode())


def describe_image(client, image, prompt, result=None, *, json_object=False, timeout=12, total_timeout=120):
    """Image/text to text, returning only after stop and [DONE]; image may be None."""
    result = result if result is not None else TextResponse()
    if not isinstance(result, TextResponse) or result.text or result.done or result.image_bytes is not None:
        raise ValueError("千问文本响应对象必须为空")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("千问文本提示不能为空")
    content = []
    if image is not None:
        with Path(image).open("rb") as source:
            jpg = source.read(MAX_IMAGE_BYTES + 1)
        check_jpeg(jpg)
        result.image_path = str(Path(image).resolve())
        result.image_sha256 = hashlib.sha256(jpg).hexdigest()
        result.image_bytes = jpg
        url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    payload = {"model": MODEL, "stream": True, "modalities": ["text"],
               "messages": [{"role": "user", "content": content}]}
    if json_object:
        payload["response_format"] = {"type": "json_object"}
    req = request.Request(client.url, data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Authorization": "Bearer " + client.key,
                                   "Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST")
    handlers = [NoRedirect()]
    if client.proxy:
        handlers.append(request.ProxyHandler({"https": client.proxy}))
    started = time.monotonic()
    try:
        with request.build_opener(*handlers).open(req, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise MediaError("千问未返回文本 SSE 流。")
            while not result.done:
                if time.monotonic() - started >= total_timeout:
                    raise MediaError("千问文本响应超过总时限。")
                line = response.readline(MAX_EVENT_BYTES + 1)
                if time.monotonic() - started >= total_timeout:
                    raise MediaError("千问文本响应超过总时限。")
                if not line:
                    raise MediaError("千问文本流中断，未收到结束标记。")
                if len(line) > MAX_EVENT_BYTES:
                    raise MediaError("千问文本流事件过大。")
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    result.done = True
                    break
                try:
                    event = json.loads(raw)
                    if not isinstance(event, dict) or event.get("error") or event.get("code"):
                        raise ValueError("流事件错误")
                    rid = event.get("id")
                    if rid:
                        if result.response_id and rid != result.response_id:
                            raise ValueError("响应编号不一致")
                        result.response_id = rid
                    choices = event.get("choices", [])
                    if not isinstance(choices, list):
                        raise ValueError("候选格式错误")
                    for choice in choices:
                        if choice.get("index", 0) != 0:
                            raise ValueError("多个候选")
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or ""
                        if not isinstance(content, str):
                            raise ValueError("文本格式错误")
                        result.text += content
                        if len(result.text) > MAX_TEXT:
                            raise ValueError("文本过长")
                        finish = choice.get("finish_reason")
                        if finish is not None:
                            result.finish_reason = finish
                            if finish != "stop":
                                raise ValueError("生成未正常结束")
                except (AttributeError, TypeError, ValueError, KeyError) as exc:
                    raise MediaError("千问文本流内容无效。") from exc
        if result.finish_reason != "stop" or not result.text.strip():
            raise MediaError("千问未确认完整的文本结果。")
        return result
    except error.HTTPError as exc:
        try:
            payload = json.loads(exc.read(4096))
            code = (payload.get("error") or payload).get("code")
        except (AttributeError, ValueError, OSError, HTTPException):
            code = None
        if code == "Arrearage":
            raise MediaError("千问返回 Arrearage：账号可能欠费或状态异常，请检查账号余额和服务状态。") from exc
        if code == "AccessDenied.Unpurchased":
            raise MediaError("千问服务未开通，请检查密钥所属账号的服务权限。") from exc
        raise MediaError(f"千问文本请求返回 HTTP {exc.code}。") from exc
    except (error.URLError, OSError, HTTPException) as exc:
        raise MediaError(f"千问文本请求失败（{network_error_detail(exc)}）。") from exc
    finally:
        result.request_s = round(time.monotonic() - started, 3)


def check_service(client, result=None):
    """Check account/model access using text only, without audio or motion."""
    return describe_image(client, None, "请只回答：就绪。", result)
