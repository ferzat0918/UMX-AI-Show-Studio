"""Stream validated model results to the graph without exposing any partial content."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

try:
    import httpx2 as httpx  # Transport used by the Studio OpenAI 3.x SDK.
except ImportError:
    import httpx
from langgraph.config import get_stream_writer
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI, Timeout
from pydantic import BaseModel, ValidationError

from .config import (
    ENABLE_NATIVE_AUDIO_CONTEXT,
    LITELLM_API_KEY,
    LITELLM_BASE_URL,
    REASONING_EFFORT,
)
from .model_stream import ContextExceeded, InvalidOutput, ProgramReply, StreamInterrupted, read_chat, read_program, read_responses

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
_LLM_SEMAPHORE = threading.Semaphore(3)
_TOOL = "submit_structured_output"


def _extract_json_object(text: str) -> str:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        return m.group(1)
    start, end = s.find("{"), s.rfind("}")
    return s[start:end + 1] if 0 <= start < end else s


def _is_responses_model(model_name: str) -> bool:
    name = model_name.strip().lower()
    return name.startswith("gpt-") or name in ("umx-codex", "umx-auto")


def _supports_native_audio(model_name: str) -> bool:
    return ENABLE_NATIVE_AUDIO_CONTEXT and "6.3-astra" in model_name.lower()


class _Progress:
    """Send only counters and an observed phase. Never send audio, prompts or model text."""

    def __init__(self, section_id: str, timeout: float, deadline: float | None):
        try:
            self.write: Callable = get_stream_writer()
        except RuntimeError:  # Unit tests and standalone node calls outside LangGraph.
            self.write = lambda _: None
        self.data = {
            "type": "model", "section_id": section_id, "attempt": 0,
            "idle_timeout_sec": timeout, "deadline_sec": deadline,
        }

    def start(self, model: str, mode: str, effort: str | None, reason: str) -> None:
        self.data.update(
            model=model, mode=mode, effort=effort, phase="waiting", reason=reason,
            attempt=self.data["attempt"] + 1, started_at=time.time(),
            events=0, output_chars=0, last_event_at=None,
        )
        self.send()

    def send(self) -> None:
        self.last_sent = time.monotonic()
        self.write(self.data.copy())

    def tick(self, phase: str, added: int) -> None:
        old = self.data["phase"]
        if phase == "processing" and old in ("reasoning", "generating", "lookup"):
            phase = old
        self.data.update(
            events=self.data["events"] + 1, last_event_at=time.time(),
            output_chars=self.data["output_chars"] + added, phase=phase,
        )
        if phase != old or time.monotonic() - self.last_sent >= 1:
            self.send()

    def finish(self, phase: str, reason: str = "") -> None:
        self.data.update(phase=phase, reason=reason)
        self.send()


def _request(
    model: str, schema: type[T], mode: str, system_prompt: str, user_content: str,
    temperature: float, effort: str | None, audio: list[dict[str, str]] | None,
) -> dict:
    responses = _is_responses_model(model)
    params: dict[str, Any] = {"model": model, "stream": True}
    spec = schema.model_json_schema()
    if mode == "tool":
        tool = {"name": _TOOL, "description": f"Return validated {schema.__name__}", "parameters": spec}
        if responses:
            params["tools"] = [{"type": "function", **tool}]
            params["tool_choice"] = {"type": "function", "name": _TOOL}
        else:
            params["tools"] = [{"type": "function", "function": tool}]
            params["tool_choice"] = {"type": "function", "function": {"name": _TOOL}}
    else:
        system_prompt += (
            "\n\nReply with ONLY one raw JSON object (no markdown), strictly following this JSON Schema:\n"
            + json.dumps(spec, ensure_ascii=False)
        )
    content: Any = user_content
    if responses:
        content = []
        if _supports_native_audio(model):
            for attachment in audio or []:
                if url := attachment.get("data_url"):
                    label = attachment.get("label", "SOURCE AUDIO")
                    content.append({"type": "input_text", "text": f"[ATTACHED SOURCE AUDIO — {label}]"})
                    content.append({"type": "input_audio", "audio_url": url})
        content.append({"type": "input_text", "text": user_content})
        if effort:
            params["reasoning"] = {"effort": effort}
    else:
        params["temperature"] = temperature
    params["input" if responses else "messages"] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    return params


async def _receive(client: AsyncOpenAI, params: dict, progress: _Progress, deadline: float | None):
    # httpx resets its read timeout on each network read. An independent
    # monotonic deadline also cancels a stuck director that only sends pings.
    responses = "input" in params
    endpoint = client.responses if responses else client.chat.completions
    reader = read_responses if responses else read_chat
    async with asyncio.timeout(deadline):
        async with await endpoint.create(**params) as stream:
            return await reader(stream, progress.tick)


def _failure(exc: Exception) -> tuple[str, str]:
    """Return a safe UI message and the *only* appropriate fallback."""
    if isinstance(exc, (TimeoutError, APITimeoutError, httpx.TimeoutException)):
        return ("达到单次请求时限" if isinstance(exc, TimeoutError) else "等待模型数据超时", "next")
    if isinstance(exc, (ValidationError, InvalidOutput)):
        return "返回格式未通过校验", "json"
    if isinstance(exc, APIStatusError):
        code = exc.status_code
        action = "json" if code in (400, 422) else "retry" if code in (408, 429) or code >= 500 else "next"
        return f"网关 HTTP {code}", action
    if isinstance(exc, (APIConnectionError, httpx.TransportError, StreamInterrupted)):
        return "连接中断或响应未完成", "retry"
    return "模型接口返回错误", "next"


async def _invoke_streaming(
    model_name: str, schema: type[T], system_prompt: str, user_content: str, temperature: float,
    timeout: float, fallback_model: str, reasoning_effort: str | None,
    audio_attachments: list[dict[str, str]] | None, deadline: float | None, progress: _Progress,
) -> T:
    models = dict.fromkeys(m for m in (model_name, fallback_model, "umx-agent-chat") if m)
    reason = ""
    # No opaque SDK replays. One retry for an interrupted connection. Only a
    # schema/tool error warrants switching formats. Don't replay a timed-out score.
    async with AsyncOpenAI(
        base_url=LITELLM_BASE_URL, api_key=LITELLM_API_KEY, max_retries=0,
        timeout=Timeout(timeout, connect=min(timeout, 20), write=min(timeout, 90)),
    ) as client:
        for model in models:
            mode, retried = "tool", False
            effort = reasoning_effort if _is_responses_model(model) else None
            while True:
                params = _request(
                    model, schema, mode, system_prompt, user_content, temperature, effort,
                    audio_attachments if model == model_name else None,
                )
                progress.start(model, mode, effort, reason)
                try:
                    result = await _receive(client, params, progress, deadline)
                    if isinstance(result, dict):
                        value = schema.model_validate(result)
                    else:
                        value = schema.model_validate_json(_extract_json_object(result))
                    progress.finish("done")
                    return value
                except (APIError, httpx.HTTPError, TimeoutError, StreamInterrupted,
                        ValidationError, InvalidOutput) as exc:
                    reason, action = _failure(exc)
                    logger.warning("Model %s %s attempt %d: %s", model, mode, progress.data["attempt"], reason)
                    progress.finish("interrupted", reason)
                    if action == "json" and mode == "tool":
                        mode = "json"
                    elif action == "retry" and not retried:
                        retried = True
                        await asyncio.sleep(2)
                    else:
                        break
    raise RuntimeError(f"所有模型均未生成完整的 {schema.__name__}，最后一次失败原因是{reason}")


def invoke_structured(
    model_name: str,
    schema: type[T],
    system_prompt: str,
    user_content: str,
    temperature: float = 0.3,
    timeout: float = 360,
    fallback_model: str = "gpt-6.2-astra",
    reasoning_effort: str | None = REASONING_EFFORT,
    audio_attachments: list[dict[str, str]] | None = None,
    *,
    section_id: str = "",
    deadline: float | None = None,
) -> T:
    """Synchronous graph node entry. Time spent queued is not part of an API attempt."""
    with _LLM_SEMAPHORE:
        progress = _Progress(section_id, timeout, deadline)
        return asyncio.run(_invoke_streaming(
            model_name, schema, system_prompt, user_content, temperature, timeout, fallback_model,
            reasoning_effort, audio_attachments, deadline, progress,
        ))


async def _program_turn(
    params: dict[str, Any], progress: _Progress, idle_timeout: float,
) -> ProgramReply:
    # No absolute deadline: the read timeout resets whenever the gateway sends data.
    async with AsyncOpenAI(
        base_url=LITELLM_BASE_URL, api_key=LITELLM_API_KEY, max_retries=0,
        timeout=Timeout(idle_timeout, connect=20.0, write=120.0),
    ) as client:
        async with await client.responses.create(**params) as stream:
            tool_name = params["tools"][0]["name"] if params.get("tools") else None
            return await read_program(stream, progress.tick, tool_name=tool_name)


def invoke_program(
    model: str, system: str, text: str, audio_url: str, history: list[dict[str, Any]],
    *, idle_timeout: float = 3600, effort: str = REASONING_EFFORT,
    lookup_tool: dict[str, Any] | None = None, turn: int = 1,
) -> ProgramReply:
    """Replay a single local conversation through the stateless gateway, never a reduced fallback."""
    content = []
    if audio_url:
        content.append({"type": "input_audio", "audio_url": audio_url})
    content.append({"type": "input_text", "text": text})
    params = {
        "model": model, "stream": True, "store": False,
        "reasoning": {"effort": effort},
        "input": [{"role": "system", "content": system}, {"role": "user", "content": content}, *history],
    }
    if lookup_tool:
        params.update(tools=[lookup_tool], tool_choice="auto")
    with _LLM_SEMAPHORE:
        progress = _Progress("", idle_timeout, None)
        progress.data["turn"] = turn
        progress.start(model, "whole_song", effort, "")
        try:
            reply = asyncio.run(_program_turn(params, progress, idle_timeout))
        except (APIError, httpx.HTTPError, TimeoutError, StreamInterrupted, InvalidOutput) as exc:
            code = getattr(exc, "code", "")
            if isinstance(exc, ContextExceeded) or code in ("context_length_exceeded", "input_too_long"):
                reason = "整曲资料已超过当前模型的上下文容量"
            elif (isinstance(exc, APIStatusError) and exc.status_code == 413) or code in (
                "request_too_large", "string_above_max_length",
            ):
                reason = "整曲请求超过网关允许的请求大小"
            elif isinstance(exc, InvalidOutput):
                reason = "模型没有返回完整程序或有效的器乐查询"
            else:
                reason = _failure(exc)[0]
            progress.finish("interrupted", reason)
            raise RuntimeError(f"整曲编程中断，{reason}。没有删减资料或切换模型。") from None
        progress.data.update(reply.usage, output_chars=len(reply.text), continuing=reply.more, lookups=len(reply.calls))
        progress.finish("done")
        return reply
