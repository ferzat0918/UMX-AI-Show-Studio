"""Decode OpenAI streams. Only a terminal success may produce a structured result."""

from __future__ import annotations

from collections.abc import AsyncIterable, Callable
from typing import Any

Tick = Callable[[str, int], None]


class StreamInterrupted(Exception):
    """A request ended without a successful terminal event."""


class InvalidOutput(Exception):
    """A complete response did not contain the requested structured output."""


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _output_item(item: Any) -> str | dict | None:
    kind = _field(item, "type")
    if kind == "function_call" and _field(item, "name") == "submit_structured_output":
        return _field(item, "arguments")
    if kind == "message":
        return "".join(
            _field(part, "text") or "" for part in _field(item, "content") or []
            if _field(part, "type") == "output_text"
        )
    return None


async def read_responses(stream: AsyncIterable, tick: Tick) -> str | dict:
    # Some gateways omit output from response.completed. Keep the indexed
    # final items and deltas, but never accept those on their own after EOF.
    finished: dict[int, str | dict] = {}
    pieces: dict[int, list[str]] = {}
    for_tool: set[int] = set()
    async for event in stream:
        kind = _field(event, "type", "")
        index = _field(event, "output_index", 0) or 0
        item = _field(event, "item")
        item_type = _field(item, "type")
        if kind in ("response.failed", "response.incomplete", "error"):
            raise StreamInterrupted(kind)
        if kind == "response.completed":
            response = _field(event, "response")
            if (not response or _field(response, "error") or
                    _field(response, "status") not in (None, "completed")):
                raise StreamInterrupted("invalid terminal status")
            tick("validating", 0)
            for entry in _field(response, "output") or []:
                if result := _output_item(entry):
                    return result
            if text := _field(response, "output_text"):
                return text
            for i in sorted(finished.keys() | pieces.keys(), key=lambda k: (k not in for_tool, k)):
                if result := finished.get(i) or "".join(pieces.get(i, [])):
                    return result
            raise InvalidOutput("missing output")
        if item_type == "function_call":
            if _field(item, "name") != "submit_structured_output":
                raise InvalidOutput("unexpected tool")
            for_tool.add(index)
        if kind in ("response.function_call_arguments.delta", "response.output_text.delta"):
            delta = _field(event, "delta") or ""
            pieces.setdefault(index, []).append(delta)
            tick("generating", len(delta))
        elif kind == "response.output_item.done" or kind in (
            "response.function_call_arguments.done", "response.output_text.done"
        ):
            result = _output_item(item) or _field(event, "arguments") or _field(event, "text")
            if result:
                finished[index] = result
            tick("generating" if result else "processing", 0)
        elif "reasoning" in kind or item_type == "reasoning":
            tick("reasoning", 0)
        else:
            tick("processing", 0)
    raise StreamInterrupted("EOF before response.completed")


async def read_chat(stream: AsyncIterable, tick: Tick) -> str:
    """Chat Completions fallback, including split tool arguments."""
    text: list[str] = []
    arguments: list[str] = []
    name: list[str] = []
    async for chunk in stream:
        choices = _field(chunk, "choices") or []
        if not choices:
            tick("processing", 0)
            continue
        choice = choices[0]
        delta = _field(choice, "delta")
        content = _field(delta, "content") or ""
        text.append(content)
        size = len(content)
        for tool in _field(delta, "tool_calls") or []:
            if _field(tool, "index", 0) != 0:
                raise InvalidOutput("unexpected second tool")
            function = _field(tool, "function")
            name.append(_field(function, "name") or "")
            part = _field(function, "arguments") or ""
            arguments.append(part)
            size += len(part)
        tick("generating" if size else "processing", size)
        finish = _field(choice, "finish_reason")
        if finish:
            if finish not in ("stop", "tool_calls"):
                raise StreamInterrupted("unexpected chat finish reason")
            if "".join(name) not in ("", "submit_structured_output"):
                raise InvalidOutput("unexpected tool")
            result = "".join(arguments) or "".join(text)
            if not result.strip():
                raise InvalidOutput("missing output")
            return result
    raise StreamInterrupted("EOF before chat finish")


class ContextExceeded(StreamInterrupted):
    """The provider explicitly rejected the complete context."""


def _text_parts(response: Any, finished: dict[int, str], pieces: dict[int, list[str]]) -> str:
    messages = [_output_item(item) for item in _field(response, "output") or []
                if _field(item, "type") == "message"]
    if any(messages):
        return "".join(text for text in messages if text)
    # Some proxies omit output altogether. The SDK's output_text property assumes a list.
    raw_text = response.get("output_text") if isinstance(response, dict) else None
    return raw_text or "".join(
        finished.get(i) or "".join(pieces.get(i, [])) for i in sorted(finished.keys() | pieces.keys())
    )


async def read_program(stream: AsyncIterable, tick: Tick) -> tuple[str, bool, dict[str, int]]:
    """Read only visible message text. Incomplete output can *only* continue on an explicit length stop."""
    finished: dict[int, str] = {}
    pieces: dict[int, list[str]] = {}
    async for event in stream:
        kind = _field(event, "type", "")
        index = _field(event, "output_index", 0) or 0
        item = _field(event, "item")
        response = _field(event, "response")
        error = _field(response, "error") or _field(event, "error")
        if _field(error, "code") == "context_length_exceeded" or _field(event, "code") == "context_length_exceeded":
            raise ContextExceeded()
        if kind in ("response.failed", "error") or error:
            raise StreamInterrupted(kind)
        if kind in ("response.completed", "response.incomplete"):
            status = _field(response, "status")
            more = kind == "response.incomplete"
            if more:
                reason = _field(_field(response, "incomplete_details"), "reason")
                if reason != "max_output_tokens" or status not in ("incomplete", None):
                    raise StreamInterrupted("provider did not finish")
            elif not response or status not in (None, "completed"):
                raise StreamInterrupted("invalid terminal status")
            text = _text_parts(response, finished, pieces)
            if not text.strip():
                raise InvalidOutput("missing program text")
            usage = _field(response, "usage")
            observed = {k: _field(usage, k) for k in ("input_tokens", "output_tokens")
                        if isinstance(_field(usage, k), int)}
            tick("validating", 0)
            return text, more, observed
        if kind == "response.output_text.delta":
            delta = _field(event, "delta") or ""
            pieces.setdefault(index, []).append(delta)
            tick("generating", len(delta))
        elif kind in ("response.output_item.done", "response.output_text.done"):
            value = _output_item(item) if _field(item, "type") == "message" else _field(event, "text")
            if value:
                finished[index] = value
            tick("generating" if value else "processing", 0)
        elif "reasoning" in kind or _field(item, "type") == "reasoning":
            tick("reasoning", 0)
        else:
            tick("processing", 0)
    raise StreamInterrupted("EOF before terminal event")
