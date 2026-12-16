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
