"""Decode OpenAI streams. Only a terminal success may produce a structured result."""

from __future__ import annotations

from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass, field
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


@dataclass
class ProgramReply:
    text: str
    more: bool
    usage: dict[str, int]
    # Private Responses input for the next turn. Never copy to progress or the published manifest.
    items: list[dict[str, Any]] = field(default_factory=list)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return [item for item in self.items if item.get("type") == "function_call"]


def _capture_item(slot: dict, item: Any, *, final: bool) -> None:
    """Keep only replayable fields. A reasoning item's encrypted payload is final only on done."""
    kind = _field(item, "type")
    if kind == "function_call":
        slot["type"] = kind
        for key in ("name", "call_id", "id", "arguments", "status"):
            if value := _field(item, key):
                slot[key] = value
        if final and _field(item, "status") in ("incomplete", "failed"):
            raise StreamInterrupted("incomplete tool call")
        if final:
            slot.pop("status", None)
    elif kind == "message":
        slot["role"] = "assistant"
        if _field(item, "phase") in ("commentary", "final_answer"):
            slot["phase"] = _field(item, "phase")
        if text := _output_item(item):
            slot["content"] = text
    elif kind == "reasoning" and final and _field(item, "encrypted_content") and _field(item, "id"):
        slot.update(type=kind, id=_field(item, "id"), summary=[],
                    encrypted_content=_field(item, "encrypted_content"))


def _program_items(slots: dict[int, dict], pieces: dict[int, list[str]], response: Any) -> list[dict]:
    """Prefer the complete output array even when a proxy renumbers items after dropping reasoning."""
    streamed = []
    for i, part in sorted(slots.items()):
        if not part:
            continue
        if part.get("type") == "function_call":
            part.setdefault("arguments", "".join(pieces.get(i, [])))
        elif part.get("role") == "assistant":
            part.setdefault("content", "".join(pieces.get(i, [])))
        streamed.append(part)

    terminal = []
    for entry in _field(response, "output") or []:
        part = {}
        _capture_item(part, entry, final=True)
        if part:
            terminal.append(part)
    if not terminal:
        return streamed
    # A sparse terminal event can omit whole item types or the arguments supplied in deltas.
    calls = {item.get("call_id"): item for item in streamed if item.get("type") == "function_call"}
    for item in terminal:
        if item.get("type") == "function_call" and item.get("call_id") in calls:
            item.setdefault("arguments", calls[item["call_id"]].get("arguments", ""))
    kinds = {item.get("type", "message") for item in terminal}
    missing = [item for item in streamed if item.get("type", "message") not in kinds]
    return [*missing, *terminal]


async def read_program(stream: AsyncIterable, tick: Tick, *, tool_name: str | None = None) -> ProgramReply:
    """Commit text or tool calls only at a successful terminal event, regardless of stream fragmentation."""
    slots: dict[int, dict[str, Any]] = {}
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

            items, messages, call_ids = [], [], set()
            for part in _program_items(slots, pieces, response):
                if part.get("type") == "function_call":
                    call_id = part.get("call_id")
                    if (more or not tool_name or part.get("name") != tool_name or not isinstance(call_id, str)
                            or not call_id or call_id in call_ids or not isinstance(part.get("arguments"), str)
                            or not part["arguments"].strip() or "role" in part):
                        raise InvalidOutput("invalid or incomplete tool call")
                    call_ids.add(call_id)
                    part.pop("status", None)
                elif part.get("role") == "assistant":
                    if not part.get("content"):
                        continue
                    messages.append(part)
                items.append(part)
            if not messages and isinstance(response, dict) and response.get("output_text"):
                messages.append({"role": "assistant", "content": response["output_text"]})
                items.extend(messages)
            text = "".join(m["content"] for m in messages if m.get("phase") != "commentary")
            if not call_ids and not text.strip():
                raise InvalidOutput("missing program text")
            usage = _field(response, "usage")
            observed = {k: _field(usage, k) for k in ("input_tokens", "output_tokens")
                        if isinstance(_field(usage, k), int)}
            tick("lookup" if call_ids else "validating", 0)
            return ProgramReply(text, more, observed, items)

        if kind in ("response.output_item.added", "response.output_item.done"):
            _capture_item(slots.setdefault(index, {}), item, final=kind.endswith(".done"))
        if kind in ("response.function_call_arguments.delta", "response.function_call_arguments.done"):
            slot = slots.setdefault(index, {})
            slot["type"] = "function_call"
            if kind.endswith(".delta"):
                pieces.setdefault(index, []).append(_field(event, "delta") or "")
            elif args := _field(event, "arguments"):
                slot["arguments"] = args
            tick("lookup", 0)
        elif _field(item, "type") == "function_call":
            tick("lookup", 0)
        elif kind in ("response.output_text.delta", "response.output_text.done"):
            slot = slots.setdefault(index, {})
            slot["role"] = "assistant"
            delta = _field(event, "delta") or ""
            if kind.endswith(".delta"):
                pieces.setdefault(index, []).append(delta)
            elif text := _field(event, "text"):
                slot["content"] = text
            tick("generating", len(delta))
        elif "reasoning" in kind or _field(item, "type") == "reasoning":
            tick("reasoning", 0)
        else:
            tick("processing", 0)
    raise StreamInterrupted("EOF before terminal event")
