"""Single creator, with visible source and GPU feedback checkpointed as one conversation."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ..llm_utils import invoke_program
from ..music_index import LOOKUP_TOOL, MusicIndex
from ..renderer import validate_show_program
from ..state import ShowProjectState
from ..whole_context import accompaniment

_FENCE = re.compile(r"^[ \t]*(?:```|~~~)[ \t]*(?:glsl|frag|fragment|c|cpp)?[ \t]*\r?\n(.*?)^[ \t]*(?:```|~~~)[ \t]*$",
                    re.IGNORECASE | re.DOTALL | re.MULTILINE)


def source_and_notes(text: str) -> tuple[str, str]:
    blocks = _FENCE.findall(text)
    source = "\n".join(blocks).strip() if blocks else text.strip()
    notes = _FENCE.sub("", text).strip() if blocks else ""
    return re.sub(r"^#version\s+330(?:\s+core)?[ \t]*\r?\n", "", source), notes


def program_show_node(state: ShowProjectState) -> dict[str, Any]:
    initial = state["song_input"]
    audio = accompaniment(state)
    if hashlib.sha256(audio.encode()).hexdigest() != initial["audio_sha256"]:
        raise RuntimeError("整曲伴奏在本次会话中发生变化，已停止以避免混用版本。")
    dialogue = state.get("dialogue", [])
    turn = state["context_info"].get("turns", 0) + 1
    indexed = bool(initial.get("index_sha256"))
    reply = invoke_program(
        initial["model"], initial["system"], initial["text"], audio, dialogue, effort=initial["effort"],
        lookup_tool=LOOKUP_TOOL if indexed else None, turn=turn,
    )
    info = {k: v for k, v in state["context_info"].items() if k not in ("input_tokens", "output_tokens")}
    info.update(turns=turn, **reply.usage)
    if turn == 1 and "input_tokens" in reply.usage:
        info["first_input_tokens"] = reply.usage["input_tokens"]
    if reply.calls:
        data = MusicIndex(state, expected_sha256=initial["index_sha256"])
        results = []
        for call in reply.calls:
            value = data.lookup(call["arguments"])
            payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            results.append({"type": "function_call_output", "call_id": call["call_id"], "output": payload})
            if "error" in value:
                info["lookup_errors"] += 1
            else:
                info["lookups"] += 1
                info["lookup_chars"] += len(payload)
        # Only completed tool exchanges become durable. Commentary alongside requests is never GLSL.
        return {
            "dialogue": [*dialogue, *reply.items, *results], "context_info": info, "lookup_pending": True,
            "logs": [f"[索引] 已返回 {len(results)} 条查询结果，继续整曲对话"],
        }
    text, more = reply.text, reply.more
    partial = state.get("partial_reply", "")
    previous = next((m.get("content") for m in reversed(dialogue)
                     if m.get("role") == "assistant" and m.get("phase") != "commentary"), None)
    if more and partial and previous == text:
        raise RuntimeError("模型续写重复了上一段输出，已停止，未发布不完整程序。")
    dialogue = [*dialogue, *reply.items]
    if more:
        dialogue.append({
            "role": "user",
            "content": "输出在长度边界中断。请紧接上一条最后一个字符续写同一份回答，系统将直接拼接，无需重发已有部分。",
        })
        return {
            "dialogue": dialogue, "partial_reply": partial + text, "context_info": info, "lookup_pending": False,
            "logs": [f"[整曲] 第 {turn} 轮达到单次输出上限，保留原对话续写"],
        }
    source, notes = source_and_notes(partial + text)
    program = {
        "source": source, "notes": notes, "model": initial["model"], "effort": initial["effort"],
        "repairs": len(state.get("rejected_programs", [])), "compiled": False,
    }
    if layout := state.get("downlight_layout"):
        program["downlight_layout"] = layout
    return {
        "whole_program": program,
        "context_info": info, "dialogue": dialogue, "partial_reply": "", "compile_feedback": "", "lookup_pending": False,
        "logs": [f"[整曲] 第 {turn} 轮收到完整回答，源码 {len(source)} 字符"],
    }


def compile_show_node(state: ShowProjectState) -> dict[str, Any]:
    program = state["whole_program"]
    ok, error = validate_show_program(program)
    if ok:
        return {
            "whole_program": {**program, "compiled": True}, "compile_feedback": "",
            "logs": ["[编译] 灯膜与 20 盏固定筒灯已通过 GPU 编译" if "downlight_layout" in program
                     else "[编译] 整曲 GLSL 已通过 GPU 编译"],
        }
    digest = hashlib.sha256(program["source"].strip().encode()).hexdigest()
    rejected = state.get("rejected_programs", [])
    if digest in rejected:
        raise RuntimeError("模型再次提交了同一份编译失败的源码，未生成播放文件。")
    feedback = f"这份程序未通过 GPU 技术校验。请根据以下诊断，在同一对话内提交修正后的完整源码。\n{error}"
    return {
        "rejected_programs": [*rejected, digest],
        "dialogue": [*state["dialogue"], {"role": "user", "content": feedback}],
        "compile_feedback": error,
        "logs": [f"[编译] 已将 GPU 诊断交回原对话，第 {len(rejected) + 1} 次修正"],
    }
