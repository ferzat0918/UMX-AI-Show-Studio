"""Single creator, with visible source and GPU feedback checkpointed as one conversation."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from ..llm_utils import invoke_program
from ..renderer import validate_membrane_shader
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
    text, more, usage = invoke_program(
        initial["model"], initial["system"], initial["text"], audio, dialogue, effort=initial["effort"],
    )
    partial = state.get("partial_reply", "")
    if more and partial and dialogue[-2]["content"] == text:
        raise RuntimeError("模型续写重复了上一段输出，已停止，未发布不完整程序。")
    dialogue = [*dialogue, {"role": "assistant", "content": text}]
    turn = sum(m["role"] == "assistant" for m in dialogue)
    info = {k: v for k, v in state["context_info"].items() if k not in ("input_tokens", "output_tokens")}
    info.update(turns=turn, **usage)
    if more:
        dialogue.append({
            "role": "user",
            "content": "输出在长度边界中断。请紧接上一条最后一个字符续写同一份回答，系统将直接拼接，无需重发已有部分。",
        })
        return {
            "dialogue": dialogue, "partial_reply": partial + text, "context_info": info,
            "logs": [f"[整曲] 第 {turn} 轮达到单次输出上限，保留原对话续写"],
        }
    source, notes = source_and_notes(partial + text)
    return {
        "whole_program": {
            "source": source, "notes": notes, "model": initial["model"], "effort": initial["effort"],
            "repairs": len(state.get("rejected_programs", [])), "compiled": False,
        },
        "context_info": info, "dialogue": dialogue, "partial_reply": "", "compile_feedback": "",
        "logs": [f"[整曲] 第 {turn} 轮收到完整回答，源码 {len(source)} 字符"],
    }


def compile_show_node(state: ShowProjectState) -> dict[str, Any]:
    program = state["whole_program"]
    ok, error = validate_membrane_shader(program["source"], whole_song=True)
    if ok:
        return {
            "whole_program": {**program, "compiled": True}, "compile_feedback": "",
            "logs": ["[编译] 整曲 GLSL 已通过 GPU 编译"],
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
