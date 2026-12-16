"""Reduce LangGraph lifecycle events to public, per-job progress counters."""

from __future__ import annotations

import time
from typing import Any


def _complete(job: dict, name: str) -> None:
    done = job.setdefault("completed_nodes", [])
    if name not in done:
        done.append(name)


def begin_step(job: dict, name: str) -> None:
    if name == job.get("current_node") and job.get("progress"):
        return
    done = job.setdefault("completed_nodes", [])
    if name == "program_show" and "compile_show" in done:
        done.remove("compile_show")
    if name in done:  # A compiler or critic can request a new batch of sections.
        done.remove(name)
    job["current_node"] = name
    job["progress"] = {"started_at": time.time(), "calls": {}, "retries": 0}
    if name == "program_section":
        job["progress"].update(
            sections_total=job.get("batch_size") or job.get("acoustic_brief", {}).get("section_count", 0),
            sections_done=0,
        )


def _model_event(job: dict, event: dict) -> bool:
    progress = job["progress"]
    calls = progress["calls"]
    slot = event["section_id"] or "main"
    phase = event["phase"]
    model = event["model"]
    label = f"{model} · {slot}" if slot != "main" else model
    if phase == "done":
        calls.pop(slot, None)
        elapsed = max(0, round(time.time() - event["started_at"]))
        if event["mode"] == "whole_song":
            detail = (f"请求查询器乐数据 {event['lookups']} 次" if event.get("lookups")
                      else f"收到 {event['output_chars']} 字符")
            job["logs"].append(f"[AI] {label} · 整曲对话第 {event['turn']} 轮 · {elapsed} 秒 · {detail}")
        else:
            job["logs"].append(f"[AI] {label} · 已通过校验 · {elapsed} 秒 · 重试 {event['attempt'] - 1} 次")
        return True
    if phase == "waiting" and event["attempt"] > 1:
        progress["retries"] += 1
        job["model_retries"] = job.get("model_retries", 0) + 1
        job["logs"].append(f"[AI] {event['reason']}，第 {event['attempt']} 次请求 · {label} · {event['mode']}")
    calls[slot] = event
    return phase in ("waiting", "interrupted")


def apply_event(job: dict[str, Any], mode: str, event: dict[str, Any]) -> bool:
    """Update in memory immediately. Return whether to persist this milestone."""
    if mode == "tasks":
        # Never copy task inputs (which include audio paths and full song metadata).
        if "input" in event and event["name"] != job.get("current_node"):
            begin_step(job, event["name"])
            return True
        return False
    if mode == "custom":
        if event.get("type") == "render":
            job["progress"].update(frames_done=event["done"], frames_total=event["total"])
            return event["done"] == event["total"]
        if event.get("type") == "model":
            return _model_event(job, event)
        return False
    if mode != "updates":
        return False
    for name, output in event.items():
        if name.startswith("__"):
            continue
        begin_step(job, name)
        result = output or {}
        job.setdefault("logs", []).extend(result.get("logs") or [])
        for key in ("song_identity", "cultural_dossier"):
            if key in result:
                job[key] = result[key]
        if "acoustic" in result:
            ac = result["acoustic"]
            job["acoustic_brief"] = {
                "bpm": ac.get("bpm"), "duration_sec": ac.get("duration_sec"),
                "section_count": len(ac.get("sections", [])),
            }
        if "context_info" in result:
            job["context_info"] = result["context_info"]
        if "rejected_programs" in result:
            job["repairs"] = len(result["rejected_programs"])
        if name == "program_show" and (result.get("partial_reply") or result.get("lookup_pending")):
            continue
        if "sections_to_reprogram" in result:
            job["batch_size"] = len(result["sections_to_reprogram"])
        if "critic_report" in result:
            job["critic_score"] = result["critic_report"].get("overall_score")
        if "package_manifest" in result:
            job["artifacts"] = result["package_manifest"].get("artifacts")
        if name == "program_section":
            progress = job["progress"]
            progress["sections_done"] += len(result.get("section_programs", {}))
            if progress["sections_done"] < progress["sections_total"]:
                continue
        _complete(job, name)
    return True
