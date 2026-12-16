"""LangGraph StateGraph orchestrating the UMX AI Show Studio multi-agent creative pipeline."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .config import CHECKPOINT_DB, MAX_COMPILE_RETRIES, MAX_CRITIC_REVISIONS
from .membrane_routing import membrane_acoustics, membrane_metadata
from .nodes.acoustic_analyzer import acoustic_mir_node
from .nodes.compiler_and_critic import aesthetic_critic_node, compile_and_simulate_node
from .nodes.identity_and_lyrics import identify_and_lyrics_node
from .nodes.master_director import master_director_node
from .nodes.music_researcher import web_music_researcher_node
from .nodes.packager import package_show_node
from .nodes.section_programmer import program_section_node
from .state import ShowProjectState


def _dispatch_sections(state: ShowProjectState) -> list[Send]:
    """LangGraph Send map-reduce fan-out: dispatch each target musical section to its own parallel programmer."""
    acoustic = membrane_acoustics(state["acoustic"])
    metadata = membrane_metadata(state.get("song_identity") or {}, state.get("cultural_dossier") or {})
    sections_by_id = {s["section_id"]: s for s in acoustic["sections"]}
    score = state["master_visual_score"]
    contracts_by_id = {c["section_id"]: c for c in score["section_contracts"]}
    target_ids = state.get("sections_to_reprogram") or list(sections_by_id.keys())
    compile_errors = state.get("compile_errors") or {}
    critic = state.get("critic_report") or {}
    critic_by_id = {c["section_id"]: c for c in critic.get("section_critiques", [])}
    prev_progs = state.get("section_programs") or {}

    sends: list[Send] = []
    for sid in target_ids:
        if sid not in sections_by_id or sid not in contracts_by_id:
            continue
        prev_attempt = int((prev_progs.get(sid) or {}).get("attempt", 0))
        c_item = critic_by_id.get(sid) or {}
        feedback = ""
        if c_item and not c_item.get("passed", True):
            feedback = (
                f"Score {c_item.get('score')}/10. Issues: {c_item.get('issues')}. "
                f"Directives: {c_item.get('revision_instructions')}"
            )
        sends.append(
            Send(
                "program_section",
                {
                    "output_dir": state.get("output_dir", ""),
                    "song_identity": metadata["song_identity"],
                    "acoustic": acoustic,
                    "master_visual_score": score,
                    "section": sections_by_id[sid],
                    "contract": contracts_by_id[sid],
                    "dossier": metadata["cultural_dossier"],
                    "director_thesis": score.get("director_thesis", ""),
                    "prev_program": prev_progs.get(sid) or {},
                    "prev_metrics": (state.get("section_metrics") or {}).get(sid) or {},
                    "compile_error": compile_errors.get(sid, ""),
                    "critic_feedback": feedback,
                    "attempt": prev_attempt + 1,
                },
            )
        )
    return sends


def _route_after_compile(state: ShowProjectState) -> list[Send] | str:
    errors = state.get("compile_errors") or {}
    retries = int(state.get("compile_retry_count", 0))
    if errors and retries <= MAX_COMPILE_RETRIES:
        return _dispatch_sections(state)
    if errors:
        raise ValueError(f"灯膜程序未通过编译校验，已停止打包。{errors}")
    return "aesthetic_critic"


def _route_after_critic(state: ShowProjectState) -> list[Send] | str:
    report = state.get("critic_report") or {}
    reprogram = state.get("sections_to_reprogram") or []
    rev_round = int(state.get("revision_round", 0))
    if (not report.get("overall_passed", True)) and reprogram and rev_round <= MAX_CRITIC_REVISIONS:
        return _dispatch_sections(state)
    return "package_show"


def build_show_studio_graph(db_path: Path | None = None):
    """Compile the persistent LangGraph StateGraph with SQLite Checkpointer."""
    ckpt_path = db_path or CHECKPOINT_DB
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(ShowProjectState)
    builder.add_node("acoustic_mir", acoustic_mir_node)
    builder.add_node("identify_and_lyrics", identify_and_lyrics_node)
    builder.add_node("web_music_researcher", web_music_researcher_node)
    builder.add_node("master_director", master_director_node)
    builder.add_node("program_section", program_section_node)
    builder.add_node("compile_and_simulate", compile_and_simulate_node)
    builder.add_node("aesthetic_critic", aesthetic_critic_node)
    builder.add_node("package_show", package_show_node)

    builder.add_edge(START, "acoustic_mir")
    builder.add_edge("acoustic_mir", "identify_and_lyrics")
    builder.add_edge("identify_and_lyrics", "web_music_researcher")
    builder.add_edge("web_music_researcher", "master_director")
    builder.add_conditional_edges("master_director", _dispatch_sections, ["program_section"])
    builder.add_edge("program_section", "compile_and_simulate")
    builder.add_conditional_edges("compile_and_simulate", _route_after_compile, ["program_section", "aesthetic_critic"])
    builder.add_conditional_edges("aesthetic_critic", _route_after_critic, ["program_section", "package_show"])
    builder.add_edge("package_show", END)

    return builder.compile(checkpointer=checkpointer)
