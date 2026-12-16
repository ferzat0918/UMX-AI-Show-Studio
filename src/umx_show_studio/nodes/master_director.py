"""Master Lighting Director Node: designs virtuoso 3-layer full-canopy Ceiling Membrane shows."""

from __future__ import annotations

import json
import logging
from typing import Any

from ..config import CONTEXT_DIR, MODEL_DIRECTOR
from ..context_bundle import get_membrane_audio_attachments
from ..llm_utils import invoke_structured
from ..membrane_routing import MEMBRANE_RULE, membrane_acoustics, membrane_metadata
from ..state import MasterVisualScore, SectionVisualContract, ShowProjectState

logger = logging.getLogger(__name__)


def _load_ceiling_context() -> tuple[dict[str, Any], str]:
    topo = json.loads((CONTEXT_DIR / "spatial_topology.json").read_text(encoding="utf-8"))
    rules = (CONTEXT_DIR / "optical_and_stagecraft_rules.md").read_text(encoding="utf-8")
    compact_topo = {
        "matrix_size": topo["matrix_size"],
        "total_patched_pixels": topo["total_patched_pixels"],
        "total_atomic_blocks": topo["total_atomic_blocks"],
        "architectural_instruments": topo["architectural_instruments"],
    }
    return compact_topo, rules


def _phrase_contract(template: SectionVisualContract, section: dict[str, Any]) -> SectionVisualContract:
    active = set(section["active_stems"])
    if active & {"drums_kick", "drums_snare", "piano_synth"}:
        active.add("spatial_echo")
    updates = {
        "section_id": section["section_id"],
        "progression_stage": int(section.get("progression_stage", 5)),
        "stem_block_bindings": [b for b in template.stem_block_bindings if b.instrument_stem in active],
    }
    if not active:
        updates.update(
            single_rhythm_authority="rest", active_membrane_zones=[], spatial_motion_direction="static",
            call_and_response_plan="", ceiling_architectural_concept="器乐休止，静态暗底",
            ceiling_hero_plan="静态暗底", front_wall_plan="静态暗底", rear_wall_and_coves_plan="静态暗底",
            target_spatial_coverage_pct=0, target_active_peak_luma=0.015,
            entry_transition="smooth_crossfade", transition_seconds=1.35, creative_notes="",
        )
    return template.model_copy(update=updates)


def master_director_node(state: ShowProjectState) -> dict[str, Any]:
    """LangGraph Node: Designs the cohesive MasterVisualScore for a breathtaking, full-canopy Ceiling Membrane show."""
    topo_summary, stagecraft_rules = _load_ceiling_context()
    acoustic = membrane_acoustics(state["acoustic"])
    dossier = state["cultural_dossier"]
    sections = acoustic["sections"]

    sys_prompt = (
        "你是世界顶级的旗舰展厅 3D 建筑灯光总导演（Master Architectural Lighting Director）。"
        "结合全曲伴奏、曲风与精密声学分析，按器乐的起伏安排每个四八拍的配器分工、情绪递进、色盘与转场。"
        "整首歌按 4/4 小节切分为四八拍（8 小节、32 拍），每段附带器乐活跃度 stem_activities、"
        "active_stems 和情绪递进层级 progression_stage 1..10。\n\n"
        f"{stagecraft_rules}\n\n"
        "硬性总谱设计指令（每一条都必须严格兑现）：\n"
        "1. `section_contracts` 必须与输入的所有 `sections`（全部 `四八拍` 乐句）**一一对应**，`section_id` 和 `progression_stage` 完全一致，一个都不能漏！\n"
        "2. 每个四八拍须制定乐器与灯块分配表 stem_block_bindings。只选 active_stems 里的乐器。"
        "独奏允许只绑定一种，其他段选 2–5 组。列表为空时绑定表也为空，single_rhythm_authority 填 rest，保持低亮留白。\n"
        "   - 例如钢琴独奏时，正面墙 Q3..Q7 和 Q16..Q12 用 qPianoChordPairs，中央天花 Z3+Z4 用 zPianoSymmetric，"
        "背面墙 #32 和 d2 用 u_stemPianoEcho 延迟 0.25 秒呼应。鼓点进入后，让 Z1..Z6 联动底鼓、走廊两翼联动军鼓。"
        "spatial_echo 仅限活跃的底鼓、军鼓或钢琴的延迟信号。\n"
        "   - **天花主舞台硬性保障**：每个非静默 `四八拍` 中，`Z1..Z6` 中央天花板至少有一组梁（前期 `Z3+Z4`，后期 `Z1..Z6`）必须绑定到 `active_stems` 中排名第 1 或第 2 的真实发声乐器，绝不允许把天花绑给沉默乐器导致黑顶！\n"
        "3. **真实情绪递进 (`递进`) 与三维空间呼应 (`呼应`)**：\n"
        "   - **`Stage 1–2`（前奏第一四八拍 / 间奏第一四八拍）必须克制留白！** 仅启用 25%–50% 核心灯块（如正面内侧 `Q3..Q7` + 天花中心 `Z3+Z4`），让外圈走廊 `L_WING/R_WING`、`Z1/Z6` 和背面墙暂时暗藏，为后续 `四八拍` 留出巨大的空间展开余地！\n"
        "   - **`Stage 3–5`（前奏第二四八拍 / 主歌律动）**：解锁更多灯块并写出明确的 `call_and_response_plan`（如正面钢琴 → 天花和弦展开 → 背面墙 0.25s 器乐回声，或左右翼与中央主顶鼓点对答）！\n"
        "   - **`Stage 6–7`（铺垫爬升）**：`Z6 → Z1` 逐梁推进叠亮 + 实时军鼓/合成器脉冲驱动紧张感拉满！\n"
        "   - **`Stage 8–9`（副歌 Drop 第一 → 第二四八拍）**：第一四八拍全功率 `zKickWave` 冲击，第二四八拍叠加合成器或踩镲驱动的副梁再推高一层！\n"
        "   - **`Stage 10` (`is_ultimate_climax == true`)**：全厅 29 块灯膜满编爆发 + 氙气白光 `W` 通道重拍封神！\n"
        "4. **丝滑段落衔接 (`entry_transition` & `transition_seconds`)**：\n"
        "   - 常规相邻 `四八拍` 一律使用 `entry_transition='smooth_crossfade'`，`transition_seconds=1.25..1.60`（GPU 双帧缓冲余弦叠化，绝不生硬硬切！）；\n"
        "   - 进入 `pre_drop_silence` 或 `breakdown` 第一乐句可使用 `entry_transition='blackout_breath'` (`transition_seconds=1.1..1.4`)；\n"
        "   - 仅在真正撞入 `drop_chorus` 第一乐句重拍时使用 `entry_transition='hard_drop_cut'` (`transition_seconds=0.16`)！\n"
        "5. **构图美学与色盘**：严格在轴对称、180° 旋转对称、往返横扫、左右交替呼应中编排；所有色盘 `max(R,G,B) >= 0.90`，高纯度舞台色；`d1/d2` 暗藏灯带保持 `0.15–0.42` 柔和辅光。"
    )

    user_payload = {
        "ceiling_membrane_topology": topo_summary,
        **membrane_metadata(state.get("song_identity") or {}, dossier),
        "acoustic_global_summary": {
            "bpm": acoustic["bpm"],
            "duration_sec": acoustic["duration_sec"],
            "beat_count": acoustic.get("beat_count"),
            "bar_count": acoustic.get("bar_count"),
            "kick_count": acoustic.get("kick_count"),
            "snare_count": acoustic.get("snare_count"),
            "hihat_count": acoustic.get("hihat_count"),
            "melody_onset_count": acoustic.get("melody_onset_count"),
            "overall_energy": acoustic.get("overall_energy"),
            "key_moments": acoustic.get("key_moments") or [],
        },
        "acoustic_sections": sections,
        "bpm": acoustic["bpm"],
        "duration_sec": acoustic["duration_sec"],
    }

    audio_attachments = get_membrane_audio_attachments(
        state.get("output_dir"),
        acoustic.get("duration_sec"),
    )

    score = invoke_structured(
        model_name=MODEL_DIRECTOR,
        schema=MasterVisualScore,
        system_prompt=MEMBRANE_RULE + sys_prompt,
        user_content=json.dumps(user_payload, ensure_ascii=False, indent=2),
        temperature=0.35,
        timeout=1800,
        deadline=1800,
        audio_attachments=audio_attachments,
    )

    by_id = {c.section_id: c for c in score.section_contracts}
    score.section_contracts = [
        _phrase_contract(by_id.get(sec["section_id"], score.section_contracts[-1]), sec)
        for sec in sections
    ]

    return {
        "master_visual_score": score.model_dump(),
        "compile_retry_count": 0,
        "revision_round": 0,
        "sections_to_reprogram": [s["section_id"] for s in sections],
        "logs": [
            f"[MasterDirector] Designed Full-Canopy Virtuoso Score ({len(score.palettes)} palettes, "
            f"{len(score.section_contracts)} sections). Thesis: '{score.director_thesis[:70]}...'"
        ],
    }
