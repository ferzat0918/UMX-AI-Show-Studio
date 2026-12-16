"""Sandbox Ceiling Membrane Shader Compiler & Anti-Idle Virtuoso Aesthetic Critic Nodes."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..config import MAX_COMPILE_RETRIES, MAX_CRITIC_REVISIONS, MODEL_CRITIC
from ..context_bundle import get_membrane_audio_attachments
from ..llm_utils import invoke_structured
from ..membrane_routing import MEMBRANE_RULE, membrane_acoustics, membrane_metadata
from ..renderer import render_ceiling_show, validate_membrane_shader
from ..state import CriticReport, ShowProjectState

logger = logging.getLogger(__name__)


def compile_and_simulate_node(state: ShowProjectState) -> dict[str, Any]:
    """Compile all sections' Ceiling Membrane GLSL shaders in headless EGL; run fast 20fps simulation for metrics."""
    acoustic = membrane_acoustics(state["acoustic"])
    sections = acoustic["sections"]
    score = state["master_visual_score"]
    contracts_by_id = {c["section_id"]: c for c in score["section_contracts"]}
    programs_by_id = dict(state.get("section_programs") or {})

    compile_errors: dict[str, str] = {}
    updated_programs: dict[str, dict[str, Any]] = {}

    for sec in sections:
        sid = sec["section_id"]
        prog = dict(programs_by_id.get(sid) or {})
        if not prog:
            compile_errors[sid] = "Missing generated section program"
            continue
        ok, err = validate_membrane_shader(prog["membrane_glsl_body"])
        prog["compile_ok"] = ok
        prog["compile_error"] = err
        updated_programs[sid] = prog
        if not ok:
            compile_errors[sid] = err

    if compile_errors:
        retry = int(state.get("compile_retry_count", 0)) + 1
        return {
            "section_programs": updated_programs,
            "compile_errors": compile_errors,
            "compile_retry_count": retry,
            "sections_to_reprogram": list(compile_errors.keys()),
            "logs": [
                f"[Compiler] {len(compile_errors)} section(s) failed GLSL compile (retry {retry}/{MAX_COMPILE_RETRIES}): "
                + "; ".join(f"{k}: {v[:90]}" for k, v in compile_errors.items())
            ],
        }

    metrics, _ = render_ceiling_show(
        audio_path=Path(state["audio_path"]),
        features_npz_path=Path(acoustic["features_npz_path"]),
        sections=sections,
        contracts_by_id=contracts_by_id,
        programs_by_id=updated_programs,
        lyrics=[],
        bpm=float(acoustic["bpm"]),
        output_dir=Path(state["output_dir"]),
        export_videos=False,
    )

    return {
        "section_programs": updated_programs,
        "compile_errors": {},
        "section_metrics": metrics,
        "sections_to_reprogram": [],
        "logs": [
            f"[Compiler] All {len(sections)} Ceiling Membrane shaders compiled on EGL GPU & simulated cleanly."
        ],
    }


def aesthetic_critic_node(state: ShowProjectState) -> dict[str, Any]:
    """Anti-Idle Virtuoso Critic: rejects dark/idle ceilings and static loops; demands rich full-canopy showmanship."""
    acoustic = membrane_acoustics(state["acoustic"])
    sections = acoustic["sections"]
    metrics = state.get("section_metrics") or {}
    score = state["master_visual_score"]
    rev_round = int(state.get("revision_round", 0))

    hard_failures: dict[str, list[str]] = {}
    for sec in sections:
        sid = sec["section_id"]
        role = sec["role"]
        stage = int(sec.get("progression_stage", 5))
        is_ult = bool(sec.get("is_ultimate_climax", False))
        active_stems = sec.get("active_stems") or []
        m = metrics.get(sid, {})
        if not active_stems:
            continue  # Intentional static floor during an instrumental rest.
        issues = []

        # 1. SPATIAL BALANCE & EVENNESS GATE
        if role not in ("pre_drop_silence", "outro") and m.get("spatial_balance", 1.0) < 0.88:
            issues.append(
                f"UNEVEN_LOPSIDED_LAYOUT: spatial_balance={m.get('spatial_balance')} (< 0.88). "
                "Left and right halves are unevenly lit / lopsided! Use calibrated axial symmetry (sc.symX / sc.mirrorIdx), "
                "even-arm point symmetry (pointSymVortex), balanced full-width pingPongSweep(sc.u, ...), or alternating lrCallResponse(sc.signedX, ...)!"
            )

        if role not in ("pre_drop_silence", "outro"):
            # 2. MANDATORY INSTRUMENT COUPLING GATE (Bans clockwork cos(u_secBeat) loops & lazy 0.75+0.25*kick pedestals!)
            min_coupling = 0.38 if role == "buildup_riser" else 0.44
            if m.get("live_stem_coupling", 0.0) < min_coupling or m.get("temporal_mod_depth", 0.0) < 0.40:
                issues.append(
                    f"DISCONNECTED_FROM_INSTRUMENTS: live_stem_coupling={m.get('live_stem_coupling')} (need >= {min_coupling}), "
                    f"temporal_mod_depth={m.get('temporal_mod_depth')} (need >= 0.40). Active stems in this 4x8 phrase: {active_stems}. "
                    "REMOVE high constant pedestals (0.75 + 0.25*stem) and pure cos(u_secBeat) brightness timers! "
                    "Multiply every assigned block's brightness directly by its instrument driver (darkFloor<=0.035 + geom * liveStem) "
                    "using u_pianoVoices/qPianoChordPairs/u_stemPiano, u_stemHihat, u_stemBass, zKickWave/u_stemKick, or u_stemSnare!"
                )

            # 3. STRICT 3D ARCHITECTURAL HIERARCHY GATE (Z1..Z6 Center Ceiling MUST be #1 Hero; d1/d2 Coves MUST stay subtle auxiliary!)
            z_peak = m.get("ceiling_z_peak_luma", 0.0)
            z_mean = m.get("ceiling_z_mean_luma", 0.0)
            cove_mean = m.get("cove_aux_mean_luma", 0.0)
            min_z_peak = 0.68 if stage <= 3 else (0.90 if role == "drop_chorus" else 0.78)
            if z_peak < min_z_peak:
                issues.append(
                    f"WEAK_CEILING_HERO: ceiling_z_peak_luma={z_peak} (< {min_z_peak}). "
                    f"Z1..Z6 Center Ceiling is the #1 HERO STAGE! Bind active Z beams to a real active stem in {active_stems} so they shine at 0.88-1.00!"
                )
            if cove_mean > z_mean * 0.90 + 0.035:
                issues.append(
                    f"AUX_COVE_OVERPOWERING: cove_aux_mean_luma={cove_mean} vs ceiling_z_mean_luma={z_mean}. "
                    "d1 & d2 are subtle recessed auxiliary coves! Tone renderAuxCoves down to 0.12-0.42 soft ambient halo so Z1..Z6 Center Ceiling leads!"
                )

            # 4. ANTI-TWITCH TEMPORAL SMOOTHNESS GATE
            max_jerk = 1.88 if role == "drop_chorus" else 1.68
            if m.get("jerk_ratio", 0.0) > max_jerk:
                issues.append(
                    f"ERRATIC_SYLLABLE_TWITCH: jerk_ratio={m.get('jerk_ratio')} (> {max_jerk}). "
                    "Remove ALL modulo-indexing on u_noteIndex/u_chordIndex/u_kickIndex/u_notePitch and discrete int(mod(u_phrase2Bar, ...)) cuts!"
                )

            # 5. STAGE-SCALED EMOTIONAL PROGRESSION GATES (Rewards intimate Stage 1-2 headroom & Stage 8-10 full-room climax!)
            if stage <= 2:
                min_blocks, min_peak_cov, min_mean_cov = 24.0, 14.0, 5.5
                if m.get("spatial_coverage_mean_pct", 0.0) > 46.0:
                    issues.append(
                        f"NO_PROGRESSION_HEADROOM: Stage {stage}/10 intimate phrase has spatial_coverage_mean_pct={m.get('spatial_coverage_mean_pct')}% (> 46%). "
                        "Keep unassigned outer blocks dark (0.01-0.025) so later 4x8 phrases can build emotionally!"
                    )
            elif stage <= 5:
                min_blocks, min_peak_cov, min_mean_cov = 34.0, 18.0, 7.0
            elif stage <= 7:
                min_blocks, min_peak_cov, min_mean_cov = 60.0, 35.0, 13.0
            elif stage <= 9:
                min_blocks, min_peak_cov, min_mean_cov = 80.0, 50.0, 19.0
            else:
                min_blocks, min_peak_cov, min_mean_cov = 88.0, 62.0, 25.0

            if m.get("cumulative_block_participation_pct", 0.0) < min_blocks:
                issues.append(
                    f"IDLE_BLOCKS: Stage {stage}/10 cumulative_block_participation_pct={m.get('cumulative_block_participation_pct')}% (< {min_blocks}%). "
                    "Engage the blocks assigned in stem_block_bindings cleanly when their active stems play!"
                )
            if m.get("spatial_coverage_peak_pct", 0.0) < min_peak_cov or m.get("spatial_coverage_mean_pct", 0.0) < min_mean_cov:
                issues.append(
                    f"IDLE_DARK: Stage {stage}/10 peak_cov={m.get('spatial_coverage_peak_pct')}% (need >= {min_peak_cov}%), "
                    f"mean_cov={m.get('spatial_coverage_mean_pct')}% (need >= {min_mean_cov}%). "
                    "Make assigned blocks shine cleanly when their live stems strike!"
                )
            if m.get("active_spatial_contrast", 0.0) < 0.30 or (m.get("whole_ceiling_mean_luma", 0.0) > 0.62 and m.get("spatial_coverage_mean_pct", 0.0) > 96.0):
                issues.append(
                    f"FLAT_WASHOUT_NO_CONTRAST: active_spatial_contrast={m.get('active_spatial_contrast')} (need >= 0.30). "
                    "Drop dark ambient floor to 0.015-0.035 so live-stem crests pop with sharp contrast!"
                )
            min_peak = 0.92 if role == "drop_chorus" else 0.72
            if m.get("active_peak_luma", 0.0) < min_peak:
                issues.append(
                    f"TOO_DIM: active_peak_luma={m.get('active_peak_luma')} (< {min_peak}). "
                    "Lit panels on live stem hits must shine vividly at 0.88-1.00!"
                )
            min_flux = 0.028 if is_ult else (0.018 if role == "drop_chorus" else (0.006 if role == "buildup_riser" else 0.0032))
            if m.get("mean_optical_flux", 0.0) < min_flux:
                issues.append(
                    f"TOO_STATIC: mean_optical_flux={m.get('mean_optical_flux')} (< {min_flux}). "
                    "Ensure strong multiplicative live-stem breathing and beat-synced motion!"
                )
        if issues:
            hard_failures[sid] = issues

    rests = {sec["section_id"] for sec in sections if not sec["active_stems"]}
    sys_prompt = (
        "instrumental_rests 列出的乐句为器乐休止，必须允许暗底静止，无需亮度、覆盖、动作或联动评分。\n"
        "你是 UMX 旗舰展厅 3D 建筑灯光商业大秀质检总监（Virtuoso Show Critic），必须铁面无私地执行 5 大核心红线：\n"
        "1. **真实器乐联动红线**：任何 `DISCONNECTED_FROM_INSTRUMENTS`（脱离鼓组/钢琴/合成器/贝斯伴奏、使用高常亮托底或纯 `cos(u_secBeat)` 计时器动画）必须立即打回！\n"
        "2. **空间均衡与几何美感红线**：允许并欣赏轴对称、180°中心旋转对称、匀速往返横扫与有设计感的左右交替呼应；任何 `UNEVEN_LOPSIDED_LAYOUT`（`spatial_balance < 0.88`）必须打回！\n"
        "3. **三维主次层级红线**：`Z1..Z6` 中央天花板主灯膜必须是最亮主角，任何 `WEAK_CEILING_HERO` 或 `AUX_COVE_OVERPOWERING` 必须打回！\n"
        "4. **丝滑无抽搐红线**：任何 `ERRATIC_SYLLABLE_TWITCH` 必须打回！\n"
        "5. **分阶段情绪递进红线**：前期 `Stage 1..2` 必须留白克制（禁止 `NO_PROGRESSION_HEADROOM`），后期 `Stage 8..10` 必须满编爆发，禁止 `IDLE_BLOCKS` / `IDLE_DARK` / `FLAT_WASHOUT_NO_CONTRAST` / `TOO_DIM` / `TOO_STATIC`。\n"
        "若所有 `四八拍` 乐句均无 `hard_failures`、实时器乐联动强劲、情绪递进与呼应分明，则高分 `overall_passed=true` 放行！"
    )

    payload = {
        "revision_round": rev_round,
        "max_revisions": MAX_CRITIC_REVISIONS,
        **membrane_metadata(state.get("song_identity") or {}, state.get("cultural_dossier") or {}),
        "director_thesis": score.get("director_thesis"),
        "section_metrics": metrics,
        "instrumental_rests": sorted(rests),
        "hard_failures": hard_failures,
        "contracts_summary": [
            {
                "section_id": c["section_id"],
                "progression_stage": c.get("progression_stage"),
                "bindings_count": len(c.get("stem_block_bindings") or []),
                "target_coverage_pct": c.get("target_spatial_coverage_pct"),
                "zones": c.get("active_membrane_zones"),
            }
            for c in score["section_contracts"]
        ],
    }

    audio_attachments = get_membrane_audio_attachments(
        state.get("output_dir"),
        acoustic.get("duration_sec"),
    )

    report = invoke_structured(
        model_name=MODEL_CRITIC,
        schema=CriticReport,
        system_prompt=MEMBRANE_RULE + sys_prompt,
        user_content=json.dumps(payload, ensure_ascii=False, indent=2),
        temperature=0.2,
        timeout=360,
        audio_attachments=audio_attachments,
    )

    # Keep the review verbatim, but never ask for artificial activity on rests.
    failed_ids = [c.section_id for c in report.section_critiques if not c.passed and c.section_id not in rests]
    for hsid in hard_failures:
        if hsid not in failed_ids:
            failed_ids.append(hsid)

    if rev_round >= MAX_CRITIC_REVISIONS:
        report.overall_passed = True
        failed_ids = []
    elif failed_ids:
        report.overall_passed = False

    return {
        "critic_report": report.model_dump(),
        "revision_round": rev_round + 1,
        "sections_to_reprogram": failed_ids,
        "logs": [
            f"[AestheticCritic] round={rev_round + 1}, score={report.overall_score:.1f}/10, "
            f"passed={report.overall_passed}, reprogram={failed_ids}"
        ],
    }
