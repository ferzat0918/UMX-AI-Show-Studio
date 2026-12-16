"""Multimodal source-audio cache, 60fps NPZ telemetry extractor & full upstream context packager."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    AUDIO_FULL_BITRATE,
    AUDIO_SAMPLE_RATE,
    AUDIO_SLICE_BITRATE,
    CONTEXT_DIR,
    ENABLE_NATIVE_AUDIO_CONTEXT,
)

logger = logging.getLogger(__name__)

_AUDIO_LOCK = threading.Lock()
_B64_CACHE: dict[tuple[str, int], str] = {}
_B64_CACHE_MAX = 32

_NPZ_LOCK = threading.Lock()
_NPZ_CACHE: dict[str, dict[str, np.ndarray]] = {}
_NPZ_CACHE_MAX = 4


def _read_b64_cached(file_path: Path) -> str:
    stat = file_path.stat()
    key = (str(file_path), int(stat.st_mtime_ns))
    with _AUDIO_LOCK:
        cached = _B64_CACHE.get(key)
        if cached is not None:
            return cached
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    with _AUDIO_LOCK:
        if len(_B64_CACHE) >= _B64_CACHE_MAX:
            _B64_CACHE.pop(next(iter(_B64_CACHE)))
        _B64_CACHE[key] = encoded
    return encoded


def resolve_best_source_audio(
    audio_path: str | Path | None,
    output_dir: str | Path | None = None,
) -> Path | None:
    """Prefer clean_audio.wav in output_dir when present; otherwise fall back to audio_path."""
    if output_dir:
        clean = Path(output_dir) / "clean_audio.wav"
        try:
            if clean.exists() and clean.stat().st_size > 1024:
                return clean
        except OSError:
            pass
    if audio_path:
        p = Path(audio_path)
        try:
            if p.exists() and p.stat().st_size > 0:
                return p
        except OSError:
            pass
    return None


def _audio_cache_dir(output_dir: str | Path | None) -> Path:
    if output_dir:
        d = Path(output_dir) / "_llm_audio_cache"
    else:
        d = Path("/tmp/umx_llm_audio_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _transcode_mp3_atomic(cmd_args: list[str], out_path: Path) -> bool:
    tmp_path = out_path.with_suffix(".mp3.tmp")
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *cmd_args, "-f", "mp3", str(tmp_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if tmp_path.exists() and tmp_path.stat().st_size > 256:
            os.replace(tmp_path, out_path)
            return True
    except Exception as e:
        logger.warning("FFmpeg audio context transcode failed (%s): %s", out_path.name, e)
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
    return False


def get_full_track_audio_attachment(
    audio_path: str | Path | None,
    output_dir: str | Path | None = None,
    duration_sec: float | None = None,
) -> list[dict[str, str]]:
    """Return a cached inline base64 MP3 attachment for the complete source track."""
    if not ENABLE_NATIVE_AUDIO_CONTEXT:
        return []
    src = resolve_best_source_audio(audio_path, output_dir)
    if src is None:
        return []

    cache_dir = _audio_cache_dir(output_dir)
    is_long = bool(duration_sec and duration_sec > 1140.0)
    bitrate = "48k" if is_long else AUDIO_FULL_BITRATE
    out_file = cache_dir / f"full_track_{AUDIO_SAMPLE_RATE}_{bitrate}.mp3"

    with _AUDIO_LOCK:
        need_build = not (out_file.exists() and out_file.stat().st_size > 256)
        if need_build:
            cmd = ["-i", str(src)]
            if is_long:
                cmd.extend(["-t", "1140"])
            cmd.extend(["-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE), "-b:a", bitrate])
            if not _transcode_mp3_atomic(cmd, out_file):
                return []

    try:
        b64 = _read_b64_cached(out_file)
    except Exception as e:
        logger.warning("Failed reading cached full track audio (%s): %s", out_file, e)
        return []

    dur_label = f"{duration_sec:.1f}s complete track" if duration_sec else "complete track"
    return [
        {
            "label": f"FULL SONG COMPLETE SOURCE AUDIO ({dur_label})",
            "data_url": f"data:audio/mpeg;base64,{b64}",
        }
    ]


def get_section_audio_attachments(
    audio_path: str | Path | None,
    output_dir: str | Path | None,
    section: dict[str, Any],
    total_duration_sec: float | None = None,
) -> list[dict[str, str]]:
    """Return [full_song_attachment, exact_section_slice_attachment] for section programming."""
    if not ENABLE_NATIVE_AUDIO_CONTEXT:
        return []
    attachments = get_full_track_audio_attachment(audio_path, output_dir, total_duration_sec)
    src = resolve_best_source_audio(audio_path, output_dir)
    if src is None:
        return attachments

    sid = str(section.get("section_id", "sec"))
    s0 = max(0.0, float(section.get("start_sec", 0.0)))
    s1 = float(section.get("end_sec", s0 + 15.0))
    dur = max(0.5, s1 - s0)

    cache_dir = _audio_cache_dir(output_dir)
    safe_sid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in sid)
    slice_file = cache_dir / f"slice_{safe_sid}_{s0:.2f}_{s1:.2f}.mp3"

    with _AUDIO_LOCK:
        need_build = not (slice_file.exists() and slice_file.stat().st_size > 256)
        if need_build:
            cmd = [
                "-ss",
                f"{s0:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-b:a",
                AUDIO_SLICE_BITRATE,
            ]
            if not _transcode_mp3_atomic(cmd, slice_file):
                return attachments

    try:
        b64 = _read_b64_cached(slice_file)
    except Exception as e:
        logger.warning("Failed reading cached section audio slice (%s): %s", slice_file, e)
        return attachments

    label = (
        f"TARGET SECTION '{sid}' EXACT AUDIO SLICE "
        f"({s0:.2f}s..{s1:.2f}s, duration={dur:.2f}s, role={section.get('role')}, "
        f"bars={section.get('start_bar')}..{section.get('end_bar')}, "
        f"progression_stage={section.get('progression_stage')}/10; "
        f"clip 0.00s = song {s0:.2f}s)"
    )
    attachments.append(
        {
            "label": label,
            "data_url": f"data:audio/mpeg;base64,{b64}",
        }
    )
    return attachments


def _load_npz_cached(npz_path: Path) -> dict[str, np.ndarray]:
    key = str(npz_path)
    with _NPZ_LOCK:
        cached = _NPZ_CACHE.get(key)
        if cached is not None:
            return cached
    wanted = (
        "t",
        "stem_kick",
        "stem_snare",
        "stem_hihat",
        "stem_bass",
        "stem_piano",
        "piano_voices",
        "stem_vocal",
        "power_curve",
        "riser_slope",
        "note_pitch",
        "downbeats",
        "kick_times",
        "snare_times",
    )
    loaded: dict[str, np.ndarray] = {}
    with np.load(npz_path) as data:
        for k in wanted:
            if k in data:
                loaded[k] = np.array(data[k])
    with _NPZ_LOCK:
        if len(_NPZ_CACHE) >= _NPZ_CACHE_MAX:
            _NPZ_CACHE.pop(next(iter(_NPZ_CACHE)))
        _NPZ_CACHE[key] = loaded
    return loaded


def extract_section_npz_telemetry(
    features_npz_path: str | Path | None,
    section: dict[str, Any],
) -> dict[str, Any]:
    """Extract compact bar-by-bar 4-stem envelope telemetry and exact drum hit offsets from features_60fps.npz."""
    if not features_npz_path:
        return {}
    p = Path(features_npz_path)
    if not p.exists():
        return {}
    try:
        arrs = _load_npz_cached(p)
        t = arrs.get("t")
        if t is None or len(t) == 0:
            return {}

        s0 = float(section.get("start_sec", 0.0))
        s1 = float(section.get("end_sec", s0 + 15.0))
        if s1 <= s0:
            return {}

        downbeats = arrs.get("downbeats")
        bar_edges: list[float] = []
        if downbeats is not None and len(downbeats) >= 2:
            inner = [float(db) for db in downbeats if (s0 - 0.08) <= float(db) <= (s1 + 0.08)]
            if len(inner) >= 2:
                bar_edges = inner
                if bar_edges[0] > s0 + 0.25:
                    bar_edges.insert(0, s0)
                if bar_edges[-1] < s1 - 0.25:
                    bar_edges.append(s1)
        if len(bar_edges) < 2:
            bar_edges = [float(x) for x in np.linspace(s0, s1, 9)]

        def _seg_stat(name: str, mask: np.ndarray, fn: str) -> float:
            a = arrs.get(name)
            if a is None or len(a) != len(t) or not np.any(mask):
                return 0.0
            vals = a[mask]
            return round(float(np.max(vals) if fn == "max" else np.mean(vals)), 3)

        bars: list[dict[str, Any]] = []
        pv = arrs.get("piano_voices")
        for idx in range(len(bar_edges) - 1):
            b0 = max(s0, bar_edges[idx])
            b1 = min(s1, bar_edges[idx + 1])
            if b1 <= b0 + 0.05:
                continue
            mask = (t >= b0) & (t < b1)
            if not np.any(mask):
                continue
            pv_peaks = [0.0, 0.0, 0.0, 0.0]
            if pv is not None and pv.ndim == 2 and pv.shape[0] == len(t) and pv.shape[1] >= 4:
                pv_peaks = [round(float(x), 3) for x in np.max(pv[mask, :4], axis=0)]
            bars.append(
                {
                    "bar_in_section": len(bars) + 1,
                    "offset_sec": [round(b0 - s0, 2), round(b1 - s0, 2)],
                    "abs_sec": [round(b0, 2), round(b1, 2)],
                    "power_mean": _seg_stat("power_curve", mask, "mean"),
                    "riser_slope_mean": _seg_stat("riser_slope", mask, "mean"),
                    "pitch_mean": _seg_stat("note_pitch", mask, "mean"),
                    "stem_peaks": {
                        "drums_kick": _seg_stat("stem_kick", mask, "max"),
                        "drums_snare": _seg_stat("stem_snare", mask, "max"),
                        "drums_hihat": _seg_stat("stem_hihat", mask, "max"),
                        "bass_groove": _seg_stat("stem_bass", mask, "max"),
                        "piano_synth": _seg_stat("stem_piano", mask, "max"),
                        "vocals_lead": _seg_stat("stem_vocal", mask, "max"),
                    },
                    "stem_means": {
                        "bass_groove": _seg_stat("stem_bass", mask, "mean"),
                        "piano_synth": _seg_stat("stem_piano", mask, "mean"),
                        "vocals_lead": _seg_stat("stem_vocal", mask, "mean"),
                    },
                    "piano_voices_peaks": pv_peaks,
                }
            )

        kick_times = arrs.get("kick_times")
        snare_times = arrs.get("snare_times")
        kick_offsets = (
            [round(float(kt - s0), 2) for kt in kick_times if s0 <= float(kt) <= s1][:48]
            if kick_times is not None
            else []
        )
        snare_offsets = (
            [round(float(st - s0), 2) for st in snare_times if s0 <= float(st) <= s1][:48]
            if snare_times is not None
            else []
        )

        return {
            "bar_by_bar_4stem_envelope": bars,
            "kick_hit_offsets_sec": kick_offsets,
            "snare_hit_offsets_sec": snare_offsets,
        }
    except Exception as e:
        logger.warning("Failed to extract NPZ telemetry for %s: %s", section.get("section_id"), e)
        return {}


def load_compact_ceiling_topology() -> dict[str, Any]:
    """Load compact 29-block 3D showroom spatial topology summary."""
    topo_path = CONTEXT_DIR / "spatial_topology.json"
    try:
        topo = json.loads(topo_path.read_text(encoding="utf-8"))
        return {
            "matrix_size": topo.get("matrix_size"),
            "total_patched_pixels": topo.get("total_patched_pixels"),
            "total_atomic_blocks": topo.get("total_atomic_blocks"),
            "architectural_instruments": topo.get("architectural_instruments"),
        }
    except Exception as e:
        logger.warning("Failed to load spatial_topology.json: %s", e)
        return {}


def build_programmer_context_bundle(payload: dict[str, Any]) -> dict[str, Any]:
    """Package ALL upstream analyzed information (identity, dossier, lyrics, global/local acoustics, topology, score, neighbors, telemetry, revision context)."""
    section = payload["section"]
    contract = payload["contract"]
    sid = section["section_id"]
    s0 = float(section.get("start_sec", 0.0))
    s1 = float(section.get("end_sec", s0 + 15.0))

    acoustic = payload.get("acoustic") or {}
    all_sections: list[dict[str, Any]] = acoustic.get("sections") or []
    score = payload.get("master_visual_score") or {}
    all_contracts: list[dict[str, Any]] = score.get("section_contracts") or []
    contracts_by_id = {c["section_id"]: c for c in all_contracts if isinstance(c, dict) and "section_id" in c}

    # Locate previous & next sections for seamless continuity
    cur_idx = next((i for i, s in enumerate(all_sections) if s.get("section_id") == sid), -1)
    prev_sec_ctx = None
    next_sec_ctx = None
    if cur_idx > 0:
        ps = all_sections[cur_idx - 1]
        prev_sec_ctx = {
            "acoustic": ps,
            "contract": contracts_by_id.get(ps.get("section_id")),
        }
    if 0 <= cur_idx < len(all_sections) - 1:
        ns = all_sections[cur_idx + 1]
        next_sec_ctx = {
            "acoustic": ns,
            "contract": contracts_by_id.get(ns.get("section_id")),
        }

    # Full & section-local synced lyrics
    all_lyrics: list[dict[str, Any]] = payload.get("lyrics") or []
    section_lyrics = []
    for line in all_lyrics:
        ls = float(line.get("start_sec", 0.0))
        le = float(line.get("end_sec", ls))
        if le >= (s0 - 0.5) and ls <= (s1 + 0.5):
            section_lyrics.append(
                {
                    "start_sec": line.get("start_sec"),
                    "end_sec": line.get("end_sec"),
                    "offset_in_section_sec": round(ls - s0, 2),
                    "text": line.get("text", ""),
                }
            )

    # Global acoustic overview + macro outline of every section
    sections_outline = [
        {
            "section_id": s.get("section_id"),
            "index": s.get("index"),
            "role": s.get("role"),
            "start_sec": s.get("start_sec"),
            "end_sec": s.get("end_sec"),
            "start_bar": s.get("start_bar"),
            "end_bar": s.get("end_bar"),
            "progression_stage": s.get("progression_stage"),
            "energy_tier": s.get("energy_tier"),
            "climax_rank": s.get("climax_rank"),
            "is_ultimate_climax": s.get("is_ultimate_climax"),
            "dominant_stem": s.get("dominant_stem"),
            "active_stems": s.get("active_stems"),
            "stem_activities": s.get("stem_activities"),
            "lyrics_excerpt": s.get("lyrics_excerpt", ""),
        }
        for s in all_sections
    ]

    global_acoustic = {
        "duration_sec": acoustic.get("duration_sec"),
        "bpm": acoustic.get("bpm"),
        "beat_count": acoustic.get("beat_count"),
        "bar_count": acoustic.get("bar_count"),
        "kick_count": acoustic.get("kick_count"),
        "snare_count": acoustic.get("snare_count"),
        "hihat_count": acoustic.get("hihat_count"),
        "melody_onset_count": acoustic.get("melody_onset_count"),
        "vocal_ratio": acoustic.get("vocal_ratio"),
        "overall_energy": acoustic.get("overall_energy"),
        "key_moments": acoustic.get("key_moments") or [],
        "full_song_sections_outline": sections_outline,
    }

    telemetry = extract_section_npz_telemetry(acoustic.get("features_npz_path"), section)

    bundle: dict[str, Any] = {
        "section_id": sid,
        "attempt": int(payload.get("attempt", 1)),
        "song_identity": payload.get("song_identity") or {},
        "cultural_dossier": payload.get("dossier") or {},
        "lyrics_context": {
            "current_section_synced_lyrics": section_lyrics,
            "full_song_synced_lyrics": all_lyrics,
        },
        "global_acoustic_analysis": global_acoustic,
        "ceiling_membrane_topology": load_compact_ceiling_topology(),
        "master_visual_score_context": {
            "director_thesis": payload.get("director_thesis") or score.get("director_thesis", ""),
            "palettes": score.get("palettes") or [],
            "previous_section": prev_sec_ctx,
            "director_contract": contract,
            "next_section": next_sec_ctx,
        },
        # Top-level exact aliases referenced by system prompt rules
        "director_thesis": payload.get("director_thesis") or score.get("director_thesis", ""),
        "director_contract": contract,
        "section_acoustic": section,
        "section_60fps_telemetry": telemetry,
    }

    prev_error = payload.get("compile_error", "")
    critic_feedback = payload.get("critic_feedback", "")
    prev_metrics = payload.get("prev_metrics") or {}
    prev_program = payload.get("prev_program") or {}

    if prev_error:
        bundle["FIX_COMPILE_ERROR_URGENT"] = prev_error
    if critic_feedback:
        bundle["CRITIC_REVISION_DIRECTIVES"] = critic_feedback
    if prev_metrics:
        bundle["previous_optical_metrics"] = prev_metrics
    if (prev_error or critic_feedback) and prev_program:
        bundle["previous_glsl_attempt"] = {
            "ceiling_glsl": prev_program.get("ceiling_glsl", ""),
            "front_wall_glsl": prev_program.get("front_wall_glsl", ""),
            "rear_wall_glsl": prev_program.get("rear_wall_glsl", ""),
            "cove_aux_glsl": prev_program.get("cove_aux_glsl", ""),
        }

    return bundle
