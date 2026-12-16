"""Acoustic MIR & Human-Calibrated Structural Climax Segmentation Node (GPU Demucs 4-stem + SOS multi-band + librosa/scipy)."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from ..config import ENABLE_NATIVE_AUDIO_CONTEXT, RENDER_FPS
from ..membrane_routing import MEMBRANE_ROUTE, instrumental_audio_path
from ..state import AcousticSummary, SectionSpec, ShowProjectState

logger = logging.getLogger(__name__)


def _bandpass(y: np.ndarray, sr: int, low: float | None, high: float | None, order: int = 4) -> np.ndarray:
    """Numerically stable second-order-sections zero-phase filter (safe down to 20Hz at 22.05kHz)."""
    nyq = 0.5 * sr
    if low and high:
        sos = butter(order, [max(1e-4, low / nyq), min(0.999, high / nyq)], btype="band", output="sos")
    elif low:
        sos = butter(order, max(1e-4, low / nyq), btype="high", output="sos")
    elif high:
        sos = butter(order, min(0.999, high / nyq), btype="low", output="sos")
    else:
        return y.astype(np.float32)
    return sosfiltfilt(sos, y).astype(np.float32)


def _envelope_from_onsets(times: np.ndarray, onset_times: np.ndarray, decay_sec: float) -> np.ndarray:
    env = np.zeros_like(times, dtype=np.float32)
    if len(onset_times) == 0:
        return env
    idx = np.searchsorted(onset_times, times, side="right") - 1
    valid = idx >= 0
    dt = np.zeros_like(times, dtype=np.float32)
    dt[valid] = times[valid] - onset_times[idx[valid]]
    env[valid] = np.exp(-dt[valid] / max(0.015, decay_sec))
    return np.clip(env, 0.0, 1.0)


def _norm_active(arr: np.ndarray, lo: float = 5.0, hi: float = 96.0) -> np.ndarray:
    """Normalize against active non-silent frames so trailing silence never skews dynamic range."""
    if len(arr) == 0:
        return arr.astype(np.float32)
    mx = float(np.max(arr))
    if mx <= 1e-7:
        return np.zeros_like(arr, dtype=np.float32)
    nz = arr[arr > mx * 0.04]
    ref = nz if len(nz) > 30 else arr
    p_hi = float(np.percentile(ref, hi))
    p_lo = float(np.percentile(ref, lo))
    denom = max(1e-6, p_hi - p_lo)
    return np.clip((arr - p_lo) / denom, 0.0, 1.0).astype(np.float32)


def _delay_60fps(arr: np.ndarray, delay_sec: float) -> np.ndarray:
    """Time-shift a 60fps 1D signal forward by delay_sec for physical 3D spatial echoes."""
    shift = max(0, int(round(delay_sec * RENDER_FPS)))
    if shift == 0 or len(arr) == 0:
        return arr.astype(np.float32).copy()
    out = np.zeros_like(arr, dtype=np.float32)
    if shift < len(arr):
        out[shift:] = arr[:-shift]
    return out


def _isolated_stem_envelope(
    sig: np.ndarray,
    sr: int,
    hop: int,
    t_grid: np.ndarray,
    smooth_sigma: float,
    abs_gate: float = 0.0055,
    rel_gate: float = 0.065,
    local_win_sec: float = 4.5,
) -> np.ndarray:
    """
    Extract a noise-gated, locally-adaptive 60fps envelope for a single Demucs stem.
    Returns strictly 0.0 when that instrument is silent (suppressing Demucs bleed),
    and peaks cleanly at 0.85..1.00 during both intimate solo passages and full drops.
    """
    r = librosa.feature.rms(y=sig, frame_length=1024, hop_length=hop)[0]
    rt = librosa.frames_to_time(np.arange(len(r)), sr=sr, hop_length=hop)
    raw_grid = gaussian_filter1d(np.interp(t_grid, rt, r), sigma=smooth_sigma).astype(np.float32)
    nz = raw_grid[raw_grid > 1e-4]
    g_p96 = float(np.percentile(nz, 96)) if len(nz) > 20 else float(np.max(raw_grid) if len(raw_grid) else 0.0)
    if g_p96 <= abs_gate * 0.8:
        return np.zeros_like(t_grid, dtype=np.float32)
    gate = max(abs_gate, rel_gate * g_p96)
    clean = np.maximum(0.0, raw_grid - gate)
    local_ref = gaussian_filter1d(clean, sigma=float(RENDER_FPS * local_win_sec)) * 1.65 + 0.14 * g_p96 + 1e-5
    env = np.clip(clean / local_ref, 0.0, 1.0).astype(np.float32)
    return np.where(clean <= 1e-5, 0.0, np.power(env, 0.85)).astype(np.float32)


def _gated_drum_impulses(
    t_grid: np.ndarray,
    raw_onset_times: np.ndarray,
    band_rms_grid: np.ndarray,
    decay_sec: float,
    abs_gate: float,
    rel_gate: float,
    smooth_sigma: float = 1.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter drum onset detections by true band RMS energy (preventing false triggers on drumless piano intros)
    and synthesize amplitude-weighted smooth LED impulse envelopes.
    """
    n_frames = len(t_grid)
    if n_frames == 0 or len(raw_onset_times) == 0:
        return np.zeros(n_frames, dtype=np.float32), np.array([], dtype=np.float32)
    nz = band_rms_grid[band_rms_grid > 1e-4]
    p96 = float(np.percentile(nz, 96)) if len(nz) > 20 else float(np.max(band_rms_grid))
    if p96 <= abs_gate:
        return np.zeros(n_frames, dtype=np.float32), np.array([], dtype=np.float32)
    gate = max(abs_gate, rel_gate * p96)
    local_ref = gaussian_filter1d(np.maximum(0.0, band_rms_grid - gate), sigma=float(RENDER_FPS * 4.0)) * 1.50 + 0.20 * p96 + 1e-5

    valid_times: list[float] = []
    valid_amps: list[float] = []
    for ot in raw_onset_times:
        t_o = float(ot)
        i0 = int(np.clip(np.searchsorted(t_grid, t_o - 0.03, side="left"), 0, n_frames - 1))
        i1 = int(np.clip(np.searchsorted(t_grid, t_o + 0.06, side="right"), i0 + 1, n_frames))
        peak_rms = float(np.max(band_rms_grid[i0:i1]))
        if peak_rms < gate:
            continue
        ci = int(np.clip(np.searchsorted(t_grid, t_o, side="left"), 0, n_frames - 1))
        amp = float(np.clip(0.45 + 0.55 * (peak_rms - gate) / max(1e-5, float(local_ref[ci])), 0.35, 1.0))
        valid_times.append(t_o)
        valid_amps.append(amp)

    if not valid_times:
        return np.zeros(n_frames, dtype=np.float32), np.array([], dtype=np.float32)

    env = np.zeros(n_frames, dtype=np.float32)
    win_sec = max(0.35, decay_sec * 5.0)
    for t_o, amp in zip(valid_times, valid_amps):
        i0 = int(np.searchsorted(t_grid, t_o, side="left"))
        i1 = int(np.searchsorted(t_grid, t_o + win_sec, side="right"))
        if i0 >= n_frames or i1 <= i0:
            continue
        dt = np.maximum(0.0, t_grid[i0:i1] - t_o)
        pulse = amp * np.exp(-dt / max(0.015, decay_sec))
        env[i0:i1] = np.maximum(env[i0:i1], pulse.astype(np.float32))

    sm = gaussian_filter1d(env, sigma=smooth_sigma).astype(np.float32)
    # Normalize against a unit impulse response so quiet drums never get blown up to 1.0
    unit_dt = np.arange(0, int(RENDER_FPS * 0.5), dtype=np.float32) / float(RENDER_FPS)
    unit_pulse = np.concatenate([np.zeros(8, dtype=np.float32), np.exp(-unit_dt / max(0.015, decay_sec))])
    unit_peak = max(0.25, float(np.max(gaussian_filter1d(unit_pulse, sigma=smooth_sigma))))
    sm = np.clip(sm / unit_peak, 0.0, 1.0).astype(np.float32)
    return sm, np.array(valid_times, dtype=np.float32)


def _subdivide_into_4x8_phrases(
    macro_sections: list[SectionSpec],
    downbeats: np.ndarray,
    halfbars: np.ndarray,
    beat_period: float,
    t_grid: np.ndarray,
    rms_curve: np.ndarray,
    power_curve: np.ndarray,
    centroid_curve: np.ndarray,
    sub_bass: np.ndarray,
    drums_curve: np.ndarray,
    harmonic_curve: np.ndarray,
    vocal_pure: np.ndarray,
    stem_kick: np.ndarray,
    stem_snare: np.ndarray,
    stem_hihat: np.ndarray,
    stem_bass: np.ndarray,
    stem_piano: np.ndarray,
    kick_times: np.ndarray,
    snare_times: np.ndarray,
    duration: float,
) -> list[SectionSpec]:
    """
    Subdivide macro musical acts into beat/downbeat-snapped 四八拍 (8-bar / 32-beat, ~13-19s) phrases,
    preserving exact kick-snapped macro endpoints (e.g. Drop 1 & Ultimate Climax) and attaching
    deterministic progression_stage (1..10) + instrument-only activity for each phrase.
    """
    phrase_target = float(np.clip(32.0 * beat_period, 13.0, 18.5))
    bar_times = downbeats if len(downbeats) >= 4 else np.linspace(0.0, duration, max(8, int(duration / 2.0)))

    phrases: list[SectionSpec] = []
    global_idx = 0

    for msec in macro_sections:
        s0, s1 = float(msec.start_sec), float(msec.end_sec)
        dur = max(0.5, s1 - s0)
        act_id = msec.section_id

        should_split = (
            (msec.role != "outro" and dur >= 1.55 * phrase_target)
            or (msec.role == "outro" and dur > 27.0)
        )
        split_pts: list[float] = [s0]
        if should_split:
            n_sub = max(2, int(round(dur / phrase_target)))
            for k in range(1, n_sub):
                ideal_t = s0 + k * (dur / n_sub)
                # Prefer snapping to nearest 4/4 bar downbeat; fallback to halfbar
                cand = downbeats[(downbeats >= s0 + 8.5) & (downbeats <= s1 - 8.5)]
                if len(cand) == 0:
                    cand = halfbars[(halfbars >= s0 + 7.5) & (halfbars <= s1 - 7.5)]
                if len(cand) > 0:
                    snapped = float(cand[int(np.argmin(np.abs(cand - ideal_t)))])
                    if snapped - split_pts[-1] >= 8.0 and s1 - snapped >= 8.0:
                        split_pts.append(snapped)
                elif ideal_t - split_pts[-1] >= 8.5 and s1 - ideal_t >= 8.5:
                    split_pts.append(ideal_t)
        split_pts.append(s1)

        n_phrases = len(split_pts) - 1
        for p_i in range(n_phrases):
            p0, p1 = split_pts[p_i], split_pts[p_i + 1]
            p_dur = max(0.5, p1 - p0)
            m = (t_grid >= p0) & (t_grid < p1)
            if not np.any(m):
                continue

            seg_rms = rms_curve[m]
            seg_pw = power_curve[m]
            seg_cent = centroid_curve[m]
            half = max(1, len(seg_pw) // 2)
            slope = float(
                (np.mean(seg_pw[half:]) - np.mean(seg_pw[:half]))
                + 0.35 * (np.mean(seg_cent[half:]) - np.mean(seg_cent[:half]))
            )

            def _stem_act(arr: np.ndarray) -> float:
                seg = arr[m]
                return round(float(np.clip(0.65 * np.percentile(seg, 90) + 0.35 * np.mean(seg), 0.0, 1.0)), 3)

            instruments = {
                "drums_kick": stem_kick, "drums_snare": stem_snare, "drums_hihat": stem_hihat,
                "bass_groove": stem_bass, "piano_synth": stem_piano,
            }
            stem_acts = {k: _stem_act(signal) for k, signal in instruments.items()}
            active_stems = [k for k, v in sorted(stem_acts.items(), key=lambda kv: kv[1], reverse=True) if v >= 0.16]
            if not active_stems:
                # A sparse hit may fall below the 90th percentile. Never invent
                # a kick in an a cappella phrase or a completely silent bar.
                peaks = {k: float(np.max(signal[m])) for k, signal in instruments.items()}
                best = max(peaks, key=peaks.get)
                if peaks[best] >= 0.16:
                    active_stems = [best]

            # Deterministic 1..10 emotional progression stage for true 递进
            role = msec.role
            if not active_stems and role == "drop_chorus":
                role = "breakdown"
            p_num = p_i + 1
            if role == "intro":
                stage = 1 if p_num == 1 else 3
            elif role == "breakdown":
                stage = 2 if p_num == 1 else 5
            elif role == "verse":
                stage = 4 if p_num == 1 else 5
            elif role == "pre_chorus":
                stage = 5 if p_num == 1 else 6
            elif role == "buildup_riser":
                stage = 6 if p_num == 1 else 7
            elif role == "pre_drop_silence":
                stage = 4
            elif role == "drop_chorus":
                if msec.is_ultimate_climax:
                    stage = 9 if (n_phrases >= 2 and p_num == 1) else 10
                else:
                    stage = 8 if p_num == 1 else 9
            else:  # outro
                stage = 2 if p_num < n_phrases else 1

            s_bar = max(1, int(np.searchsorted(bar_times, p0, side="right")))
            e_bar = max(s_bar + 1, int(np.searchsorted(bar_times, p1, side="right")))

            global_idx += 1
            phrases.append(
                SectionSpec(
                    section_id=f"sec_{global_idx:02d}_{role}_p{p_num}",
                    index=global_idx - 1,
                    role=role,
                    start_sec=round(p0, 3),
                    end_sec=round(p1, 3),
                    start_bar=s_bar,
                    end_bar=e_bar,
                    energy_mean=round(float(np.clip(np.mean(seg_rms), 0.0, 1.0)), 3),
                    energy_peak=round(float(np.clip(np.percentile(seg_rms, 95), 0.0, 1.0)), 3),
                    riser_slope=round(slope, 3),
                    kick_density_hz=round(float(np.sum((kick_times >= p0) & (kick_times < p1)) / p_dur), 3),
                    snare_density_hz=round(float(np.sum((snare_times >= p0) & (snare_times < p1)) / p_dur), 3),
                    vocal_energy=round(float(np.clip(np.mean(vocal_pure[m]), 0.0, 1.0)), 3),
                    spectral_brightness=round(float(np.clip(np.mean(seg_cent), 0.0, 1.0)), 3),
                    energy_tier=msec.energy_tier if active_stems else 1,
                    climax_rank=msec.climax_rank if active_stems else 0,
                    is_ultimate_climax=msec.is_ultimate_climax and bool(active_stems),
                    dominant_stem=active_stems[0] if active_stems else "rest",
                    sub_bass_mean=round(float(np.clip(np.mean(sub_bass[m]), 0.0, 1.0)), 3),
                    drums_energy=round(float(np.clip(np.mean(drums_curve[m]), 0.0, 1.0)), 3),
                    harmonic_energy=round(float(np.clip(np.mean(harmonic_curve[m]), 0.0, 1.0)), 3),
                    act_id=act_id,
                    phrase_in_act=p_num,
                    phrases_in_act=n_phrases,
                    progression_stage=stage,
                    stem_activities=stem_acts,
                    active_stems=active_stems,
                )
            )

    # Group consecutive same-role phrases (e.g. adjacent Drop 1A -> Drop 1B or Verse 2A -> 2B)
    # so phrase numbering (_p1, _p2) and progression_stage (8 -> 9) escalate cleanly across macro runs
    i = 0
    while i < len(phrases):
        j = i + 1
        while j < len(phrases) and phrases[j].role == phrases[i].role and phrases[j].is_ultimate_climax == phrases[i].is_ultimate_climax:
            j += 1
        run_len = j - i
        if run_len >= 2:
            for k_run in range(run_len):
                ph = phrases[i + k_run]
                p_num = k_run + 1
                new_stage = ph.progression_stage
                if ph.role == "drop_chorus" and not ph.is_ultimate_climax:
                    new_stage = 8 if p_num == 1 else 9
                elif ph.role == "drop_chorus" and ph.is_ultimate_climax:
                    new_stage = 9 if p_num == 1 else 10
                elif ph.role == "verse":
                    new_stage = 4 if p_num == 1 else 5
                phrases[i + k_run] = ph.model_copy(
                    update={
                        "section_id": f"sec_{ph.index + 1:02d}_{ph.role}_p{p_num}",
                        "phrase_in_act": p_num,
                        "phrases_in_act": run_len,
                        "progression_stage": new_stage,
                    }
                )
        i = j
    return phrases


def _run_demucs_4stem(audio_path: Path, stems_root: Path) -> dict[str, Path]:
    """Run Meta Demucs htdemucs on ROCm GPU (falls back to CPU if unavailable)."""
    stems_root.mkdir(parents=True, exist_ok=True)
    stem_dir = stems_root / "htdemucs" / audio_path.stem
    expected = {s: stem_dir / f"{s}.wav" for s in ("drums", "bass", "vocals", "other")}
    if all(p.exists() and p.stat().st_size > 1000 for p in expected.values()):
        return expected

    device = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    cmd = [
        sys.executable, "-m", "demucs",
        "-n", "htdemucs",
        "-d", device,
        "-o", str(stems_root),
        str(audio_path),
    ]
    logger.info("Running Demucs 4-stem separation on %s: %s", device, " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 and device == "cuda":
        logger.warning("Demucs GPU failed (%s), retrying on CPU", res.stderr[-400:])
        cmd[cmd.index("-d") + 1] = "cpu"
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if res.returncode != 0:
        raise RuntimeError(f"Demucs failed (rc={res.returncode}): {res.stderr[-600:]}")
    if not all(p.exists() for p in expected.values()):
        found = list((stems_root / "htdemucs").glob("*/drums.wav"))
        if found:
            base = found[0].parent
            expected = {s: base / f"{s}.wav" for s in ("drums", "bass", "vocals", "other")}
    return expected


def _detect_lighting_sections(
    y_instrumental: np.ndarray,
    y_bass: np.ndarray,
    y_other: np.ndarray,
    sr: int,
    duration: float,
    beat_times: np.ndarray,
    downbeats: np.ndarray,
    halfbars: np.ndarray,
    beat_period: float,
    t_grid: np.ndarray,
    rms_curve: np.ndarray,
    drums_curve: np.ndarray,
    sub_bass: np.ndarray,
    harmonic_curve: np.ndarray,
    high_air: np.ndarray,
    centroid_curve: np.ndarray,
    power_curve: np.ndarray,
    kick_times: np.ndarray,
    snare_times: np.ndarray,
) -> list[SectionSpec]:
    """
    Phase-aligned Half-Bar Multi-Band Novelty + Beat/Kick-Exact Drop-Impact + Dynamic-Range-Aware Climax Segmenter.
    Accurately pinpoints instrumental intros, buildups, pre-drop countdown valleys, drop impacts, post-drop verses,
    atmospheric breakdowns, ultimate climaxes, and outros across EDM, Pop, Club House, and Orchestral tracks.
    """
    nh = len(halfbars)
    if nh < 8:
        return [
            SectionSpec(
                section_id="sec_01_drop_chorus", index=0, role="drop_chorus",
                start_sec=0.0, end_sec=round(duration, 3), start_bar=1, end_bar=max(1, len(downbeats)),
                energy_mean=0.7, energy_peak=0.95, energy_tier=5, climax_rank=1, is_ultimate_climax=True,
                dominant_stem="full_drop_impact",
            )
        ]

    hb_end = np.append(halfbars[1:], duration)
    chroma = librosa.feature.chroma_cqt(y=y_other + 0.4 * y_bass, sr=sr, hop_length=512)
    mfcc = librosa.feature.mfcc(y=y_instrumental, sr=sr, n_mfcc=8, hop_length=512)
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)
    mfcc_n = librosa.util.normalize(mfcc, axis=1)

    F_rows: list[np.ndarray] = []
    hb_pow = np.zeros(nh, dtype=np.float32)
    hb_drm = np.zeros(nh, dtype=np.float32)
    hb_sub = np.zeros(nh, dtype=np.float32)

    for i in range(nh):
        t0, t1 = float(halfbars[i]), float(hb_end[i])
        m = (t_grid >= t0) & (t_grid < max(t0 + 0.1, t1))
        mf = (ft >= t0) & (ft < max(t0 + 0.1, t1))
        ch_v = np.mean(chroma[:, mf], axis=1) if np.any(mf) else np.zeros(12, dtype=np.float32)
        mf_v = np.mean(mfcc_n[:, mf], axis=1) if np.any(mf) else np.zeros(8, dtype=np.float32)
        if np.any(m):
            pw = float(np.mean(power_curve[m]))
            tt = float(np.mean(rms_curve[m]))
            dr = float(np.mean(drums_curve[m]))
            sb = float(np.mean(sub_bass[m]))
            hm = float(np.mean(harmonic_curve[m]))
            hi = float(np.mean(high_air[m]))
        else:
            pw = tt = dr = sb = hm = hi = 0.0
        hb_pow[i] = pw
        hb_drm[i] = dr
        hb_sub[i] = sb
        F_rows.append(np.concatenate([
            np.array([2.6 * pw, 2.2 * dr, 2.2 * sb, 1.8 * tt, 1.3 * hm, 1.1 * hi], dtype=np.float32),
            0.50 * ch_v.astype(np.float32),
            0.40 * mf_v.astype(np.float32),
        ]))
    F = np.vstack(F_rows)

    # Multi-scale structural novelty (W=4 half-bars = 2 bars for crisp drops/breaks + W=8 = 4 bars for macro acts)
    nov = np.zeros(nh, dtype=np.float32)
    for W, weight in ((4, 0.45), (8, 0.55)):
        if nh > 2 * W:
            for i in range(W, nh - W):
                nov[i] += weight * float(np.linalg.norm(np.mean(F[i : i + W], axis=0) - np.mean(F[i - W : i], axis=0)))

    # Boost exact Drop-Onset and Drop-Offset step discontinuities
    max_pw = max(1e-4, float(np.percentile(hb_pow, 95)))
    for i in range(2, nh - 6):
        pw_before = float(np.mean(hb_pow[max(0, i - 4) : i]))
        pw_imm_before = float(np.mean(hb_pow[max(0, i - 2) : i]))
        pw_after = float(np.mean(hb_pow[i : min(nh, i + 8)]))
        dr_after = float(np.mean(hb_drm[i : min(nh, i + 8)]))
        dr_before = float(np.mean(hb_drm[max(0, i - 4) : i]))
        sb_after = float(np.mean(hb_sub[i : min(nh, i + 8)]))
        sb_imm_before = float(np.mean(hb_sub[max(0, i - 2) : i]))
        step_up = max(pw_after - pw_before, pw_after - pw_imm_before) + 0.45 * (dr_after - dr_before) + 0.45 * (sb_after - sb_imm_before)
        if pw_after >= 0.78 * max_pw and step_up >= 0.25:
            nov[i] += 2.4 * step_up * pw_after

        pw_prev8 = float(np.mean(hb_pow[max(0, i - 8) : i]))
        dr_prev8 = float(np.mean(hb_drm[max(0, i - 8) : i]))
        step_dn = (pw_prev8 - pw_after) + 0.6 * (dr_prev8 - dr_after)
        if pw_prev8 >= 0.78 * max_pw and step_dn >= 0.28:
            nov[i] += 1.6 * step_dn

    target_sections = int(np.clip(round(duration / 24.0), 6, 12))
    min_hb_dist = max(8, int(round(12.0 / max(0.3, 2.0 * beat_period))))
    peaks, _ = find_peaks(nov, distance=min_hb_dist, prominence=0.25)
    if len(peaks) > target_sections - 1:
        top_idx = np.argsort(nov[peaks])[-(target_sections - 1) :]
        peaks = np.sort(peaks[top_idx])

    raw_cuts = [float(halfbars[p]) for p in peaks if 5.0 <= halfbars[p] <= duration - 5.0]

    # Beat/Kick-exact Drop Impact snapping so every Drop starts on the literal millisecond of the drop downbeat!
    snapped_cuts: list[float] = []
    for ct in raw_cuts:
        m_a = (t_grid >= ct) & (t_grid < min(duration, ct + 8.0))
        m_b = (t_grid >= max(0.0, ct - 4.0)) & (t_grid < ct)
        if (
            np.any(m_a)
            and np.any(m_b)
            and float(np.mean(power_curve[m_a])) >= 0.78 * max_pw
            and float(np.mean(power_curve[m_a]) - np.mean(power_curve[m_b])) >= 0.16
        ):
            cands = beat_times[(beat_times >= ct - 1.5) & (beat_times <= ct + 1.8)]
            if len(cands) > 0:
                best_bt = float(
                    max(
                        cands,
                        key=lambda bt: float(
                            np.mean(power_curve[(t_grid >= bt) & (t_grid < min(duration, bt + 1.5))])
                            - np.mean(power_curve[(t_grid >= max(0.0, bt - 1.2)) & (t_grid < bt)])
                        ),
                    )
                )
                # Refine to exact first kick onset within +-0.18s if available
                if len(kick_times) > 0:
                    near_k = kick_times[np.abs(kick_times - best_bt) <= 0.18]
                    if len(near_k) > 0:
                        best_bt = float(near_k[int(np.argmin(np.abs(near_k - best_bt)))])
                ct = best_bt
        if not snapped_cuts or ct - snapped_cuts[-1] >= 8.0:
            snapped_cuts.append(ct)

    bounds = [0.0] + snapped_cuts + [duration]

    # Per-segment acoustic telemetry
    raw_segs: list[dict[str, Any]] = []
    for i in range(len(bounds) - 1):
        s0, s1 = bounds[i], bounds[i + 1]
        m = (t_grid >= s0) & (t_grid < s1)
        if not np.any(m):
            continue
        seg_rms = rms_curve[m]
        seg_pw = power_curve[m]
        seg_cent = centroid_curve[m]
        dur = max(0.5, s1 - s0)
        half = max(1, len(seg_pw) // 2)
        slope = float((np.mean(seg_pw[half:]) - np.mean(seg_pw[:half])) + 0.35 * (np.mean(seg_cent[half:]) - np.mean(seg_cent[:half])))
        raw_segs.append({
            "start": s0,
            "end": s1,
            "pw": float(np.mean(seg_pw)),
            "e_mean": float(np.mean(seg_rms)),
            "e_peak": float(np.percentile(seg_rms, 95)),
            "drm": float(np.mean(drums_curve[m])),
            "sub": float(np.mean(sub_bass[m])),
            "harm": float(np.mean(harmonic_curve[m])),
            "hi": float(np.mean(high_air[m])),
            "bright": float(np.mean(seg_cent)),
            "slope": slope,
            "k_dens": float(np.sum((kick_times >= s0) & (kick_times < s1)) / dur),
            "s_dens": float(np.sum((snare_times >= s0) & (snare_times < s1)) / dur),
        })

    if not raw_segs:
        return [
            SectionSpec(
                section_id="sec_01_drop_chorus", index=0, role="drop_chorus",
                start_sec=0.0, end_sec=round(duration, 3), start_bar=1, end_bar=max(1, len(downbeats)),
                energy_mean=0.7, energy_peak=0.95, energy_tier=5, climax_rank=1, is_ultimate_climax=True,
                dominant_stem="full_drop_impact",
            )
        ]

    all_pw = [s["pw"] for s in raw_segs]
    peak_pw = max(all_pw)
    med_pw = float(np.median(all_pw))
    drop_thr = max(0.84 * peak_pw, med_pw + 0.42 * (peak_pw - med_pw))
    max_drm = max(0.1, max(s["drm"] for s in raw_segs))

    classified: list[dict[str, Any]] = []
    n_seg = len(raw_segs)
    for i, st in enumerate(raw_segs):
        next_pw = raw_segs[i + 1]["pw"] if i + 1 < n_seg else 0.0
        is_drop = (
            (st["pw"] >= drop_thr)
            and (st["drm"] >= 0.58 * max_drm)
            and (i > 0)
            and (i < n_seg - 1 or st["pw"] >= 0.92 * peak_pw)
        )
        if i == 0:
            role = "intro"
        elif i == n_seg - 1 and not is_drop:
            role = "outro"
        elif is_drop:
            role = "drop_chorus"
        elif next_pw >= drop_thr and st["pw"] < next_pw - 0.06:
            role = "buildup_riser"
        elif st["drm"] < 0.22 * max_drm:
            role = "breakdown"
        elif next_pw >= drop_thr:
            role = "pre_chorus"
        else:
            role = "verse"

        # Detect 1.6s–6.5s Pre-Drop Breakdown/Countdown Valley right before a true Drop (e.g. 55.9s–61.7s on 开场秀.mp3)
        if role == "buildup_riser" and (st["end"] - st["start"]) >= 10.0:
            cand_hbs = [float(hb) for hb in halfbars if st["end"] - 6.5 <= hb <= st["end"] - 1.6]
            best_split: float | None = None
            for chb in cand_hbs:
                m_pre = (t_grid >= st["start"]) & (t_grid < chb)
                m_val = (t_grid >= chb) & (t_grid < st["end"])
                if np.any(m_pre) and np.any(m_val):
                    if float(np.mean(sub_bass[m_val])) < 0.22 and (
                        float(np.mean(drums_curve[m_val])) < 0.18
                        or float(np.mean(power_curve[m_val])) < float(np.mean(power_curve[m_pre])) * 0.75
                    ):
                        best_split = chb
                        break
            if best_split is not None:
                m_b = (t_grid >= st["start"]) & (t_grid < best_split)
                m_v = (t_grid >= best_split) & (t_grid < st["end"])
                st_b = dict(
                    st,
                    end=best_split,
                    role="buildup_riser",
                    pw=float(np.mean(power_curve[m_b])),
                    e_mean=float(np.mean(rms_curve[m_b])),
                    e_peak=float(np.percentile(rms_curve[m_b], 95)),
                    drm=float(np.mean(drums_curve[m_b])),
                    sub=float(np.mean(sub_bass[m_b])),
                )
                st_v = dict(
                    st,
                    start=best_split,
                    role="pre_drop_silence",
                    pw=float(np.mean(power_curve[m_v])),
                    e_mean=float(np.mean(rms_curve[m_v])),
                    e_peak=float(np.max(rms_curve[m_v])),
                    drm=float(np.mean(drums_curve[m_v])),
                    sub=float(np.mean(sub_bass[m_v])),
                    harm=float(np.mean(harmonic_curve[m_v])),
                )
                classified.append(st_b)
                classified.append(st_v)
                continue

        st["role"] = role
        classified.append(st)

    # Guarantee at least one drop_chorus on the highest-power non-intro segment
    drop_indices = [idx for idx, s in enumerate(classified) if s["role"] == "drop_chorus"]
    if not drop_indices and len(classified) >= 2:
        best_i = max(range(1, max(2, len(classified) - 1)), key=lambda idx: classified[idx]["pw"])
        classified[best_i]["role"] = "drop_chorus"
        drop_indices = [best_i]

    # Rank climax drops so Rank #1 is explicitly flagged as ★ ULTIMATE CLIMAX ★
    n_cls = len(classified)
    ranked_drops = sorted(
        drop_indices,
        key=lambda idx: (
            classified[idx]["pw"]
            + 0.06 * classified[idx]["hi"]
            + 0.04 * classified[idx]["sub"]
            + (0.025 if idx >= n_cls // 2 else 0.0)
        ),
        reverse=True,
    )
    climax_rank_map = {idx: rank + 1 for rank, idx in enumerate(ranked_drops)}

    bar_times = downbeats if len(downbeats) >= 4 else np.linspace(0.0, duration, max(8, int(duration / 2.0)))
    sections: list[SectionSpec] = []
    for idx, st in enumerate(classified):
        role = st["role"]
        c_rank = climax_rank_map.get(idx, 0)
        is_ult = c_rank == 1

        if role == "drop_chorus":
            e_tier = 5
        elif role == "buildup_riser":
            e_tier = 4
        elif role in ("verse", "pre_chorus", "bridge"):
            e_tier = 3
        elif role in ("intro", "breakdown", "pre_drop_silence"):
            e_tier = 2
        else:
            e_tier = 1

        if role == "drop_chorus":
            dom = "full_drop_impact"
        elif role == "buildup_riser":
            dom = "riser_percussion" if st["drm"] >= 0.12 else "synth_harmonic_riser"
        elif role == "pre_drop_silence":
            dom = "tension_countdown"
        elif st["drm"] < 0.10:
            dom = "piano_harmonic"
        else:
            dom = "groove_bass"

        s_bar = int(np.searchsorted(bar_times, st["start"], side="right"))
        e_bar = max(s_bar + 1, int(np.searchsorted(bar_times, st["end"], side="right")))
        sections.append(
            SectionSpec(
                section_id=f"sec_{idx + 1:02d}_{role}",
                index=idx,
                role=role,
                start_sec=round(float(st["start"]), 3),
                end_sec=round(float(st["end"]), 3),
                start_bar=max(1, s_bar),
                end_bar=e_bar,
                energy_mean=round(float(np.clip(st["e_mean"], 0.0, 1.0)), 3),
                energy_peak=round(float(np.clip(st["e_peak"], 0.0, 1.0)), 3),
                riser_slope=round(float(st["slope"]), 3),
                kick_density_hz=round(float(st["k_dens"]), 3),
                snare_density_hz=round(float(st["s_dens"]), 3),
                spectral_brightness=round(float(np.clip(st["bright"], 0.0, 1.0)), 3),
                energy_tier=e_tier,
                climax_rank=c_rank,
                is_ultimate_climax=is_ult,
                dominant_stem=dom,
                sub_bass_mean=round(float(np.clip(st["sub"], 0.0, 1.0)), 3),
                drums_energy=round(float(np.clip(st["drm"], 0.0, 1.0)), 3),
                harmonic_energy=round(float(np.clip(st["harm"], 0.0, 1.0)), 3),
            )
        )
    return sections


def _normalize_audio_to_wav(audio_path: Path, out_dir: Path) -> Path:
    """Decode any MP3/M4A/FLAC/VBR/malformed-header file via ffmpeg into clean 44.1kHz stereo PCM WAV."""
    clean_wav = out_dir / "clean_audio.wav"
    if clean_wav.exists() and clean_wav.stat().st_size > 4096:
        return clean_wav
    out_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_path), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(clean_wav)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0 or not clean_wav.exists():
        raise RuntimeError(f"ffmpeg audio normalization failed: {res.stderr[-500:]}")
    return clean_wav


def acoustic_mir_node(state: ShowProjectState) -> dict[str, Any]:
    """LangGraph Node: ffmpeg normalize + Demucs 4-stem GPU separation + phase-aligned beats/bars + SOS transients + climax segmentation."""
    raw_audio_path = Path(state["audio_path"])
    out_dir = Path(state["output_dir"])
    clean_wav = _normalize_audio_to_wav(raw_audio_path, out_dir)
    stems_root = out_dir / "stems"
    stems = _run_demucs_4stem(clean_wav, stems_root)

    sr = 22050
    y_full, _ = librosa.load(str(clean_wav), sr=sr, mono=True)
    duration = float(len(y_full) / sr)

    y_drums, _ = librosa.load(str(stems["drums"]), sr=sr, mono=True)
    y_bass, _ = librosa.load(str(stems["bass"]), sr=sr, mono=True)
    y_vocals, _ = librosa.load(str(stems["vocals"]), sr=sr, mono=True)
    y_other, _ = librosa.load(str(stems["other"]), sr=sr, mono=True)

    n_samples = len(y_full)

    def _fit(arr: np.ndarray) -> np.ndarray:
        if len(arr) >= n_samples:
            return arr[:n_samples]
        return np.pad(arr, (0, n_samples - len(arr)))

    y_drums, y_bass, y_vocals, y_other = _fit(y_drums), _fit(y_bass), _fit(y_vocals), _fit(y_other)

    # All membrane inputs, including indirect ones like section cuts and
    # global energy, share the exact same time-aligned instrumental mix.
    y_instrumental = y_drums + y_bass + y_other
    if ENABLE_NATIVE_AUDIO_CONTEXT:
        mix_path = instrumental_audio_path(out_dir)
        mix_path.parent.mkdir(parents=True, exist_ok=True)
        scale = 32767.0 / max(1.0, float(np.max(np.abs(y_instrumental))))
        wavfile.write(mix_path, sr, np.rint(y_instrumental * scale).astype(np.int16))

    # Beat grid extrapolated across full song (including drumless piano intros & outros)
    hop = 256
    tempo, beat_frames = librosa.beat.beat_track(y=y_drums + 0.45 * y_instrumental, sr=sr, hop_length=hop)
    bpm = float(np.atleast_1d(tempo)[0])
    if bpm < 55.0 or bpm > 210.0:
        bpm = 120.0
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    if len(beat_times) < 4:
        beat_times = np.arange(0.0, duration, 60.0 / bpm)
    beat_period = float(np.median(np.diff(beat_times))) if len(beat_times) >= 4 else 60.0 / bpm
    while len(beat_times) > 0 and beat_times[0] - beat_period >= 0.05:
        beat_times = np.insert(beat_times, 0, beat_times[0] - beat_period)
    while len(beat_times) > 0 and beat_times[-1] + beat_period < duration - 0.1:
        beat_times = np.append(beat_times, beat_times[-1] + beat_period)

    # Sub-10ms stem-isolated drum transients using numerically stable SOS filters
    hop_onset = 128  # 5.8ms resolution
    y_kick = _bandpass(y_drums, sr, 28.0, 130.0)
    y_snare = _bandpass(y_drums, sr, 180.0, 2600.0)
    y_hihat = _bandpass(y_drums, sr, 4800.0, None)

    raw_kick_times = librosa.onset.onset_detect(y=y_kick, sr=sr, hop_length=hop_onset, units="time", backtrack=True, delta=0.12, wait=int(0.14 * sr / hop_onset))
    raw_snare_times = librosa.onset.onset_detect(y=y_snare, sr=sr, hop_length=hop_onset, units="time", backtrack=True, delta=0.14, wait=int(0.16 * sr / hop_onset))
    raw_hihat_times = librosa.onset.onset_detect(y=y_hihat, sr=sr, hop_length=hop_onset, units="time", backtrack=True, delta=0.10, wait=int(0.07 * sr / hop_onset))

    # Sensitive piano / melody onset detector (fast notes) + Human-designer chord-strike detector (>=0.72s musical cadence!)
    oenv_raw = librosa.onset.onset_strength(y=y_other, sr=sr, hop_length=hop_onset)
    local_scale = gaussian_filter1d(np.maximum(oenv_raw, 1e-4), sigma=120.0)
    oenv_local = np.clip(oenv_raw / (local_scale * 1.8 + 0.05), 0.0, 4.0)
    melody_times = librosa.onset.onset_detect(
        onset_envelope=oenv_local, sr=sr, hop_length=hop_onset, units="time",
        backtrack=True, delta=0.06, wait=int(0.16 * sr / hop_onset),
    )

    oenv_ch_raw = oenv_raw
    ch_scale = gaussian_filter1d(np.maximum(oenv_ch_raw, 1e-4), sigma=160.0)
    oenv_ch_local = np.clip(oenv_ch_raw / (ch_scale * 1.6 + 0.04), 0.0, 4.0)
    chord_times = librosa.onset.onset_detect(
        onset_envelope=oenv_ch_local, sr=sr, hop_length=hop_onset, units="time",
        backtrack=True, delta=0.11, wait=int(0.72 * sr / hop_onset),
    )

    # 60fps continuous feature tensor
    n_frames = max(1, int(round(duration * RENDER_FPS)))
    t_grid = np.linspace(0.0, duration, n_frames, endpoint=False, dtype=np.float32)

    def _rms_raw_on_grid(sig: np.ndarray, smooth_sigma: float = 2.0) -> np.ndarray:
        r = librosa.feature.rms(y=sig, frame_length=1024, hop_length=hop)[0]
        rt = librosa.frames_to_time(np.arange(len(r)), sr=sr, hop_length=hop)
        return gaussian_filter1d(np.interp(t_grid, rt, r), sigma=smooth_sigma).astype(np.float32)

    rms_raw = _rms_raw_on_grid(y_instrumental, 2.0)
    rms_total = _norm_active(rms_raw)

    # 10-second sliding-window locally-adaptive energy (swings 0.35..0.95 even during quiet piano intros!)
    local_ref = gaussian_filter1d(rms_raw, sigma=float(RENDER_FPS * 5.0)) * 1.45 + 0.012
    local_energy = np.where(rms_raw < 0.0035, 0.0, np.clip(rms_raw / local_ref, 0.0, 1.0)).astype(np.float32)

    # Incoherent power sum for bass + kick (zero phase cancellation!)
    bass_raw = np.sqrt(_rms_raw_on_grid(y_bass, 2.0) ** 2 + _rms_raw_on_grid(y_kick, 1.5) ** 2)
    sub_bass = _norm_active(bass_raw)
    drums_curve = _norm_active(_rms_raw_on_grid(y_drums, 2.0))
    harmonic_curve = _norm_active(_rms_raw_on_grid(y_other, 2.5))
    # Preserve isolated voice contours for research and future LED work.
    mid_vocal = _norm_active(_rms_raw_on_grid(y_vocals, 6.0))
    vocal_pure = _norm_active(_rms_raw_on_grid(y_vocals, 4.0))
    high_air = _norm_active(_rms_raw_on_grid(y_hihat + _bandpass(y_other, sr, 3800.0, None), 2.5))

    # Isolated, noise-gated, locally-adaptive 60fps Live 4-Stem envelopes (0.0 when silent, 0.85..1.00 when playing!)
    stem_bass = _isolated_stem_envelope(y_bass, sr, hop, t_grid, smooth_sigma=2.0, abs_gate=0.0065, rel_gate=0.075)
    stem_piano = _isolated_stem_envelope(y_other, sr, hop, t_grid, smooth_sigma=2.2, abs_gate=0.0055, rel_gate=0.060)
    stem_vocal = _isolated_stem_envelope(y_vocals, sr, hop, t_grid, smooth_sigma=3.8, abs_gate=0.0055, rel_gate=0.065)

    kick_rms_grid = _rms_raw_on_grid(y_kick, 1.2)
    snare_rms_grid = _rms_raw_on_grid(y_snare, 1.2)
    hihat_rms_grid = _rms_raw_on_grid(y_hihat, 1.2)
    stem_kick, kick_times = _gated_drum_impulses(t_grid, raw_kick_times, kick_rms_grid, decay_sec=0.16, abs_gate=0.0075, rel_gate=0.085, smooth_sigma=1.05)
    stem_snare, snare_times = _gated_drum_impulses(t_grid, raw_snare_times, snare_rms_grid, decay_sec=0.19, abs_gate=0.0065, rel_gate=0.080, smooth_sigma=1.05)
    stem_hihat, hihat_times = _gated_drum_impulses(t_grid, raw_hihat_times, hihat_rms_grid, decay_sec=0.085, abs_gate=0.0045, rel_gate=0.075, smooth_sigma=0.95)

    # 4-Voice Real Piano/Synth Polyphonic ADSR Faders (triggered ONLY by real gated other.wav onsets; 0.0 when piano rests!)
    oenv_other = oenv_raw
    other_scale = gaussian_filter1d(np.maximum(oenv_other, 1e-4), sigma=130.0)
    oenv_other_norm = np.clip(oenv_other / (other_scale * 1.65 + 0.04), 0.0, 4.0)
    raw_piano_times = librosa.onset.onset_detect(
        onset_envelope=oenv_other_norm, sr=sr, hop_length=hop_onset, units="time",
        backtrack=True, delta=0.09, wait=int(0.30 * sr / hop_onset),
    )
    piano_voices = np.zeros((n_frames, 4), dtype=np.float32)
    p_att, p_sus, p_rel = 0.038, 0.06, 0.38
    p_voice_k = 0
    for pt in raw_piano_times:
        t_p = float(pt)
        i0 = int(np.searchsorted(t_grid, t_p, side="left"))
        i_chk = int(np.clip(np.searchsorted(t_grid, t_p + 0.09, side="right"), i0 + 1, n_frames))
        if i0 >= n_frames:
            continue
        peak_p = float(np.max(stem_piano[i0:i_chk]))
        if peak_p < 0.16:
            continue
        amp = float(np.clip(0.45 + 0.65 * peak_p, 0.45, 1.0))
        slot = p_voice_k % 4
        p_voice_k += 1
        i1 = int(np.searchsorted(t_grid, t_p + 2.2, side="right"))
        if i1 <= i0:
            continue
        dt = t_grid[i0:i1] - t_p
        env_seg = np.zeros_like(dt, dtype=np.float32)
        att_m = dt < p_att
        sus_m = (dt >= p_att) & (dt < p_att + p_sus)
        rel_m = dt >= p_att + p_sus
        env_seg[att_m] = 0.5 - 0.5 * np.cos(np.pi * dt[att_m] / p_att)
        env_seg[sus_m] = 1.0
        env_seg[rel_m] = np.exp(-(dt[rel_m] - (p_att + p_sus)) / p_rel)
        piano_voices[i0:i1, slot] = np.maximum(piano_voices[i0:i1, slot], env_seg * amp)

    # 3D Spatial Delayed Echo Channels for Front->Ceiling->Rear Call-and-Response
    z_kick_wave_a = np.stack([stem_kick, _delay_60fps(stem_kick, 0.035), _delay_60fps(stem_kick, 0.070)], axis=1).astype(np.float32)
    z_kick_wave_b = np.stack([_delay_60fps(stem_kick, 0.105), _delay_60fps(stem_kick, 0.140), _delay_60fps(stem_kick, 0.175)], axis=1).astype(np.float32)
    rear_kick_echo = _delay_60fps(stem_kick, 0.215)
    stem_snare_echo = _delay_60fps(stem_snare, 0.180)
    stem_piano_echo = _delay_60fps(stem_piano, 0.250)
    stem_vocal_echo = _delay_60fps(stem_vocal, 0.270)

    # Composite physical show power curve (0..1)
    power_curve = np.clip(0.38 * rms_total + 0.34 * drums_curve + 0.28 * sub_bass, 0.0, 1.0).astype(np.float32)

    cent = librosa.feature.spectral_centroid(y=y_instrumental, sr=sr, hop_length=hop)[0]
    cent_t = librosa.frames_to_time(np.arange(len(cent)), sr=sr, hop_length=hop)
    spectral_centroid = _norm_active(gaussian_filter1d(np.interp(t_grid, cent_t, cent), sigma=4.0))

    # Align TRUE 4/4 Bar Downbeat Phase (0..3)
    oenv_low = librosa.onset.onset_strength(y=y_kick, sr=sr, hop_length=hop) + librosa.onset.onset_strength(y=y_bass, sr=sr, hop_length=hop)
    oenv_harm = librosa.onset.onset_strength(y=y_other, sr=sr, hop_length=hop)
    ot = librosa.frames_to_time(np.arange(len(oenv_low)), sr=sr, hop_length=hop)
    low_at_beats = np.interp(beat_times, ot, oenv_low)
    harm_at_beats = np.interp(beat_times, ot, oenv_harm)
    p_jumps = np.array([
        float(
            np.mean(power_curve[(t_grid >= bt) & (t_grid < min(duration, bt + 4.0 * beat_period))])
            - (np.mean(power_curve[(t_grid >= max(0.0, bt - 4.0 * beat_period)) & (t_grid < bt)]) if bt > 0 else 0.0)
        )
        for bt in beat_times
    ], dtype=np.float32)
    best_phase = int(
        np.argmax([
            float(np.mean(low_at_beats[p::4]) + 0.4 * np.mean(harm_at_beats[p::4]) + 4.0 * np.sum(np.maximum(0.0, p_jumps[p::4])))
            for p in range(min(4, len(beat_times)))
        ])
    )
    downbeats = beat_times[best_phase::4]
    halfbars = beat_times[best_phase % 2 :: 2]

    # Beat phase & bar phase + monotonic event step counters at 60fps
    b_idx = np.clip(np.searchsorted(beat_times, t_grid, side="right") - 1, 0, max(0, len(beat_times) - 2))
    b_dur = np.maximum(0.15, beat_times[np.minimum(b_idx + 1, len(beat_times) - 1)] - beat_times[b_idx])
    beat_phase = np.clip((t_grid - beat_times[b_idx]) / b_dur, 0.0, 1.0).astype(np.float32)
    rel_b_idx = np.maximum(0, b_idx - best_phase)
    bar_phase = np.clip(((rel_b_idx % 4) + beat_phase) / 4.0, 0.0, 1.0).astype(np.float32)

    bar_index = np.searchsorted(downbeats, t_grid, side="right").astype(np.float32)
    beat_index = np.searchsorted(beat_times, t_grid, side="right").astype(np.float32)
    kick_index = np.searchsorted(kick_times, t_grid, side="right").astype(np.float32)
    snare_index = np.searchsorted(snare_times, t_grid, side="right").astype(np.float32)
    note_index = np.searchsorted(melody_times, t_grid, side="right").astype(np.float32)
    chord_index = np.searchsorted(chord_times, t_grid, side="right").astype(np.float32)

    # Exponential impulse envelopes locked to exact transients with gentle 20ms LED attack smoothing (zero 1-frame spikes)
    def _smooth_env(arr: np.ndarray, sigma: float = 1.1) -> np.ndarray:
        sm = gaussian_filter1d(arr, sigma=sigma)
        mx = float(np.max(sm)) if len(sm) else 0.0
        if mx > 0.25:
            sm = sm / mx
        return np.clip(sm, 0.0, 1.0).astype(np.float32)

    kick_env = stem_kick
    snare_env = stem_snare
    hihat_env = stem_hihat
    note_env = _smooth_env(_envelope_from_onsets(t_grid, melody_times, decay_sec=0.55), sigma=1.4)
    chord_env = _smooth_env(_envelope_from_onsets(t_grid, chord_times, decay_sec=0.78), sigma=1.6)

    # 6-Channel Beat/Half-Bar Quantized Polyphonic Overlapping Console Faders (Tiger Touch smooth fade-out overlap!)
    # Guarantees a new chord/accent NEVER yanks the previous glowing beam to 0.0 mid-fade!
    min_gap = max(0.80, 1.75 * beat_period)
    fader_triggers: list[tuple[float, float]] = []  # (time_sec, amp)
    for ct in chord_times:
        t_snap = float(ct)
        if len(beat_times) > 0:
            nearest_b = float(beat_times[int(np.argmin(np.abs(beat_times - t_snap)))])
            if abs(nearest_b - t_snap) <= 0.22:
                t_snap = nearest_b
        if not fader_triggers or (t_snap - fader_triggers[-1][0]) >= min_gap:
            fader_triggers.append((t_snap, 1.0))

    # Gentle downbeat auto-pulse during quiet ambient openings before first chord (> 4 beats gap)
    first_chord_t = fader_triggers[0][0] if fader_triggers else duration
    pad_triggers: list[tuple[float, float]] = []
    for db in downbeats:
        if db < first_chord_t - min_gap * 0.8:
            fi_db = int(np.clip(round(float(db) * RENDER_FPS), 0, n_frames - 1))
            if local_energy[fi_db] <= 0:
                continue
            amp = max(0.45, min(0.85, float(local_energy[fi_db]) * 0.85 + 0.35))
            pad_triggers.append((float(db), amp))
    all_triggers = sorted(pad_triggers + fader_triggers, key=lambda x: x[0])

    poly_slots = np.zeros((n_frames, 6), dtype=np.float32)
    attack_sec = 0.055
    sustain_sec = 0.15
    release_tau = 0.78
    for k, (t_tr, amp) in enumerate(all_triggers):
        slot = k % 6
        i0 = int(np.searchsorted(t_grid, t_tr, side="left"))
        i1 = int(np.searchsorted(t_grid, t_tr + 3.6, side="right"))
        if i0 >= n_frames or i1 <= i0:
            continue
        dt = t_grid[i0:i1] - t_tr
        env_seg = np.zeros_like(dt, dtype=np.float32)
        att_m = dt < attack_sec
        sus_m = (dt >= attack_sec) & (dt < attack_sec + sustain_sec)
        rel_m = dt >= attack_sec + sustain_sec
        env_seg[att_m] = 0.5 - 0.5 * np.cos(np.pi * dt[att_m] / attack_sec)
        env_seg[sus_m] = 1.0
        env_seg[rel_m] = np.exp(-(dt[rel_m] - (attack_sec + sustain_sec)) / release_tau)
        poly_slots[i0:i1, slot] = np.maximum(poly_slots[i0:i1, slot], env_seg * amp)

    slot_env_a = poly_slots[:, 0:3].astype(np.float32)
    slot_env_b = poly_slots[:, 3:6].astype(np.float32)

    # Normalized melody pitch contour from other stem (0..1)
    try:
        f0 = librosa.yin(y_other, fmin=65.0, fmax=1400.0, sr=sr, frame_length=2048, hop_length=hop * 2)
        f0_t = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop * 2)
        midi_pitch = np.clip((librosa.hz_to_midi(np.clip(f0, 65.0, 1400.0)) - 36.0) / 48.0, 0.0, 1.0)
        note_pitch = gaussian_filter1d(np.interp(t_grid, f0_t, midi_pitch), sigma=2.0).astype(np.float32)
    except Exception:
        note_pitch = np.full(n_frames, 0.5, dtype=np.float32)

    # Riser tension curve (positive smoothed derivative of power + spectral centroid over 4s window)
    win = int(4.0 * RENDER_FPS)
    pw_slow = gaussian_filter1d(power_curve, sigma=win * 0.35)
    cent_slow = gaussian_filter1d(spectral_centroid, sigma=win * 0.35)
    riser_raw = np.gradient(pw_slow + 0.6 * cent_slow) * RENDER_FPS
    riser_slope = np.clip(riser_raw * 2.5, 0.0, 1.0).astype(np.float32)

    vocal_rms_abs = float(np.sqrt(np.mean(y_vocals ** 2)))
    full_rms_abs = max(1e-6, float(np.sqrt(np.mean(y_full ** 2))))
    vocal_ratio = round(min(1.0, vocal_rms_abs / full_rms_abs), 3)

    macro_sections = _detect_lighting_sections(
        y_instrumental, y_bass, y_other, sr, duration, beat_times, downbeats, halfbars, beat_period,
        t_grid, rms_total, drums_curve, sub_bass, harmonic_curve, high_air,
        spectral_centroid, power_curve, kick_times, snare_times,
    )
    sections = _subdivide_into_4x8_phrases(
        macro_sections, downbeats, halfbars, beat_period, t_grid,
        rms_total, power_curve, spectral_centroid, sub_bass, drums_curve, harmonic_curve, vocal_pure,
        stem_kick, stem_snare, stem_hihat, stem_bass, stem_piano,
        kick_times, snare_times, duration,
    )

    npz_path = out_dir / "features_60fps.npz"
    np.savez_compressed(
        npz_path,
        membrane_route=MEMBRANE_ROUTE,
        t=t_grid,
        beat_phase=beat_phase,
        bar_phase=bar_phase,
        bar_index=bar_index,
        beat_index=beat_index,
        kick_index=kick_index,
        snare_index=snare_index,
        note_index=note_index,
        chord_index=chord_index,
        local_energy=local_energy,
        power_curve=power_curve,
        drums_curve=drums_curve,
        harmonic_curve=harmonic_curve,
        kick_env=kick_env,
        snare_env=snare_env,
        hihat_env=hihat_env,
        stem_kick=stem_kick,
        stem_snare=stem_snare,
        stem_hihat=stem_hihat,
        z_kick_wave_a=z_kick_wave_a,
        z_kick_wave_b=z_kick_wave_b,
        rear_kick_echo=rear_kick_echo,
        stem_snare_echo=stem_snare_echo,
        stem_bass=stem_bass,
        stem_piano=stem_piano,
        stem_piano_echo=stem_piano_echo,
        piano_voices=piano_voices,
        stem_vocal=stem_vocal,
        stem_vocal_echo=stem_vocal_echo,
        note_env=note_env,
        chord_env=chord_env,
        slot_env_a=slot_env_a,
        slot_env_b=slot_env_b,
        note_pitch=note_pitch,
        sub_bass=sub_bass,
        mid_vocal=mid_vocal,
        high_air=high_air,
        rms=rms_total,
        spectral_centroid=spectral_centroid,
        riser_slope=riser_slope,
        beat_times=beat_times.astype(np.float32),
        downbeats=downbeats.astype(np.float32),
        kick_times=kick_times.astype(np.float32),
        snare_times=snare_times.astype(np.float32),
        hihat_times=hihat_times.astype(np.float32),
        melody_times=melody_times.astype(np.float32),
        chord_times=chord_times.astype(np.float32),
    )

    key_moments = [
        {
            "time_sec": s.start_sec,
            "end_sec": s.end_sec,
            "role": s.role,
            "energy_tier": s.energy_tier,
            "climax_rank": s.climax_rank,
            "is_ultimate_climax": s.is_ultimate_climax,
            "dominant_stem": s.dominant_stem,
        }
        for s in sections
        if s.role in ("buildup_riser", "pre_drop_silence", "drop_chorus", "breakdown")
    ]

    summary = AcousticSummary(
        duration_sec=round(duration, 3),
        bpm=round(bpm, 2),
        beat_count=len(beat_times),
        bar_count=len(downbeats),
        kick_count=len(kick_times),
        snare_count=len(snare_times),
        hihat_count=len(hihat_times),
        melody_onset_count=len(melody_times),
        vocal_ratio=vocal_ratio,
        overall_energy=round(float(np.mean(rms_total)), 3),
        sections=sections,
        features_npz_path=str(npz_path),
        stems_dir=str(stems["drums"].parent),
        key_moments=key_moments,
    )

    ult_list = [f"{s.section_id}@{s.start_sec:.2f}s" for s in sections if s.is_ultimate_climax]
    return {
        "acoustic": summary.model_dump(),
        "logs": [
            f"[AcousticMIR] BPM={summary.bpm}, duration={summary.duration_sec:.1f}s, "
            f"sections={len(sections)}, kicks={summary.kick_count}, snares={summary.snare_count}, "
            f"chords={len(chord_times)}, ultimate_climax={ult_list}, vocal_ratio={vocal_ratio}, "
            f"membrane={MEMBRANE_ROUTE}, vocals=LED reserved"
        ],
    }
