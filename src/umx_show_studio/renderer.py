"""Headless ModernGL (EGL) Ceiling Membrane Compiler, 60fps Frosted Stretch-Membrane Diffuser Preview & Metrics Engine."""

from __future__ import annotations

import gzip
import json
import logging
import struct
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import moderngl
import numpy as np
from PIL import Image
from scipy.optimize import nnls

from .config import CONTEXT_DIR, MEMBRANE_H, MEMBRANE_W, RENDER_FPS
from .downlights import COLS, ROWS, TRACK_NAME, export_track
from .glsl_lib import VERTEX_SHADER_SRC, build_membrane_fragment_shader
from .membrane_routing import MEMBRANE_ROUTE
from .whole_shader import build_whole_shader, event_texture, music_texture, show_shaders

logger = logging.getLogger(__name__)

_DIFFUSION_LUT_CACHE: dict[str, np.ndarray] | None = None
_ARTNET_LUT_CACHE: dict[str, Any] | None = None


def _get_artnet_lut() -> dict[str, Any]:
    """Precompute vectorized pixel -> (universe_slot, dmx_offset) scatter LUT from artnet_patch.json."""
    global _ARTNET_LUT_CACHE
    if _ARTNET_LUT_CACHE is None:
        ap = json.loads((CONTEXT_DIR / "artnet_patch.json").read_text(encoding="utf-8"))
        pixels = ap["pixels"]
        unis = sorted({int(p[3]) for p in pixels})
        uni_to_slot = {u: idx for idx, u in enumerate(unis)}
        wire_unis = np.array([max(0, u - 1) for u in unis], dtype=np.uint16)
        pix_xs = np.array([int(p[1]) for p in pixels], dtype=np.int32)
        pix_ys = np.array([int(p[2]) for p in pixels], dtype=np.int32)
        pix_slots = np.array([uni_to_slot[int(p[3])] for p in pixels], dtype=np.int32)
        pix_offs = np.array([int(p[4]) for p in pixels], dtype=np.int32)
        _ARTNET_LUT_CACHE = {
            "num_universes": len(unis),
            "wire_unis": wire_unis,
            "pix_xs": pix_xs,
            "pix_ys": pix_ys,
            "pix_slots": pix_slots,
            "pix_offs": pix_offs,
        }
    return _ARTNET_LUT_CACHE


def _ascii_safe(text: str) -> str:
    s = (text or "").replace("后", "REAR").replace("→", "->").replace("↔", "<->")
    return s.encode("ascii", "ignore").decode("ascii").strip()


def create_egl_context() -> moderngl.Context:
    try:
        return moderngl.create_context(standalone=True, backend="egl")
    except Exception:
        return moderngl.create_context(standalone=True)


def _get_diffusion_lut() -> dict[str, np.ndarray]:
    global _DIFFUSION_LUT_CACHE
    if _DIFFUSION_LUT_CACHE is None:
        with np.load(CONTEXT_DIR / "panel_diffusion_lut.npz", allow_pickle=False) as raw:
            panel = raw["panel_mask"]
            xy = np.stack([raw["led_x_idx"], raw["led_y_idx"]], axis=-1).astype(np.int16, copy=False)
            xy[~panel] = -1  # remap samples black outside each sealed panel.
            base = np.full((*panel.shape, 3), (10, 12, 16), dtype=np.uint8)
            base[panel] = (20, 22, 28)
            _DIFFUSION_LUT_CACHE = {
                "xy": xy, "panel": panel.astype(np.uint8), "base": base,
                "seam": raw["seam_mask"].astype(np.uint8),
                "frame": np.full_like(base, (46, 50, 62)),
                "bloom": (np.arange(256, dtype=np.float32) * 0.22).astype(np.uint8),
            }
    return _DIFFUSION_LUT_CACHE


def validate_membrane_shader(membrane_body: str, *, whole_song: bool = False) -> tuple[bool, str]:
    """Compile Ceiling Membrane GLSL shader in headless ModernGL; returns (ok, error_message)."""
    try:
        m_src = build_whole_shader(membrane_body) if whole_song else build_membrane_fragment_shader(membrane_body)
    except ValueError as exc:
        return False, str(exc)
    return _validate_shaders({"membrane": m_src})


def validate_show_program(program: dict[str, Any]) -> tuple[bool, str]:
    try:
        return _validate_shaders(show_shaders(program))
    except ValueError as exc:
        return False, str(exc)


def _validate_shaders(sources: dict[str, str]) -> tuple[bool, str]:
    ctx = create_egl_context()
    try:
        for target, source in sources.items():
            try:
                ctx.program(vertex_shader=VERTEX_SHADER_SRC, fragment_shader=source).release()
            except Exception as e:
                name = "筒灯 vec4 renderDownlight(Downlight d)" if target == "downlights" else "Membrane"
                return False, f"{name} GLSL compile error: {e}"
        return True, ""
    finally:
        ctx.release()


def _set_uniform(prog: moderngl.Program, name: str, val: Any) -> None:
    if name in prog:
        prog[name].value = val


def _render_frosted_membrane_bgr(mem_vis_rgb: np.ndarray, lut: dict[str, np.ndarray]) -> np.ndarray:
    """
    Fast vectorized physical stretch-membrane optical diffuser simulation (480x792 BGR).
    Projects each panel's real LEDs into its sealed panel interior via precomputed Voronoi LUT,
    applies frosted Gaussian diffusion strictly inside panel boundaries (zero cross-seam bleed),
    adds soft architectural bloom, and draws crisp charcoal aluminum seams.
    """
    filled = cv2.remap(mem_vis_rgb, lut["xy"], None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    blurred = cv2.GaussianBlur(filled, (11, 11), 3.4)
    diffused = cv2.bitwise_and(blurred, blurred, mask=lut["panel"])
    height, width = lut["panel"].shape
    small = cv2.GaussianBlur(mem_vis_rgb, (9, 9), 2.8)
    bloom = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    # The substrate and diffused RGB are integral, so floor after adding a positive
    # bloom is exactly a saturating byte add of its truncated value.
    result = cv2.add(cv2.max(lut["base"], diffused), cv2.LUT(bloom, lut["bloom"]))
    cv2.copyTo(lut["frame"], lut["seam"], result)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def _draw_downlights(panel: np.ndarray, frame: np.ndarray, numbers: list[list[int]]) -> None:
    """Desk view only. Effective RGB is the colour multiplied by the independent dimmer."""
    cv2.putText(panel, "FIXED DOWNLIGHTS    /    4 x 5", (16, 386), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (8, 252, 218), 1, cv2.LINE_AA)
    effective = frame[..., :3].astype("f4") * (frame[..., 3:] / 255.0)
    for r in range(ROWS):
        for c in range(COLS):
            x, y = 49 + c * 70, 420 + r * 54
            color = effective[r, c, ::-1]
            # Fixed rings remain visible in blackout, with fixture numbers below.
            for radius, gain in ((20, 0.09), (16, 0.23), (12, 1.0)):
                bgr = np.maximum(color * gain, (21, 25, 33) if radius == 12 else (14, 16, 22))
                cv2.circle(panel, (x, y), radius, tuple(bgr.tolist()), -1, cv2.LINE_AA)
            cv2.circle(panel, (x, y), 13, (67, 75, 90), 1, cv2.LINE_AA)
            cv2.putText(panel, str(numbers[r][c]), (x - 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.37, (188, 197, 216), 1, cv2.LINE_AA)
    cv2.putText(panel, "TITAN GRID    /    PREVIEW ONLY", (16, 634), cv2.FONT_HERSHEY_SIMPLEX,
                0.39, (165, 176, 198), 1, cv2.LINE_AA)


def _draw_ceiling_studio_frame(
    mem_rgba: np.ndarray,
    lut: dict[str, np.ndarray],
    zone_energies: dict[str, float],
    coverage_pct: float,
    active_peak_pct: float,
    contrast_pct: float,
    sym_pct: float,
    sec_label: str,
    energy_tier: int,
    progression_stage: int,
    is_ultimate_climax: bool,
    in_crossfade: bool,
    t_sec: float,
    dur_sec: float,
    bpm: float,
    sec_progress: float,
    stem_kick: float,
    stem_snare: float,
    stem_hihat: float,
    stem_bass: float,
    stem_piano: float,
    routing_lines: list[str],
    lyric_text: str,
    whole_song: bool = False,
    downlight_frame: np.ndarray | None = None,
    desk_numbers: list[list[int]] | None = None,
) -> np.ndarray:
    """Compose the studio monitor with five live instrumental meters."""
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[:, :] = (8, 9, 12)

    # 1. Header bar
    cv2.rectangle(canvas, (0, 0), (1280, 46), (15, 17, 23), -1)
    cv2.rectangle(canvas, (16, 12), (22, 34), (8, 252, 218), -1)  # BGR UMX neon green
    xfade_tag = " [XFADE]" if in_crossfade else ""
    tier_tag = f"S{progression_stage}/10 *CLIMAX{xfade_tag}" if is_ultimate_climax else f"S{progression_stage}/10 T{energy_tier}{xfade_tag}"
    cv2.putText(
        canvas,
        "UMX  //  WHOLE SONG  /  CONTINUOUS TIMELINE" if whole_song else f"UMX 3D LIVE-STEM SHOW // {sec_label.upper()} [{tier_tag}]",
        (32, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (8, 252, 218) if (is_ultimate_climax or in_crossfade) else (242, 246, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"T {t_sec:05.2f}s/{dur_sec:05.1f}s  BPM {bpm:.1f}  SYM {sym_pct:3.0f}%  COV {coverage_pct:4.1f}%  PEAK {active_peak_pct:3.0f}%",
        (650, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (175, 190, 210),
        1,
        cv2.LINE_AA,
    )

    # Combine RGB + W channel cleanly in perceptual space
    rgb_f = mem_rgba[:, :, :3].astype(np.float32)
    w_f = mem_rgba[:, :, 3:4].astype(np.float32) * 0.92
    mem_vis_rgb = np.clip(rgb_f + w_f, 0, 255).astype(np.uint8)

    # 2. HERO LEFT VIEWPORT: Frosted Stretch-Membrane Real Ceiling View (390 x 644, exact 160:264 ratio!)
    frosted_bgr = _render_frosted_membrane_bgr(mem_vis_rgb, lut)
    hero_w, hero_h = 390, 644
    hero_img = cv2.resize(frosted_bgr, (hero_w, hero_h), interpolation=cv2.INTER_AREA)
    hx0, hy0 = 28, 56
    cv2.rectangle(canvas, (hx0 - 2, hy0 - 2), (hx0 + hero_w + 2, hy0 + hero_h + 2), (55, 62, 76), 1)
    canvas[hy0 : hy0 + hero_h, hx0 : hx0 + hero_w] = hero_img
    led_y0 = hy0 + int(32.5 / 264.0 * hero_h)
    led_y1 = hy0 + int(40.5 / 264.0 * hero_h)
    cv2.rectangle(canvas, (hx0 + 34, led_y0), (hx0 + hero_w - 22, led_y1), (80, 120, 140), 1)
    cv2.putText(canvas, "FRONT WALL: LED SCREEN SLOT", (hx0 + 106, led_y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (130, 195, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "CENTER CEILING (Z1..Z6)", (hx0 + 106, hy0 + int(79.0 / 264.0 * hero_h)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 200, 160), 1, cv2.LINE_AA)
    cv2.putText(canvas, "REAR ELEVATION WALL (#32)", (hx0 + 114, hy0 + int(203.0 / 264.0 * hero_h)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 165, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "3D ARCHITECTURE: FRONT WALL + CEILING + REAR WALL", (hx0 + 4, 714), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (8, 252, 218), 1, cv2.LINE_AA)

    # 3. MIDDLE VIEWPORT: Raw 160x264 Physical LED Matrix (240x396) + 6 Architectural Zone Meters
    mx0, my0 = 446, 56
    raw_bgr = cv2.cvtColor(mem_vis_rgb, cv2.COLOR_RGB2BGR)
    raw_scaled = cv2.resize(raw_bgr, (240, 396), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(canvas, (mx0 - 2, my0 - 2), (mx0 + 242, my0 + 398), (48, 54, 66), 1)
    canvas[my0 : my0 + 396, mx0 : mx0 + 240] = raw_scaled
    cv2.putText(canvas, "RAW 160x264 LED MATRIX (4,459 PX)", (mx0, my0 + 414), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 165, 185), 1, cv2.LINE_AA)

    zx0, zy0, zw, zh = 446, 482, 400, 218
    cv2.rectangle(canvas, (zx0, zy0), (zx0 + zw, zy0 + zh), (14, 16, 22), -1)
    cv2.rectangle(canvas, (zx0, zy0), (zx0 + zw, zy0 + zh), (48, 54, 66), 1)
    cv2.putText(canvas, "ZONE LEVELS", (zx0 + 12, zy0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (8, 252, 218), 1, cv2.LINE_AA)
    zone_rows = [
        ("1. Z1..Z6 CENTER CEILING", zone_energies.get("Z", 0.0), (8, 252, 218)),
        ("2. L/R CORRIDOR CEILING", zone_energies.get("WINGS", 0.0), (0, 212, 255)),
        ("3. Q1..18 FRONT STAGE WALL", zone_energies.get("Q", 0.0), (255, 180, 30)),
        ("4. #32 REAR ELEVATION WALL", zone_energies.get("REAR", 0.0), (140, 165, 255)),
        ("5. d1 FRONT COVE [AUX]", zone_energies.get("d1", 0.0), (150, 150, 180)),
        ("6. d2 REAR COVE [AUX]", zone_energies.get("d2", 0.0), (170, 130, 200)),
    ]
    for zi, (zlabel, zval, zcol) in enumerate(zone_rows):
        zy = zy0 + 44 + zi * 28
        cv2.putText(canvas, f"{zlabel}", (zx0 + 12, zy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 205, 220), 1, cv2.LINE_AA)
        bx0, bx1 = zx0 + 235, zx0 + zw - 14
        cv2.rectangle(canvas, (bx0, zy - 10), (bx1, zy + 2), (28, 32, 42), -1)
        bw = int((bx1 - bx0) * max(0.0, min(1.0, zval)))
        if bw > 0:
            cv2.rectangle(canvas, (bx0, zy - 10), (bx0 + bw, zy + 2), zcol, -1)

    # 4. RIGHT PANEL: Instrumental Drivers + Current 4x8 Routing Matrix
    rx0, ry0, rw, rh = 874, 56, 378, 644
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (14, 16, 22), -1)
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (48, 54, 66), 1)
    cv2.putText(canvas, "INSTRUMENTS" if downlight_frame is not None else "MEMBRANE INSTRUMENTS",
                (rx0 + 16, ry0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (8, 252, 218), 1, cv2.LINE_AA)

    stage_label = "SONG PROGRESS" if whole_song else f"STAGE {progression_stage}/10 PHRASE" + (" [XFADE]" if in_crossfade else "")
    meters = [
        ("1. DRUMS: KICK", stem_kick, (8, 252, 218)),
        ("2. DRUMS: SNARE", stem_snare, (255, 85, 145)),
        ("3. DRUMS: HI-HAT", stem_hihat, (220, 120, 255)),
        ("4. BASS STEM (GROOVE)", stem_bass, (255, 165, 35)),
        ("5. PIANO / SYNTH STEM", stem_piano, (40, 220, 255)),
        (stage_label, sec_progress, (255, 1, 114)),
    ]
    for mi, (mlabel, mval, mcol) in enumerate(meters):
        my = ry0 + 58 + mi * 50
        cv2.putText(canvas, f"{mlabel}   {mval:.2f}", (rx0 + 16, my), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 215, 230), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (rx0 + 16, my + 8), (rx0 + rw - 16, my + 24), (28, 32, 42), -1)
        bw = int((rw - 32) * max(0.0, min(1.0, mval)))
        if bw > 0:
            cv2.rectangle(canvas, (rx0 + 16, my + 8), (rx0 + 16 + bw, my + 24), mcol, -1)

    cv2.line(canvas, (rx0 + 16, ry0 + 362), (rx0 + rw - 16, ry0 + 362), (40, 45, 58), 1)
    if downlight_frame is not None:
        _draw_downlights(canvas[ry0:ry0+rh, rx0:rx0+rw], downlight_frame, desk_numbers)
        return canvas
    if whole_song:
        routing_lines = ["FRONT WALL  Q1-Q18", "CEILING     Z1-Z6 / LEFT / RIGHT",
                         "REAR WALL   #32", "COVES       D1 / D2"]
    caption = "ONE PROGRAM / 29 BLOCKS" if whole_song else "4x8 PHRASE LIVE STEM -> BLOCK ROUTING:"
    cv2.putText(canvas, caption, (rx0 + 16, ry0 + 384), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (8, 252, 218), 1, cv2.LINE_AA)
    for ri, rline in enumerate(routing_lines[:4]):
        cv2.putText(canvas, rline[:46], (rx0 + 16, ry0 + 408 + ri * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 224, 238), 1, cv2.LINE_AA)

    cv2.line(canvas, (rx0 + 16, ry0 + 502), (rx0 + rw - 16, ry0 + 502), (40, 45, 58), 1)
    cv2.putText(canvas, f"ACTIVE COV: {coverage_pct:5.1f}%   PEAK: {active_peak_pct:5.1f}%", (rx0 + 16, ry0 + 528), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"CONTRAST:   {contrast_pct:5.1f}%   SYM:  {sym_pct:5.1f}%", (rx0 + 16, ry0 + 554), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (8, 252, 218), 1, cv2.LINE_AA)

    if lyric_text:
        safe_txt = _ascii_safe(lyric_text)
        if safe_txt:
            cv2.putText(canvas, "SYNCED LYRIC:", (rx0 + 16, ry0 + 590), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 150, 168), 1, cv2.LINE_AA)
            cv2.putText(canvas, safe_txt[:38], (rx0 + 16, ry0 + 618), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 255), 1, cv2.LINE_AA)

    return canvas


def render_ceiling_show(
    audio_path: Path,
    features_npz_path: Path,
    sections: list[dict[str, Any]],
    contracts_by_id: dict[str, dict[str, Any]],
    programs_by_id: dict[str, dict[str, Any]],
    lyrics: list[dict[str, Any]],
    bpm: float,
    output_dir: Path,
    export_videos: bool = True,
    export_artnet_only: bool = False,
    *,
    legacy_vocals: bool = False,
    whole_program: dict[str, Any] | None = None,
    on_frame: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """
    Render all ceiling membrane sections at 60fps on headless ModernGL GPU, compute true per-panel
    active peak luminance & spatial coverage metrics, and export H.264 MP4s.
    """
    whole_song = whole_program is not None
    if whole_song and legacy_vocals:
        raise ValueError("整曲程序不能使用旧版人声通道。")
    if legacy_vocals and not export_artnet_only:
        raise ValueError("旧版人声通道仅允许用于已完成节目的 Art-Net 回填。")
    with np.load(features_npz_path) as source:
        if legacy_vocals:
            if "membrane_route" in source.files:
                raise ValueError("新版灯膜特征不能使用旧版人声通道。")
        elif "membrane_route" not in source.files or str(source["membrane_route"]) != MEMBRANE_ROUTE:
            raise ValueError("灯膜需要独立的伴奏特征，请重新分析音频。")
        # Load once, keeping LED-only arrays out of every new render and metric.
        reserved = {"stem_vocal", "stem_vocal_echo", "mid_vocal"}
        feats = {k: source[k] for k in source.files if legacy_vocals or k not in reserved}
    t_arr = feats["t"]
    n_frames = len(t_arr)
    dur_sec = float(t_arr[-1]) + (1.0 / RENDER_FPS) if n_frames else 1.0

    if not n_frames:
        raise ValueError("声学分析没有可渲染的帧。")
    if whole_song:
        # One interval solely for reusing the export machinery. Acoustic markers are never GPU boundaries.
        dur_sec = float(t_arr[1]) * n_frames if n_frames > 1 else 1.0 / RENDER_FPS
        sections = [{"section_id": "whole_song", "role": "whole_song", "start_sec": 0.0, "end_sec": dur_sec}]
        contracts_by_id = {"whole_song": {}}
        lyrics = []

    mask_img = Image.open(CONTEXT_DIR / "block_id_mask.png").convert("RGBA")
    mask_np = np.array(mask_img)
    bid_map = mask_np[:, :, 0]
    active_led_mask = mask_np[:, :, 3] > 127

    # Precomputed boolean masks per architectural zone on 160x264 matrix
    zone_led_masks = {
        "d1": active_led_mask & (bid_map == 30),
        "Q": active_led_mask & (bid_map >= 1) & (bid_map <= 18),
        "WINGS": active_led_mask & ((bid_map == 33) | (bid_map == 34)),
        "Z": active_led_mask & (bid_map >= 21) & (bid_map <= 26),
        "REAR": active_led_mask & (bid_map == 32),
        "d2": active_led_mask & (bid_map == 31),
    }

    lut = _get_diffusion_lut()

    ctx = create_egl_context()
    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
    vbo = ctx.buffer(quad.tobytes())

    block_tex = ctx.texture((MEMBRANE_W, MEMBRANE_H), 4, mask_img.tobytes())
    block_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    block_tex.use(location=0)

    mem_tex = ctx.texture((MEMBRANE_W, MEMBRANE_H), 4)
    mem_fbo = ctx.framebuffer(color_attachments=[mem_tex])
    mem_tex_b = ctx.texture((MEMBRANE_W, MEMBRANE_H), 4)
    mem_fbo_b = ctx.framebuffer(color_attachments=[mem_tex_b])

    compiled_passes: dict[str, tuple[moderngl.Program, moderngl.VertexArray]] = {}
    music_tex = event_tex = None
    downlight_fbo = downlight_tex = downlight_frames = None
    try:
        if whole_program is not None:
            shaders = show_shaders(whole_program)
            sources = {"whole_song": shaders["membrane"]}
            if "downlights" in shaders and export_videos and not export_artnet_only:
                sources["downlights"] = shaders["downlights"]
                downlight_tex = ctx.texture((COLS, ROWS), 4)
                downlight_fbo = ctx.framebuffer(color_attachments=[downlight_tex])
                downlight_frames = np.zeros((n_frames, ROWS, COLS, 4), dtype=np.uint8)
        else:
            sources = {
                sec["section_id"]: build_membrane_fragment_shader(
                    programs_by_id[sec["section_id"]]["membrane_glsl_body"], legacy_vocals=legacy_vocals,
                ) for sec in sections
            }
        for sid, source_code in sources.items():
            mp = ctx.program(vertex_shader=VERTEX_SHADER_SRC, fragment_shader=source_code)
            _set_uniform(mp, "u_blockMask", 0)
            if whole_song:
                _set_uniform(mp, "u_duration", dur_sec)
                _set_uniform(mp, "u_bpm", float(bpm))
                _set_uniform(mp, "u_frameRate", float(RENDER_FPS))
                _set_uniform(mp, "u_frameCount", n_frames)
                if "u_music" in mp:
                    if music_tex is None:
                        pixels = music_texture(feats)
                        height, width, _ = pixels.shape
                        music_tex = ctx.texture((width, height), 4, pixels.tobytes(), dtype="f4")
                        music_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                        music_tex.use(location=1)
                    mp["u_music"].value = 1
                if "u_events" in mp:
                    if event_tex is None:
                        events = event_texture(feats)
                        height, width = events.shape
                        event_tex = ctx.texture((width, height), 1, events.tobytes(), dtype="f4")
                        event_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                        event_tex.use(location=2)
                    mp["u_events"].value = 2
            mvao = ctx.simple_vertex_array(mp, vbo, "in_pos")
            compiled_passes[sid] = (mp, mvao)
    except Exception:
        ctx.release()
        raise

    out_dir = output_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    mem_writer = None
    prev_writer = None
    artnet_gz = None
    artnet_lut = None
    dmx_frame_buf = None
    mem_raw_path = out_dir / "membrane_160x264_60fps_raw.mp4"
    prev_raw_path = out_dir / "director_preview_raw.mp4"
    artnet_gz_path = out_dir / "artnet_dmx_60fps.bin.gz"
    artnet_tmp_path = out_dir / "artnet_dmx_60fps.bin.gz.tmp"

    if export_videos and not export_artnet_only:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        mem_writer = cv2.VideoWriter(str(mem_raw_path), fourcc, RENDER_FPS, (MEMBRANE_W, MEMBRANE_H))
        prev_writer = cv2.VideoWriter(str(prev_raw_path), fourcc, RENDER_FPS, (1280, 720))
    if export_videos or export_artnet_only:
        artnet_lut = _get_artnet_lut()
        dmx_frame_buf = np.zeros((artnet_lut["num_universes"], 512), dtype=np.uint8)
        artnet_gz = gzip.open(str(artnet_tmp_path), "wb", compresslevel=5)
        artnet_gz.write(b"UMXART01")
        artnet_gz.write(struct.pack("<III", int(RENDER_FPS), int(artnet_lut["num_universes"]), int(n_frames)))
        artnet_gz.write(artnet_lut["wire_unis"].tobytes())

    sec_ends = [s["end_sec"] for s in sections]
    # Precompute section-start beat/bar offsets so u_secBeat / u_secBar / u_phrase2Bar start cleanly at 0.0 per section
    beat_idx_arr = feats["beat_index"] if "beat_index" in feats else np.zeros(n_frames, dtype=np.float32)
    bar_idx_arr = feats["bar_index"] if "bar_index" in feats else np.zeros(n_frames, dtype=np.float32)
    beat_phase_arr = feats["beat_phase"] if "beat_phase" in feats else np.zeros(n_frames, dtype=np.float32)
    bar_phase_arr = feats["bar_phase"] if "bar_phase" in feats else np.zeros(n_frames, dtype=np.float32)
    sec_start_beats: dict[str, float] = {}
    sec_start_bars: dict[str, float] = {}
    for s in sections:
        s_fi = int(np.clip(np.searchsorted(t_arr, s["start_sec"], side="left"), 0, max(0, n_frames - 1)))
        sec_start_beats[s["section_id"]] = float(beat_idx_arr[s_fi] + beat_phase_arr[s_fi])
        sec_start_bars[s["section_id"]] = float(bar_idx_arr[s_fi] + bar_phase_arr[s_fi])

    # Precompute Dual-FBO GPU Crossfade Windows across every adjacent 四八拍 phrase boundary
    boundary_windows: list[tuple[int, float, float, float, str]] = []
    for k in range(len(sections) - 1):
        s_out = sections[k]
        s_in = sections[k + 1]
        b_time = float(s_out["end_sec"])
        dur_out = max(0.5, float(s_out["end_sec"]) - float(s_out["start_sec"]))
        dur_in = max(0.5, float(s_in["end_sec"]) - float(s_in["start_sec"]))
        c_in = contracts_by_id[s_in["section_id"]]
        tr_type = str(c_in.get("entry_transition", "smooth_crossfade"))
        raw_w = 0.16 if tr_type == "hard_drop_cut" else float(c_in.get("transition_seconds", 1.35))
        half_w = min(0.5 * max(0.10, raw_w), 0.35 * dur_out, 0.35 * dur_in)
        boundary_windows.append((k, b_time, b_time - half_w, b_time + half_w, tr_type))

    # Precompute clean ASCII routing summary lines per phrase for the 60fps HUD
    routing_lines_by_id: dict[str, list[str]] = {}
    for s in sections:
        sid_r = s["section_id"]
        c_r = contracts_by_id[sid_r]
        rlines: list[str] = []
        for b_item in (c_r.get("stem_block_bindings") or [])[:4]:
            st_name = _ascii_safe(str(b_item.get("instrument_stem", ""))).upper()
            blks = ", ".join(_ascii_safe(str(x)) for x in (b_item.get("assigned_blocks") or []))
            if st_name and blks:
                rlines.append(f"> {st_name}: {blks}")
        routing_lines_by_id[sid_r] = rlines

    # Precompute active LED indices per atomic block (29 blocks) + zone subsets + EXACT 1-to-1 pixel bilateral mirror permutation
    active_ys, active_xs = np.where(active_led_mask)
    active_bids = bid_map[active_led_mask]
    unique_bids = sorted(int(b) for b in np.unique(active_bids) if b > 0)
    bid_led_indices = {b: np.where(active_bids == b)[0] for b in unique_bids}
    z_hero_led_idx = np.where((active_bids >= 21) & (active_bids <= 26))[0]
    q_wall_led_idx = np.where((active_bids >= 1) & (active_bids <= 18))[0]
    rear_wall_led_idx = np.where(active_bids == 32)[0]
    wings_led_idx = np.where((active_bids == 33) | (active_bids == 34))[0]
    cove_aux_led_idx = np.where((active_bids == 30) | (active_bids == 31))[0]

    coord_to_idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(active_ys, active_xs))}
    mirror_perm = np.arange(len(active_bids), dtype=np.int32)
    for i, (y, x, b) in enumerate(zip(active_ys, active_xs, active_bids)):
        yi, xi, bi = int(y), int(x), int(b)
        if 21 <= bi <= 26:
            mx = 162 - xi  # Z1..Z6 center X = 81
        elif bi == 32:
            mx = 160 - xi  # Rear Wall center X = 80
        elif (1 <= bi <= 18) or bi in (33, 34):
            mx = 164 - xi  # Q1..18 & L/R_WING center X = 82
        elif bi in (30, 31):
            mx = 166 - xi  # d1 & d2 9-bar coves center X = 83
        else:
            mx = xi
        mirror_perm[i] = coord_to_idx.get((yi, mx), i)

    slot_a_arr = feats["slot_env_a"] if "slot_env_a" in feats else np.zeros((n_frames, 3), dtype=np.float32)
    slot_b_arr = feats["slot_env_b"] if "slot_env_b" in feats else np.zeros((n_frames, 3), dtype=np.float32)
    stem_kick_arr = feats["stem_kick"] if "stem_kick" in feats else feats["kick_env"]
    stem_snare_arr = feats["stem_snare"] if "stem_snare" in feats else feats["snare_env"]
    stem_hihat_arr = feats["stem_hihat"] if "stem_hihat" in feats else feats["hihat_env"]
    z_kw_a_arr = feats["z_kick_wave_a"] if "z_kick_wave_a" in feats else np.repeat(stem_kick_arr[:, None], 3, axis=1)
    z_kw_b_arr = feats["z_kick_wave_b"] if "z_kick_wave_b" in feats else np.repeat(stem_kick_arr[:, None], 3, axis=1)
    rear_ke_arr = feats["rear_kick_echo"] if "rear_kick_echo" in feats else stem_kick_arr
    snare_echo_arr = feats["stem_snare_echo"] if "stem_snare_echo" in feats else stem_snare_arr
    stem_bass_arr = feats["stem_bass"] if "stem_bass" in feats else feats["sub_bass"]
    stem_piano_arr = feats["stem_piano"] if "stem_piano" in feats else feats["harmonic_curve"]
    piano_echo_arr = feats["stem_piano_echo"] if "stem_piano_echo" in feats else stem_piano_arr
    piano_voices_arr = feats["piano_voices"] if "piano_voices" in feats else np.zeros((n_frames, 4), dtype=np.float32)
    if legacy_vocals:
        stem_vocal_arr = feats["stem_vocal"] if "stem_vocal" in feats else feats["mid_vocal"]
        vocal_echo_arr = feats.get("stem_vocal_echo", stem_vocal_arr)

    def _render_phrase_frame(
        p_sec: dict[str, Any],
        p_contract: dict[str, Any],
        fi_cur: int,
        t_cur: float,
        target_fbo: moderngl.Framebuffer,
    ) -> np.ndarray:
        p_sid = p_sec["section_id"]
        # Continuous unclamped sec_time / sec_beat / sec_bar so incoming/outgoing waves NEVER freeze during crossfade pre-roll!
        p_sec_time = t_cur - float(p_sec["start_sec"])
        p_sec_dur = max(0.1, float(p_sec["end_sec"]) - float(p_sec["start_sec"]))
        p_sec_prog = float(np.clip(p_sec_time / p_sec_dur, 0.0, 1.0))
        p_sec_beat = float(beat_idx_arr[fi_cur] + beat_phase_arr[fi_cur]) - sec_start_beats[p_sid]
        p_sec_bar = float(bar_idx_arr[fi_cur] + bar_phase_arr[fi_cur]) - sec_start_bars[p_sid]
        p_phrase_2bar = float(int(max(0.0, p_sec_bar) // 2.0))

        u_map = {
            "u_resolution": (float(MEMBRANE_W), float(MEMBRANE_H)),
            "u_time": t_cur,
            "u_secTime": p_sec_time,
            "u_secProgress": p_sec_prog,
            "u_secBeat": p_sec_beat,
            "u_secBar": p_sec_bar,
            "u_phrase2Bar": p_phrase_2bar,
            "u_barPhase": float(feats["bar_phase"][fi_cur]),
            "u_beatPhase": float(feats["beat_phase"][fi_cur]),
            "u_barIndex": float(bar_idx_arr[fi_cur]),
            "u_beatIndex": float(beat_idx_arr[fi_cur]),
            "u_kickIndex": float(feats["kick_index"][fi_cur]) if "kick_index" in feats else 0.0,
            "u_snareIndex": float(feats["snare_index"][fi_cur]) if "snare_index" in feats else 0.0,
            "u_noteIndex": float(feats["note_index"][fi_cur]) if "note_index" in feats else 0.0,
            "u_chordIndex": float(feats["chord_index"][fi_cur]) if "chord_index" in feats else 0.0,
            "u_chordEnv": float(feats["chord_env"][fi_cur]) if "chord_env" in feats else float(feats["note_env"][fi_cur]),
            "u_localEnergy": float(feats["local_energy"][fi_cur]) if "local_energy" in feats else float(feats["rms"][fi_cur]),
            "u_power": float(feats["power_curve"][fi_cur]) if "power_curve" in feats else float(feats["rms"][fi_cur]),
            "u_energyTier": float(p_sec.get("energy_tier", 3)),
            "u_isUltimateClimax": 1.0 if p_sec.get("is_ultimate_climax", False) else 0.0,
            "u_slotEnvA": (float(slot_a_arr[fi_cur, 0]), float(slot_a_arr[fi_cur, 1]), float(slot_a_arr[fi_cur, 2])),
            "u_slotEnvB": (float(slot_b_arr[fi_cur, 0]), float(slot_b_arr[fi_cur, 1]), float(slot_b_arr[fi_cur, 2])),
            "u_stemKick": float(stem_kick_arr[fi_cur]),
            "u_stemSnare": float(stem_snare_arr[fi_cur]),
            "u_stemHihat": float(stem_hihat_arr[fi_cur]),
            "u_zKickWaveA": (float(z_kw_a_arr[fi_cur, 0]), float(z_kw_a_arr[fi_cur, 1]), float(z_kw_a_arr[fi_cur, 2])),
            "u_zKickWaveB": (float(z_kw_b_arr[fi_cur, 0]), float(z_kw_b_arr[fi_cur, 1]), float(z_kw_b_arr[fi_cur, 2])),
            "u_rearKickEcho": float(rear_ke_arr[fi_cur]),
            "u_stemSnareEcho": float(snare_echo_arr[fi_cur]),
            "u_stemBass": float(stem_bass_arr[fi_cur]),
            "u_stemPiano": float(stem_piano_arr[fi_cur]),
            "u_stemPianoEcho": float(piano_echo_arr[fi_cur]),
            "u_pianoVoices": (
                float(piano_voices_arr[fi_cur, 0]),
                float(piano_voices_arr[fi_cur, 1]),
                float(piano_voices_arr[fi_cur, 2]),
                float(piano_voices_arr[fi_cur, 3]),
            ),
            "u_kick": float(stem_kick_arr[fi_cur]),
            "u_snare": float(stem_snare_arr[fi_cur]),
            "u_hihat": float(stem_hihat_arr[fi_cur]),
            "u_noteEnv": float(feats["note_env"][fi_cur]),
            "u_notePitch": float(feats["note_pitch"][fi_cur]),
            "u_subBass": float(feats["sub_bass"][fi_cur]),
            "u_highAir": float(feats["high_air"][fi_cur]),
            "u_riser": float(feats["riser_slope"][fi_cur]),
            "u_rms": float(feats["rms"][fi_cur]),
        }
        if not whole_song:
            u_map.update(
                u_primaryColor=tuple(float(c) for c in p_contract["primary_rgb"][:3]),
                u_secondaryColor=tuple(float(c) for c in p_contract["secondary_rgb"][:3]),
                u_accentColor=tuple(float(c) for c in p_contract["accent_rgb"][:3]),
            )
        if legacy_vocals:
            u_map.update(
                u_stemVocal=float(stem_vocal_arr[fi_cur]),
                u_stemVocalEcho=float(vocal_echo_arr[fi_cur]),
                u_midVocal=float(feats["mid_vocal"][fi_cur]),
            )
        if downlight_fbo is not None:
            # Both passes read this exact instant, with independent RGBA outputs.
            # OpenGL row zero is also the first row read back into the desk grid.
            lamp_program, lamp_vao = compiled_passes["downlights"]
            for key, value in u_map.items():
                _set_uniform(lamp_program, key, value)
            _set_uniform(lamp_program, "u_resolution", (float(COLS), float(ROWS)))
            downlight_fbo.use()
            ctx.viewport = (0, 0, COLS, ROWS)
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            lamp_vao.render(moderngl.TRIANGLE_STRIP)
            downlight_frames[fi_cur] = np.frombuffer(downlight_fbo.read(components=4), "u1").reshape(ROWS, COLS, 4)
        mp_cur, mvao_cur = compiled_passes[p_sid]
        for uk, uv in u_map.items():
            _set_uniform(mp_cur, uk, uv)
        target_fbo.use()
        ctx.viewport = (0, 0, MEMBRANE_W, MEMBRANE_H)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        mvao_cur.render(moderngl.TRIANGLE_STRIP)
        raw_buf = np.frombuffer(target_fbo.read(components=4), dtype=np.uint8).reshape((MEMBRANE_H, MEMBRANE_W, 4))
        return np.flipud(raw_buf)

    per_sec_active_peak: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_cov: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_mean: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_contrast: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_contrast98: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_sym: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_z_mean: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_z_peak: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_cove_mean: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_flux: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_jerk: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_kick: dict[str, list[float]] = {s["section_id"]: [] for s in sections}
    per_sec_led_sum: dict[str, np.ndarray] = {s["section_id"]: np.zeros(len(active_bids), dtype=np.float64) for s in sections}
    per_sec_block_hits: dict[str, dict[int, int]] = {s["section_id"]: {b: 0 for b in unique_bids} for s in sections}

    # Interior-frame (non-crossfade) per-zone & live-stem series for true live_stem_coupling measurement
    per_sec_interior_zones: dict[str, dict[str, list[float]]] = {
        s["section_id"]: {"Z": [], "Q": [], "REAR": [], "WINGS": [], "ALL": []} for s in sections
    }
    per_sec_interior_stems: dict[str, list[list[float]]] = {s["section_id"]: [] for s in sections}
    per_sec_boundary_jump: dict[str, float] = {s["section_id"]: 0.0 for s in sections}

    prev_led_luma: np.ndarray | None = None
    prev2_led_luma: np.ndarray | None = None
    prev_frame_mean: float | None = None
    step_stride = 1 if (export_videos or export_artnet_only) else 3

    try:
        if export_videos and not export_artnet_only and not (mem_writer.isOpened() and prev_writer.isOpened()):
            raise RuntimeError("无法创建灯膜视频文件。")
        for fi in range(0, n_frames, step_stride):
            t_val = float(t_arr[fi])
            s_idx = 0
            for idx, e_t in enumerate(sec_ends):
                if t_val <= e_t or idx == len(sec_ends) - 1:
                    s_idx = idx
                    break
            sec = sections[s_idx]
            sid = sec["section_id"]
            contract = contracts_by_id[sid]

            sec_time = max(0.0, t_val - float(sec["start_sec"]))
            sec_dur = max(0.1, float(sec["end_sec"]) - float(sec["start_sec"]))
            sec_prog = float(np.clip(sec_time / sec_dur, 0.0, 1.0))

            # Check if t_val is inside a Dual-FBO GPU Silk Crossfade boundary window
            active_xfade: tuple[int, float, float, float, str] | None = None
            for bw in boundary_windows:
                if bw[2] <= t_val <= bw[3]:
                    active_xfade = bw
                    break

            if active_xfade is not None:
                bk, _b_time, ws, we, tr_type = active_xfade
                s_out, s_in = sections[bk], sections[bk + 1]
                rgba_out = _render_phrase_frame(s_out, contracts_by_id[s_out["section_id"]], fi, t_val, mem_fbo)
                rgba_in = _render_phrase_frame(s_in, contracts_by_id[s_in["section_id"]], fi, t_val, mem_fbo_b)
                u_xf = float(np.clip((t_val - ws) / max(1e-4, we - ws), 0.0, 1.0))
                alpha = 0.5 - 0.5 * float(np.cos(np.pi * u_xf))
                out_f = rgba_out.astype(np.float32)
                in_f = rgba_in.astype(np.float32)
                if tr_type == "blackout_breath":
                    breath = 1.0 - 0.55 * float(np.sin(np.pi * u_xf))
                    blended = ((1.0 - alpha) * out_f + alpha * in_f) * breath
                else:
                    lin = (1.0 - alpha) * out_f + alpha * in_f
                    rms_b = np.sqrt((1.0 - alpha) * (out_f ** 2) + alpha * (in_f ** 2))
                    blended = 0.55 * lin + 0.45 * rms_b
                mem_rgba = np.clip(blended, 0.0, 255.0).astype(np.uint8)
            else:
                mem_rgba = _render_phrase_frame(sec, contract, fi, t_val, mem_fbo)

            # Accurate per-LED perceptual brightness (max of R, G, B, W)
            led_rgba = mem_rgba[active_led_mask].astype(np.float32) / 255.0
            led_luma = np.maximum(np.max(led_rgba[:, :3], axis=1), led_rgba[:, 3])

            frame_active_peak = float(np.percentile(led_luma, 99.2))
            frame_cov = float(np.mean(led_luma > 0.10))
            frame_mean = float(np.mean(led_luma))
            frame_contrast = float(np.percentile(led_luma, 95) - np.percentile(led_luma, 25))
            frame_contrast98 = float(np.percentile(led_luma, 98) - np.percentile(led_luma, 25))
            frame_sym = float(np.clip(1.0 - float(np.mean(np.abs(led_luma - led_luma[mirror_perm]))) / max(0.15, frame_active_peak), 0.0, 1.0))
            frame_z_mean = float(np.mean(led_luma[z_hero_led_idx])) if len(z_hero_led_idx) else 0.0
            frame_z_peak = float(np.percentile(led_luma[z_hero_led_idx], 98)) if len(z_hero_led_idx) else 0.0
            frame_q_mean = float(np.mean(led_luma[q_wall_led_idx])) if len(q_wall_led_idx) else 0.0
            frame_rear_mean = float(np.mean(led_luma[rear_wall_led_idx])) if len(rear_wall_led_idx) else 0.0
            frame_wings_mean = float(np.mean(led_luma[wings_led_idx])) if len(wings_led_idx) else 0.0
            frame_cove_mean = float(np.mean(led_luma[cove_aux_led_idx])) if len(cove_aux_led_idx) else 0.0

            if prev_frame_mean is not None and active_xfade is not None:
                bk_id = sections[active_xfade[0] + 1]["section_id"]
                if abs(t_val - active_xfade[1]) <= 0.08:
                    per_sec_boundary_jump[bk_id] = max(per_sec_boundary_jump[bk_id], abs(frame_mean - prev_frame_mean))
            prev_frame_mean = frame_mean

            per_sec_active_peak[sid].append(frame_active_peak)
            per_sec_cov[sid].append(frame_cov)
            per_sec_mean[sid].append(frame_mean)
            per_sec_contrast[sid].append(frame_contrast)
            per_sec_contrast98[sid].append(frame_contrast98)
            per_sec_sym[sid].append(frame_sym)
            per_sec_z_mean[sid].append(frame_z_mean)
            per_sec_z_peak[sid].append(frame_z_peak)
            per_sec_cove_mean[sid].append(frame_cove_mean)
            per_sec_kick[sid].append(float(stem_kick_arr[fi]))
            per_sec_led_sum[sid] += led_luma
            b_hits = per_sec_block_hits[sid]
            for b, b_idxs in bid_led_indices.items():
                if float(np.mean(led_luma[b_idxs])) > 0.25:
                    b_hits[b] += 1

            # Record pure interior frames (outside crossfade windows) for uncontaminated live_stem_coupling
            if active_xfade is None:
                iz = per_sec_interior_zones[sid]
                iz["Z"].append(frame_z_mean)
                iz["Q"].append(frame_q_mean)
                iz["REAR"].append(frame_rear_mean)
                iz["WINGS"].append(frame_wings_mean)
                iz["ALL"].append(frame_mean)
                z_kw_mean = float(np.mean(z_kw_a_arr[fi]) + np.mean(z_kw_b_arr[fi])) * 0.5
                p_v_max = float(np.max(piano_voices_arr[fi]))
                per_sec_interior_stems[sid].append([
                    float(stem_kick_arr[fi]),
                    z_kw_mean,
                    float(stem_snare_arr[fi]),
                    float(stem_hihat_arr[fi]),
                    float(stem_bass_arr[fi]),
                    float(stem_piano_arr[fi]),
                    p_v_max,
                    float(piano_echo_arr[fi]),
                    float(rear_ke_arr[fi]),
                    float(snare_echo_arr[fi]),
                    float(feats["riser_slope"][fi]) if sec["role"] == "buildup_riser" else 0.0,
                ])

            if prev_led_luma is not None:
                per_sec_flux[sid].append(float(np.mean(np.abs(led_luma - prev_led_luma))))
                if prev2_led_luma is not None:
                    per_sec_jerk[sid].append(float(np.mean(np.abs(led_luma - 2.0 * prev_led_luma + prev2_led_luma))))
            prev2_led_luma = prev_led_luma
            prev_led_luma = led_luma

            if artnet_gz is not None and artnet_lut is not None and dmx_frame_buf is not None:
                dmx_frame_buf.fill(0)
                px_rgba = mem_rgba[artnet_lut["pix_ys"], artnet_lut["pix_xs"]]
                ps = artnet_lut["pix_slots"]
                po = artnet_lut["pix_offs"]
                dmx_frame_buf[ps, po] = px_rgba[:, 0]
                dmx_frame_buf[ps, po + 1] = px_rgba[:, 1]
                dmx_frame_buf[ps, po + 2] = px_rgba[:, 2]
                dmx_frame_buf[ps, po + 3] = px_rgba[:, 3]
                artnet_gz.write(dmx_frame_buf.tobytes())

            if export_videos and not export_artnet_only and mem_writer and prev_writer:
                rgb_f = mem_rgba[:, :, :3].astype(np.float32)
                w_f = mem_rgba[:, :, 3:4].astype(np.float32) * 0.92
                mem_vis = np.clip(rgb_f + w_f, 0, 255).astype(np.uint8)
                mem_writer.write(cv2.cvtColor(mem_vis, cv2.COLOR_RGB2BGR))

                full_luma = np.maximum(np.max(mem_rgba[:, :, :3].astype(np.float32), axis=2), mem_rgba[:, :, 3].astype(np.float32)) / 255.0
                z_eng = {zk: float(np.mean(full_luma[zm])) for zk, zm in zone_led_masks.items()}
                cur_lyric = ""
                for l in lyrics:
                    if l["start_sec"] <= t_val <= l["end_sec"]:
                        cur_lyric = l["text"]
                        break
                mon = _draw_ceiling_studio_frame(
                    mem_rgba, lut, z_eng, frame_cov * 100.0, frame_active_peak * 100.0, frame_contrast98 * 100.0, frame_sym * 100.0,
                    sid, int(sec.get("energy_tier", 3)), int(sec.get("progression_stage", 5)),
                    bool(sec.get("is_ultimate_climax", False)), active_xfade is not None,
                    t_val, dur_sec, bpm, sec_prog,
                    float(stem_kick_arr[fi]),
                    float(stem_snare_arr[fi]), float(stem_hihat_arr[fi]),
                    float(stem_bass_arr[fi]),
                    max(float(stem_piano_arr[fi]), float(np.max(piano_voices_arr[fi]))),
                    routing_lines_by_id.get(sid, []),
                    cur_lyric, whole_song=whole_song,
                    downlight_frame=downlight_frames[fi] if downlight_frames is not None else None,
                    desk_numbers=whole_program["downlight_layout"]["numbers"] if downlight_frames is not None else None,
                )
                prev_writer.write(mon)
            if on_frame and ((fi + 1) % RENDER_FPS == 0 or fi == n_frames - 1):
                on_frame(fi + 1, n_frames)
    finally:
        if artnet_gz is not None:
            artnet_gz.close()
        if mem_writer:
            mem_writer.release()
        if prev_writer:
            prev_writer.release()
        for mp, mvao in compiled_passes.values():
            mvao.release()
            mp.release()
        if downlight_fbo is not None:
            downlight_fbo.release()
            downlight_tex.release()
        mem_fbo_b.release()
        mem_tex_b.release()
        mem_fbo.release()
        mem_tex.release()
        if music_tex is not None:
            music_tex.release()
        if event_tex is not None:
            event_tex.release()
        block_tex.release()
        vbo.release()
        ctx.release()

    zone_pixel_weights = {
        "Z": float(len(z_hero_led_idx)),
        "Q": float(len(q_wall_led_idx)),
        "REAR": float(len(rear_wall_led_idx)),
        "WINGS": float(len(wings_led_idx)),
    }

    section_metrics: dict[str, dict[str, Any]] = {}
    for sec in sections:
        sid = sec["section_id"]
        peaks = np.array(per_sec_active_peak[sid] or [0.0], dtype=np.float32)
        covs = np.array(per_sec_cov[sid] or [0.0], dtype=np.float32)
        means = np.array(per_sec_mean[sid] or [0.0], dtype=np.float32)
        contrasts = np.array(per_sec_contrast[sid] or [0.0], dtype=np.float32)
        contrasts98 = np.array(per_sec_contrast98[sid] or [0.0], dtype=np.float32)
        syms = np.array(per_sec_sym[sid] or [1.0], dtype=np.float32)
        z_means = np.array(per_sec_z_mean[sid] or [0.0], dtype=np.float32)
        z_peaks = np.array(per_sec_z_peak[sid] or [0.0], dtype=np.float32)
        cove_means = np.array(per_sec_cove_mean[sid] or [0.0], dtype=np.float32)
        fluxes = np.array(per_sec_flux[sid] or [0.0], dtype=np.float32)
        jerks = np.array(per_sec_jerk[sid] or [0.0], dtype=np.float32)
        kicks = np.array(per_sec_kick[sid] or [0.0], dtype=np.float32)

        corr = 0.0
        if len(means) > 5 and np.std(means) > 1e-4 and np.std(kicks) > 1e-4:
            corr = float(np.corrcoef(means, kicks)[0, 1])

        if whole_song:
            section_metrics[sid] = {
                "frame_count": n_frames, "fps": RENDER_FPS,
                "whole_ceiling_mean_luma": round(float(np.mean(means)), 4),
                "active_peak_luma": round(float(np.percentile(peaks, 95)), 4),
                "spatial_coverage_mean_pct": round(float(np.mean(covs)) * 100, 1),
                "mean_optical_flux": round(float(np.mean(fluxes)), 5),
            }
            continue

        # Compute true Non-Negative Multi-Stem Live Coupling + Temporal Modulation Depth on interior frames
        iz = per_sec_interior_zones[sid]
        X_stems = np.asarray(per_sec_interior_stems[sid], dtype=np.float64)
        live_stem_coupling = 0.0
        temporal_mod_depth = 0.0
        if len(X_stems) >= 8:
            y_all_int = np.array(iz["ALL"], dtype=np.float64)
            p95_all = float(np.percentile(y_all_int, 95))
            p10_all = float(np.percentile(y_all_int, 10))
            temporal_mod_depth = float(np.clip((p95_all - p10_all) / max(0.08, p95_all), 0.0, 1.0))

            X_aug = np.column_stack([np.ones(len(X_stems), dtype=np.float64), X_stems])
            w_num = 0.0
            w_den = 0.0
            for zkey in ("Z", "Q", "REAR", "WINGS"):
                yz = np.array(iz[zkey], dtype=np.float64)
                if len(yz) != len(X_stems) or float(np.max(yz)) < 0.032:
                    continue
                p95_z = float(np.percentile(yz, 95))
                p10_z = float(np.percentile(yz, 10))
                mod_z = float(np.clip((p95_z - p10_z) / (0.45 * max(0.10, p95_z)), 0.0, 1.0))
                r_z = 0.0
                if np.std(yz) > 1e-4:
                    try:
                        coef, _ = nnls(X_aug, yz)
                        y_stem_pred = X_stems @ coef[1:]
                        if np.std(y_stem_pred) > 1e-5:
                            r_z = float(np.clip(np.corrcoef(yz, y_stem_pred)[0, 1], 0.0, 1.0))
                    except Exception:
                        r_z = 0.0
                z_w = zone_pixel_weights[zkey] * max(0.15, p95_z)
                w_num += z_w * (r_z * mod_z)
                w_den += z_w
            if w_den > 0.0:
                live_stem_coupling = float(np.clip(w_num / w_den, 0.0, 1.0))
        else:
            p95_all = float(np.percentile(means, 95))
            p10_all = float(np.percentile(means, 10))
            temporal_mod_depth = float(np.clip((p95_all - p10_all) / max(0.08, p95_all), 0.0, 1.0))
            live_stem_coupling = 0.50

        # Active spatial contrast on top 40% brightest frames (rewards musical breaths at dark floor!)
        active_thr = float(np.percentile(means, 60)) if len(means) >= 5 else 0.0
        active_mask = means >= active_thr
        active_spatial_contrast = float(np.mean(contrasts98[active_mask])) if np.any(active_mask) else float(np.mean(contrasts98))

        active_peak = float(np.percentile(peaks, 95))
        cov_mean = float(np.mean(covs))
        cov_peak = float(np.max(covs))
        mean_contrast = float(np.mean(contrasts))
        mean_sym = float(np.mean(syms))
        mean_led_map = (per_sec_led_sum[sid] / max(1, len(peaks))).astype(np.float32)
        ref_p98 = max(0.10, float(np.percentile(mean_led_map, 98)))
        spatial_balance = float(np.clip(1.0 - float(np.mean(np.abs(mean_led_map - mean_led_map[mirror_perm]))) / ref_p98, 0.0, 1.0))
        mean_flux = float(np.mean(fluxes))
        jerk_ratio = float(np.mean(jerks) / max(0.008, mean_flux))
        min_hit_frames = 1 if len(peaks) < 10 else 3
        lit_blocks = sum(1 for cnt in per_sec_block_hits[sid].values() if cnt >= min_hit_frames)
        cum_block_pct = (lit_blocks / max(1, len(unique_bids))) * 100.0
        expect_light = bool(sec.get("active_stems")) and sec["role"] not in ("pre_drop_silence", "outro")
        dead_black = expect_light and (active_peak < 0.25 or cov_peak < 0.005)
        too_dim = expect_light and active_peak < 0.45

        section_metrics[sid] = {
            "role": sec["role"],
            "energy_tier": int(sec.get("energy_tier", 3)),
            "progression_stage": int(sec.get("progression_stage", 5)),
            "is_ultimate_climax": bool(sec.get("is_ultimate_climax", False)),
            "active_stems": sec.get("active_stems", []),
            "live_stem_coupling": round(live_stem_coupling, 3),
            "temporal_mod_depth": round(temporal_mod_depth, 3),
            "max_boundary_frame_delta": round(float(per_sec_boundary_jump[sid]), 4),
            "spatial_balance": round(spatial_balance, 4),
            "bilateral_symmetry": round(mean_sym, 4),
            "ceiling_z_mean_luma": round(float(np.mean(z_means)), 3),
            "ceiling_z_peak_luma": round(float(np.percentile(z_peaks, 95)), 3),
            "cove_aux_mean_luma": round(float(np.mean(cove_means)), 3),
            "jerk_ratio": round(jerk_ratio, 3),
            "active_peak_luma": round(active_peak, 3),
            "spatial_coverage_mean_pct": round(cov_mean * 100.0, 1),
            "spatial_coverage_peak_pct": round(cov_peak * 100.0, 1),
            "cumulative_block_participation_pct": round(cum_block_pct, 1),
            "active_spatial_contrast": round(active_spatial_contrast, 3),
            "spatial_contrast": round(mean_contrast, 3),
            "whole_ceiling_mean_luma": round(float(np.mean(means)), 3),
            "mean_optical_flux": round(mean_flux, 4),
            "kick_correlation": round(corr, 3),
            "dead_black": dead_black,
            "too_dim": too_dim,
        }

    exported: dict[str, str] = {}
    if export_artnet_only:
        exported = {"artnet_stream": str(artnet_gz_path)}
    elif export_videos:
        mem_mp4 = out_dir / "membrane_160x264_60fps.mp4"
        prev_mp4 = out_dir / "director_preview_60fps.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mem_raw_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(mem_mp4)],
            check=True, capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(prev_raw_path),
                "-i", str(audio_path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                # A recording can end a few milliseconds before its nearest 60 Hz
                # boundary. -shortest would then discard the final preview frame.
                "-c:a", "aac", "-b:a", "192k", *([] if whole_song else ["-shortest"]),
                "-movflags", "+faststart",
                str(prev_mp4),
            ],
            check=True, capture_output=True,
        )
        if whole_song:
            for encoded in (mem_mp4, prev_mp4):
                capture = cv2.VideoCapture(str(encoded))
                try:
                    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                finally:
                    capture.release()
                if count != n_frames:
                    raise RuntimeError(f"{encoded.name} 含 {count} 帧，与灯光流的 {n_frames} 帧不符，已停止打包。")
        if downlight_frames is not None:
            section_metrics["whole_song"]["downlights"] = export_track(
                out_dir, whole_program["downlight_layout"], downlight_frames, n_frames,
            )
        for tmp in (mem_raw_path, prev_raw_path):
            tmp.unlink(missing_ok=True)
        exported = {
            "membrane_video": str(mem_mp4),
            "director_preview": str(prev_mp4),
            "artnet_stream": str(artnet_gz_path),
        }

        if downlight_frames is not None:
            exported["downlight_stream"] = str(out_dir / TRACK_NAME)

    # Never publish a partial frame stream if a render or either encoder fails.
    if artnet_gz is not None:
        artnet_tmp_path.replace(artnet_gz_path)
    return section_metrics, exported
