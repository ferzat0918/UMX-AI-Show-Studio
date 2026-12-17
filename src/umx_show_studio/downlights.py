"""Logical fixed lights in Titan desk order. No device addresses or control protocol."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .config import CONTEXT_DIR, RENDER_FPS

# Canonical digest from tools/downlight_patch.py. A different show requires a new audit.
PATCH_SHA256 = "f20045b17fd03048d0daddfad10baf7eec72122d547c7bdb9d63a92fe931ba6f"
ROWS, COLS = 4, 5
TRACK_NAME = "downlights_60fps.bin"
HEADER = struct.Struct("<8sIIII20B")


def desk_layout() -> dict[str, Any]:
    patch = json.loads((CONTEXT_DIR / "downlights_zt.json").read_text(encoding="utf-8"))
    canonical = json.dumps(patch, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != PATCH_SHA256:
        raise ValueError("筒灯配接表与已核对的 ZT 工程不一致，请重新核对。")
    by_cell = {(f["y"], f["x"]): f["number"] for f in patch["fixtures"]}
    return {
        "space": "titan_zt", "rows": ROWS, "columns": COLS,
        "numbers": [[by_cell[r, c] for c in range(COLS)] for r in range(ROWS)],
        "fixed": True, "physical_positions_verified": False, "channels_verified": False,
    }


def check_layout(layout: dict[str, Any]) -> list[int]:
    # The saved grid, not the current patch, travels with the source on resume and replay.
    numbers = layout.get("numbers")
    if (layout.get("space") != "titan_zt" or layout.get("fixed") is not True
            or layout.get("physical_positions_verified") is not False or layout.get("channels_verified") is not False
            or (layout.get("rows"), layout.get("columns")) != (ROWS, COLS)
            or not isinstance(numbers, list) or len(numbers) != ROWS
            or any(not isinstance(row, list) or len(row) != COLS for row in numbers)):
        raise ValueError("筒灯程序的控台灯位表不完整或版本不匹配。")
    flat = [n for row in numbers for n in row]
    if any(type(n) is not int for n in flat) or flat != list(range(32, 12, -1)):
        raise ValueError("筒灯程序的灯号和控台排列不符。")
    return flat


def export_track(folder: Path, layout: dict[str, Any], samples: np.ndarray, frame_count: int) -> dict[str, Any]:
    """One RGB + separate dimmer byte per fixture. Keep it out of UMXART01."""
    numbers = check_layout(layout)
    if samples.dtype != np.uint8 or samples.shape != (frame_count, ROWS, COLS, 4) or not frame_count:
        raise ValueError("筒灯与灯膜帧数或数据格式不符。")
    header = HEADER.pack(b"UMXDL001", RENDER_FPS, frame_count, ROWS, COLS, *numbers)
    target = folder / TRACK_NAME
    tmp = target.with_suffix(".bin.tmp")
    with tmp.open("wb") as out:
        out.write(header)
        out.write(samples.tobytes())
    if tmp.stat().st_size != HEADER.size + frame_count * ROWS * COLS * 4:
        raise RuntimeError("筒灯帧文件写入不完整。")
    visible = np.max(samples[..., :3], axis=-1).astype(np.uint16) * samples[..., 3]
    lit = visible >= 128  # rounds to at least one visible byte
    stats = {
        "frame_count": frame_count, "fps": RENDER_FPS, "fixtures_used": int(lit.any(axis=0).sum()),
        "active_frames": int(lit.any(axis=(1, 2)).sum()), "peak_lights": int(lit.sum(axis=(1, 2)).max()),
        "sha256": hashlib.sha256(tmp.read_bytes()).hexdigest(),
    }
    tmp.replace(target)
    return stats
