"""Read-only, time-indexed instrument data for the current whole-song conversation."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import RENDER_FPS
from .membrane_routing import MEMBRANE_ROUTE
from .whole_shader import EVENTS, TRACKS, instrumental_curves

TOOL_NAME = "lookup_music"
CHANNELS = [*TRACKS, *(f"voice{i}" for i in range(4))]
EVENT_KEYS = list(EVENTS.values())
# Bound each page, not the accessible duration. A query can continue at next_start_sec.
PAGE_VALUES = 4096
LOOKUP_TOOL = {
    "type": "function", "name": TOOL_NAME, "strict": True,
    "description": (
        "只读查询本曲器乐数据，时间为全曲秒数，左闭右开。frames 返回指定轨迹的逐帧值，"
        "bars 返回指定轨迹按小节汇总的均值和峰值，events 返回指定事件的精确秒点。"
        "如有 next_start_sec，用它替换 start_sec 继续原查询。可同时查询不同区间。"
    ),
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "view": {"type": "string", "enum": ["frames", "bars", "events"]},
            "tracks": {"type": "array", "items": {"type": "string", "enum": CHANNELS + EVENT_KEYS},
                       "description": "frames 和 bars 用 music_index.tracks 中的名称，events 用 event_counts 中的名称。"},
            "start_sec": {"type": "number"},
            "end_sec": {"type": "number"},
        },
        "required": ["view", "tracks", "start_sec", "end_sec"],
    },
}


def _times(values: np.ndarray) -> np.ndarray:
    """Use the same microsecond grid for searches, results and pagination cursors."""
    t = np.round(values.astype(np.float64), 6)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("器乐分析时间轴无效，请重新分析。")
    return t


class MusicIndex:
    """The model supplies only an interval and channel names, never a file or project ID."""

    def __init__(self, state: dict[str, Any], *, expected_sha256: str | None = None):
        acoustic = state["acoustic"]
        path = Path(state["output_dir"]).resolve() / "features_60fps.npz"
        if path.is_symlink() or Path(acoustic["features_npz_path"]).resolve() != path:
            raise ValueError("器乐轨迹与当前工程不匹配。")
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("器乐分析在会话中发生变化，已停止以避免混用版本。")
        with np.load(io.BytesIO(raw), allow_pickle=False) as features:
            if str(features.get("membrane_route", "")) != MEMBRANE_ROUTE:
                raise ValueError("缺少独立器乐分析，请重新分析音频。")
            self.t = _times(features["t"])
            self.curves = instrumental_curves(features)
            self.events = {key: _times(features[key]) for key in EVENT_KEYS}
        self.duration = float(acoustic["duration_sec"])
        if (not math.isfinite(self.duration) or self.t[0] < 0 or self.t[-1] >= self.duration
                or np.any(np.diff(self.t) <= 0)):
            raise ValueError("器乐轨迹与曲长不匹配。")
        downbeats = self.events["downbeats"]
        self.edges = np.unique([0.0, *downbeats[(downbeats > 0) & (downbeats < self.duration)], self.duration])

    def describe(self) -> dict[str, Any]:
        return {
            "tool": TOOL_NAME, "duration_sec": self.duration, "frame_count": len(self.t), "fps": RENDER_FPS,
            "tracks": list(self.curves),
            "event_counts": {k: len(v) for k, v in self.events.items()},
            "bar_starts_sec": self.edges[:-1].tolist(),
            "guide": (
                "任意秒区间可查 frames 逐帧强度或 bars 小节统计，数值归一化到 0–1。"
                "轨迹名对应 GLSL musicAt(t) 字段，voice0–3 对应 voices.xyzw 四路钢琴或合成器。"
                "events 可查 event_counts 中的拍点和起音。实时渲染始终读取全曲原始数据。"
            ),
        }

    def lookup(self, arguments: str) -> dict[str, Any]:
        """Return repairable argument errors to the model without reflecting arbitrary input."""
        try:
            q = json.loads(arguments)
        except (TypeError, ValueError, RecursionError):
            return {"error": "请用合法 JSON 提交查询。"}
        if not isinstance(q, dict) or set(q) != {"view", "tracks", "start_sec", "end_sec"}:
            return {"error": "只接受 view、tracks、start_sec、end_sec 四项参数。"}
        view, names = q["view"], q["tracks"]
        if view not in ("frames", "bars", "events"):
            return {"error": "view 必须为 frames、bars 或 events。"}
        valid = self.events if view == "events" else self.curves
        if (not isinstance(names, list) or not names or len(names) > len(valid)
                or not all(isinstance(k, str) and k in valid for k in names) or len(set(names)) != len(names)):
            return {"error": "请从此查询类型的索引中选择一项或多项，不要重复。", "available": list(valid)}
        a, b = q["start_sec"], q["end_sec"]
        if not all(type(x) in (int, float) and 0 <= x <= self.duration for x in (a, b)) or a >= b:
            return {"error": "请使用 0 ≤ start_sec < end_sec ≤ 曲长的区间。", "duration_sec": self.duration}
        result = {"view": view, "start_sec": a, "end_sec": b}
        if view == "events":
            # Page all requested lanes at the same time, so simultaneous onsets stay together.
            times = {k: self.events[k] for k in names}
            hits = {k: t[t.searchsorted(a):t.searchsorted(b)] for k, t in times.items()}
            merged = np.sort(np.concatenate(list(hits.values())))
            if len(merged) > PAGE_VALUES:
                cutoff = float(merged[PAGE_VALUES])
                if cutoff == merged[0]:
                    cutoff = next((float(t) for t in merged if t > cutoff), b)
                if cutoff < b:
                    result["next_start_sec"] = cutoff
                    hits = {k: t[:t.searchsorted(cutoff)] for k, t in hits.items()}
            result["events_sec"] = {k: t.tolist() for k, t in hits.items()}
        elif view == "frames":
            i, j = self.t.searchsorted([a, b]).tolist()
            stop = min(j, i + PAGE_VALUES // (1 + len(names)))
            if stop < j:
                result["next_start_sec"] = float(self.t[stop])
            result["first_frame"] = i
            result["times_sec"] = self.t[i:stop].tolist()
            result["tracks"] = {
                k: np.round(self.curves[k][i:stop].astype(np.float64), 5).tolist() for k in names
            }
        else:
            # Clip the first and last bar to the requested time range, including the pickup.
            edges = [a, *self.edges[(self.edges > a) & (self.edges < b)].tolist(), b]
            limit = PAGE_VALUES // (2 + 2 * len(names))
            if len(edges) > limit + 1:
                result["next_start_sec"] = edges[limit]
                edges = edges[:limit + 1]
            bars = []
            for start, end in zip(edges, edges[1:]):
                i, j = self.t.searchsorted([start, end])
                if j > i:
                    bars.append({
                        "sec": [start, end],
                        "mean": [round(float(self.curves[k][i:j].mean()), 5) for k in names],
                        "peak": [round(float(self.curves[k][i:j].max()), 5) for k in names],
                    })
            result.update(columns=names, bars=bars)
        return result
