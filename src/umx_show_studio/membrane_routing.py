"""Keep the membrane's musical inputs separate from the original mix and future LED track."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, get_args

MEMBRANE_ROUTE = "instrumental_v1"
Instrument = Literal["drums_kick", "drums_snare", "drums_hihat", "bass_groove", "piano_synth"]
INSTRUMENTS = get_args(Instrument)
MEMBRANE_RULE = (
    "灯膜只跟随实际发声的鼓组、贝斯、钢琴、合成器等伴奏及其器乐回声。"
    "人声、和声演唱、气口、歌词和人声回声只预留给未来的 LED 大屏。"
    "禁止用它们或按演唱秒点编写的定时器驱动任何灯膜的明暗、颜色、运动、转场。"
    "没有活跃乐器时保持静态暗底，不补拍。没有伴奏附件时只按器乐数据编排。\n"
)

_VOCAL_CUE = re.compile(
    r"vocal|lyrics?|singing|singer|\bvoice\b|人声|主唱|歌声|歌词|唱词|演唱|气口|清唱|合唱|吟唱|歌手",
    re.IGNORECASE,
)
_TIMED_NOTE = re.compile(r"\d+:\d+|\d+(?:\.\d+)?\s*(?:秒|s\b|sec\b)", re.IGNORECASE)


def has_vocal_cue(text: str) -> bool:
    return bool(_VOCAL_CUE.search(text))


def instrumental_audio_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / "_llm_audio_cache" / "instrumental.wav"


def membrane_section(section: dict[str, Any]) -> dict[str, Any]:
    """Project a phrase without mutating the full research/LED record."""
    result = {k: v for k, v in section.items() if k not in ("vocal_energy", "lyrics_excerpt")}
    active = [k for k in section.get("active_stems") or [] if k in INSTRUMENTS]
    result.update(
        active_stems=active,
        stem_activities={k: v for k, v in (section.get("stem_activities") or {}).items() if k in INSTRUMENTS},
        dominant_stem=active[0] if active else "rest",
    )
    return result


def membrane_acoustics(acoustic: dict[str, Any]) -> dict[str, Any]:
    sections = [membrane_section(s) for s in acoustic.get("sections", [])]
    result = {k: v for k, v in acoustic.items() if k not in ("vocal_ratio", "stems_dir")}
    result["sections"] = sections
    result["key_moments"] = [
        moment for moment in acoustic.get("key_moments", [])
        if not has_vocal_cue(str(moment.get("dominant_stem", "")))
    ]
    return result


def membrane_metadata(identity: dict[str, Any], dossier: dict[str, Any]) -> dict[str, Any]:
    # Research can hear the song and analyze lyrics. Pass on style, never timed
    # commentary, listener quotes, lyric themes or suggested vocal cues.
    def untimed(text: str) -> bool:
        return not has_vocal_cue(text) and not _TIMED_NOTE.search(text)

    style = {}
    for name in ("genre_primary", "genre_substyle", "emotional_core", "color_psychology_notes",
                 "recommended_visual_motifs"):
        value = dossier.get(name)
        if isinstance(value, list):
            value = [s for s in value if untimed(s)]
        if value and (isinstance(value, list) or untimed(value)):
            style[name] = value
    return {
        "song_identity": {k: identity[k] for k in ("title", "artist", "album", "duration_sec") if k in identity},
        "cultural_dossier": style,
    }
