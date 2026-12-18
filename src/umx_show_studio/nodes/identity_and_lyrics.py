"""Song Identity (Mutagen + ShazamIO) & Synced Lyrics Alignment (syncedlyrics + NetEase + faster-whisper fallback)."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from mutagen import File as MutagenFile

from ..config import MODELS_DIR
from ..state import LyricLine, ShowProjectState, SongIdentity

logger = logging.getLogger(__name__)


def _parse_lrc(lrc_text: str) -> list[LyricLine]:
    pattern = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\](.*)")
    raw_items: list[tuple[float, str]] = []
    for line in lrc_text.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        mm = int(m.group(1))
        ss = int(m.group(2))
        ms_str = (m.group(3) or "0").ljust(3, "0")[:3]
        t = mm * 60.0 + ss + int(ms_str) / 1000.0
        txt = m.group(4).strip()
        if txt:
            raw_items.append((t, txt))
    raw_items.sort(key=lambda x: x[0])
    out: list[LyricLine] = []
    for i, (t, txt) in enumerate(raw_items):
        end_t = raw_items[i + 1][0] if i + 1 < len(raw_items) else t + 4.0
        out.append(LyricLine(start_sec=round(t, 3), end_sec=round(max(t + 0.4, end_t), 3), text=txt))
    return out


def _read_mutagen_meta(audio_path: Path) -> tuple[str, str, str, float]:
    title = audio_path.stem
    artist = ""
    album = ""
    duration = 0.0
    try:
        mf = MutagenFile(str(audio_path), easy=True)
        if mf is not None:
            if getattr(mf, "info", None) and getattr(mf.info, "length", None):
                duration = float(mf.info.length)
            if mf.tags:
                t = mf.tags.get("title")
                a = mf.tags.get("artist")
                al = mf.tags.get("album")
                if t and str(t[0]).strip():
                    title = str(t[0]).strip()
                if a and str(a[0]).strip():
                    artist = str(a[0]).strip()
                if al and str(al[0]).strip():
                    album = str(al[0]).strip()
    except Exception as e:
        logger.debug("mutagen read failed: %s", e)
    return title, artist, album, duration


async def _recognize_shazam(audio_path: Path) -> dict[str, Any] | None:
    try:
        from shazamio import Shazam
        shazam = Shazam()
        res = await asyncio.wait_for(shazam.recognize(str(audio_path)), timeout=25.0)
        track = res.get("track") if isinstance(res, dict) else None
        if track and track.get("title"):
            return {
                "title": str(track.get("title", "")).strip(),
                "artist": str(track.get("subtitle", "")).strip(),
                "genre": str(track.get("genres", {}).get("primary", "")).strip(),
            }
    except Exception as e:
        logger.info("ShazamIO recognition skipped/unmatched: %s", e)
    return None


def _fetch_synced_lyrics(title: str, artist: str) -> list[LyricLine]:
    query = f"{title} {artist}".strip()
    if not query or title in ("开场秀", "Unknown Track"):
        return []
    # 1. Try open-source syncedlyrics (NetEase / LRCLIB / Musixmatch)
    try:
        import syncedlyrics
        lrc = syncedlyrics.search(query, synced_only=True)
        if lrc:
            parsed = _parse_lrc(lrc)
            if parsed:
                return parsed
    except Exception as e:
        logger.debug("syncedlyrics failed: %s", e)

    # 2. Direct NetEase Cloud Music public search + lyric API fallback
    try:
        with httpx.Client(timeout=8.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            r = client.get(
                "https://music.163.com/api/search/get/web",
                params={"s": query, "type": 1, "limit": 3},
            )
            songs = r.json().get("result", {}).get("songs", [])
            if songs:
                sid = songs[0]["id"]
                lr = client.get(
                    "https://music.163.com/api/song/lyric",
                    params={"id": sid, "lv": 1, "tv": -1},
                )
                lrc = lr.json().get("lrc", {}).get("lyric", "")
                if lrc:
                    return _parse_lrc(lrc)
    except Exception as e:
        logger.debug("NetEase lyric fallback failed: %s", e)
    return []


def _whisper_vocal_fallback(vocals_wav: Path) -> list[LyricLine]:
    if not vocals_wav.exists():
        return []
    try:
        from faster_whisper import WhisperModel
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(MODELS_DIR))
        segments, _ = model.transcribe(str(vocals_wav), word_timestamps=True, vad_filter=True)
        lines: list[LyricLine] = []
        for seg in segments:
            txt = (seg.text or "").strip()
            if txt and len(txt) >= 2:
                lines.append(LyricLine(
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(float(seg.end), 3),
                    text=txt,
                ))
        return lines
    except Exception as e:
        logger.warning("faster-whisper fallback failed: %s", e)
        return []


def identify_and_lyrics_node(state: ShowProjectState) -> dict[str, Any]:
    """LangGraph Node: Audio fingerprint song ID + synced lyrics alignment (with Whisper vocal fallback)."""
    audio_path = Path(state["audio_path"])
    acoustic = state.get("acoustic") or {}
    vocal_ratio = float(acoustic.get("vocal_ratio", 0.0))

    title, artist, album, duration = _read_mutagen_meta(audio_path)
    if duration <= 0.0:
        duration = float(acoustic.get("duration_sec", 0.0))
    source = "id3_metadata" if artist else "filename"

    # Run ShazamIO audio fingerprint
    try:
        shaz = asyncio.run(_recognize_shazam(audio_path))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        shaz = loop.run_until_complete(_recognize_shazam(audio_path))
        loop.close()

    if shaz and shaz.get("title"):
        title = shaz["title"]
        if shaz.get("artist"):
            artist = shaz["artist"]
        source = "shazamio_fingerprint"

    is_vocal = vocal_ratio >= 0.18
    lyrics: list[LyricLine] = []
    if is_vocal or source == "shazamio_fingerprint":
        lyrics = _fetch_synced_lyrics(title, artist)
        if not lyrics and is_vocal:
            stems_dir = acoustic.get("stems_dir")
            if stems_dir:
                lyrics = _whisper_vocal_fallback(Path(stems_dir) / "vocals.wav")

    # Annotate sections with lyrics excerpts if present
    updated_acoustic = dict(acoustic)
    if lyrics and updated_acoustic.get("sections"):
        for sec in updated_acoustic["sections"]:
            s0, s1 = sec["start_sec"], sec["end_sec"]
            excerpts = [l.text for l in lyrics if l.start_sec >= s0 - 0.5 and l.start_sec < s1]
            sec["lyrics_excerpt"] = " / ".join(excerpts[:4])

    identity = SongIdentity(
        title=title,
        artist=artist or "Unknown Artist",
        album=album,
        source=source,
        duration_sec=round(duration, 3),
        is_vocal=is_vocal or bool(lyrics),
        vocal_ratio=vocal_ratio,
    )

    return {
        "song_identity": identity.model_dump(),
        "lyrics": [l.model_dump() for l in lyrics],
        "acoustic": updated_acoustic,
        "logs": [
            f"[Identity&Lyrics] '{identity.title}' - '{identity.artist}' (via {source}), "
            f"vocal={identity.is_vocal}, lyric_lines={len(lyrics)}"
        ],
    }
