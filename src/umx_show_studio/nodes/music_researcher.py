"""Web Music Researcher Node: gathers public music reviews, genre sub-style, emotional consensus & cultural dossier."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import trafilatura
from ..config import MODEL_RESEARCHER
from ..context_bundle import get_full_track_audio_attachment
from ..llm_utils import invoke_structured
from ..state import CulturalDossier, ShowProjectState

logger = logging.getLogger(__name__)


def _search_netease_reviews(title: str, artist: str) -> dict[str, Any]:
    """Query NetEase Cloud Music public search + hot listener comments (乐评)."""
    query = f"{title} {artist}".strip()
    if not query or title in ("Unknown Track",):
        return {"found": False, "comments": []}
    try:
        with httpx.Client(timeout=8.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            r = client.get(
                "https://music.163.com/api/search/get/web",
                params={"s": query, "type": 1, "limit": 3},
            )
            songs = r.json().get("result", {}).get("songs", [])
            if not songs:
                return {"found": False, "comments": []}
            song = songs[0]
            sid = song["id"]
            cr = client.get(
                f"https://music.163.com/api/v1/resource/comments/R_SO_4_{sid}",
                params={"limit": 10, "offset": 0},
            )
            hot = cr.json().get("hotComments", [])
            comments = [
                {"likes": c.get("likedCount", 0), "text": (c.get("content") or "")}
                for c in hot
                if c.get("content")
            ]
            return {
                "found": True,
                "song_name": song.get("name"),
                "artists": [a.get("name") for a in song.get("artists", [])],
                "album": (song.get("album") or {}).get("name"),
                "hot_comments": comments,
            }
    except Exception as e:
        logger.debug("NetEase review search failed: %s", e)
        return {"found": False, "comments": []}


def _search_web_snippets(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Query DuckDuckGo + trafilatura for music reviews, genre classification & analysis."""
    results: list[dict[str, str]] = []
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                url = item.get("href", "")
                snippet = item.get("body", "")
                title = item.get("title", "")
                extracted = ""
                if url and len(results) < 2:
                    try:
                        downloaded = trafilatura.fetch_url(url)
                        if downloaded:
                            text = trafilatura.extract(downloaded, include_comments=False) or ""
                            extracted = text
                    except Exception:
                        pass
                results.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "excerpt": extracted,
                })
    except Exception as e:
        logger.info("Web search fallback (offline/rate-limited): %s", e)
    return results


def _gather_references(identity: dict[str, Any]) -> dict[str, Any]:
    title = identity.get("title", "Unknown Track")
    artist = identity.get("artist", "Unknown Artist")
    is_generic = title in ("开场秀", "Unknown Track") and artist == "Unknown Artist"

    netease_data = {} if is_generic else _search_netease_reviews(title, artist)
    web_hits: list[dict[str, str]] = []
    if not is_generic:
        q = f"{title} {artist} 乐评 曲风 情绪 分析 OR review genre"
        web_hits = _search_web_snippets(q, max_results=4)

    return {"netease_reviews": netease_data, "web_research_hits": web_hits}


def collect_references_node(state: ShowProjectState) -> dict[str, Any]:
    """Keep the original sources. Interpretation belongs to the whole-song conversation."""
    refs = _gather_references(state.get("song_identity") or {})
    comments = len(refs["netease_reviews"].get("hot_comments", []))
    hits = len(refs["web_research_hits"])
    return {
        "references": refs,
        "logs": [f"[资料] 乐评 {comments} 条，网页 {hits} 条，已汇入整曲资料"],
    }


def web_music_researcher_node(state: ShowProjectState) -> dict[str, Any]:
    """LangGraph Node: Synthesizes CulturalDossier from web reviews, NetEase hot comments, lyrics & acoustic metrics."""
    identity = state.get("song_identity") or {}
    acoustic = state.get("acoustic") or {}
    lyrics = state.get("lyrics") or []

    refs = _gather_references(identity)
    netease_data, web_hits = refs["netease_reviews"], refs["web_research_hits"]

    lyrics_sample = "\n".join(
        f"[{l['start_sec']:.1f}s] {l['text']}" for l in lyrics
    )
    sections_brief = [
        {
            "id": s["section_id"],
            "role": s["role"],
            "time": f"{s['start_sec']:.1f}s-{s['end_sec']:.1f}s",
            "bars": f"{s['start_bar']}-{s['end_bar']}",
            "progression_stage": s.get("progression_stage"),
            "energy": s["energy_mean"],
            "riser_slope": s["riser_slope"],
            "kick_hz": s["kick_density_hz"],
            "snare_hz": s["snare_density_hz"],
            "vocal": s["vocal_energy"],
            "active_stems": s.get("active_stems") or [],
            "stem_activities": s.get("stem_activities") or {},
        }
        for s in acoustic.get("sections", [])
    ]

    sys_prompt = (
        "你是世界顶级的演唱会音乐总监与灯光美学研究员。你拿到一首歌的**完整原生音频源文件**、音频识别结果、完整歌词时间轴、"
        "全网乐评/评论线索以及精密声学结构表，需要结合你直接听到的音频质感与所有分析数据，写出极其专业、深入骨髓的《歌曲人文与情绪调研档案》。\n"
        "要求：\n"
        "1. **直接倾听附带的完整原曲音频**：亲自听辨真实配器、人声/器乐音色质感、鼓组律动、留白呼吸、铺垫爬升与真正的情绪炸点/高潮秒点（即使歌曲没有联网乐评也要凭听觉做出世界级专业判断）。\n"
        "2. 精准判断曲风大类与细分流派（例如：如果是 DJ/电音，明确区分 Melodic Techno / Progressive House / "
        "Hardstyle / Big Room / Cyberpunk Midtempo / Future Bass；如果是情歌，明确区分钢琴抒情 / 流行摇滚 / R&B；"
        "如果是纯器乐展厅开场秀，明确其管弦史诗/赛博电子/科技感定位）。\n"
        "3. 深入剖析这首歌给人带来的真实情绪与想要表达的内核，不要泛泛而谈，要指出哪几段是铺垫、哪一段是封神高潮/泪点/炸点。\n"
        "4. 视觉隐喻和色彩建议只描述整体气质、器乐与色彩。歌词和演唱分析保留在调研档案中，"
        "不要建议灯膜跟随人声、气口或歌词，这些联动预留给未来 LED 大屏。"
    )
    user_payload = {
        "song_identity": identity,
        "acoustic_overview": {
            "bpm": acoustic.get("bpm"),
            "duration_sec": acoustic.get("duration_sec"),
            "vocal_ratio": acoustic.get("vocal_ratio"),
            "overall_energy": acoustic.get("overall_energy"),
            "key_moments": acoustic.get("key_moments") or [],
            "sections": sections_brief,
        },
        "lyrics_timeline_full": lyrics_sample or "(纯器乐 / 无明显人声歌词)",
        "netease_reviews": netease_data,
        "web_research_hits": web_hits,
    }

    audio_attachments = get_full_track_audio_attachment(
        state.get("audio_path"),
        state.get("output_dir"),
        acoustic.get("duration_sec"),
    )

    dossier = invoke_structured(
        model_name=MODEL_RESEARCHER,
        schema=CulturalDossier,
        system_prompt=sys_prompt,
        user_content=json.dumps(user_payload, ensure_ascii=False, indent=2),
        temperature=0.3,
        timeout=240,
        audio_attachments=audio_attachments,
    )

    sources = list(dossier.sources_consulted)
    if netease_data.get("found"):
        sources.append("NetEase Cloud Music Hot Comments")
    for h in web_hits:
        if h.get("url"):
            sources.append(h["url"])
    dossier.sources_consulted = list(dict.fromkeys(sources))[:8]

    return {
        "cultural_dossier": dossier.model_dump(),
        "logs": [
            f"[MusicResearcher] genre='{dossier.genre_primary} / {dossier.genre_substyle}', "
            f"sources={len(dossier.sources_consulted)}, core='{dossier.emotional_core[:60]}...'"
        ],
    }
