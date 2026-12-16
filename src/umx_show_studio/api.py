"""FastAPI Server + SSE Pipeline Stream for UMX AI Show Studio (port 8095)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import shutil
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import CONTEXT_DIR, JOBS_DIR, LIVE_AGENT_URL, STUDIO_LAN_URL, WEB_DIR
from .graph import build_show_studio_graph
from .renderer import render_ceiling_show

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("umx_show_studio.api")

app = FastAPI(title="UMX AI Show Studio", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_studio_assets(request: Request, call_next):
    resp = await call_next(request)
    p = request.url.path
    if p in ("/", "/index.html", "/app.js", "/styles.css"):
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return resp

JOBS_DIR.mkdir(parents=True, exist_ok=True)
_GRAPH = build_show_studio_graph()

# In-memory live job registry (backed by disk job_status.json + show_manifest.json)
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_job_status(job_id: str, record: dict[str, Any]) -> None:
    p = JOBS_DIR / job_id / "job_status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_existing_jobs() -> None:
    if not JOBS_DIR.exists():
        return
    for d in sorted(JOBS_DIR.iterdir()):
        if not d.is_dir():
            continue
        sp = d / "job_status.json"
        if sp.exists():
            try:
                rec = json.loads(sp.read_text(encoding="utf-8"))
                _JOBS[d.name] = rec
            except Exception:
                pass


_load_existing_jobs()


def _run_job_thread(job_id: str, audio_path: Path, job_dir: Path) -> None:
    def _update(patch: dict[str, Any]) -> None:
        with _JOBS_LOCK:
            rec = _JOBS[job_id]
            rec.update(patch)
            rec["updated_at"] = _now_iso()
            _save_job_status(job_id, rec)

    try:
        _update({"status": "running", "current_node": "acoustic_mir"})
        init_state = {
            "job_id": job_id,
            "audio_path": str(audio_path),
            "output_dir": str(job_dir),
            "logs": [f"[Studio] Started LangGraph show programming job {job_id}"],
        }
        config = {"configurable": {"thread_id": job_id}}

        for event in _GRAPH.stream(init_state, config=config, stream_mode="updates"):
            for node_name, node_out in event.items():
                logs_delta = (node_out or {}).get("logs") or []
                with _JOBS_LOCK:
                    rec = _JOBS[job_id]
                    rec["current_node"] = node_name
                    rec.setdefault("completed_nodes", [])
                    if node_name not in rec["completed_nodes"]:
                        rec["completed_nodes"].append(node_name)
                    rec.setdefault("logs", []).extend(logs_delta)
                    if "song_identity" in (node_out or {}):
                        rec["song_identity"] = node_out["song_identity"]
                    if "cultural_dossier" in (node_out or {}):
                        rec["cultural_dossier"] = node_out["cultural_dossier"]
                    if "acoustic" in (node_out or {}):
                        ac = node_out["acoustic"]
                        rec["acoustic_brief"] = {
                            "bpm": ac.get("bpm"),
                            "duration_sec": ac.get("duration_sec"),
                            "section_count": len(ac.get("sections", [])),
                        }
                    if "critic_report" in (node_out or {}):
                        rec["critic_score"] = node_out["critic_report"].get("overall_score")
                    if "package_manifest" in (node_out or {}):
                        rec["artifacts"] = node_out["package_manifest"].get("artifacts")
                    rec["updated_at"] = _now_iso()
                    _save_job_status(job_id, rec)

        _update({"status": "completed", "current_node": "done"})
    except Exception as e:
        logger.exception("Job %s failed", job_id)
        with _JOBS_LOCK:
            rec = _JOBS[job_id]
            rec["status"] = "failed"
            rec["error"] = str(e)
            rec.setdefault("logs", []).append(f"[ERROR] {e}")
            rec["updated_at"] = _now_iso()
            _save_job_status(job_id, rec)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "umx-ai-show-studio", "jobs_count": len(_JOBS)}


@app.get("/api/topology")
def get_topology() -> JSONResponse:
    p = CONTEXT_DIR / "spatial_topology.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="spatial_topology.json not found")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.get("/api/topology/preview.png")
def get_topology_preview() -> FileResponse:
    p = CONTEXT_DIR / "topology_map_preview.png"
    if not p.exists():
        raise HTTPException(status_code=404, detail="topology_map_preview.png not found")
    return FileResponse(str(p), media_type="image/png")


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    with _JOBS_LOCK:
        items = sorted(_JOBS.values(), key=lambda x: x.get("created_at", ""), reverse=True)
    return {"jobs": items}


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)) -> dict[str, Any]:
    orig_name = file.filename or "track.mp3"
    ext = Path(orig_name).suffix.lower() or ".mp3"
    if ext not in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"):
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {ext}")

    job_id = f"show_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    audio_path = job_dir / f"input_audio{ext}"

    with audio_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    record = {
        "job_id": job_id,
        "filename": orig_name,
        "status": "queued",
        "current_node": "queued",
        "completed_nodes": [],
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "logs": [f"[Studio] Uploaded '{orig_name}' ({audio_path.stat().st_size} bytes)"],
        "audio_url": f"/jobs/{job_id}/input_audio{ext}",
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = record
        _save_job_status(job_id, record)

    t = threading.Thread(target=_run_job_thread, args=(job_id, audio_path, job_dir), daemon=True)
    t.start()
    return record


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        rec = dict(_JOBS.get(job_id) or {})
    if not rec:
        raise HTTPException(status_code=404, detail="Job not found")
    manifest_path = JOBS_DIR / job_id / "output" / "show_manifest.json"
    if manifest_path.exists():
        rec["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return rec


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str):
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_gen():
        last_sent = ""
        while True:
            with _JOBS_LOCK:
                rec = dict(_JOBS.get(job_id) or {})
            payload = json.dumps(rec, ensure_ascii=False)
            if payload != last_sent:
                last_sent = payload
                yield f"data: {payload}\n\n"
            if rec.get("status") in ("completed", "failed"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# --- Live Showroom Master PC Agent Proxy (Scheme A: 192.168.1.35:8096) ---
_BACKFILL_LOCK = threading.Lock()
_LIVE_LOCK = threading.Lock()
_play_revision = 0
_preparing_live: str | None = None


def _call_live_agent(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
    url = f"{LIVE_AGENT_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")
        try:
            error = json.loads(err_body).get("error")
        except (ValueError, AttributeError):
            error = None
        detail = str(error)[:200] if error else f"Live agent HTTP {e.code}"
        raise HTTPException(status_code=502, detail=detail) from e
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Master PC Live Agent ({LIVE_AGENT_URL}) unreachable: {e}")


def _ensure_job_artnet_and_audio(job_id: str) -> tuple[str, str]:
    job_dir = JOBS_DIR / job_id
    manifest_path = job_dir / "output" / "show_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"Completed show_manifest.json not found for {job_id}")

    artnet_gz = job_dir / "output" / "artnet_dmx_60fps.bin.gz"
    clean_wav = job_dir / "clean_audio.wav"
    if not clean_wav.exists():
        raise HTTPException(status_code=404, detail=f"clean_audio.wav not found for {job_id}")

    if not artnet_gz.exists() or artnet_gz.stat().st_size < 1024:
        with _BACKFILL_LOCK:
            if not artnet_gz.exists() or artnet_gz.stat().st_size < 1024:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                feats_npz = job_dir / "features_60fps.npz"
                if not feats_npz.exists():
                    raise HTTPException(status_code=404, detail="features_60fps.npz missing; cannot build Art-Net stream")
                sections = manifest["acoustic"]["sections"]
                contracts_by_id = {c["section_id"]: c for c in manifest["master_visual_score"]["section_contracts"]}
                programs_by_id = manifest["section_programs"]
                render_ceiling_show(
                    audio_path=clean_wav,
                    features_npz_path=feats_npz,
                    sections=sections,
                    contracts_by_id=contracts_by_id,
                    programs_by_id=programs_by_id,
                    lyrics=manifest.get("lyrics") or [],
                    bpm=float(manifest["acoustic"]["bpm"]),
                    output_dir=job_dir,
                    export_videos=False,
                    export_artnet_only=True,
                    legacy_vocals="audio_routing" not in manifest,
                )

    artnet_url = f"{STUDIO_LAN_URL}/jobs/{job_id}/output/artnet_dmx_60fps.bin.gz"
    audio_url = f"{STUDIO_LAN_URL}/jobs/{job_id}/clean_audio.wav"
    return artnet_url, audio_url


@app.get("/api/live/status")
def live_status() -> dict[str, Any]:
    status = _call_live_agent("GET", "/status", timeout=4.0)
    with _LIVE_LOCK:
        if _preparing_live and not status.get("playing"):
            status["preparing"] = True
            status["engine"] = _preparing_live
    return status


@app.post("/api/live/volume")
def live_volume(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return _call_live_agent("POST", "/volume", body, timeout=5.0)


@app.post("/api/live/brightness")
def live_brightness(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return _call_live_agent("POST", "/brightness", body, timeout=5.0)


@app.post("/api/live/gamma")
def live_gamma(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return _call_live_agent("POST", "/gamma", body, timeout=5.0)


@app.post("/api/live/play")
def live_play(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    global _preparing_live
    job_id = str(body.get("job_id") or "").strip()
    if not re.fullmatch(r"show_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id")
    engine = body.get("engine", "xschedule")
    if engine not in ("xschedule", "legacy"):
        raise HTTPException(status_code=400, detail="Unknown playback engine")
    with _LIVE_LOCK:
        if _preparing_live:
            raise HTTPException(status_code=409, detail="Another show is preparing")
        revision = _play_revision
        _preparing_live = engine
    try:
        status = _call_live_agent("GET", "/status", timeout=4.0)
        if status.get("playing") or status.get("preparing") or status.get("madrix_paused"):
            raise HTTPException(status_code=409, detail="Stop the current show before playing another")
        if engine == "xschedule" and not status.get("xschedule_available"):
            raise HTTPException(status_code=503, detail="xSchedule 尚未就绪。可手动选择原播放器。")
        generation = status.get("play_generation")
        if type(generation) is not int:
            raise HTTPException(status_code=503, detail="请更新中控机播放器后再启动。")
        if body.get("play_generation", generation) != generation:
            raise HTTPException(status_code=409, detail="播放状态已改变，本次启动已取消。")
        return _prepare_live_show(job_id, engine, body, revision, generation)
    finally:
        with _LIVE_LOCK:
            _preparing_live = None


def _live_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(status_code=400, detail="Invalid show position") from None
    if not math.isfinite(seconds) or not 0 <= seconds <= 3600:
        raise HTTPException(status_code=400, detail="Invalid show position")
    return seconds


def _prepare_live_show(job_id: str, engine: str, body: dict[str, Any], revision: int, generation: int) -> dict[str, Any]:
    start = _live_seconds(body.get("start_sec", 0.0))
    artnet_url, audio_url = _ensure_job_artnet_and_audio(job_id)
    job_dir = JOBS_DIR / job_id
    req_payload: dict[str, Any] = {
        "job_id": job_id,
        "engine": engine,
        "play_generation": generation,
        "artnet_url": artnet_url,
        "audio_url": audio_url,
        "start_sec": start,
    }
    for name, path in (("artnet", job_dir / "output" / "artnet_dmx_60fps.bin.gz"),
                       ("audio", job_dir / "clean_audio.wav")):
        with path.open("rb") as asset:
            req_payload[f"{name}_sha256"] = hashlib.file_digest(asset, "sha256").hexdigest()
    if body.get("volume_pct") is not None:
        req_payload["volume_pct"] = float(body["volume_pct"])
    if body.get("muted") is not None:
        req_payload["muted"] = bool(body["muted"])
    if body.get("brightness_pct") is not None:
        req_payload["brightness_pct"] = float(body["brightness_pct"])
    if body.get("gamma") is not None:
        req_payload["gamma"] = float(body["gamma"])
    with _LIVE_LOCK:
        if revision != _play_revision:
            raise HTTPException(status_code=409, detail="Playback cancelled during preparation")
    return _call_live_agent("POST", "/play", req_payload, timeout=95.0)


@app.post("/api/live/pause")
def live_pause() -> dict[str, Any]:
    return _call_live_agent("POST", "/pause", {}, timeout=6.0)


@app.post("/api/live/seek")
def live_seek(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return _call_live_agent("POST", "/seek", {"position_sec": _live_seconds(body.get("position_sec", 0.0))}, timeout=9.0)


@app.post("/api/live/stop")
def live_stop() -> dict[str, Any]:
    global _play_revision
    with _LIVE_LOCK:
        _play_revision += 1
    return _call_live_agent("POST", "/stop", {}, timeout=12.0)


# Mount job outputs and static web studio
app.mount("/jobs", StaticFiles(directory=str(JOBS_DIR)), name="jobs")
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
