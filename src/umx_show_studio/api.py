"""FastAPI Server + SSE Pipeline Stream for UMX AI Show Studio (port 8095)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import Any, BinaryIO

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import titan_client
from .config import CONTEXT_DIR, JOBS_DIR, LIVE_AGENT_URL, STUDIO_LAN_URL, WEB_DIR
from .graph import build_show_studio_graph
from .job_progress import apply_event, begin_step
from .renderer import render_ceiling_show
from .state import WHOLE_SONG, render_inputs

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("umx_show_studio.api")

@asynccontextmanager
async def _lifespan(app: FastAPI):
    # The single Studio worker resumes only jobs explicitly marked during maintenance.
    _resume_marked_jobs()
    yield


app = FastAPI(title="UMX AI Show Studio", version="0.1.0", lifespan=_lifespan)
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


@cache
def _legacy_graph():
    return build_show_studio_graph(legacy=True)


# In-memory live job registry (backed by disk job_status.json + show_manifest.json)
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_job_status(job_id: str, record: dict[str, Any]) -> None:
    p = JOBS_DIR / job_id / "job_status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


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
                if rec.get("status") in ("queued", "running") and not rec.get("resume_on_start"):
                    # A record loaded from an old process has no worker assigned.
                    rec["status"] = "interrupted"
                    rec.pop("progress", None)
                _JOBS[d.name] = rec
            except Exception:
                pass


_load_existing_jobs()


def _resume_marked_jobs() -> None:
    for job_id, rec in list(_JOBS.items()):
        if rec.get("status") != "running" or rec.pop("resume_on_start", None) is not True:
            continue
        if rec.get("job_id") != job_id or not re.fullmatch(r"show_\d{8}_\d{6}_[a-f0-9]{6}", job_id):
            continue
        _save_job_status(job_id, rec)
        threading.Thread(target=_run_job_thread, args=(job_id, None, JOBS_DIR / job_id), daemon=True).start()


def _run_job_thread(job_id: str, audio_path: Path | None, job_dir: Path) -> None:
    config = {"configurable": {"thread_id": job_id}}
    try:
        graph = _GRAPH
        if audio_path is None:
            pipeline = _JOBS[job_id].get("pipeline")
            if pipeline is None:
                graph = _legacy_graph()
            elif pipeline != WHOLE_SONG:
                raise ValueError("无法识别此工程的编程版本，已停止恢复")
            snapshot = graph.get_state(config)
            state = snapshot.values
            if (not snapshot.next or state.get("pipeline") != pipeline or state.get("job_id") != job_id or
                    state.get("output_dir") != str(job_dir) or not Path(state["audio_path"]).is_file()):
                raise ValueError("检查点与当前工程不匹配，已停止恢复")
            initial = None  # LangGraph resumes pending work and reuses successful sibling writes.
            first_node = snapshot.next[0]
        else:
            initial = {
                "job_id": job_id, "pipeline": WHOLE_SONG, "audio_path": str(audio_path), "output_dir": str(job_dir),
                "include_downlights": _JOBS[job_id].get("include_downlights", False),
                "logs": [f"[Studio] Started LangGraph show programming job {job_id}"],
            }
            first_node = "acoustic_mir"

        with _JOBS_LOCK:
            rec = _JOBS[job_id]
            rec.update(status="running", updated_at=_now_iso())
            rec.pop("progress", None)
            if initial is None:
                if graph is not _GRAPH:
                    rec["batch_size"] = len(state.get("sections_to_reprogram") or [])
                rec["logs"].append(f"[Studio] 从检查点继续 · {first_node}")
            begin_step(rec, first_node)
            _save_job_status(job_id, rec)

        last_save = time.monotonic()
        for mode, event in graph.stream(
            initial, config=config, stream_mode=["tasks", "updates", "custom"], durability="sync",
        ):
            with _JOBS_LOCK:
                milestone = apply_event(rec, mode, event)
                if milestone or mode == "custom":
                    rec["updated_at"] = _now_iso()
                    if milestone or time.monotonic() - last_save >= 15:
                        _save_job_status(job_id, rec)
                        last_save = time.monotonic()

        with _JOBS_LOCK:
            rec.pop("progress", None)
            rec.update(status="completed", current_node="done", updated_at=_now_iso())
            _save_job_status(job_id, rec)
    except Exception as e:
        logger.exception("Job %s failed", job_id)
        with _JOBS_LOCK:
            rec = _JOBS[job_id]
            rec.pop("progress", None)
            rec.update(status="failed", error=str(e), updated_at=_now_iso())
            rec.setdefault("logs", []).append(f"[ERROR] {e}")
            _save_job_status(job_id, rec)


def _job_snapshot(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        rec = copy.deepcopy(_JOBS.get(job_id) or {})
    if rec:
        rec["server_time"] = time.time()
    return rec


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
        items = sorted(copy.deepcopy(list(_JOBS.values())), key=lambda x: x.get("created_at", ""), reverse=True)
    return {"jobs": items}


AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac")


def _start_new_show(audio: BinaryIO, orig_name: str, include_downlights: bool) -> dict[str, Any]:
    ext = Path(orig_name).suffix.lower() or ".mp3"
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {ext}")

    job_id = f"show_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    audio_path = job_dir / f"input_audio{ext}"

    with audio_path.open("wb") as f:
        shutil.copyfileobj(audio, f)

    record = {
        "job_id": job_id,
        "filename": orig_name,
        "pipeline": WHOLE_SONG,
        "include_downlights": include_downlights,
        "status": "queued",
        "current_node": "queued",
        "completed_nodes": [],
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "logs": [f"[Studio] {orig_name} · " + ("灯膜和 20 盏固定筒灯从头编排" if include_downlights else "仅编排灯膜")],
        "audio_url": f"/jobs/{job_id}/input_audio{ext}",
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = record
        _save_job_status(job_id, record)

    t = threading.Thread(target=_run_job_thread, args=(job_id, audio_path, job_dir), daemon=True)
    t.start()
    return _job_snapshot(job_id)


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...), include_downlights: bool = Form(True)) -> dict[str, Any]:
    return _start_new_show(file.file, file.filename or "track.mp3", include_downlights)


@app.post("/api/jobs/{job_id}/reprogram")
def reprogram(job_id: str, include_downlights: bool = Form(True)) -> dict[str, Any]:
    """Reuse only the original upload. A fresh job ID means a new graph, analysis and conversation."""
    if not re.fullmatch(r"show_\d{8}_\d{6}_[a-f0-9]{6}", job_id):
        raise HTTPException(status_code=400, detail="工程编号无效")
    with _JOBS_LOCK:
        record = _JOBS.get(job_id)
        if not record:
            raise HTTPException(status_code=404, detail="找不到原工程")
        name = record["filename"]
    ext = Path(name).suffix.lower() or ".mp3"
    folder = JOBS_DIR / job_id
    path = folder / f"input_audio{ext}"
    if ext not in AUDIO_EXTENSIONS or folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise HTTPException(status_code=404, detail="原始音频不可用，请重新上传")
    with path.open("rb") as audio:
        return _start_new_show(audio, name, include_downlights)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    rec = _job_snapshot(job_id)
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
        last_version = None
        last_sent = 0.0
        while True:
            rec = _job_snapshot(job_id)
            version = (rec.get("status"), rec.get("updated_at"))
            # Keep idle event streams open without sending the full job on every poll.
            if version != last_version or time.monotonic() - last_sent >= 12:
                last_version, last_sent = version, time.monotonic()
                yield f"data: {json.dumps(rec, ensure_ascii=False)}\n\n"
            if rec.get("status") not in ("queued", "running"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(event_gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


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
                render_ceiling_show(
                    audio_path=clean_wav,
                    features_npz_path=feats_npz,
                    **render_inputs(manifest),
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


@app.get("/api/live/downlights")
def downlight_status() -> dict[str, Any]:
    return titan_client.status()


@app.post("/api/jobs/{job_id}/check-downlights")
def check_downlights(job_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"show_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}", job_id):
        raise HTTPException(400, "Invalid job_id")
    return titan_client.transfer(JOBS_DIR / job_id, CONTEXT_DIR, "check")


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
    mode = body.get("downlight_mode", "off")
    if mode not in ("off", "monitor", "titan") or (mode != "off" and engine != "xschedule"):
        raise HTTPException(400, "筒灯联动需要 xSchedule 和有效的播放模式。")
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
        if mode != "off" and status.get("downlight_protocol") != titan_client.PROTOCOL:
            raise HTTPException(503, "当前中控机尚不支持筒灯同步。")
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
    mode = body.get("downlight_mode", "off")
    if mode != "off":
        req_payload.update(titan_client.transfer(job_dir, CONTEXT_DIR, mode, req_payload["artnet_sha256"]))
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
