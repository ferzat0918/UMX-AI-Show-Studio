"""Trusted local show files only. The browser cannot supply a path, slot, ticket or IP."""
import gzip
import hashlib
import json
import re
import socket
import struct
import zlib
from pathlib import Path

from fastapi import HTTPException

from .titan import COMPONENTS, MAX_TRACK, ORDER, PATCH_SHA256, PORT, PROTOCOL, RELAY, TRACK_NAME, Track, patch_data


def _request(line: str, data: bytes = b"") -> dict:
    try:
        with socket.create_connection((RELAY, PORT), timeout=1.2) as sock:
            sock.settimeout(12 if data else 1.2)
            sock.sendall((line + "\n").encode("ascii"))
            if data:
                sock.sendall(data)
            with sock.makefile("rb") as stream:
                result = json.loads(stream.readline(4096))
        if not isinstance(result, dict) or result.get("ok") is not True or result.get("protocol") != PROTOCOL:
            raise ValueError
        return result
    except (ValueError, OSError):
        raise HTTPException(503, "筒灯网关未就绪或正在使用，请检查网关状态。") from None


def status() -> dict:
    result = _request("STATUS")
    return {k: result[k] for k in ("ok", "attached", "verified", "ready", "mode", "frames",
                                    "position_ms", "lit", "job_id", "last_error") if k in result}


def load_track(job: Path, context: Path) -> Track:
    try:
        patch_data(context / "downlights_zt.json")
        out = job / "output"
        manifest = json.loads((out / "show_manifest.json").read_text(encoding="utf-8"))
        item = manifest["downlights"]
        layout = item["layout"]
        path = out / TRACK_NAME
        if (manifest["job_id"] != job.name or manifest["mode"] != "whole_song_v1"
                or item["patch_sha256"] != PATCH_SHA256 or item["format"] != "UMXDL001"
                or item["components"] != list(COMPONENTS) or item["fps"] != 60
                or layout["space"] != "titan_zt" or layout["fixed"] is not True
                or (layout["rows"], layout["columns"]) != (4, 5)
                or layout["numbers"] != [list(ORDER[i:i+5]) for i in range(0, 20, 5)]
                or manifest["whole_program"]["downlight_layout"] != layout
                or manifest["artifacts"]["downlight_stream_url"] != f"/jobs/{job.name}/output/{TRACK_NAME}"
                or path.stat().st_size > MAX_TRACK):
            raise ValueError
        track = Track(path.read_bytes(), item["sha256"])
        with gzip.open(out / "artnet_dmx_60fps.bin.gz", "rb") as stream:
            art = struct.unpack("<8sIII", stream.read(20))
        if (art != (b"UMXART01", 60, 40, track.count)
                or track.count != item["frame_count"] or track.count != manifest["metrics"]["frame_count"]
                or track.count != manifest["context_info"]["frames"]):
            raise ValueError
        return track
    except (OSError, EOFError, ValueError, KeyError, TypeError, struct.error, zlib.error):
        raise HTTPException(409, "筒灯文件、配接或帧数与当前灯膜工程不一致，请检查演出包。") from None


def transfer(job: Path, context: Path, mode: str, art_hash: str = "0" * 64) -> dict:
    if mode not in ("monitor", "titan", "check") or not re.fullmatch(r"show_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}", job.name):
        raise HTTPException(400, "无效的筒灯请求")
    if mode == "titan" and status().get("ready") is not True:
        raise HTTPException(409, "老虎控台未连接 ZT 或实灯配接尚未确认，已阻止启动。")
    track = load_track(job, context)
    digest = hashlib.sha256(track.raw).hexdigest()
    result = _request(f"TRACK {mode} {job.name} {art_hash} {digest} {len(track.raw)}", track.raw)
    if result.get("steps") != track.steps:
        raise HTTPException(502, "筒灯网关与灯膜播放帧数不一致")
    if mode == "check":
        # Never expose capabilities via the read-only test path.
        if (result.get("live_output") is not False or result.get("frames") != track.count
                or result.get("fixtures_used") not in range(21) or result.get("protected_slots") != 432):
            raise HTTPException(502, "筒灯校验结果无效")
        return dict(ok=True, frames=track.count, steps=track.steps,
                    fixtures_used=result["fixtures_used"], protected_slots=result["protected_slots"], live_output=False)
    ticket = result.get("ticket")
    if not isinstance(ticket, str) or not re.fullmatch("[0-9a-f]{64}", ticket):
        raise HTTPException(502, "筒灯播放凭据无效")
    return {"downlight_mode": mode, "downlight_ticket": ticket}
