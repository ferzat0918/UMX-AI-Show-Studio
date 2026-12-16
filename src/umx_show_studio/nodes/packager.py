"""Final Ceiling Membrane ShowPackage Renderer & Packager Node."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.config import get_stream_writer

from ..membrane_routing import MEMBRANE_ROUTE
from ..renderer import render_ceiling_show
from ..state import WHOLE_SONG, ShowProjectState, render_inputs

logger = logging.getLogger(__name__)


def package_show_node(state: ShowProjectState) -> dict[str, Any]:
    """Render full 60fps H.264 outputs (160x264 raw ceiling + frosted stretch-membrane studio preview with audio)."""
    acoustic = state["acoustic"]
    whole = state.get("pipeline") == WHOLE_SONG
    try:
        write = get_stream_writer()
    except RuntimeError:  # Standalone offline render.
        write = lambda _: None
    out_dir = Path(state["output_dir"])

    # Prefer clean_audio.wav if generated for guaranteed clean AAC muxing
    clean_wav = out_dir / "clean_audio.wav"
    mux_audio = clean_wav if clean_wav.exists() else Path(state["audio_path"])

    metrics, exported = render_ceiling_show(
        audio_path=mux_audio,
        features_npz_path=Path(acoustic["features_npz_path"]),
        **render_inputs(state),
        on_frame=(lambda done, total: write({"type": "render", "done": done, "total": total})) if whole else None,
        bpm=float(acoustic["bpm"]),
        output_dir=out_dir,
        export_videos=True,
    )

    manifest = {
        "job_id": state["job_id"],
        "mode": WHOLE_SONG if whole else "ceiling_membrane_focused",
        "audio_routing": {"membrane": MEMBRANE_ROUTE, "reserved_for_led": ["vocals_lead"]},
        "song_identity": state.get("song_identity"),
        "acoustic": {
            k: v for k, v in acoustic.items() if k not in ("features_npz_path", "stems_dir")
        },
        "lyrics": state.get("lyrics") or [],
        "artifacts": {
            "director_preview_url": f"/jobs/{state['job_id']}/output/director_preview_60fps.mp4",
            "membrane_video_url": f"/jobs/{state['job_id']}/output/membrane_160x264_60fps.mp4",
            "artnet_stream_url": f"/jobs/{state['job_id']}/output/artnet_dmx_60fps.bin.gz",
            "clean_audio_url": f"/jobs/{state['job_id']}/clean_audio.wav",
            "audio_url": f"/jobs/{state['job_id']}/input_audio{Path(state['audio_path']).suffix}",
        },
        "local_paths": exported,
    }

    if whole:
        manifest.update(
            whole_program=state["whole_program"], context_info=state["context_info"],
            metrics=metrics["whole_song"],
        )
    else:
        manifest.update(
            master_visual_score=state["master_visual_score"], section_programs=state["section_programs"],
            section_metrics=metrics, cultural_dossier=state.get("cultural_dossier"),
            critic_report=state.get("critic_report"),
        )

    manifest_path = out_dir / "output" / "show_manifest.json"
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(manifest_path)

    return {
        "section_metrics": metrics,
        "package_manifest": manifest,
        "logs": [
            f"[Packager] Ceiling Membrane ShowPackage exported -> {manifest_path}"
        ],
    }
