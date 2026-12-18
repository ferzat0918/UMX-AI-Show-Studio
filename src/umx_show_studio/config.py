from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("UMX_SHOW_STUDIO_ROOT", Path(__file__).resolve().parent.parent.parent))
CONTEXT_DIR = BASE_DIR / "context"
JOBS_DIR = BASE_DIR / "jobs"
MODELS_DIR = BASE_DIR / "models"
WEB_DIR = BASE_DIR / "web"
CHECKPOINT_DB = BASE_DIR / "data" / "langgraph_checkpoints.sqlite"

LITELLM_BASE_URL = os.environ.get("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1").rstrip("/")
LITELLM_API_KEY = os.environ.get("LITELLM_API_KEY", "").strip()

# Flagship reasoning / coding models available on CT 142 LiteLLM
MODEL_RESEARCHER = os.environ.get("UMX_MODEL_RESEARCHER", "gpt-6.3-astra")
MODEL_DIRECTOR = os.environ.get("UMX_MODEL_DIRECTOR", "gpt-6.3-astra")
MODEL_PROGRAMMER = os.environ.get("UMX_MODEL_PROGRAMMER", "gpt-6.3-astra")
MODEL_CRITIC = os.environ.get("UMX_MODEL_CRITIC", "gpt-6.3-astra")

# Reasoning effort & native multimodal audio context (GPT-6.3 Astra Responses API)
REASONING_EFFORT = os.environ.get("UMX_REASONING_EFFORT", "max").strip() or "max"
ENABLE_NATIVE_AUDIO_CONTEXT = os.environ.get("UMX_ENABLE_NATIVE_AUDIO", "1").strip().lower() not in ("0", "false", "no")
AUDIO_SAMPLE_RATE = int(os.environ.get("UMX_AUDIO_SAMPLE_RATE", "24000"))
AUDIO_FULL_BITRATE = os.environ.get("UMX_AUDIO_FULL_BITRATE", "64k")
AUDIO_SLICE_BITRATE = os.environ.get("UMX_AUDIO_SLICE_BITRATE", "96k")

# Render / Simulation defaults
RENDER_FPS = int(os.environ.get("UMX_RENDER_FPS", "60"))
MEMBRANE_W = 160
MEMBRANE_H = 264
SCREEN_W = 720
SCREEN_H = 40  # Exact 18:1 aspect ratio; full 1440x80 can be enabled via env
SCREEN_FULL_W = int(os.environ.get("UMX_SCREEN_W", "1440"))
SCREEN_FULL_H = int(os.environ.get("UMX_SCREEN_H", "80"))

# Per-device physical latency pre-compensation (milliseconds)
LATENCY_LEAD_MS = {
    "midi_tiger_touch": 12,
    "artnet_membrane": 25,
    "arena_screen": 35,
    "outlet_hc": 45,
    "fog_dispersion": 15000,
}

MAX_COMPILE_RETRIES = 2
MAX_CRITIC_REVISIONS = 2

# Live Showroom Master PC Agent (Scheme A: 60fps RGBW Art-Net + Windows CoreAudio Volume)
LIVE_AGENT_URL = os.environ.get("UMX_LIVE_AGENT_URL", "http://192.168.1.35:8096").rstrip("/")
STUDIO_LAN_URL = os.environ.get("UMX_STUDIO_LAN_URL", "http://192.168.1.223:8095").rstrip("/")
