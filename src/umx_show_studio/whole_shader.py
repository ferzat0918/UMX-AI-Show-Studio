"""One continuous instrument timeline and one programmable RGBW pass for every physical LED."""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np

from .downlights import check_layout
from .glsl_lib import GEOMETRY_CONSTANTS, GEOMETRY_GLSL

# The same table defines the context traces and the exact GPU texture layout.
# Each group is one RGBA32F texel. Never upload the separate LED-only channels.
TRACKS = {
    "kick": "stem_kick", "snare": "stem_snare", "hihat": "stem_hihat", "bass": "stem_bass",
    "piano": "stem_piano", "note": "note_env", "chord": "chord_env", "pitch": "note_pitch",
    "drums": "drums_curve", "harmonic": "harmonic_curve", "low": "sub_bass", "air": "high_air",
    "rms": "rms", "energy": "local_energy", "power": "power_curve", "rise": "riser_slope",
}
EVENTS = {
    "BEAT": "beat_times", "DOWNBEAT": "downbeats", "KICK": "kick_times", "SNARE": "snare_times",
    "HIHAT": "hihat_times", "MELODY": "melody_times", "CHORD": "chord_times",
}
TEXTURE_WIDTH = 1024


def instrumental_curves(features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    curves = {name: features[key] for name, key in TRACKS.items()}
    voices = features["piano_voices"]
    curves.update({f"voice{i}": voices[:, i] for i in range(4)})
    n = len(features["t"])
    if not n or any(a.shape != (n,) or not np.isfinite(a).all() for a in curves.values()):
        raise ValueError("器乐轨迹缺帧或包含非法数值，请重新分析。")
    return curves


def music_texture(features: Mapping[str, np.ndarray]) -> np.ndarray:
    curves = instrumental_curves(features)
    n = len(features["t"])
    height = (n + TEXTURE_WIDTH - 1) // TEXTURE_WIDTH
    result = np.zeros((height, 5, TEXTURE_WIDTH, 4), dtype="f4")
    data = np.stack(list(curves.values()), axis=-1).reshape(n, 5, 4)
    for i in range(height):
        chunk = data[i * TEXTURE_WIDTH:(i + 1) * TEXTURE_WIDTH]
        result[i, :, :len(chunk), :] = chunk.transpose(1, 0, 2)
    return result.reshape(height * 5, TEXTURE_WIDTH, 4)


def event_texture(features: Mapping[str, np.ndarray]) -> np.ndarray:
    """Each lane starts with a count, then all onset times as float32 seconds, across as many rows as needed."""
    lanes = [features[key] for key in EVENTS.values()]
    rows = 1 + max(map(len, lanes)) // TEXTURE_WIDTH
    data = np.zeros((len(lanes), rows * TEXTURE_WIDTH), dtype="f4")
    for lane, values in enumerate(lanes):
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(np.diff(values) < 0):
            raise ValueError("器乐事件时间无效，请重新分析。")
        data[lane, 0] = len(values)
        data[lane, 1:1 + len(values)] = values
    return data.reshape(len(lanes) * rows, TEXTURE_WIDTH)


_EVENT_API = "uniform sampler2D u_events;\n" + "".join(
    f"const int EVENT_{name} = {index};\n" for index, name in enumerate(EVENTS)
) + """
// Query the actual event grid even when tempo changes. Indices are zero-based.
float umxReadEvent(int lane, int index) {
    ivec2 size = textureSize(u_events, 0);
    int y = lane * (size.y / UMX_EVENT_LANES) + index / size.x;
    return texelFetch(u_events, ivec2(index % size.x, y), 0).r;
}
int eventCount(int lane) {
    if (lane < 0 || lane >= UMX_EVENT_LANES) return 0;
    return int(umxReadEvent(lane, 0));
}
float eventTime(int lane, int index) {
    if (index < 0 || index >= eventCount(lane)) return -1.0;
    return umxReadEvent(lane, 1 + index);
}
// Count of events at or before a time. Also the index of the next event.
int eventsThrough(int lane, float seconds) {
    int lo = 0, hi = eventCount(lane);
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (umxReadEvent(lane, mid + 1) <= seconds) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
""".replace("UMX_EVENT_LANES", str(len(EVENTS)))


_HEADER = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_blockMask;
uniform vec2 u_resolution;
uniform float u_time;       // elapsed seconds since start of the recording
uniform float u_duration;   // full duration in seconds
uniform float u_frameRate;  // output frames per second
uniform float u_bpm;
uniform float u_beatPhase, u_barPhase; // 0..1
uniform float u_beatIndex, u_barIndex, u_kickIndex, u_snareIndex, u_noteIndex, u_chordIndex; // counts so far
uniform float u_stemKick, u_stemSnare, u_stemHihat, u_stemBass, u_stemPiano;
uniform vec4 u_pianoVoices;
uniform float u_noteEnv, u_notePitch, u_chordEnv, u_subBass, u_highAir, u_riser, u_rms, u_localEnergy, u_power;
uniform sampler2D u_music;
uniform int u_frameCount;

// The instrument mix at any time, in normalized floats. Samples outside the song are silent.
struct Music {
    float kick, snare, hihat, bass;
    float piano, note, chord, pitch;
    float drums, harmonic, low, air;
    float rms, energy, power, rise;
    vec4 voices;
};
vec4 umxFetch(int frame, int lane) {
    int w = textureSize(u_music, 0).x;
    return texelFetch(u_music, ivec2(frame % w, 5 * (frame / w) + lane), 0);
}
vec4 umxSample(float f, int lane) {
    int i = int(floor(f));
    return mix(umxFetch(i, lane), umxFetch(min(i+1, u_frameCount-1), lane), fract(f));
}
Music musicAt(float seconds) {
    float f = clamp(seconds / u_duration * float(u_frameCount), 0.0, float(u_frameCount-1));
    float gain = (seconds >= 0.0 && seconds < u_duration) ? 1.0 : 0.0;
    vec4 a = gain * umxSample(f, 0);
    vec4 b = gain * umxSample(f, 1);
    vec4 c = gain * umxSample(f, 2);
    vec4 d = gain * umxSample(f, 3);
    return Music(a.x,a.y,a.z,a.w, b.x,b.y,b.z,b.w, c.x,c.y,c.z,c.w, d.x,d.y,d.z,d.w, gain * umxSample(f, 4));
}
float umxWhite = 0.0;
void setWhite(float value) { umxWhite = value; } // optional, independent W emitter
"""

WHOLE_PREAMBLE = _HEADER + _EVENT_API + GEOMETRY_CONSTANTS + GEOMETRY_GLSL

DOWNLIGHT_API = """
// Fixed lights. Row 0 is at the top of the console grid, column 0 at the left.
// uv = (col/4, row/3). No physical orientation, motion, zoom or DMX channels.
struct Downlight {
    int row, col, number;
    vec2 uv;
};
// Implement vec4 renderDownlight(Downlight d) returning (red,green,blue,dimmer).
"""

_DOWNLIGHT_MAIN = """
void main() {
    const int deskNumbers[20] = int[20](NUMBERS);
    ivec2 cell = ivec2(gl_FragCoord.xy);
    Downlight d = Downlight(cell.y, cell.x, deskNumbers[cell.y*5+cell.x], vec2(cell)/vec2(4.0,3.0));
    vec4 sampleValue = renderDownlight(d);
    fragColor = vec4(0.0);
    if (any(isnan(sampleValue)) || any(isinf(sampleValue))) return;
    fragColor = clamp(sampleValue, 0.0, 1.0);
}
"""

_EPILOGUE = """
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 pos = ivec2(px.x, 263 - px.y);
    BlockInfo blk = getBlock(pos);
    fragColor = vec4(0.0);
    if (!blk.isLit) return;
    vec3 rgb = renderShow(blk, getSurfaceCoords(pos, blk));
    vec4 rgbw = vec4(rgb, umxWhite);
    if (any(isnan(rgbw)) || any(isinf(rgbw))) return;
    fragColor = clamp(rgbw, 0.0, 1.0);
}
"""


def build_whole_shader(source: str, *, joint: bool = False, grid: dict[str, Any] | None = None) -> str:
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    # Reserve the disconnected legacy channels, without rejecting an instrumental
    # helper named "voice" or a piano part called "voicing".
    if re.search(r"\b(?:u_midVocal|u_stemVocal(?:Echo)?|zVocalBreath)\b", code):
        raise ValueError("灯膜和筒灯使用器乐轨迹。人声与歌词通道已单独留给 LED。")
    main = _EPILOGUE
    if grid is not None:
        main = _DOWNLIGHT_MAIN.replace("NUMBERS", ",".join(map(str, check_layout(grid))))
    api = DOWNLIGHT_API if joint or grid is not None else ""
    return WHOLE_PREAMBLE + api + "\n#line 1\n" + source + "\n" + main


def show_shaders(program: dict[str, Any]) -> dict[str, str]:
    """Compile the same two targets at validation and export. Old shaders stay byte-identical."""
    grid = program.get("downlight_layout")
    source = program["source"]
    result = {"membrane": build_whole_shader(source, joint=grid is not None)}
    if grid is not None:
        result["downlights"] = build_whole_shader(source, grid=grid)
    return result
