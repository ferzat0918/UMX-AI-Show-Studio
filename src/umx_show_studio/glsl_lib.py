"""Battle-tested 3D Multi-Surface Center-Symmetric GLSL #version 330 core SDK for UMX 29-Block Showroom Architecture."""

from __future__ import annotations

import re

from .membrane_routing import has_vocal_cue

VERTEX_SHADER_SRC = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_LEGACY_HEADER = """
#version 330 core
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform vec2 u_resolution;
uniform float u_time;
uniform float u_secTime;
uniform float u_secProgress;
uniform float u_secBeat;
uniform float u_secBar;
uniform float u_phrase2Bar;
uniform float u_barPhase;
uniform float u_beatPhase;
uniform float u_barIndex;
uniform float u_beatIndex;
uniform float u_kickIndex;
uniform float u_snareIndex;
uniform float u_noteIndex;
uniform float u_chordIndex;
uniform float u_chordEnv;
uniform float u_kick;
uniform float u_snare;
uniform float u_hihat;
uniform float u_noteEnv;
uniform float u_notePitch;
uniform float u_subBass;
uniform float u_highAir;
uniform float u_riser;
uniform float u_rms;
uniform float u_localEnergy;
uniform float u_power;
uniform float u_energyTier;
uniform float u_isUltimateClimax;
uniform vec3 u_slotEnvA;
uniform vec3 u_slotEnvB;
// --- Isolated instrument uniforms (0.0 when silent, 0.35..1.00 when playing) ---
uniform float u_stemKick;
uniform float u_stemSnare;
uniform float u_stemHihat;
uniform vec3 u_zKickWaveA;
uniform vec3 u_zKickWaveB;
uniform float u_rearKickEcho;
uniform float u_stemSnareEcho;
uniform float u_stemBass;
uniform float u_stemPiano;
uniform float u_stemPianoEcho;
uniform vec4 u_pianoVoices;
uniform vec3 u_primaryColor;
uniform vec3 u_secondaryColor;
uniform vec3 u_accentColor;
uniform sampler2D u_blockMask;

"""

GEOMETRY_CONSTANTS = """
const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// --- 3D Architectural Surface Constants ---
const int SURFACE_CEILING    = 1; // Z1..Z6 Center Ceiling + L_WING/R_WING Corridor Ceiling
const int SURFACE_FRONT_WALL = 2; // #2 FRONT WALL: Q1..Q9 (above LED) + Q18..Q10 (below LED)
const int SURFACE_REAR_WALL  = 3; // #3 REAR WALL: #32 后 (vertical rear wall)
const int SURFACE_AUX_COVE   = 4; // #4 AUX COVES: d1 (front recessed cove) + d2 (rear recessed cove)

// --- Direct Addressable Constants for All 29 Physical Blocks ---
const int BLK_Q1 = 1;  const int BLK_Q2 = 2;  const int BLK_Q3 = 3;
const int BLK_Q4 = 4;  const int BLK_Q5 = 5;  const int BLK_Q6 = 6;
const int BLK_Q7 = 7;  const int BLK_Q8 = 8;  const int BLK_Q9 = 9;
const int BLK_Q10 = 10; const int BLK_Q11 = 11; const int BLK_Q12 = 12;
const int BLK_Q13 = 13; const int BLK_Q14 = 14; const int BLK_Q15 = 15;
const int BLK_Q16 = 16; const int BLK_Q17 = 17; const int BLK_Q18 = 18;
const int BLK_Z1 = 21; const int BLK_Z2 = 22; const int BLK_Z3 = 23;
const int BLK_Z4 = 24; const int BLK_Z5 = 25; const int BLK_Z6 = 26;
const int BLK_D1 = 30; const int BLK_D2 = 31; const int BLK_REAR = 32;
const int BLK_L_WING = 33; const int BLK_R_WING = 34;

"""

_LEGACY_EFFECTS = """
float sat(float x) { return clamp(x, 0.0, 1.0); }
vec3 sat3(vec3 x) { return clamp(x, 0.0, 1.0); }

// Instrument gate: rests at floorVal (0.01..0.04) when silent, surges to 1.0 when playing
float stemGate(float stemVal, float floorVal) {
    return clamp(floorVal + (1.0 - floorVal) * sat(stemVal), 0.0, 1.0);
}

// 4-Voice Real Piano/Synth Polyphonic Faders (triggered ONLY by real gated other.wav onsets; 0.0 when piano rests!)
float pianoVoice(int idx) {
    int s = int(mod(float(max(idx, 0)), 4.0));
    if (s == 0) return u_pianoVoices.x;
    if (s == 1) return u_pianoVoices.y;
    if (s == 2) return u_pianoVoices.z;
    return u_pianoVoices.w;
}

// Physical Front-to-Back Kick Drum Shockwave travelling across Z1 (0ms) -> Z6 (175ms) on every real kick hit!
float zKickWave(int zRow) {
    int r = clamp(zRow, 0, 5);
    if (r == 0) return u_zKickWaveA.x;
    if (r == 1) return u_zKickWaveA.y;
    if (r == 2) return u_zKickWaveA.z;
    if (r == 3) return u_zKickWaveB.x;
    if (r == 4) return u_zKickWaveB.y;
    return u_zKickWaveB.z;
}

// Live Piano/Synth Symmetric Chord Pairs across Front Wall Q1..Q18 (mirrorIdx 0=center Q5/Q14 .. 4=outer Q1+Q9/Q18+Q10)
float qPianoChordPairs(int qRow, int mirrorIdx) {
    int m = clamp(mirrorIdx, 0, 4);
    float v = 0.0;
    if (m == 0) v = max(u_pianoVoices.x, u_pianoVoices.z * 0.55);
    else if (m == 1) v = max(u_pianoVoices.y, u_pianoVoices.x * 0.35);
    else if (m == 2) v = max(u_pianoVoices.z, u_pianoVoices.y * 0.35);
    else if (m == 3) v = max(u_pianoVoices.w, u_pianoVoices.z * 0.35);
    else v = max(u_pianoVoices.w * 0.85, u_stemPianoEcho * 0.90);
    // Subtle upper/lower row harmonic shimmer while staying 100% left-right symmetric
    float rowTint = (qRow == 0) ? 1.0 : 0.88;
    return sat(max(v * rowTint, u_stemPiano * 0.25 * (1.0 - float(m) * 0.16)));
}

// Live Piano/Synth Symmetric Beams across Center Ceiling Z1..Z6 (0.0 when piano/synth is silent!)
float zPianoSymmetric(int zRow) {
    int r = clamp(zRow, 0, 5);
    if (r == 2 || r == 3) return sat(max(u_pianoVoices.x, u_pianoVoices.z * 0.65));
    if (r == 1 || r == 4) return sat(max(u_pianoVoices.y, u_pianoVoices.w * 0.65));
    return sat(max(u_pianoVoices.z, max(u_pianoVoices.w * 0.85, u_stemPianoEcho * 0.70)));
}

// 6-Channel Polyphonic Overlapping Console Faders (smooth 55ms attack + 1.1s release, zero 1-frame snapping!)
float slotEnv(int idx) {
    int s = int(mod(float(max(idx, 0)), 6.0));
    if (s == 0) return u_slotEnvA.x;
    if (s == 1) return u_slotEnvA.y;
    if (s == 2) return u_slotEnvA.z;
    if (s == 3) return u_slotEnvB.x;
    if (s == 4) return u_slotEnvB.y;
    return u_slotEnvB.z;
}

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i + vec2(0.0, 0.0)), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
        v += a * noise2d(p);
        p = rot * p * 2.02 + vec2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

float ringPulse(float dist, float radius, float width) {
    return exp(-pow((dist - radius) / max(0.002, width), 2.0));
}

float barSweep(float coord, float pos, float width) {
    return exp(-pow((coord - pos) / max(0.01, width), 2.0));
}

// --- Architectural Panel Framing Primitives ---
float panelSoftbox(vec2 localUV, float edgeSoftness) {
    vec2 d = min(localUV, 1.0 - localUV);
    float edge = min(d.x, d.y);
    return smoothstep(0.0, max(0.02, edgeSoftness), edge);
}

float panelBorder(vec2 localUV, float width) {
    vec2 d = min(localUV, 1.0 - localUV);
    float edge = min(d.x, d.y);
    return 1.0 - smoothstep(0.0, max(0.02, width), edge);
}

// --- 100% Bilaterally Center-Symmetric Showpiece Primitives (Operate on sc.symX in 0..1!) ---
// Center-symmetric V-chevron wave travelling smoothly along depth/v
float symChevron(float symX, float v, float phase, float freq, float slope) {
    float d = v + symX * slope;
    return pow(0.5 + 0.5 * cos((d * freq - phase) * TAU), 3.0);
}

// Center-symmetric diamond shockwave (expanding from center symX=0 OR colliding from outer edges symX=1)
float symDiamond(float symX, float v, float centerV, float phase, float freq) {
    float d = symX * 0.85 + abs(v - centerV);
    return pow(0.5 + 0.5 * cos((d * freq - phase) * TAU), 3.0);
}

// Dual colliding Left+Right symmetric diamond shockwaves meeting at exact centerline symX=0
float symDualDiamonds(float symX, float v, float centerV, float phase, float freq) {
    float dOuter = (1.0 - symX) * 0.90 + abs(v - centerV);
    float dCenter = symX * 0.90 + abs(v - centerV);
    float w1 = pow(0.5 + 0.5 * cos((dOuter * freq - phase) * TAU), 3.0);
    float w2 = pow(0.5 + 0.5 * cos((dCenter * freq - phase) * TAU), 3.0);
    return sat(max(w1, w2 * 0.72));
}

// 100% Bilaterally Mirror-Symmetric Radial Star/Fan Burst (Left and Right halves mirror identically!)
float symStarFan(float symX, float v, float centerV, float rays, float phase) {
    float dy = v - centerV;
    float a = atan(dy, symX + 0.002);
    float r = length(vec2(symX, dy));
    float beam = pow(0.5 + 0.5 * cos(a * rays - phase * TAU + r * 2.2), 3.5);
    return beam * smoothstep(0.015, 0.12, r);
}

// 100% Bilaterally Symmetric 2D Orthogonal Travelling Light Lattice
float symCrossLattice(float symX, float v, float phase, float freq) {
    float wx = pow(0.5 + 0.5 * cos((symX * freq - phase) * TAU), 4.0);
    float wy = pow(0.5 + 0.5 * cos((v * freq * 1.2 - phase * 1.1) * TAU), 4.0);
    return sat(max(wx, wy));
}

// --- Designed Balanced Directional & 180-deg Point-Symmetric Primitives ---
// Full-width smooth Left->Right->Left back-and-forth sweep (100% even left/right coverage!)
float pingPongSweep(float u01, float phase, float width) {
    float pos = 1.0 - abs(2.0 * fract(phase * 0.5) - 1.0);
    return barSweep(u01, pos, width);
}

// Designed Left-Half <-> Right-Half alternating call-and-response (signedX in -1..+1)
float lrCallResponse(float signedX, float phase, float softness) {
    float s = max(0.05, softness);
    float dir = sin(phase * TAU);
    return smoothstep(-s, s, signedX * dir);
}

// 180-deg Point-Symmetric / Rotational Spiral Vortex centered on calibrated (signedX=0, centerV)
float pointSymVortex(float signedX, float v, float centerV, float arms, float phase, float twist) {
    vec2 p = vec2(signedX * 0.68, v - centerV);
    float a = atan(p.y, p.x);
    float r = length(p);
    float s = pow(0.5 + 0.5 * cos(a * arms + r * twist - phase * TAU), 3.5);
    return s * smoothstep(0.015, 0.12, r);
}

// Smooth Polyphonic Overlapping Chord Blooms across Z1..Z6 Center Ceiling (ZERO 1-frame snapping!)
float zPolyChords(int zRow, int variant) {
    int r = clamp(zRow, 0, 5);
    int v = int(mod(float(max(variant, 0)), 4.0));
    float e0 = slotEnv(0 + v);
    float e1 = slotEnv(1 + v);
    float e2 = slotEnv(2 + v);
    float e3 = slotEnv(3 + v);
    float e4 = slotEnv(4 + v);
    float e5 = slotEnv(5 + v);
    float acc = 0.0;
    if (r == 2 || r == 3) acc = max(acc, e0);              // Z3+Z4 center heart
    if (r == 1 || r == 4) acc = max(acc, e1);              // Z2+Z5 inner frame
    if (r == 0 || r == 5) acc = max(acc, e2);              // Z1+Z6 outer frame
    if (r == 1 || r == 2) acc = max(acc, e3 * 0.92);       // Z2+Z3 front half
    if (r == 3 || r == 4) acc = max(acc, e4 * 0.92);       // Z4+Z5 rear half
    if (r == 0 || r == 2 || r == 3 || r == 5) acc = max(acc, e5 * 0.95); // grand chord
    return sat(acc);
}

// Smooth Polyphonic Overlapping Center-Symmetric Blooms across Front Wall Q1..Q18 (mirrorIdx 0=center .. 4=outer)
float qPolySymmetric(int qRow, int mirrorIdx, int variant) {
    int m = clamp(mirrorIdx, 0, 4);
    int v = int(mod(float(max(variant, 0)), 4.0));
    float acc = 0.0;
    if (m == 0) acc = max(acc, max(slotEnv(0 + v), slotEnv(5 + v) * 0.85));
    if (m == 1) acc = max(acc, max(slotEnv(1 + v), slotEnv(4 + v) * 0.80));
    if (m == 2) acc = max(acc, max(slotEnv(2 + v), slotEnv(5 + v) * 0.85));
    if (m == 3) acc = max(acc, max(slotEnv(3 + v), slotEnv(1 + v) * 0.72));
    if (m == 4) acc = max(acc, max(slotEnv(4 + v), slotEnv(2 + v) * 0.78));
    // Subtle row breathing differentiation without breaking left-right symmetry
    float rowScale = (v == 2) ? ((qRow == 0) ? 1.0 : 0.75) : 1.0;
    return sat(acc * rowScale);
}

// Progressive Back-to-Front Beam Stack (Z6 zRow=5 -> Z1 zRow=0) for Buildups & Pre-Drop Countdowns
float beamAdditiveStack(int zRow, float progress) {
    float p = sat(progress);
    float revIdx = 5.0 - float(clamp(zRow, 0, 5));
    float activeLevel = p * 6.0;
    if (revIdx < floor(activeLevel)) return 0.82;
    if (revIdx < activeLevel) return 1.0;
    return 0.0;
}

"""

GEOMETRY_GLSL = """
// BlockInfo decoded from 160x264 block_id_mask.png:
struct BlockInfo {
    int id;        // 1..18=Q1..Q18, 21..26=Z1..Z6, 30=d1, 31=d2, 32=Rear, 33=L_WING, 34=R_WING
    int zone;      // 1=Q_Wall, 2=Z_Ceiling, 3=Rear_Wall, 4=Aux_Coves_d1_d2, 5=Corridor_Wings
    int gridRow;   // Q: 0=top above LED, 1=bottom below LED | Z: 0..5 (Z1..Z6) | Cove: 0=d1, 1=d2
    int gridCol;   // Q: 0..8 L->R | Wings: 0=L_WING, 1=R_WING
    int stripIdx;  // d1/d2: 0..8 L->R (exact 9 symmetric double-row bars, center=4!)
    vec2 localUV;  // 0..1 inside this single physical block
    bool isLit;
};

// Pixel-Exact Per-Surface Calibrated Coordinates (Zero 160x264 X-Center Drift!)
struct SurfaceCoords {
    int surface;       // 1=CEILING, 2=FRONT_WALL, 3=REAR_WALL, 4=AUX_COVE
    bool isWing;       // true for L_WING / R_WING corridor ceiling strips
    float u;           // 0..1 calibrated horizontal coord (0.5 = exact center pixel of THIS surface)
    float v;           // 0..1 calibrated vertical/depth coord
    float signedX;     // -1.0 exact left edge .. 0.0 exact midpoint .. +1.0 exact right edge
    float symX;        // 0.0 at exact centerline -> 1.0 at left & right outer edges
    float inwardX;     // 1.0 facing center -> 0.0 facing outer edge/window
    float fromScreenY; // Front Wall Q only: 0.0 at middle LED screen border -> 1.0 at outer top/bottom edge
    int mirrorIdx;     // Q & d1/d2: abs(col - 4) in 0..4 | Z: gridRow in 0..5
};

// Direct Per-Block & Symmetric-Pair Calling Helpers
float callBlock(BlockInfo blk, int targetId) { return (blk.id == targetId) ? 1.0 : 0.0; }
float callZBeam(BlockInfo blk, int zNum1to6) { return (blk.id == (20 + zNum1to6)) ? 1.0 : 0.0; }
float callQMirrorPair(BlockInfo blk, int row0or1, int distFromCenter0to4) {
    return (blk.zone == 1 && blk.gridRow == row0or1 && abs(blk.gridCol - 4) == distFromCenter0to4) ? 1.0 : 0.0;
}
float callCoveMirrorPair(BlockInfo blk, int row0or1, int distFromCenter0to4) {
    return (blk.zone == 4 && blk.gridRow == row0or1 && abs(blk.stripIdx - 4) == distFromCenter0to4) ? 1.0 : 0.0;
}

BlockInfo getBlock(ivec2 px) {
    ivec2 clamped = clamp(px, ivec2(0), ivec2(159, 263));
    vec4 m = texelFetch(u_blockMask, clamped, 0);
    int bid = int(floor(m.r * 255.0 + 0.5));
    int z = 0;
    int r = 0;
    int c = 0;
    int st = 0;
    if (bid >= 1 && bid <= 9) {
        z = 1; r = 0; c = bid - 1;
    } else if (bid >= 10 && bid <= 18) {
        z = 1; r = 1; c = 18 - bid; // Strictly Left->Right (Q18=0 .. Q10=8)
    } else if (bid >= 21 && bid <= 26) {
        z = 2; r = bid - 21; c = 0;
    } else if (bid == 32) {
        z = 3; r = 0; c = 0;
    } else if (bid == 30 || bid == 31) {
        z = 4; r = (bid == 30) ? 0 : 1; c = 0;
        // Exact 9 physical double-column strips at x=58..108 spaced by 6px (center strip = 4 at x=82,84)
        st = clamp(int(floor((float(clamped.x) - 57.0) / 6.0)), 0, 8);
    } else if (bid == 33 || bid == 34) {
        z = 5; r = 0; c = (bid == 33) ? 0 : 1;
    }
    BlockInfo info;
    info.id = bid;
    info.zone = z;
    info.gridRow = r;
    info.gridCol = c;
    info.stripIdx = st;
    info.localUV = m.gb;
    info.isLit = (m.a > 0.5) && (bid > 0);
    return info;
}

SurfaceCoords getSurfaceCoords(ivec2 madrixPx, BlockInfo blk) {
    SurfaceCoords sc;
    sc.surface = 0;
    sc.isWing = false;
    sc.u = 0.5;
    sc.v = 0.5;
    sc.signedX = 0.0;
    sc.symX = 0.0;
    sc.inwardX = 1.0;
    sc.fromScreenY = 0.0;
    sc.mirrorIdx = 0;

    float fx = float(madrixPx.x);
    if (blk.zone == 2) {
        // Center Ceiling Z1..Z6 (x=35..127, exact center x=81.0)
        sc.surface = SURFACE_CEILING;
        sc.isWing = false;
        sc.u = clamp((fx - 35.0) / 92.0, 0.0, 1.0);
        sc.v = (float(blk.gridRow) + blk.localUV.y) / 6.0;
        sc.signedX = (sc.u - 0.5) * 2.0;
        sc.symX = abs(sc.signedX);
        sc.inwardX = 1.0 - sc.symX;
        sc.mirrorIdx = blk.gridRow;
    } else if (blk.zone == 5) {
        // Left & Right Corridor Ceiling Wings (L: x=5..9, R: x=155..159, exact mirror axis x=82.0)
        sc.surface = SURFACE_CEILING;
        sc.isWing = true;
        sc.inwardX = (blk.id == BLK_L_WING)
            ? clamp((fx - 5.0) / 4.0, 0.0, 1.0)
            : clamp((159.0 - fx) / 4.0, 0.0, 1.0);
        sc.symX = 1.0 - sc.inwardX;
        sc.signedX = (blk.id == BLK_L_WING) ? (-1.0 + 0.25 * sc.inwardX) : (1.0 - 0.25 * sc.inwardX);
        sc.u = (blk.id == BLK_L_WING) ? (0.5 * sc.inwardX) : (1.0 - 0.5 * sc.inwardX);
        sc.v = blk.localUV.y;
        sc.mirrorIdx = 0;
    } else if (blk.zone == 1) {
        // Front Stage Wall Q1..Q18 (x=12..152, exact center Q5/Q14 x=82.0)
        sc.surface = SURFACE_FRONT_WALL;
        sc.u = clamp((fx - 12.0) / 140.0, 0.0, 1.0);
        sc.v = 0.5 * (float(blk.gridRow) + blk.localUV.y);
        sc.signedX = (sc.u - 0.5) * 2.0;
        sc.symX = abs(sc.signedX);
        sc.inwardX = (blk.gridCol < 4)
            ? blk.localUV.x
            : ((blk.gridCol > 4) ? (1.0 - blk.localUV.x) : (1.0 - abs(blk.localUV.x - 0.5) * 2.0));
        sc.fromScreenY = (blk.gridRow == 0) ? (1.0 - blk.localUV.y) : blk.localUV.y;
        sc.mirrorIdx = abs(blk.gridCol - 4);
    } else if (blk.zone == 3) {
        // Rear Elevation Wall #32 后 (x=33..127, exact center x=80.0)
        sc.surface = SURFACE_REAR_WALL;
        sc.u = clamp((fx - 33.0) / 94.0, 0.0, 1.0);
        sc.v = blk.localUV.y;
        sc.signedX = (sc.u - 0.5) * 2.0;
        sc.symX = abs(sc.signedX);
        sc.inwardX = 1.0 - sc.symX;
        sc.mirrorIdx = 0;
    } else if (blk.zone == 4) {
        // Auxiliary Recessed Coves d1 & d2 (x=58..108, exact center x=83.0, 9 symmetric strips 0..8)
        sc.surface = SURFACE_AUX_COVE;
        sc.u = clamp((fx - 58.0) / 50.0, 0.0, 1.0);
        sc.v = blk.localUV.y;
        sc.signedX = (sc.u - 0.5) * 2.0;
        sc.symX = abs(sc.signedX);
        sc.inwardX = 1.0 - sc.symX;
        sc.mirrorIdx = abs(blk.stripIdx - 4);
    }
    return sc;
}
"""

MEMBRANE_PREAMBLE = _LEGACY_HEADER + GEOMETRY_CONSTANTS + _LEGACY_EFFECTS + GEOMETRY_GLSL

MEMBRANE_EPILOGUE = """
void main() {
    ivec2 px = ivec2(floor(gl_FragCoord.xy));
    ivec2 madrixPx = ivec2(px.x, 263 - px.y);
    BlockInfo blk = getBlock(madrixPx);
    if (!blk.isLit) {
        fragColor = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    SurfaceCoords sc = getSurfaceCoords(madrixPx, blk);
    vec4 c = vec4(0.0);
    if (sc.surface == SURFACE_CEILING) {
        c = renderCeiling(blk, sc);
    } else if (sc.surface == SURFACE_FRONT_WALL) {
        c = renderFrontWall(blk, sc);
    } else if (sc.surface == SURFACE_REAR_WALL) {
        c = renderRearWall(blk, sc);
    } else if (sc.surface == SURFACE_AUX_COVE) {
        c = renderAuxCoves(blk, sc);
    }
    c = clamp(c, 0.0, 1.0);
    // Hardware RGBW safety guard: prevent accidental OpenGL alpha=1.0 from blasting full White W channel on dark/non-drop pixels
    float maxRGB = max(c.r, max(c.g, c.b));
    if (u_energyTier < 4.5 || maxRGB < 0.15) {
        c.a = 0.0;
    }
    fragColor = c;
}
"""


def assemble_surface_glsl(ceiling_glsl: str, front_wall_glsl: str, rear_wall_glsl: str, cove_aux_glsl: str) -> str:
    return (
        "// === SURFACE 1 (#1 HERO): CENTER CEILING (Z1..Z6) + L/R CORRIDOR CEILING ===\n"
        + ceiling_glsl.strip()
        + "\n\n// === SURFACE 2 (#2 FRONT STAGE WALL): Q1..Q18 FRAMING LED SCREEN ===\n"
        + front_wall_glsl.strip()
        + "\n\n// === SURFACE 3 (#3 REAR ELEVATION WALL): #32 后 ===\n"
        + rear_wall_glsl.strip()
        + "\n\n// === SURFACE 4 (#4 AUXILIARY RECESSED COVES): d1 (FRONT) & d2 (REAR) ===\n"
        + cove_aux_glsl.strip()
    )


# Only historical manifests may request this when rebuilding missing Art-Net
# data. New programs never see these declarations, even if validation is skipped.
_LEGACY_VOCAL_GLSL = """
uniform float u_midVocal;
uniform float u_stemVocal;
uniform float u_stemVocalEcho;
float zVocalBreath(BlockInfo blk, SurfaceCoords sc) {
    float vEnv = sat(u_stemVocal);
    float span = 0.20 + 0.82 * vEnv;
    float radial = 1.0 - smoothstep(span * 0.45, span, sc.symX);
    float soft = panelSoftbox(blk.localUV, 0.14);
    return sat(radial * soft * vEnv);
}
"""


def build_membrane_fragment_shader(body: str, *, legacy_vocals: bool = False) -> str:
    preamble = MEMBRANE_PREAMBLE
    if legacy_vocals:
        preamble += _LEGACY_VOCAL_GLSL
    elif has_vocal_cue(re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.DOTALL)):
        raise ValueError("灯膜只能使用器乐信号，请改用活跃的鼓、贝斯、钢琴或其器乐回声。")
    return preamble + "\n// --- AI Generated 4-Surface Architectural Shader ---\n" + body.strip() + "\n" + MEMBRANE_EPILOGUE
