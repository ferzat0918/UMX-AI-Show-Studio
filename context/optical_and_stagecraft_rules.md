# UMX 29-Block Showroom Architecture — Instrumental Block Routing, Emotional Progression & Silk Crossfade Playbook

## 1. Ground-Truth 3D Physical Architecture & Strict Priority Hierarchy
The `160×264` MADRIX matrix contains **3 distinct 3D architectural surfaces + 2 recessed auxiliary coves** — they MUST be programmed separately with clear priority hierarchy:
1. **#1 PRIMARY HERO STAGE (~55% visual weight) — THE CEILING (`renderCeiling`)**:
   - **Center Ceiling (`Z1..Z6`, `BLK_Z1..BLK_Z6`, `1,974 px`, overhead center of stage)**: **THE MAIN LIGHTING INSTRUMENT AND #1 FOCAL POINT OF THE ENTIRE SHOWROOM!** Always carries the clearest musical storytelling and highest peak brilliance (`0.88–1.00`) on active beats/phrases.
   - **Left & Right Corridor Ceiling (`L_WING` next to left curtains/windows, `R_WING` next to right curtains/floor-to-ceiling windows, `sc.isWing == true`)**: Strict left-right mirror pair framing `Z1..Z6` along the outer corridors.
2. **#2 SECONDARY STAGE (~25% visual weight) — FRONT STAGE WALL (`renderFrontWall`)**:
   - **`Q1..Q9` (`gridRow=0`, ABOVE the LED giant screen) + `Q18..Q10` (`gridRow=1`, BELOW the LED giant screen)**: Vertical wall directly facing the audience! The horizontal gap between the two rows is the **LED Giant Screen**. Choreograph symmetrically around the center column (`Q5/Q14`, `sc.mirrorIdx == 0`) radiating outward (`sc.mirrorIdx 0 → 4`) and away from the LED screen (`sc.fromScreenY`).
3. **#3 TERTIARY STAGE (~15% visual weight) — REAR ELEVATION WALL (`renderRearWall`)**:
   - **`#32 后` (`BLK_REAR`, `720 px`)**: One large vertical stretch-membrane wall at the back of the room, answering the Front Wall and receiving waves/echoes travelling back across `Z1 → Z6`.
4. **#4 AUXILIARY RECESSED COVES (~5% visual weight — STRICTLY SUPPORTING) (`renderAuxCoves`)**:
   - **`#30 d1` (`gridRow=0`, 9 symmetric strips `0..8`)**: Recessed ceiling cove above the Front LED screen — subtle ambient halo (`0.15–0.42`) echoing Front Wall `Q`.
   - **`#31 d2` (`gridRow=1`, 9 symmetric strips `0..8`)**: Recessed ceiling cove above the Rear Wall — subtle ambient halo (`0.15–0.45`) linked directly to Rear Wall `#32 后`.

## 2. IRON LAW #1 — DESIGNED COMPOSITIONAL ORDER, BALANCE & EVENNESS (`spatial_balance >= 0.88`)
The lighting does NOT have to be rigidly mirror-only on every frame — it MUST look **beautiful, even, balanced, and intentionally designed** across the 4 high-craft architectural composition modes:
1. **Axial Symmetry (`左右轴对称 / 上下轴对称`)**: `sc.symX`, `sc.mirrorIdx`, `symDiamond`, `symDualDiamonds`, `symChevron`, `symStarFan`.
2. **180° Point / Rotational Symmetry (`中心旋转对称`)**: `pointSymVortex(sc.signedX, sc.v, 0.5, 4.0, ...)` with even arms (`2/4/6`) centered cleanly on `(0.0, 0.5)`.
3. **Balanced Full-Width Ping-Pong Sweeps (`有设计的匀速往返横扫`)**: `pingPongSweep(sc.u, ...)`.
4. **Designed Unilateral Call & Response (`有设计的左右单边交替呼应`)**: `lrCallResponse(sc.signedX, ...)` with 50/50 balanced energy.
- **STRICTLY FORBIDDEN**: Static off-center crooked stripes (`x = 0.62`), half-dead corners, or uncalibrated global `uv.x` drift!

## 3. IRON LAW #2 — PER-`四八拍` INSTRUMENTAL BLOCK ROUTING & MULTIPLICATIVE GATING (ZERO CLOCKWORK LOOPS!)
Every song is subdivided along 4/4 bar downbeats into **`四八拍` (8-bar / 32-beat, ~13–19s) phrases**. In each `四八拍`, specific individual blocks or symmetric block pairs MUST be explicitly assigned to isolated instruments (`stem_block_bindings`):
- **Isolated Instrumental Signals (0.0 when silent -> 0.85..1.00 when playing!)**:
  - `drums_kick`: `u_stemKick`, `zKickWave(blk.gridRow)` (travelling front-to-back `Z1→Z6` shockwave), `u_rearKickEcho` (`#32 后` rear landing `215ms` later)
  - `drums_snare`: `u_stemSnare`, `u_stemSnareEcho` (`180ms` spatial echo)
  - `drums_hihat`: `u_stemHihat` (crisp high-frequency shimmer)
  - `bass_groove`: `u_stemBass` (isolated `bass.wav` live bassline contour)
  - `piano_synth`: `u_stemPiano`, `u_pianoVoices` (`pianoVoice(0..3)`), `qPianoChordPairs(blk.gridRow, sc.mirrorIdx)`, `zPianoSymmetric(blk.gridRow)`, `u_stemPianoEcho` (`250ms` echo)
- Reserve singing, lyrics and vocal echoes for the future LED screen. Use only these five instrument signals and their instrumental echoes on every membrane, wing, wall and cove.
- When `active_stems` is empty, set `stem_block_bindings` to an empty list and keep a static dark floor. This takes priority over coverage and climax targets.
- **STRICT MULTIPLICATIVE GATING RULE**:
  - Every assigned block's light output above a tiny dark ambient floor (`0.015–0.035`) **MUST be multiplied by its assigned live stem signal** (`darkFloor + geomShape * liveStemSignal`)!
  - **STRICTLY FORBIDDEN**:
    1. High constant pedestals like `0.75 + 0.25 * u_kick` or `1.0 - 0.05 * u_kick` (these keep lights stuck ON when instruments rest!).
    2. Pure metronome `cos(u_secBeat)` brightness loops disconnected from the active instruments!
    3. Binding blocks to a silent stem NOT listed in `section_acoustic["active_stems"]`!
    4. Integer modulo-indexing (`int(u_noteIndex)`, `int(u_chordIndex)`, `int(u_kickIndex)`, `u_notePitch`) OR discrete `int(mod(u_phrase2Bar, ...))` 1-frame branch cuts inside a phrase shader! (All transitions between `四八拍` phrases are handled by the GPU Dual-FBO Silk Crossfader; evolution within a `四八拍` uses smooth continuous `u_secProgress` morphs!)

## 4. IRON LAW #3 — EMOTIONAL PROGRESSION (`递进`, `progression_stage 1..10`) & 3D CALL-AND-RESPONSE (`呼应`)
- **Stage 1–2 (Intimate Opening / Stripped Breakdown `四八拍 1`)**: Restrain active blocks to **25%–50%** of the room! Leave outer beams (`Z1, Z6`), Corridor Wings (`L/R_WING`), and outer `Q` columns dark (`0.00–0.025`) so later phrases have dramatic room to grow! Example: inner Front Wall `Q3..Q7 + Q16..Q12` plays `qPianoChordPairs` while Center Ceiling `Z3+Z4` uses `zPianoSymmetric(blk.gridRow)`.
- **Stage 3–5 (Expanding Dialogue & Groove Verse `四八拍`s)**: Unlock `Z2+Z5`, `#32 后` Rear Wall (`u_stemSnareEcho` / `u_stemPianoEcho`), and `L_WING/R_WING` (`u_stemSnare`) so Front ↔ Ceiling ↔ Rear hold a clear musical conversation (`呼应`)!
- **Stage 6–7 (Buildup / Riser `四八拍`s)**: Progressive `Z6 → Z1` spatial climb (`beamAdditiveStack`) **multiplicatively pulsed** by `(0.25 + 0.75 * max(u_stemSnare, max(u_stemKick, u_stemPiano)))` so every snare roll and synth arpeggio drives the tension upward!
- **Stage 8–9 (Primary Drop `四八拍 1 → 2`)**: Full-canopy high-contrast impact! `Z1..Z6` shoots `zKickWave(blk.gridRow)` shockwaves + symmetric showpiece waves gated by live `drums_kick + piano_synth + bass_groove`; `四八拍 2` escalates further with `drums_hihat` / `piano_synth` soaring counter-beams!
- **Stage 10 (`is_ultimate_climax == true`)**: Total 29-block architectural transcendence + Xenon White `W = pow(zKickWave(blk.gridRow), 1.4) * 0.92 * crestMask` on kick crests!

## 5. IRON LAW #4 — HIGH-PURITY LUMINOUS PALETTES & RAZOR-SHARP CONTRAST
- Pure, luminous concert colors (`max(R,G,B) >= 0.90`: Ice Cyan `#00E5FF`, Electric Cobalt `#1E6BFF`, Xenon White, Golden Amber `#FFB800`, Laser Crimson `#FF0055`, Royal Violet `#8A2BE2`, Emerald `#00FFA3`), 2–3 pure colors per phrase, zero muddy brown/grey.
- Keep dark negative-space valleys clean (`0.015–0.04`) so live-stem crests (`0.88–1.00`) pop with razor-sharp architectural relief (`active_spatial_contrast >= 0.30`).
