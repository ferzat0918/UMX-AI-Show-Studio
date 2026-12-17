from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict
from pydantic import BaseModel, Field, field_validator

from .membrane_routing import Instrument, has_vocal_cue


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(left or {})
    if right:
        out.update(right)
    return out


class SongIdentity(BaseModel):
    title: str = Field(default="Unknown Track")
    artist: str = Field(default="Unknown Artist")
    album: str = Field(default="")
    source: str = Field(default="filename")
    duration_sec: float = Field(default=0.0)
    is_vocal: bool = Field(default=False)
    vocal_ratio: float = Field(default=0.0)


class LyricLine(BaseModel):
    start_sec: float
    end_sec: float
    text: str


class SectionSpec(BaseModel):
    section_id: str
    index: int
    role: Literal[
        "intro",
        "verse",
        "pre_chorus",
        "buildup_riser",
        "pre_drop_silence",
        "drop_chorus",
        "breakdown",
        "bridge",
        "outro",
    ]
    start_sec: float
    end_sec: float
    start_bar: int
    end_bar: int
    energy_mean: float = Field(ge=0.0, le=1.0)
    energy_peak: float = Field(ge=0.0, le=1.0)
    riser_slope: float = Field(default=0.0)
    kick_density_hz: float = Field(default=0.0)
    snare_density_hz: float = Field(default=0.0)
    vocal_energy: float = Field(default=0.0)
    spectral_brightness: float = Field(default=0.5)
    energy_tier: int = Field(default=3, ge=1, le=5, description="1=Ambient/Outro, 2=Piano/Breakdown, 3=Verse/Groove, 4=Buildup/Riser, 5=Climax Drop")
    climax_rank: int = Field(default=0, description="1 = Ultimate Climax of entire song, 2+ = secondary climax drops, 0 = non-drop")
    is_ultimate_climax: bool = Field(default=False)
    dominant_stem: str = Field(default="rest", description="Most active membrane instrument, or rest")
    sub_bass_mean: float = Field(default=0.0)
    drums_energy: float = Field(default=0.0)
    harmonic_energy: float = Field(default=0.0)
    lyrics_excerpt: str = Field(default="")
    act_id: str = Field(default="", description="Macro musical act identifier before 四八拍 phrase subdivision")
    phrase_in_act: int = Field(default=1, ge=1)
    phrases_in_act: int = Field(default=1, ge=1)
    progression_stage: int = Field(default=5, ge=1, le=10, description="1..10 emotional escalation stage across the song")
    stem_activities: dict[str, float] = Field(
        default_factory=dict,
        description="Measured 0..1 activity per membrane instrument in this 四八拍",
    )
    active_stems: list[str] = Field(
        default_factory=list,
        description="Isolated stems actually playing in this 四八拍, ordered by prominence",
    )


class AcousticSummary(BaseModel):
    duration_sec: float
    bpm: float
    beat_count: int
    bar_count: int
    kick_count: int
    snare_count: int
    hihat_count: int
    melody_onset_count: int
    vocal_ratio: float
    overall_energy: float
    sections: list[SectionSpec]
    features_npz_path: str
    stems_dir: str
    key_moments: list[dict[str, Any]] = Field(default_factory=list)


class CulturalDossier(BaseModel):
    genre_primary: str = Field(description="Primary genre, e.g. Electronic/EDM, Ballad, Epic Orchestral, Pop, Hip-Hop")
    genre_substyle: str = Field(description="Specific sub-style, e.g. Melodic Techno, Progressive House, Tech House, Mandopop Ballad")
    is_vocal: bool = Field(default=False)
    emotional_core: str = Field(description="Core emotional narrative and feeling conveyed to listeners")
    emotional_arc: str = Field(description="How emotion evolves from intro through buildup, drop/climax, and outro")
    lyric_themes: str = Field(default="", description="Meaning of lyrics if vocal, or instrumental storytelling motif")
    listener_consensus_highlights: list[str] = Field(default_factory=list, description="Public review insights / iconic moments")
    recommended_visual_motifs: list[str] = Field(default_factory=list, description="Concrete architectural ceiling light metaphors")
    color_psychology_notes: str = Field(default="", description="Recommended disciplined color palette rationale")
    sources_consulted: list[str] = Field(default_factory=list)


class PaletteSpec(BaseModel):
    name: str
    primary_hex: str
    secondary_hex: str
    accent_hex: str
    use_white_channel: bool = False


class StemBlockBinding(BaseModel):
    instrument_stem: Literal[Instrument, "spatial_echo"] = Field(
        description="Active instrument driving these blocks, or a delayed kick, snare or piano echo"
    )
    glsl_driver: str = Field(
        description="GLSL instrument signal, e.g. qPianoChordPairs, u_stemPiano, zKickWave, u_stemSnare, u_stemHihat, u_stemBass, u_stemPianoEcho, u_stemSnareEcho or u_rearKickEcho"
    )
    assigned_blocks: list[str] = Field(
        description="Specific individual blocks or symmetric block pairs assigned to this stem in this 四八拍, e.g. ['Q3..Q7', 'Q16..Q12'], ['Z3', 'Z4'], ['Z1..Z6'], ['L_WING', 'R_WING'], ['#32 REAR', 'd2']"
    )
    visual_behavior: str = Field(
        description="How these blocks respond vividly (0.85..1.00) when this instrument plays and breathe down to dark floor (0.01..0.04) when this instrument rests"
    )

    @field_validator("glsl_driver")
    @classmethod
    def instrument_driver_only(cls, value: str) -> str:
        if has_vocal_cue(value):
            raise ValueError("Use an instrumental driver or an echo of kick, snare or piano")
        return value


class SectionVisualContract(BaseModel):
    section_id: str
    progression_stage: int = Field(default=5, ge=1, le=10, description="1..10 emotional escalation stage matching acoustic progression_stage")
    stem_block_bindings: list[StemBlockBinding] = Field(
        default_factory=list,
        description="Assign blocks only to active instruments or their echoes. Empty for a musical rest.",
    )
    call_and_response_plan: str = Field(
        default="",
        description="Concrete A -> B spatial & instrument dialogue across Front Wall, Ceiling, Corridor Wings, and Rear Wall",
    )
    ceiling_architectural_concept: str = Field(default="", description="Overall 3D architectural thesis for this 四八拍 phrase")
    ceiling_hero_plan: str = Field(description="PRIMARY HERO STAGE choreography for Z1..Z6 Center Ceiling + L/R Corridor Ceiling Wings")
    front_wall_plan: str = Field(description="FRONT STAGE WALL choreography for Q1..Q18 framing the middle LED screen slot")
    rear_wall_and_coves_plan: str = Field(description="REAR ELEVATION WALL (#32 后) choreography + subtle auxiliary linkage for d2 (rear cove) and d1 (front cove)")
    single_rhythm_authority: str = Field(description="Primary instrumental driver, e.g. live_piano_dialogue, riser_snare_stack, live_kick_bass_overdrive, rest")
    palette_name: str
    primary_rgb: list[float] = Field(description="[R, G, B] each 0.0..1.0")
    secondary_rgb: list[float] = Field(description="[R, G, B] each 0.0..1.0")
    accent_rgb: list[float] = Field(description="[R, G, B] each 0.0..1.0")
    target_spatial_coverage_pct: int = Field(ge=0, le=100, description="Target % of LEDs active on live stem hits")
    target_active_peak_luma: float = Field(ge=0.0, le=1.0, description="Vivid peak brightness of lit panels (0.85..1.00)")
    active_membrane_zones: list[str] = Field(description="Which architectural zones participate: e.g. ['Z1..Z6', 'L_WING', 'R_WING', 'Q_grid', '后', 'd1', 'd2']")
    spatial_motion_direction: str = Field(description="e.g. front_to_rear_call_response, center_out_piano_bloom, back_to_front_beam_stack, z_kick_shockwave")
    entry_transition: Literal["smooth_crossfade", "hard_drop_cut", "blackout_breath"] = "smooth_crossfade"
    transition_seconds: float = Field(default=1.35, ge=0.12, le=2.5, description="GPU optical crossfade duration: 1.1..1.6s silk crossfade; 0.14..0.22s crisp drop impact")
    creative_notes: str = ""

    @field_validator("single_rhythm_authority", "spatial_motion_direction")
    @classmethod
    def instrument_motion_only(cls, value: str) -> str:
        if has_vocal_cue(value):
            raise ValueError("Choose an instrumental rhythm and motion, or rest")
        return value


class MasterVisualScore(BaseModel):
    director_thesis: str
    palettes: list[PaletteSpec]
    section_contracts: list[SectionVisualContract]


class GeneratedSectionProgram(BaseModel):
    section_id: str
    ceiling_glsl: str = Field(description="GLSL function `vec4 renderCeiling(BlockInfo blk, SurfaceCoords sc)` for #1 Hero Stage: Z1..Z6 Center Ceiling + L/R Corridor Wings")
    front_wall_glsl: str = Field(description="GLSL function `vec4 renderFrontWall(BlockInfo blk, SurfaceCoords sc)` for Front Stage Wall Q1..Q18 framing the LED screen")
    rear_wall_glsl: str = Field(description="GLSL function `vec4 renderRearWall(BlockInfo blk, SurfaceCoords sc)` for Rear Elevation Wall #32 后")
    cove_aux_glsl: str = Field(description="GLSL function `vec4 renderAuxCoves(BlockInfo blk, SurfaceCoords sc)` for subtle auxiliary coves d1 (front) & d2 (rear)")
    membrane_glsl_body: str = Field(default="", description="Auto-assembled combined 4-surface GLSL source")
    rationale: str = ""
    compile_ok: bool = False
    compile_error: str = ""
    attempt: int = 1


class SectionCritique(BaseModel):
    section_id: str
    passed: bool
    score: float = Field(ge=0.0, le=10.0)
    issues: list[str] = Field(default_factory=list)
    revision_instructions: str = ""


class CriticReport(BaseModel):
    overall_passed: bool
    overall_score: float = Field(ge=0.0, le=10.0)
    summary: str
    section_critiques: list[SectionCritique] = Field(default_factory=list)


WHOLE_SONG = "whole_song_v1"


class ShowProjectState(TypedDict, total=False):
    pipeline: str
    include_downlights: bool
    downlight_layout: dict[str, Any]
    references: dict[str, Any]
    song_input: dict[str, str]
    context_info: dict[str, Any]
    dialogue: list[dict[str, Any]]
    lookup_pending: bool
    partial_reply: str
    whole_program: dict[str, Any]
    compile_feedback: str
    rejected_programs: list[str]
    job_id: str
    audio_path: str
    output_dir: str
    song_identity: dict[str, Any]
    lyrics: list[dict[str, Any]]
    acoustic: dict[str, Any]
    cultural_dossier: dict[str, Any]
    master_visual_score: dict[str, Any]
    section_programs: Annotated[dict[str, dict[str, Any]], merge_dicts]
    compile_errors: dict[str, str]
    section_metrics: dict[str, dict[str, Any]]
    critic_report: dict[str, Any]
    compile_retry_count: int
    revision_round: int
    sections_to_reprogram: list[str]
    package_manifest: dict[str, Any]
    logs: Annotated[list[str], operator.add]


def render_inputs(project: dict[str, Any]) -> dict[str, Any]:
    """Identical source selection for initial export and on-demand reconstruction."""
    if project.get("pipeline", project.get("mode")) == WHOLE_SONG:
        program = project.get("whole_program") or {}
        if not program.get("compiled") or not program.get("source"):
            raise ValueError("整曲源码尚未通过编译校验。")
        return {"whole_program": program, "sections": [], "contracts_by_id": {}, "programs_by_id": {}, "lyrics": []}
    return {
        "sections": project["acoustic"]["sections"],
        "contracts_by_id": {c["section_id"]: c for c in project["master_visual_score"]["section_contracts"]},
        "programs_by_id": project["section_programs"],
        "lyrics": project.get("lyrics") or [],
    }
