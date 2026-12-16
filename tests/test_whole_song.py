"""Local fixtures only. No upstream model, production service or lighting network."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umx_show_studio import context_bundle, whole_context
from umx_show_studio.membrane_routing import MEMBRANE_ROUTE, instrumental_audio_path
from umx_show_studio.whole_shader import TRACKS, WHOLE_PREAMBLE, build_whole_shader, music_texture


def song(root: Path, n=120, markers=19):
    """Create a synthetic accompaniment, a distinct original mix and 19 advisory markers."""
    root.mkdir(parents=True, exist_ok=True)
    t = np.arange(n, dtype="f4") / 60
    duration = n / 60
    beats = np.arange(0.15, duration, 0.5)
    curves = {key: np.abs(np.sin(t * (i + 1))).astype("f4") for i, key in enumerate(TRACKS.values())}
    extra = dict(
        membrane_route=MEMBRANE_ROUTE, t=t, beat_phase=t * 2 % 1, bar_phase=t * 0.5 % 1,
        beat_index=np.floor(t * 2), bar_index=np.floor(t * 0.5),
        beat_times=beats, downbeats=beats[::4], piano_voices=np.tile(t[:, None] % 1, (1, 4)),
        kick_times=beats, snare_times=beats[::2], melody_times=beats, chord_times=beats[::3],
        hihat_times=np.linspace(0.01, duration - 0.01, 123),
        stem_vocal=np.ones_like(t), mid_vocal=np.ones_like(t), stem_vocal_echo=np.ones_like(t),
    )
    path = root / "features_60fps.npz"
    np.savez_compressed(path, **curves, **extra)
    inst = instrumental_audio_path(root)
    inst.parent.mkdir(exist_ok=True)
    x = np.arange(int(duration * 22050)) / 22050
    wavfile.write(inst, 22050, (0.25 * np.sin(x * 2 * np.pi * 330)).astype("f4"))
    audio = root / "clean_audio.wav"
    wavfile.write(audio, 22050, (0.25 * np.sin(x * 2 * np.pi * 729)).astype("f4"))
    sections = [
        {"section_id": f"ref_{i}", "start_sec": duration * i / markers, "end_sec": duration * (i + 1) / markers,
         "role": "intro", "vocal_energy": 0.98, "lyrics_excerpt": "PRIVATE_LINE",
         "active_stems": ["vocals_lead", "drums_kick"]}
        for i in range(markers)
    ]
    return {
        "job_id": "show_20261216_070000_abcdef", "output_dir": str(root), "audio_path": str(audio),
        "song_identity": {"title": "Offline", "artist": "Test", "vocal_ratio": 0.7},
        "acoustic": {"bpm": 120.0, "duration_sec": duration, "features_npz_path": str(path),
                     "sections": sections, "stems_dir": "/PRIVATE/PATH"},
        "lyrics": [{"text": "PRIVATE_LINE", "start_sec": 0, "end_sec": 1}],
        "references": {"web_research_hits": [{"snippet": "铜管很突出。人声在 1s 出现。PRIVATE_LINE"}]},
    }


class ContextTests(unittest.TestCase):
    def test_entire_recording_and_every_marker_are_kept_only_as_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = song(Path(tmp), 1109)
            ctx = whole_context.build_song_context(state)
            self.assertEqual(len(ctx["space"]["atomic_blocks"]), 29)
            self.assertEqual(len(ctx["acoustic_estimates"]["sections"]), 19)
            self.assertEqual(len(ctx["events_sec"]["hihat_times"]), 123)
            self.assertAlmostEqual(ctx["events_sec"]["hihat_times"][-1], 1109 / 60 - 0.01, places=5)
            self.assertEqual(ctx["bars"][0]["sec"][0], 0)
            self.assertAlmostEqual(ctx["bars"][-1]["sec"][1], 1109 / 60, places=3)
            self.assertIn("铜管很突出", json.dumps(ctx, ensure_ascii=False))
            self.assertNotRegex(json.dumps(ctx, ensure_ascii=False), r"vocal|lyrics|人声|PRIVATE|priority_rank|严格左右镜像")
            self.assertNotRegex(WHOLE_PREAMBLE, r"u_primaryColor|u_secTime|u_energyTier|u_stemVocal|HERO")
            self.assertEqual(state["lyrics"][0]["text"], "PRIVATE_LINE")
            with np.load(state["acoustic"]["features_npz_path"]) as features:
                tex = music_texture(features)
                self.assertEqual(tex.shape, (10, 1024, 4))
                for i, (name, key) in enumerate(TRACKS.items()):
                    rows = ctx["samples"]["tracks"][name]
                    digits = "".join(s * 60 if len(s) == 3 else s for s in rows)
                    raw = np.frombuffer(digits.encode(), dtype="S3").astype(int)[:1109]
                    np.testing.assert_array_equal(raw, np.rint(features[key] * 255))
                    for idx in [0, 1023, 1024, 1108]:
                        self.assertEqual(tex[5 * (idx // 1024) + i // 4, idx % 1024, i % 4], features[key][idx])

    def test_audio_is_complete_and_never_replaced_with_original(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(whole_context, "ENABLE_NATIVE_AUDIO_CONTEXT", True), \
                patch.object(context_bundle, "ENABLE_NATIVE_AUDIO_CONTEXT", True):
            state = song(Path(tmp))
            cached = context_bundle.get_full_track_audio_attachment(None, tmp, 2)[0]["data_url"]
            with patch.object(context_bundle, "_transcode_mp3_atomic", wraps=context_bundle._transcode_mp3_atomic) as enc:
                item = context_bundle.get_membrane_audio_attachments(tmp, 1441)[0]
                self.assertNotIn("-t", enc.call_args.args[0])
                self.assertNotEqual(item["data_url"], cached)
            prepared = whole_context.prepare_context_node(state)
            self.assertEqual(prepared["song_input"]["audio_sha256"], hashlib.sha256(item["data_url"].encode()).hexdigest())
            self.assertNotIn("base64", str(prepared))
            instrumental_audio_path(tmp).unlink()
            with self.assertRaisesRegex(ValueError, "整曲伴奏"):
                whole_context.prepare_context_node(state)

    def test_only_explicit_white_and_instrumental_channels(self):
        code = build_whole_shader("vec3 renderShow(BlockInfo b, SurfaceCoords s){return vec3(0.0);}")
        self.assertIn("float umxWhite = 0.0", code)
        self.assertNotIn("u_energyTier", code)
        with self.assertRaises(ValueError):
            build_whole_shader("float f = u_midVocal;")


class DialogueTests(unittest.TestCase):
    def test_repairs_use_same_inputs_and_full_history_without_fixed_revision_count(self):
        from umx_show_studio.nodes import whole_programmer as programmer
        with tempfile.TemporaryDirectory() as tmp:
            state = song(Path(tmp))
            state.update(whole_context.prepare_context_node(state))
            ctx = state["song_input"].copy()
            with patch.object(programmer, "invoke_program") as call:
                for n in range(3):
                    text = f"vec3 renderShow(BlockInfo b, SurfaceCoords s) {{return missing{n};}}"
                    call.return_value = (text, False, {})
                    before = state.get("dialogue", [])
                    state.update(programmer.program_show_node(state))
                    self.assertEqual(call.call_args.args[4], before)
                    self.assertEqual(call.call_args.args[1:3], (ctx["system"], ctx["text"]))
                    self.assertEqual(hashlib.sha256(call.call_args.args[3].encode()).hexdigest(), ctx["audio_sha256"])
                    state.update(programmer.compile_show_node(state))
                    self.assertTrue(state["compile_feedback"])
                    self.assertEqual(state["dialogue"][-2], {"role": "assistant", "content": text})
                    self.assertIn(state["compile_feedback"], state["dialogue"][-1]["content"])
                part = "作品说明\n```glsl\nvec3 renderShow(BlockInfo b, SurfaceCoords s){return vec3("
                call.return_value = (part, True, {})
                state.update(programmer.program_show_node(state))
                self.assertEqual(state["partial_reply"], part)
                call.return_value = ("s.u, 0.0, 1.0);}\n```", False, {"input_tokens": 1234})
                state.update(programmer.program_show_node(state))
                self.assertEqual(len(call.call_args.args[4]), 8)
                state.update(programmer.compile_show_node(state))
                self.assertTrue(state["whole_program"]["compiled"])
                self.assertEqual(state["whole_program"]["repairs"], 3)
                self.assertEqual(state["whole_program"]["notes"], "作品说明")
                self.assertEqual(state["context_info"]["input_tokens"], 1234)
                self.assertEqual(state["partial_reply"], "")

    def test_repeated_failed_source_stops_without_publishing(self):
        from umx_show_studio.nodes.whole_programmer import compile_show_node
        state = {"whole_program": {"source": "bad"}, "dialogue": []}
        state.update(compile_show_node(state))
        with self.assertRaisesRegex(RuntimeError, "同一份"):
            compile_show_node(state)
