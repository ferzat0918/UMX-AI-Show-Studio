"""Offline checks only. Never contact the model, player or lighting network."""

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umx_show_studio.glsl_lib import build_membrane_fragment_shader
from umx_show_studio.membrane_routing import (
    MEMBRANE_ROUTE, instrumental_audio_path, membrane_acoustics, membrane_metadata,
)


def phrase(sid="p1", instruments=("piano_synth",)):
    return {
        "section_id": sid, "start_sec": 0, "end_sec": 1, "role": "intro",
        "active_stems": ["vocals_lead", *instruments],
        "dominant_stem": "vocals_lead", "vocal_energy": 0.8, "lyrics_excerpt": "PRIVATE_LINE",
        "stem_activities": {"vocals_lead": 1.0, **{k: 0.5 for k in instruments}},
    }


class MembraneRoutingTests(unittest.TestCase):
    def test_legacy_input_keeps_voice_for_led_but_not_for_membranes(self):
        original = {
            "sections": [phrase(), phrase("p2", ())], "vocal_ratio": 0.9,
            "key_moments": [{"dominant_stem": "vocal_melodic"}],
        }
        projected = membrane_acoustics(original)
        first, second = projected["sections"]
        self.assertEqual(first["active_stems"], ["piano_synth"])
        self.assertEqual(first["dominant_stem"], "piano_synth")
        self.assertEqual(second["active_stems"], [])
        self.assertEqual(second["dominant_stem"], "rest")
        self.assertNotRegex(json.dumps(projected), "vocal|lyrics|PRIVATE_LINE")
        self.assertEqual(original["sections"][0]["lyrics_excerpt"], "PRIVATE_LINE")
        self.assertEqual(original["sections"][0]["active_stems"][0], "vocals_lead")

    def test_style_survives_but_timed_and_lyric_guidance_does_not(self):
        meta = membrane_metadata(
            {"title": "Test", "is_vocal": True},
            {"genre_primary": "Jazz", "lyric_themes": "PRIVATE_LINE",
             "recommended_visual_motifs": ["铜管", "人声高亮", "01:25 切色", "唱到 25 秒时变亮"]},
        )
        self.assertEqual(meta["song_identity"], {"title": "Test"})
        self.assertEqual(meta["cultural_dossier"], {"genre_primary": "Jazz", "recommended_visual_motifs": ["铜管"]})

    def test_vocal_uniforms_and_helper_only_exist_for_legacy_backfill(self):
        for symbol in ("u_stemVocal", "u_stemVocalEcho", "u_midVocal", "zVocalBreath"):
            with self.subTest(symbol=symbol):
                self.assertNotIn(symbol, build_membrane_fragment_shader("float x = u_pianoVoices.x;"))
                with self.assertRaises(ValueError):
                    build_membrane_fragment_shader(f"float x = {symbol};")
                self.assertIn(symbol, build_membrane_fragment_shader("", legacy_vocals=True))
        build_membrane_fragment_shader("// skip u_stemVocal\nfloat x = u_stemPianoEcho;")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class AttachmentTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_original_and_instrumental_audio_never_share_cache_or_fallback(self):
        import wave
        import numpy as np
        from umx_show_studio import context_bundle as cb

        def write(path, hz):
            path.parent.mkdir(exist_ok=True)
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 22050, 0, "NONE", ""))
                audio = 18000 * np.sin(2 * np.pi * hz * np.arange(22050) / 22050)
                stream.writeframes(audio.astype("<i2").tobytes())

        with tempfile.TemporaryDirectory() as temp, patch.object(cb, "ENABLE_NATIVE_AUDIO_CONTEXT", True):
            d = Path(temp)
            write(d / "clean_audio.wav", 660)
            original = cb.get_full_track_audio_attachment(None, d, 1)
            self.assertEqual(len(original), 1)
            self.assertEqual(cb.get_membrane_audio_attachments(d, 1, phrase()), [])
            write(instrumental_audio_path(d), 220)
            attachments = cb.get_membrane_audio_attachments(d, 1, phrase())
            self.assertEqual(len(attachments), 2)
            for item in attachments:
                self.assertIn("INSTRUMENTAL", item["label"])
                self.assertNotEqual(item["data_url"], original[0]["data_url"])
            self.assertEqual(cb.get_full_track_audio_attachment(None, d, 1), original)
            instrumental_audio_path(d).unlink()
            self.assertEqual(cb.get_membrane_audio_attachments(d, 1, phrase()), [])

    def test_phrase_neighbors_telemetry_and_retries_exclude_vocals(self):
        import numpy as np
        from umx_show_studio.context_bundle import build_programmer_context_bundle

        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "features.npz"
            np.savez(p, t=np.arange(60) / 60, stem_vocal=np.ones(60),
                     stem_piano=np.full(60, 0.5), membrane_route=MEMBRANE_ROUTE)
            bundle = build_programmer_context_bundle({
                "section": phrase(), "contract": {},
                "acoustic": {"sections": [phrase("prev"), phrase(), phrase("next")], "features_npz_path": str(p)},
                "lyrics": [{"text": "PRIVATE_LINE"}],
                "prev_program": {"ceiling_glsl": "use(u_stemVocal);"},
                "critic_feedback": "use vocals_lead", "compile_error": "invalid driver",
            })
            self.assertNotRegex(json.dumps(bundle), "vocal|Vocal|lyrics|PRIVATE_LINE")
            self.assertEqual(bundle["FIX_COMPILE_ERROR_URGENT"], "invalid driver")
            bars = bundle["section_60fps_telemetry"]["bar_by_bar_instrument_envelope"]
            self.assertEqual(bars[0]["stem_peaks"]["piano_synth"], 0.5)


@unittest.skipUnless(importlib.util.find_spec("pydantic"), "requires Studio's Pydantic")
class BindingTests(unittest.TestCase):
    def test_vocal_alias_and_echo_cannot_be_bound(self):
        from umx_show_studio.state import StemBlockBinding

        for stem, driver in [("vocals_lead", "u_stemPiano"), ("spatial_echo", "u_stemVocalEcho"),
                             ("piano_synth", "zVocalBreath"), ("drums_kick", "u_midVocal")]:
            with self.subTest(stem=stem, driver=driver), self.assertRaises(ValueError):
                StemBlockBinding(instrument_stem=stem, glsl_driver=driver, assigned_blocks=["Z3"], visual_behavior="pulse")
        StemBlockBinding(instrument_stem="spatial_echo", glsl_driver="u_stemPianoEcho",
                         assigned_blocks=["Z4"], visual_behavior="echo")


@unittest.skipUnless(importlib.util.find_spec("langgraph") and importlib.util.find_spec("moderngl"),
                     "requires Studio runtime")
class PipelineTests(unittest.TestCase):
    def test_only_led_features_change_when_the_vocal_stem_changes(self):
        import numpy as np
        from scipy.io import wavfile
        from umx_show_studio.nodes import acoustic_analyzer as analyzer

        sr = 22050
        t = np.arange(3 * sr) / sr
        voice = (0.3 + 0.2 * np.cos(t * 13)) * np.sin(2 * np.pi * 886 * t)
        piano = 0.3 * np.sin(2 * np.pi * 233 * t) * ((t % 0.5) < 0.3)
        silent = np.zeros_like(t)

        def analyze(d, accompaniment, vocals):
            d.mkdir()
            sources = {"drums": silent, "bass": silent, "other": accompaniment, "vocals": vocals}
            stems = {k: d / f"{k}.wav" for k in sources}
            for name, samples in sources.items():
                wavfile.write(stems[name], sr, samples.astype("float32"))
            original = d / "clean_audio.wav"
            wavfile.write(original, sr, (accompaniment + vocals).astype("float32"))
            with patch.object(analyzer, "_run_demucs_4stem", return_value=stems):
                result = analyzer.acoustic_mir_node({"audio_path": str(original), "output_dir": str(d)})
            acoustic = membrane_acoustics(result["acoustic"])
            with np.load(acoustic.pop("features_npz_path")) as f:
                return acoustic, {k: f[k] for k in f.files}

        with tempfile.TemporaryDirectory() as temp, patch.object(analyzer, "ENABLE_NATIVE_AUDIO_CONTEXT", True):
            a, b, c = (Path(temp) / name for name in ("original", "instrumental", "solo"))
            first, with_voice = analyze(a, piano, voice)
            second, without_voice = analyze(b, piano, silent)
            self.assertEqual(first, second)
            self.assertEqual(first["sections"][0]["active_stems"], ["piano_synth"])
            self.assertEqual(instrumental_audio_path(a).read_bytes(), instrumental_audio_path(b).read_bytes())
            changed = {k for k in with_voice if not np.array_equal(with_voice[k], without_voice[k])}
            self.assertEqual(changed, {"stem_vocal", "stem_vocal_echo", "mid_vocal"})
            solo, arrays = analyze(c, silent, voice)
            self.assertEqual(solo["sections"][0]["active_stems"], [])
            self.assertFalse(solo["sections"][0]["is_ultimate_climax"])
            for key in ("power_curve", "slot_env_a", "slot_env_b", "rms", "note_env", "chord_env"):
                self.assertFalse(arrays[key].any(), key)

    def test_rejected_program_cannot_be_released_after_retries(self):
        from umx_show_studio.graph import _route_after_compile
        from umx_show_studio.renderer import validate_membrane_shader

        ok, why = validate_membrane_shader("float x = u_stemVocalEcho;")
        self.assertFalse(ok)
        with self.assertRaises(ValueError):
            _route_after_compile({"compile_errors": {"p1": why}, "compile_retry_count": 99})

    def test_vocal_only_phrase_is_a_static_rest_and_never_forces_a_rewrite(self):
        from umx_show_studio.nodes import compiler_and_critic as critic, section_programmer as programmer
        from umx_show_studio.state import CriticReport

        section = phrase(instruments=())
        with patch.object(programmer, "invoke_structured") as model:
            generated = programmer.program_section_node({"section": section})
            model.assert_not_called()
        body = generated["section_programs"]["p1"]["membrane_glsl_body"]
        self.assertNotRegex(body, "Vocal|u_stem|u_time|u_sec")
        self.assertIn("0.015 * u_primaryColor", body)
        report = CriticReport(overall_passed=False, overall_score=6, summary="rest",
                              section_critiques=[{"section_id": "p1", "passed": False, "score": 6}])
        with patch.object(critic, "invoke_structured", return_value=report) as model:
            result = critic.aesthetic_critic_node({
                "acoustic": {"sections": [section]}, "master_visual_score": {"section_contracts": []},
            })
        request = json.loads(model.call_args.kwargs["user_content"])
        self.assertEqual(request["hard_failures"], {})
        self.assertEqual(request["instrumental_rests"], ["p1"])
        self.assertEqual(result["sections_to_reprogram"], [])


if __name__ == "__main__":
    unittest.main()
