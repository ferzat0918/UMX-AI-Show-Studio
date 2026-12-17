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
from umx_show_studio.model_stream import ProgramReply
from umx_show_studio.music_index import MusicIndex, TOOL_NAME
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
    def test_patch_changes_are_not_silently_inferred(self):
        from umx_show_studio import downlights
        layout = downlights.desk_layout()
        with tempfile.TemporaryDirectory() as tmp, patch.object(downlights, "CONTEXT_DIR", Path(tmp)):
            (Path(tmp) / "downlights_zt.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "配接表"):
                downlights.desk_layout()
            # Saved programs use their checkpointed layout, not a replacement patch.
            self.assertEqual(downlights.check_layout(layout), list(range(32, 12, -1)))
            layout["numbers"][0][0] = 13
            with self.assertRaisesRegex(ValueError, "灯号"):
                downlights.check_layout(layout)

    def test_entire_recording_and_every_marker_are_kept_only_as_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = song(Path(tmp), 1109)
            ctx = whole_context.build_song_context(state)
            self.assertEqual(len(ctx["space"]["atomic_blocks"]), 29)
            from umx_show_studio.renderer import _get_artnet_lut
            lut = _get_artnet_lut()
            positions = {(x, y) for block in ctx["space"]["atomic_blocks"] for y, xs in block["x_by_y"].items() for x in xs}
            self.assertEqual(len(positions), 4459)
            self.assertEqual(positions, set(zip(lut["pix_xs"], lut["pix_ys"])))
            self.assertEqual(len(ctx["acoustic_estimates"]["sections"]), 19)
            index = ctx["music_index"]
            self.assertEqual(index["event_counts"]["hihat_times"], 123)
            self.assertEqual(index["bar_starts_sec"][0], 0)
            self.assertEqual(index["duration_sec"], 1109 / 60)
            self.assertEqual(index["tool"], TOOL_NAME)
            self.assertEqual(len(index["tracks"]), 20)
            self.assertTrue({"samples", "bars", "events_sec"}.isdisjoint(ctx))
            self.assertIn("铜管很突出", json.dumps(ctx, ensure_ascii=False))
            self.assertNotRegex(json.dumps(ctx, ensure_ascii=False), r"vocal|lyrics|人声|PRIVATE|priority_rank|严格左右镜像")
            self.assertNotRegex(WHOLE_PREAMBLE, r"u_primaryColor|u_secTime|u_energyTier|u_stemVocal|HERO")
            self.assertEqual(state["lyrics"][0]["text"], "PRIVATE_LINE")
            data = MusicIndex(state)
            with np.load(state["acoustic"]["features_npz_path"]) as features:
                tex = music_texture(features)
                self.assertEqual(tex.shape, (10, 1024, 4))
                for i, (name, key) in enumerate(TRACKS.items()):
                    raw = data.lookup(json.dumps({"view": "frames", "tracks": [name], "start_sec": 0,
                                                  "end_sec": index["duration_sec"]}))
                    np.testing.assert_allclose(raw["tracks"][name], features[key], atol=0.0000051)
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

    def test_explicit_text_only_configuration_does_not_claim_to_attach_audio(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(whole_context, "ENABLE_NATIVE_AUDIO_CONTEXT", False):
            prepared = whole_context.prepare_context_node(song(Path(tmp)))
            self.assertFalse(prepared["context_info"]["has_audio"])
            self.assertIn("关闭了音频附件", prepared["song_input"]["system"])
            self.assertNotIn("听完伴奏", prepared["song_input"]["system"])

    def test_only_explicit_white_and_instrumental_channels(self):
        code = build_whole_shader("vec3 renderShow(BlockInfo b, SurfaceCoords s){return vec3(0.0);}")
        self.assertIn("float umxWhite = 0.0", code)
        self.assertNotIn("u_energyTier", code)
        with self.assertRaises(ValueError):
            build_whole_shader("float f = u_midVocal;")


class DialogueTests(unittest.TestCase):
    def test_repairs_use_same_inputs_and_full_history_without_fixed_revision_count(self):
        from umx_show_studio.nodes import whole_programmer as programmer

        def reply(text, more=False, usage=None):
            return ProgramReply(text, more, usage or {}, [{"role": "assistant", "content": text}])

        with tempfile.TemporaryDirectory() as tmp:
            state = song(Path(tmp))
            state.update(whole_context.prepare_context_node(state))
            ctx = state["song_input"].copy()
            with patch.object(programmer, "invoke_program") as call:
                for n in range(3):
                    text = f"vec3 renderShow(BlockInfo b, SurfaceCoords s) {{return missing{n};}}"
                    call.return_value = reply(text)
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
                call.return_value = reply(part, True)
                state.update(programmer.program_show_node(state))
                self.assertEqual(state["partial_reply"], part)
                call.return_value = reply("s.u, 0.0, 1.0);}\n```", usage={"input_tokens": 1234})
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


PROGRAM = """vec3 renderShow(BlockInfo b, SurfaceCoords sc) {
    Music m = musicAt(u_time);
    if (b.id == BLK_Z3) setWhite(0.25);
    return vec3(u_time / u_duration, m.kick, b.id == BLK_Q1 ? 0.9 : 0.1);
}"""

JOINT = PROGRAM + """
vec4 renderDownlight(Downlight d) {
    Music m = musicAt(u_time);
    int beat = eventsThrough(EVENT_BEAT, u_time);
    return vec4(d.uv.x, float(d.row)/3.0, float(d.number)/32.0, 0.5*m.kick+float(beat)*0.1);
}"""


class WholeGraphTests(unittest.TestCase):
    def setUp(self):
        import threading
        from http.server import ThreadingHTTPServer
        from test_model_stream import FakeGateway
        from umx_show_studio import graph, llm_utils

        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
        server.requests, server.replies = [], []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.gateway = server
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = root
        self.st = song(root)
        self.cfg = {"configurable": {"thread_id": self.st["job_id"]}}
        self.enterContext(patch.multiple(
            llm_utils, LITELLM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
            LITELLM_API_KEY="test-local",
        ))
        self.enterContext(patch.multiple(
            graph,
            acoustic_mir_node=lambda _: {"acoustic": self.st["acoustic"]},
            identify_and_lyrics_node=lambda _: {k: self.st[k] for k in ("song_identity", "lyrics")},
            collect_references_node=lambda _: {"references": self.st["references"]},
        ))
        self.workflow = graph.build_show_studio_graph(root / "checkpoint.sqlite")
        self.addCleanup(self.workflow.checkpointer.conn.close)

    def respond(self, text):
        from test_model_stream import completed
        terminal = completed()
        terminal["response"]["usage"] = {"input_tokens": 123456, "output_tokens": 872}
        self.gateway.replies.append([(0, {"type": "response.output_text.delta", "delta": text}), (0, terminal)])

    def test_model_can_query_multiple_ranges_then_resume_in_same_dialogue_and_repair(self):
        from test_model_stream import completed
        from umx_show_studio import graph
        from umx_show_studio.job_progress import apply_event

        def call(n, view, tracks, a, b):
            return {"type": "function_call", "call_id": f"call_{n}", "name": TOOL_NAME,
                    "arguments": json.dumps(dict(view=view, tracks=tracks, start_sec=a, end_sec=b))}

        first = call(1, "frames", ["kick", "voice0"], 0.5, 0.6)
        second = call(2, "events", ["beat_times"], 1, 2)
        opaque = {"type": "reasoning", "id": "rs_test", "encrypted_content": "OPAQUE_TEST", "summary": []}
        note = {"type": "message", "role": "assistant", "phase": "commentary",
                "content": [{"type": "output_text", "text": "PRIVATE_NOTE"}]}
        terminal = completed([opaque, note, first, second])
        terminal["response"]["usage"] = {"input_tokens": 22001, "output_tokens": 27}
        self.gateway.replies.append([(0, terminal)])
        self.gateway.replies.append([(0, completed([call(3, "bars", ["bass"], 0.1, 1.5)]))])
        self.respond("vec3 renderShow(BlockInfo b, SurfaceCoords sc) {return badName;}")
        self.respond(PROGRAM)
        job = {"logs": []}
        for mode, event in self.workflow.stream(
            self.st, self.cfg, stream_mode=["tasks", "updates", "custom"], interrupt_after=["program_show"],
        ):
            apply_event(job, mode, event)
        self.assertNotIn("program_show", job["completed_nodes"])
        snapshot = self.workflow.get_state(self.cfg)
        self.assertEqual(snapshot.next, ("program_show",))
        self.assertNotIn("whole_program", snapshot.values)
        self.assertEqual(job["context_info"]["lookups"], 2)
        self.assertNotRegex(json.dumps(job), "OPAQUE_TEST|PRIVATE_NOTE|call_1|times_sec|function_call|base64")
        resumed = graph.build_show_studio_graph(self.root / "checkpoint.sqlite")
        self.addCleanup(resumed.checkpointer.conn.close)
        result = resumed.invoke(None, self.cfg)
        self.assertEqual(result["whole_program"]["source"], PROGRAM)
        self.assertEqual(result["whole_program"]["repairs"], 1)
        self.assertEqual(result["context_info"]["turns"], 4)
        self.assertEqual(result["context_info"]["first_input_tokens"], 22001)
        self.assertEqual(result["context_info"]["input_tokens"], 123456)
        self.assertEqual(result["context_info"]["lookups"], 3)
        self.assertGreater(result["context_info"]["lookup_chars"], 0)
        self.assertNotRegex(json.dumps(result["package_manifest"]), "PRIVATE_NOTE|call_1|OPAQUE_TEST|index_sha256")
        self.assertEqual(len(self.gateway.requests), 4)
        inputs = [body["input"] for _, body in self.gateway.requests]
        for previous, current in zip(inputs, inputs[1:]):
            self.assertEqual(previous, current[:len(previous)])
        reason, message, a, b, out_a, out_b = inputs[1][2:]
        self.assertEqual(reason, opaque)
        self.assertEqual(message, {"role": "assistant", "phase": "commentary", "content": "PRIVATE_NOTE"})
        self.assertEqual([a, b], [first, second])
        self.assertEqual([out_a["call_id"], out_b["call_id"]], ["call_1", "call_2"])
        self.assertEqual(out_a["type"], "function_call_output")
        self.assertEqual(len(json.loads(out_a["output"])["tracks"]["kick"]), 6)
        self.assertEqual(json.loads(out_b["output"])["events_sec"], {"beat_times": [1.15, 1.65]})
        self.assertEqual(json.loads(inputs[2][-1]["output"])["columns"], ["bass"])
        self.assertIn("badName", inputs[3][-1]["content"])

    def test_rejected_channel_can_be_corrected_and_lookup_can_interrupt_length_continuation(self):
        from test_model_stream import completed
        cut = len(PROGRAM) // 2
        partial = {"type": "response.incomplete", "response": {"status": "incomplete",
                   "incomplete_details": {"reason": "max_output_tokens"}}}
        self.gateway.replies.append([(0, {"type": "response.output_text.delta", "delta": PROGRAM[:cut]}), (0, partial)])
        for i, track in enumerate(("stem_vocal", "kick")):
            item = {"type": "function_call", "call_id": f"call_{i}", "name": TOOL_NAME,
                    "arguments": json.dumps(dict(view="frames", tracks=[track], start_sec=0, end_sec=1))}
            self.gateway.replies.append([(0, completed([item]))])
        self.respond(PROGRAM[cut:])
        result = self.workflow.invoke(self.st, self.cfg, interrupt_after=["compile_show"])
        self.assertEqual(result["context_info"]["lookup_errors"], 1)
        self.assertEqual(result["context_info"]["lookups"], 1)
        self.assertEqual(result["whole_program"]["source"], PROGRAM)
        self.assertTrue(result["whole_program"]["compiled"])
        denied = self.gateway.requests[2][1]["input"][-1]["output"]
        self.assertIn("error", json.loads(denied))
        self.assertNotIn("vocal", denied)

    def test_pre_index_checkpoint_keeps_its_original_prompt_without_tools(self):
        from umx_show_studio.nodes.whole_programmer import program_show_node
        self.respond(PROGRAM)
        state = {**self.st, **whole_context.prepare_context_node(self.st)}
        state["song_input"].pop("index_sha256")
        state["song_input"]["text"] = "ORIGINAL_PRE_INDEX_INPUT"
        state["context_info"] = {"turns": 1}
        result = program_show_node(state)
        self.assertEqual(result["context_info"]["turns"], 2)
        request = self.gateway.requests[0][1]
        self.assertNotIn("tools", request)
        self.assertEqual(request["input"][1]["content"][-1]["text"], "ORIGINAL_PRE_INDEX_INPUT")

    def test_single_request_for_19_markers_real_gpu_export_and_bit_exact_backfill(self):
        import gzip
        import struct
        import subprocess
        from PIL import Image
        from umx_show_studio.job_progress import apply_event
        from umx_show_studio.renderer import _get_artnet_lut, render_ceiling_show
        from umx_show_studio.state import WHOLE_SONG, render_inputs

        self.respond("整曲设计\n```glsl\n" + PROGRAM + "\n```")
        job = {"logs": []}
        steps, frames = [], []
        for mode, event in self.workflow.stream(
            self.st, self.cfg, stream_mode=["tasks", "updates", "custom"], durability="sync",
        ):
            apply_event(job, mode, event)
            if mode == "tasks" and "input" in event:
                steps.append(event["name"])
            if mode == "custom" and event.get("type") == "render":
                frames.append(event["done"])
        self.assertEqual(steps, ["acoustic_mir", "identify_and_lyrics", "collect_references",
                                 "prepare_context", "program_show", "compile_show", "package_show"])
        self.assertEqual(job["completed_nodes"], steps)
        self.assertEqual(frames, [60, 120])
        self.assertEqual(job["context_info"]["input_tokens"], 123456)
        self.assertNotRegex(json.dumps(job), "base64|renderShow|PRIVATE_LINE|voice0|references.*snippet")
        self.assertEqual(len(self.gateway.requests), 1)
        _, request = self.gateway.requests[0]
        self.assertEqual(request["tool_choice"], "auto")
        self.assertEqual([t["name"] for t in request["tools"]], [TOOL_NAME])
        self.assertEqual(len(request["input"]), 2)
        parts = request["input"][1]["content"]
        self.assertEqual([part["type"] for part in parts], ["input_audio", "input_text"])
        self.assertEqual(parts[0]["audio_url"], whole_context.accompaniment(self.st))
        self.assertIn("ref_18", parts[1]["text"])
        self.assertIn('"music_index"', parts[1]["text"])
        self.assertNotIn('"samples"', parts[1]["text"])
        self.assertNotRegex(parts[1]["text"], "section_contracts|PRIVATE_LINE|vocal_energy|u_stemVocal|priority_rank")
        folder = self.root / "output"
        manifest = json.loads((folder / "show_manifest.json").read_text())
        self.assertEqual(manifest["mode"], WHOLE_SONG)
        self.assertEqual(manifest["whole_program"]["source"], PROGRAM)
        self.assertEqual(manifest["whole_program"]["notes"], "整曲设计")
        self.assertNotIn("section_programs", manifest)
        self.assertNotIn("critic_report", manifest)
        self.assertNotIn("master_visual_score", manifest)
        self.assertEqual(len(manifest["acoustic"]["sections"]), 19)
        self.assertEqual(manifest["lyrics"], self.st["lyrics"])
        self.assertNotRegex(json.dumps(manifest), "data:audio|song_input|dialogue|audio_sha256")
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,r_frame_rate,nb_frames",
            "-of", "json", str(folder / "director_preview_60fps.mp4"),
        ])
        video, audio = json.loads(probe)["streams"]
        self.assertEqual((video["r_frame_rate"], video["nb_frames"], audio["codec_type"]), ("60/1", "120", "audio"))
        path = folder / "artnet_dmx_60fps.bin.gz"
        original = gzip.decompress(path.read_bytes())
        self.assertEqual(struct.unpack_from("<8sIII", original), (b"UMXART01", 60, 40, 120))
        dmx = np.frombuffer(original, offset=20 + 40 * 2, dtype="u1").reshape(120, 40, 512)
        lut = _get_artnet_lut()
        colors = dmx[:, lut["pix_slots"][:, None], lut["pix_offs"][:, None] + np.arange(4)]
        self.assertEqual(colors.shape, (120, 4459, 4))
        ids = np.array(Image.open(ROOT / "context/block_id_mask.png"))[lut["pix_ys"], lut["pix_xs"], 0]
        self.assertEqual(len(np.unique(ids)), 29)
        # Every frame, including all 18 internal boundaries. Red is an uninterrupted ramp.
        with np.load(self.st["acoustic"]["features_npz_path"]) as f:
            expected = [np.arange(120)[:, None] / 120, f["stem_kick"][:, None],
                        np.where(ids == 1, 0.9, 0.1), np.where(ids == 23, 0.25, 0)]
            for i, component in enumerate(expected):
                self.assertLessEqual(float(np.max(np.abs(colors[:, :, i] - component * 255))), 1)
        render_ceiling_show(
            Path(self.st["audio_path"]), Path(self.st["acoustic"]["features_npz_path"]),
            **render_inputs(manifest), bpm=120, output_dir=self.root, export_videos=False, export_artnet_only=True,
        )
        self.assertEqual(gzip.decompress(path.read_bytes()), original)

    def test_upload_api_streams_only_counters_and_backfills_the_same_program(self):
        import gzip
        import importlib.util
        from fastapi.testclient import TestClient
        from umx_show_studio import graph, config
        from umx_show_studio.state import WHOLE_SONG

        def local_analysis(state):
            return {"acoustic": song(Path(state["output_dir"]), n=65)["acoustic"]}

        spec = importlib.util.spec_from_file_location("umx_show_studio.api_test", ROOT / "src/umx_show_studio/api.py")
        api = importlib.util.module_from_spec(spec)
        with (patch.object(config, "JOBS_DIR", self.root / "jobs"),
              patch.object(graph, "CHECKPOINT_DB", self.root / "api.sqlite"),
              patch.object(graph, "acoustic_mir_node", local_analysis)):
            spec.loader.exec_module(api)
        self.addCleanup(api._GRAPH.checkpointer.conn.close)
        self.respond(JOINT)
        with patch.object(api, "_call_live_agent", side_effect=AssertionError("No live traffic")) as agent, \
                TestClient(api.app) as client:
            result = client.post("/api/jobs", files={
                "file": ("Synthetic.wav", Path(self.st["audio_path"]).read_bytes(), "audio/wav"),
            })
            self.assertEqual(result.status_code, 200)
            job = result.json()
            self.assertEqual(job["pipeline"], WHOLE_SONG)
            job_id = job["job_id"]
            stream = client.get(f"/api/jobs/{job_id}/events").text
            self.assertNotRegex(stream, "song_input|dialogue|renderShow|renderDownlight|base64|PRIVATE_LINE|synthetic_context")
            self.assertIn('"status": "completed"', stream)
            result = client.get(f"/api/jobs/{job_id}").json()
            self.assertEqual(result["manifest"]["whole_program"]["source"], JOINT)
            self.assertTrue(result["include_downlights"])
            self.assertEqual(result["manifest"]["downlights"]["frame_count"], 65)
            track = result["manifest"]["artifacts"]["downlight_stream_url"]
            samples = client.get(track).content
            self.assertEqual(len(samples), 44 + 65 * 80)
            self.assertEqual(len(self.gateway.requests), 1)
            target = api.JOBS_DIR / job_id / "output/artnet_dmx_60fps.bin.gz"
            raw = gzip.decompress(target.read_bytes())
            target.rename(target.with_suffix(".saved"))
            api._ensure_job_artnet_and_audio(job_id)
            self.assertEqual(raw, gzip.decompress(target.read_bytes()))
            self.assertEqual(samples, client.get(track).content)
            # New graph from the original audio only. Neither the completed show nor its prompt
            # should be reused. An explicit membrane-only request keeps the historical contract.
            self.respond(PROGRAM)
            response = client.post(f"/api/jobs/{job_id}/reprogram", data={"include_downlights": "false"})
            self.assertEqual(response.status_code, 200)
            fresh = response.json()["job_id"]
            self.assertNotEqual(job_id, fresh)
            self.assertIn('"status": "completed"', client.get(f"/api/jobs/{fresh}/events").text)
            second = client.get(f"/api/jobs/{fresh}").json()
            self.assertNotIn("downlights", second["manifest"])
            self.assertEqual(second["manifest"]["whole_program"]["source"], PROGRAM)
            self.assertEqual(second["completed_nodes"][0], "acoustic_mir")
            self.assertEqual(len(self.gateway.requests), 2)
            self.assertNotIn("renderDownlight", str(self.gateway.requests[1]))
            self.assertEqual(client.get(f"/api/jobs/{job_id}").json()["manifest"], result["manifest"])
            self.assertEqual(client.post("/api/jobs/bad/reprogram").status_code, 400)
            self.assertEqual(client.post("/api/jobs/show_20000101_000000_abcdef/reprogram").status_code, 404)
            agent.assert_not_called()

    def test_joint_grid_requires_both_functions_and_repairs_on_same_timeline(self):
        import gzip
        from umx_show_studio.downlights import HEADER, TRACK_NAME
        from umx_show_studio.renderer import render_ceiling_show

        self.st["include_downlights"] = True
        self.respond(PROGRAM)  # missing downlight function
        self.respond(JOINT)
        self.workflow.invoke(self.st, self.cfg, interrupt_after=["compile_show"])
        checkpoint = self.workflow.get_state(self.cfg)
        self.assertEqual(checkpoint.next, ("program_show",))
        self.assertIn("renderDownlight", checkpoint.values["compile_feedback"])
        self.assertFalse((self.root / "output" / TRACK_NAME).exists())
        result = self.workflow.invoke(None, self.cfg)
        self.assertEqual(len(self.gateway.requests), 2)
        first, repair = (req["input"] for _, req in self.gateway.requests)
        self.assertEqual(first, repair[:2])
        self.assertIn("renderDownlight", repair[-1]["content"])
        self.assertIn("不能摇头", first[0]["content"])
        text = first[1]["content"][-1]["text"]
        self.assertIn("struct Downlight", text)
        self.assertNotRegex(text, "address_raw|titan_id|DMX 线|PRIVATE_LINE")
        grid = json.JSONDecoder().raw_decode(text)[0]["space"]["downlights"]
        m = result["package_manifest"]
        track = m["downlights"]
        self.assertEqual(grid, track["layout"])
        self.assertFalse(grid["physical_positions_verified"])
        self.assertFalse(track["live_output"])
        self.assertEqual(m["audio_routing"]["downlights"], MEMBRANE_ROUTE)
        self.assertEqual(m["context_info"]["downlights"], 20)
        self.assertEqual(track["fixtures_used"], 20)
        raw = (self.root / "output" / TRACK_NAME).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), track["sha256"])
        self.assertEqual(HEADER.unpack_from(raw), (b"UMXDL001", 60, 120, 4, 5, *range(32, 12, -1)))
        data = np.frombuffer(raw, "u1", offset=HEADER.size).reshape(120, 4, 5, 4)
        with np.load(self.st["acoustic"]["features_npz_path"]) as f:
            beats = np.searchsorted(f["beat_times"].astype("f4"), f["t"], side="right")
            dim = 0.5*f["stem_kick"] + 0.1*beats
        for component, expected in enumerate([np.arange(5)/4, np.arange(4)[:, None]/3,
                                               np.array(grid["numbers"])/32, dim[:, None, None]]):
            self.assertLessEqual(float(np.max(np.abs(data[..., component] - expected*255))), 1)
        # A downlight dimmer must never enter the LED W channel or change the universe layout.
        artnet = self.root / "output/artnet_dmx_60fps.bin.gz"
        before = gzip.decompress(artnet.read_bytes())
        render_ceiling_show(Path(self.st["audio_path"]), Path(self.st["acoustic"]["features_npz_path"]),
                            [], {}, {}, [], 120, self.root, export_artnet_only=True, whole_program={"source": PROGRAM})
        self.assertEqual(before, gzip.decompress(artnet.read_bytes()))
        self.assertEqual(raw, (self.root / "output" / TRACK_NAME).read_bytes())

    def test_length_stop_resumes_in_same_graph_before_any_compile(self):
        from umx_show_studio.job_progress import apply_event
        cut = len(PROGRAM) // 2
        partial = {"type": "response.incomplete", "response": {"status": "incomplete",
                   "incomplete_details": {"reason": "max_output_tokens"}}}
        self.gateway.replies.append([(0, {"type": "response.output_text.delta", "delta": PROGRAM[:cut]}), (0, partial)])
        self.respond(PROGRAM[cut:])
        job = {"logs": []}
        starts = []
        for mode, event in self.workflow.stream(
            self.st, self.cfg, stream_mode=["tasks", "updates", "custom"], interrupt_after=["compile_show"],
        ):
            apply_event(job, mode, event)
            if mode == "tasks" and "input" in event:
                starts.append(event["name"])
            if mode == "updates" and event.get("program_show", {}).get("partial_reply"):
                self.assertNotIn("program_show", job["completed_nodes"])
        self.assertEqual(starts[-3:], ["program_show", "program_show", "compile_show"])
        self.assertEqual(len(self.gateway.requests), 2)
        first, second = (body["input"] for _, body in self.gateway.requests)
        self.assertEqual(first, second[:2])
        self.assertEqual(second[2]["content"], PROGRAM[:cut])
        snapshot = self.workflow.get_state(self.cfg)
        self.assertEqual(snapshot.next, ("package_show",))
        self.assertEqual(snapshot.values["whole_program"]["source"], PROGRAM)
        self.assertEqual(snapshot.values["context_info"]["turns"], 2)
        self.assertEqual(snapshot.values["whole_program"]["repairs"], 0)
        self.assertNotRegex(json.dumps(job), "renderShow|base64|song_input|dialogue")

    def test_sqlite_resume_after_gpu_error_keeps_one_conversation(self):
        from umx_show_studio import graph
        self.respond("vec3 renderShow(BlockInfo b, SurfaceCoords sc){return unknownName;}")
        self.respond(PROGRAM)
        self.workflow.invoke(self.st, self.cfg, interrupt_after=["compile_show"])
        state = self.workflow.get_state(self.cfg)
        self.assertEqual(state.next, ("program_show",))
        self.assertFalse((self.root / "output/show_manifest.json").exists())
        with patch.object(graph, "package_show_node", lambda s: {"package_manifest": {"ok": True}}):
            resumed = graph.build_show_studio_graph(self.root / "checkpoint.sqlite")
            self.addCleanup(resumed.checkpointer.conn.close)
            out = resumed.invoke(None, self.cfg)
        self.assertTrue(out["whole_program"]["compiled"])
        self.assertEqual(out["whole_program"]["repairs"], 1)
        self.assertEqual(len(self.gateway.requests), 2)
        first, second = (body["input"] for _, body in self.gateway.requests)
        self.assertEqual(second[:2], first)
        self.assertEqual([m["role"] for m in second[2:]], ["assistant", "user"])
        self.assertIn("unknownName", second[2]["content"])
        self.assertIn(state.values["compile_feedback"], second[3]["content"])

    def test_every_onset_can_be_queried_even_across_texture_rows(self):
        import gzip
        from umx_show_studio.renderer import _get_artnet_lut, render_ceiling_show

        features_path = Path(self.st["acoustic"]["features_npz_path"])
        with np.load(features_path) as stored:
            features = {k: stored[k] for k in stored.files}
        features.update(hihat_times=np.linspace(0, 1.99, 2137, dtype="f4"), chord_times=np.empty(0, "f4"))
        np.savez(features_path, **features)
        program = """vec3 renderShow(BlockInfo b, SurfaceCoords sc) {
            float voice = musicAt(u_time).voices.x;
            int i = eventsThrough(EVENT_HIHAT, u_time);
            if (eventCount(EVENT_HIHAT) != 2137 || eventTime(EVENT_CHORD, 0) != -1.0) setWhite(1.0);
            return vec3(voice, eventTime(EVENT_HIHAT, i-1) / 2.0, eventTime(EVENT_HIHAT, 2048) / 2.0);
        }"""
        _, files = render_ceiling_show(
            Path(self.st["audio_path"]), features_path, [], {}, {}, [], 120, self.root,
            export_artnet_only=True, whole_program={"source": program},
        )
        raw = gzip.decompress(Path(files["artnet_stream"]).read_bytes())
        dmx = np.frombuffer(raw, offset=100, dtype="u1").reshape(120, 40, 512)
        lut = _get_artnet_lut()
        slot, offset = lut["pix_slots"][0], lut["pix_offs"][0]
        actual = dmx[:, slot, offset:offset+4]
        hats = features["hihat_times"]
        indices = np.searchsorted(hats, features["t"], side="right") - 1
        np.testing.assert_allclose(actual[:, 0], 255 * features["piano_voices"][:, 0], atol=1)
        np.testing.assert_allclose(actual[:, 1], 255 * hats[indices] / 2, atol=1)
        np.testing.assert_allclose(actual[:, 2], 255 * hats[2048] / 2, atol=1)
        self.assertFalse(actual[:, 3].any())

    def test_audio_ending_two_ms_before_frame_boundary_keeps_last_frame(self):
        import subprocess
        from umx_show_studio.renderer import render_ceiling_show

        audio = Path(self.st["audio_path"])
        rate, samples = wavfile.read(audio)
        wavfile.write(audio, rate, samples[:-round(rate * 0.002)])
        _, files = render_ceiling_show(
            audio, Path(self.st["acoustic"]["features_npz_path"]), [], {}, {}, [], 120, self.root,
            whole_program={"source": PROGRAM},
        )
        for key in ("director_preview", "membrane_video"):
            info = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames,duration",
                "-of", "json", files[key],
            ]))
            self.assertEqual(info["streams"][0]["nb_frames"], "120")
            if key == "director_preview":
                self.assertEqual(info["streams"][1]["codec_type"], "audio")
                self.assertAlmostEqual(float(info["streams"][1]["duration"]), 1.998, delta=0.005)

    def test_failed_render_cannot_publish_partial_artnet_stream(self):
        from umx_show_studio.renderer import render_ceiling_show
        def abort(*_):
            raise RuntimeError("simulate interruption")
        with self.assertRaisesRegex(RuntimeError, "simulate interruption"):
            render_ceiling_show(
                Path(self.st["audio_path"]), Path(self.st["acoustic"]["features_npz_path"]),
                self.st["acoustic"]["sections"], {}, {}, [], 120, self.root,
                export_artnet_only=True, on_frame=abort, whole_program={"source": PROGRAM},
            )
        self.assertFalse((self.root / "output/artnet_dmx_60fps.bin.gz").exists())
        from umx_show_studio.downlights import desk_layout, TRACK_NAME
        with self.assertRaisesRegex(RuntimeError, "simulate interruption"):
            render_ceiling_show(
                Path(self.st["audio_path"]), Path(self.st["acoustic"]["features_npz_path"]),
                [], {}, {}, [], 120, self.root, on_frame=abort,
                whole_program={"source": JOINT, "downlight_layout": desk_layout()},
            )
        self.assertFalse((self.root / "output" / TRACK_NAME).exists())
        self.assertFalse((self.root / "output/artnet_dmx_60fps.bin.gz").exists())


class DiffusionTests(unittest.TestCase):
    def test_precomputed_diffusion_matches_original_pixels(self):
        import cv2
        from umx_show_studio.renderer import _get_diffusion_lut, _render_frosted_membrane_bgr
        lut = _get_diffusion_lut()
        with np.load(ROOT / "context/panel_diffusion_lut.npz") as source:
            panel = source["panel_mask"]
            seam = source["seam_mask"]
            y, x = source["led_y_idx"], source["led_x_idx"]
        h, w = panel.shape
        rng = np.random.default_rng(29)
        for pixels in [np.zeros((264, 160, 3), "u1"), np.full((264, 160, 3), 255, "u1"),
                       rng.integers(0, 256, size=(264, 160, 3), dtype="u1")]:
            filled = pixels[y, x]
            filled[~panel] = 0
            diffused = cv2.GaussianBlur(filled, (11, 11), 3.4)
            diffused[~panel] = 0
            bloom = cv2.resize(cv2.GaussianBlur(pixels, (9, 9), 2.8), (w, h), interpolation=cv2.INTER_LINEAR)
            expected = np.full_like(diffused, (10, 12, 16), dtype="f4")
            expected[panel] = np.maximum((20, 22, 28), diffused[panel])
            expected = np.clip(expected + bloom.astype("f4") * 0.22, 0, 255).astype("u1")
            expected[seam] = (46, 50, 62)
            np.testing.assert_array_equal(_render_frosted_membrane_bgr(pixels, lut), expected[:, :, ::-1])
        # All possible base/bloom byte combinations, including the saturation edge.
        levels = np.arange(256, dtype="f4")
        expected = np.clip(levels[:, None] + levels * 0.22, 0, 255).astype("u1")
        np.testing.assert_array_equal(np.minimum(levels[:, None] + lut["bloom"], 255), expected)
