"""Offline contract checks. No GPU, model calls, actual HTTP, audio or lights."""

import gzip
import hashlib
import json
import os
import struct
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
JOB = "show_20261215_105021_cb9f79"


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("multipart"),
                     "requires FastAPI and python-multipart")
class LivePlaybackTests(unittest.TestCase):
    def setUp(self):
        import fastapi  # keep the same HTTPException class across temporary import mocks
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        cfg = SimpleNamespace(JOBS_DIR=base, WEB_DIR=base / "web", CONTEXT_DIR=base / "context",
                              LIVE_AGENT_URL="http://agent.invalid", STUDIO_LAN_URL="http://studio.invalid")
        spec = importlib.util.spec_from_file_location("umx_show_studio.test_api", ROOT / "src/umx_show_studio/api.py")
        self.api = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "umx_show_studio.config": cfg,
            "umx_show_studio.graph": SimpleNamespace(build_show_studio_graph=lambda: None),
            "umx_show_studio.renderer": SimpleNamespace(render_ceiling_show=Mock()),
        }):
            spec.loader.exec_module(self.api)
        self.job = base / JOB
        (self.job / "output").mkdir(parents=True)
        (self.job / "output/show_manifest.json").write_text("{}", encoding="utf-8")
        self.art = self.job / "output/artnet_dmx_60fps.bin.gz"
        self.art.write_bytes(b"a" * 2048)
        (self.job / "clean_audio.wav").write_bytes(b"silent")
        self.status = dict(ok=True, xschedule_available=True, play_generation=13, playing=False)
        self.calls = []

        def agent(method, path, payload=None, timeout=None):
            self.calls.append((method, path, payload))
            return self.status.copy()

        self.api._call_live_agent = agent

    def assert_error(self, code, fn, *args):
        with self.assertRaises(self.api.HTTPException) as exc:
            fn(*args)
        self.assertEqual(exc.exception.status_code, code)

    def test_default_and_cache_invalidation(self):
        self.api.live_play({"job_id": JOB})
        method, path, req = self.calls[-1]
        self.assertEqual((method, path), ("POST", "/play"))
        self.assertEqual(req["engine"], "xschedule")
        self.assertEqual(req["play_generation"], 13)
        self.assertEqual(req["artnet_url"], f"http://studio.invalid/jobs/{JOB}/output/artnet_dmx_60fps.bin.gz")
        self.assertEqual(req["audio_url"], f"http://studio.invalid/jobs/{JOB}/clean_audio.wav")
        self.assertEqual(req["audio_sha256"], hashlib.sha256(b"silent").hexdigest())
        self.assertEqual(req["artnet_sha256"], hashlib.sha256(self.art.read_bytes()).hexdigest())
        self.assertFalse({"muted", "volume_pct", "gamma", "brightness_pct"} & req.keys())
        self.art.write_bytes(b"b" * 2048)
        self.api.live_play({"job_id": JOB})
        self.assertNotEqual(req["artnet_sha256"], self.calls[-1][2]["artnet_sha256"])

    def test_no_implicit_fallback(self):
        self.status["xschedule_available"] = False
        self.assert_error(503, self.api.live_play, {"job_id": JOB})
        self.assertEqual([p for _, p, _ in self.calls], ["/status"])
        self.api.live_play({"job_id": JOB, "engine": "legacy", "start_sec": 2.25})
        self.assertEqual(self.calls[-1][2]["engine"], "legacy")
        self.assertEqual(self.calls[-1][2]["start_sec"], 2.25)

    def test_downlights_never_reach_live_transport(self):
        (self.job / "output/show_manifest.json").write_text(
            '{"downlights":{"live_output":false},"artifacts":{"downlight_stream_url":"/preview.bin"}}'
        )
        for engine in ("legacy", "xschedule"):
            self.api.live_play({"job_id": JOB, "engine": engine, "downlights": True, "downlight_url": "/test"})
            payload = self.calls[-1][2]
            self.assertEqual(set(payload), {"job_id", "engine", "play_generation", "start_sec",
                                            "audio_url", "audio_sha256", "artnet_url", "artnet_sha256"})

    def install_track(self):
        from umx_show_studio.titan import HEADER, ORDER, PATCH_SHA256, TRACK_NAME
        self.status.update(downlight_protocol="UMXCLK01")
        self.api.CONTEXT_DIR = ROOT / "context"
        out = self.job / "output"
        track = HEADER.pack(b"UMXDL001", 60, 61, 4, 5, *ORDER) + bytes([120, 23, 34, 111]) * 20 * 61
        (out / TRACK_NAME).write_bytes(track)
        self.art.write_bytes(gzip.compress(struct.pack("<8sIII", b"UMXART01", 60, 40, 61) + os.urandom(2000)))
        layout = {"space": "titan_zt", "fixed": True, "rows": 4, "columns": 5,
                  "numbers": [list(ORDER[i:i+5]) for i in range(0, 20, 5)]}
        m = dict(job_id=JOB, mode="whole_song_v1", metrics=dict(frame_count=61),
                 context_info=dict(frames=61), whole_program=dict(downlight_layout=layout),
                 artifacts={"downlight_stream_url": f"/jobs/{JOB}/output/{TRACK_NAME}"},
                 downlights=dict(format="UMXDL001", fps=60, frame_count=61, patch_sha256=PATCH_SHA256,
                                 layout=layout, components=["r","g","b","dimmer"], live_output=False,
                                 sha256=hashlib.sha256(track).hexdigest()))
        (out / "show_manifest.json").write_text(json.dumps(m))
        return out / TRACK_NAME

    def test_check_only_no_audio_or_live_agent(self):
        path = self.install_track()
        with patch.object(self.api.titan_client, "_request", return_value=dict(
                ok=True, steps=34, frames=61, fixtures_used=20, protected_slots=432, live_output=False, ticket="private")) as send:
            self.assert_error(400, self.api.check_downlights, "../example")
            result = self.api.check_downlights(JOB)
            self.assertNotIn("ticket", result)
            self.assertFalse(result["live_output"])
            self.assertEqual(self.calls, [])
            self.assertTrue(send.call_args.args[0].startswith("TRACK check " + JOB))
            self.assertEqual(send.call_args.args[1], path.read_bytes())

    def test_relay_rejects_unverified_output_or_wrong_engine(self):
        body = {"job_id": JOB, "downlight_mode": "monitor"}
        self.assert_error(503, self.api.live_play, body)
        self.install_track()
        self.assert_error(400, self.api.live_play, dict(body, engine="legacy"))
        self.assert_error(400, self.api.live_play, dict(body, downlight_mode=True))
        with patch.object(self.api.titan_client, "_request", return_value=dict(ok=True, ready=False)):
            self.assert_error(409, self.api.live_play, dict(body, downlight_mode="titan"))
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_only_validated_files_session_and_cancel(self):
        path = self.install_track()
        body = dict(job_id=JOB, downlight_mode="monitor", downlight_ticket="untrusted", host="untrusted")
        with patch.object(self.api.titan_client, "_request", return_value=dict(steps=34,ticket="a"*64)) as send:
            self.api.live_play(body)
            req = self.calls[-1][2]
            self.assertEqual(req["downlight_ticket"], "a"*64)
            self.assertEqual(req["downlight_mode"], "monitor")
            self.assertNotIn("host",req)
            self.assertIn(req["artnet_sha256"], send.call_args.args[0])
            self.assertEqual(send.call_args.args[1],path.read_bytes())
            self.calls.clear()
            send.side_effect = lambda *a: (self.api.live_stop(), dict(steps=34, ticket="b"*64))[1]
            self.assert_error(409, self.api.live_play, body)
            self.assertEqual([p for m,p,_ in self.calls if m == "POST"], ["/stop"])

    def test_mismatch_never_staged(self):
        path = self.install_track()
        body = dict(job_id=JOB, downlight_mode="monitor")
        original = path.read_bytes()
        with patch.object(self.api.titan_client, "_request") as send:
            path.write_bytes(original[:-1])
            self.assert_error(409, self.api.live_play, body)
            path.write_bytes(original)
            self.art.write_bytes(gzip.compress(struct.pack("<8sIII", b"UMXART01", 60, 40, 62) + os.urandom(2000)))
            self.assert_error(409, self.api.live_play, body)
            self.assertFalse(send.called)
            self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_rejects_stale_player_and_overlapping_start(self):
        self.assert_error(409, self.api.live_play, {"job_id": JOB, "play_generation": 12})
        for field in ("playing", "preparing", "madrix_paused"):
            self.status[field] = True
            self.assert_error(409, self.api.live_play, {"job_id": JOB})
            self.status[field] = False
        self.status.pop("play_generation")
        self.assert_error(503, self.api.live_play, {"job_id": JOB})
        self.assertFalse(any(path == "/play" for _, path, _ in self.calls))

    def test_stop_during_preparation_cannot_start_later(self):
        real_prepare = self.api._ensure_job_artnet_and_audio

        def interrupt(job_id):
            state = self.api.live_status()
            self.assertTrue(state["preparing"])
            self.assertEqual(state["engine"], "legacy")
            self.assert_error(409, self.api.live_play, {"job_id": JOB})
            self.api.live_stop()
            return real_prepare(job_id)

        with patch.object(self.api, "_ensure_job_artnet_and_audio", interrupt):
            self.assert_error(409, self.api.live_play, {"job_id": JOB, "engine": "legacy"})
        self.assertEqual([p for m, p, _ in self.calls if m == "POST"], ["/stop"])
        self.assertFalse(self.api.live_status().get("preparing"))
        self.api.live_play({"job_id": JOB})
        self.assertEqual(self.calls[-1][1], "/play")

    def test_invalid_arguments_and_missing_job(self):
        for invalid in ("../show", "", JOB + "/other"):
            self.assert_error(400, self.api.live_play, {"job_id": invalid})
        self.assert_error(400, self.api.live_play, {"job_id": JOB, "engine": "other"})
        for invalid in (-1, float("nan"), "bad", None, 1e99):
            self.assert_error(400, self.api.live_seek, {"position_sec": invalid})
            self.assert_error(400, self.api.live_play, {"job_id": JOB, "start_sec": invalid})
        self.assert_error(404, self.api.live_play, {"job_id": JOB[:-1] + "0"})
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))
        self.assertFalse(self.api.live_status().get("preparing"))


if __name__ == "__main__":
    unittest.main()
