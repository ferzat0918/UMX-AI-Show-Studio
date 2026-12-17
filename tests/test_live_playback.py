"""Offline contract checks. No GPU, model calls, actual HTTP, audio or lights."""

import hashlib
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
