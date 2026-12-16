"""Time range, routing and size checks for per-song instrument lookups. No network access."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_whole_song import song
from umx_show_studio import music_index, whole_context
from umx_show_studio.music_index import CHANNELS, EVENT_KEYS, LOOKUP_TOOL, MusicIndex


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = song(self.root, n=1109)
        self.index = MusicIndex(self.state)
        self.path = Path(self.state["acoustic"]["features_npz_path"])

    def query(self, view="frames", tracks=("kick",), a=0, b=None):
        return self.index.lookup(json.dumps({
            "view": view, "tracks": tracks, "start_sec": a, "end_sec": self.index.duration if b is None else b,
        }))

    def test_index_covers_the_entire_recording_without_dense_arrays(self):
        state = song(self.root, n=16955)
        with patch.object(whole_context, "accompaniment", return_value="AUDIO"):
            prepared = whole_context.prepare_context_node(state)
        prompt = prepared["song_input"]["text"]
        self.assertLess(len(prompt), 70_000)
        self.assertNotRegex(prompt, r'"samples"|"events_sec"|"bars"|"features_npz_path"|stem_vocal|PRIVATE_LINE')
        index = json.JSONDecoder().raw_decode(prompt)[0]["music_index"]
        self.assertEqual(index["tracks"], CHANNELS)
        self.assertEqual(list(index["event_counts"]), EVENT_KEYS)
        self.assertEqual(index["frame_count"], 16955)
        self.assertEqual(prepared["context_info"]["lookups"], 0)
        self.assertTrue(prepared["context_info"]["indexed"])
        self.assertNotIn("index_sha256", prompt)
        self.assertTrue(LOOKUP_TOOL["strict"])
        self.assertNotIn("vocal", json.dumps(LOOKUP_TOOL))

    def test_all_frame_pages_match_gpu_input_including_last_partial_second(self):
        start, frames, retrieved = 0, [], {k: [] for k in CHANNELS}
        while start < self.index.duration:
            data = self.query(tracks=CHANNELS, a=start)
            self.assertEqual(data["first_frame"], len(frames))
            self.assertLessEqual(len(data["times_sec"]) * 21, music_index.PAGE_VALUES)
            frames.extend(data["times_sec"])
            for k in CHANNELS:
                retrieved[k].extend(data["tracks"][k])
            next_time = data.get("next_start_sec", self.index.duration)
            self.assertGreater(next_time, start)
            start = next_time
        self.assertEqual(frames, self.index.t.tolist())
        for name in CHANNELS:
            np.testing.assert_allclose(retrieved[name], self.index.curves[name], atol=0.0000051)

    def test_ranges_are_half_open_and_only_requested_channels_are_returned(self):
        a, b = self.index.t[1023], self.index.t[1025]
        data = self.query(tracks=["voice1", "bass"], a=a, b=b)
        self.assertEqual(list(data["tracks"]), ["voice1", "bass"])
        self.assertEqual(data["times_sec"], [a, self.index.t[1024]])
        self.assertEqual(self.query(a=0.001, b=0.002)["times_sec"], [])
        self.assertEqual(self.query("events", ["beat_times"], 0.15, 0.65)["events_sec"], {"beat_times": [0.15]})

    def test_event_and_bar_cursors_preserve_simultaneous_onsets_and_clipped_ranges(self):
        with patch.object(music_index, "PAGE_VALUES", 12):
            start, collected = 0, {key: [] for key in EVENT_KEYS}
            while start < self.index.duration:
                page = self.query("events", EVENT_KEYS, start)
                for key in EVENT_KEYS:
                    collected[key].extend(page["events_sec"][key])
                cursor = page.get("next_start_sec", self.index.duration)
                self.assertGreater(cursor, start)
                start = cursor
            self.assertEqual(collected, {k: v.tolist() for k, v in self.index.events.items()})
            rows, start = [], 0.08
            while start < 10.1:
                page = self.query("bars", ["piano", "kick"], start, 10.1)
                self.assertEqual(page["columns"], ["piano", "kick"])
                rows.extend(page["bars"])
                start = page.get("next_start_sec", 10.1)
            self.assertEqual(rows[0]["sec"], [0.08, 0.15])
            self.assertEqual(rows[-1]["sec"][-1], 10.1)
            self.assertEqual(len(self.query("bars", ["piano", "kick"], 0.08, 10.1)["bars"]), 2)
        self.assertEqual(rows, self.query("bars", ["piano", "kick"], 0.08, 10.1)["bars"])
        for row in rows:
            i, j = self.index.t.searchsorted(row["sec"])
            self.assertAlmostEqual(row["peak"][0], float(self.index.curves["piano"][i:j].max()), places=4)
            self.assertAlmostEqual(row["mean"][1], float(self.index.curves["kick"][i:j].mean()), places=4)

    def test_malformed_requests_and_forbidden_lanes_are_safe_repairable_errors(self):
        base = dict(view="frames", tracks=["kick"], start_sec=0, end_sec=1)
        bad = ["invalid", "[]", "{}", "null"] + [json.dumps({**base, **change}) for change in [
            {"tracks": ["stem_vocal"]}, {"tracks": ["../PRIVATE"]}, {"tracks": ["kick", "kick"]},
            {"tracks": ["kick", "voice4"]}, {"tracks": []}, {"tracks": "bass"}, {"tracks": [{}]},
            {"view": "other"}, {"view": "events"}, {"path": "/PRIVATE"}, {"job_id": "PRIVATE"},
            {"start_sec": -1}, {"end_sec": False}, {"start_sec": "1"}, {"end_sec": 0},
            {"end_sec": 10000}, {"start_sec": float("nan")}, {"end_sec": float("inf")},
        ]]
        for argument in bad:
            with self.subTest(argument=argument):
                result = self.index.lookup(argument)
                self.assertIn("error", result)
                self.assertNotRegex(str(result), "PRIVATE|stem_vocal|features_60fps")

    def test_feature_replacement_or_another_jobs_data_is_rejected(self):
        prior = self.index.sha256
        other = song(self.root / "other")
        other["acoustic"]["features_npz_path"] = str(self.path)
        with self.assertRaisesRegex(ValueError, "工程不匹配"):
            MusicIndex(other)
        song(self.root, n=1108)
        with self.assertRaisesRegex(ValueError, "变化"):
            MusicIndex(self.state, expected_sha256=prior)


if __name__ == "__main__":
    unittest.main()
