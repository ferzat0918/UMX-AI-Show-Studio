"""No console, bridge, audio system or network access is needed for these tests."""

import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools import downlight_patch as audit


class DownlightPatchTest(unittest.TestCase):
    def setUp(self):
        self.data = audit.read_json(audit.PATCH)

    def test_grid_joins_all_twenty_independent_addresses(self):
        audit.validate(self.data)
        grid = {(f["x"], f["y"]): (f["number"], f["start"]) for f in self.data["fixtures"]}
        self.assertEqual(len(grid), 20)
        self.assertEqual(grid[0, 0], (32, 452))
        self.assertEqual(grid[4, 0], (28, 420))
        self.assertEqual(grid[0, 3], (17, 332))
        self.assertEqual(grid[4, 3], (13, 300))
        self.assertTrue(all(f["physical_position"] is None for f in self.data["fixtures"]))

    def test_reject_corrupt_desk_coordinates_or_mode(self):
        for key, value in [
            ("start", 308), ("x", 3), ("y", 2), ("handle_index", 133), ("handle_page", 1),
            ("number", 14), ("titan_id", 2520), ("model_id", 123), ("mode_id", 2518),
            ("line", 2), ("universe_raw", 1), ("output_raw", 1), ("address_raw", 300),
            ("physical_position", [4, 5]),
        ]:
            with self.subTest(key=key):
                changed = copy.deepcopy(self.data)
                changed["fixtures"][0][key] = value
                with self.assertRaises(ValueError):
                    audit.validate(changed)

    def test_no_gap_no_duplicate_no_substitution(self):
        for start in (308, 301):
            changed = copy.deepcopy(self.data)
            changed["fixtures"][0].update(start=start, address_raw=start-1)
            with self.assertRaises(ValueError):
                audit.validate(changed)
        self.data["fixtures"].pop()
        with self.assertRaises(ValueError):
            audit.validate(self.data)

    def test_no_inference_from_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entry = {"Key": 2519, "Value": {"Id": 2519, "XPosition": 4, "YPosition": 3}}
            group = {"Id": 4620, "Legend": "射灯", "FixtureLocations": [entry]}
            (root / "spot-group.json").write_text(json.dumps({"Information": group}))
            handles = [
                {"titanId": 4620, "type": "groupHandle", "legend": "射灯"},
                {"titanId": 2519, "type": "fixtureHandle", "handleLocation": {"group": "Fixtures"}},
            ]
            (root / "handles.json").write_text(json.dumps(handles))
            with self.assertRaises(FileNotFoundError):
                audit.import_snapshot(root)

    def test_report_and_csv_are_in_sync(self):
        report = audit.REPORT.read_text(encoding="utf-8")
        self.assertEqual(audit.render(report, self.data), report)
        self.assertIn("connect-src 'none'", report)
        self.assertNotIn("http://", report)
        self.assertNotIn("https://", report)
        buf = audit.table(self.data)
        self.assertEqual(audit.TABLE.read_bytes(), buf)
        rows = list(csv.reader(io.StringIO(buf.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 21)
        for f, row in zip(self.data["fixtures"], rows[1:], strict=True):
            self.assertEqual([int(row[i]) for i in (0, 1, 4, 5)],
                             [f["number"], f["titan_id"], f["line"], f["start"]])
            position = audit.field_entries(self.data).get(f["number"])
            self.assertEqual(row[11:13], list(map(str, position)) if position else ["", ""])

    def test_observations_are_separate_from_the_immutable_desk_patch(self):
        self.assertEqual(audit.field_entries(self.data)[13], (4, 5))
        self.assertEqual(audit.digest(self.data),
                         "f20045b17fd03048d0daddfad10baf7eec72122d547c7bdb9d63a92fe931ba6f")
        self.assertTrue(all(f["physical_position"] is None for f in self.data["fixtures"]))

    def record(self, positions):
        return {"schema": "umx.zt.observations.v1", "patch_sha256": audit.digest(self.data),
                "observations": [{"number": n, "row": r, "col": c} for n, r, c in positions]}

    def test_keep_unobserved_positions_unknown(self):
        self.assertEqual(audit.recorded_positions(self.data, self.record([])), {})
        obs = self.record([(13, 1, 1), (32, 4, 5)])
        self.assertEqual(audit.recorded_positions(self.data, obs), {(1, 1): 13, (4, 5): 32})
        self.assertTrue(all(f["physical_position"] is None for f in self.data["fixtures"]))

    def test_reject_invalid_observations_and_wrong_revision(self):
        for values in ([(13, 1, 1), (14, 1, 1)], [(13, 1, 2), (13, 1, 3)],
                       [(12, 1, 1)], [(33, 4, 5)], [(13, 0, 1)], [(13, 4, 6)], [(13, True, 1)]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                audit.recorded_positions(self.data, self.record(values))
        with self.assertRaises(ValueError):
            audit.recorded_positions(self.data, {**self.record([]), "patch_sha256": "mismatch"})


if __name__ == "__main__":
    unittest.main()
