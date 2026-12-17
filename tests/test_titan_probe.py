"""No network or physical outputs. All device responses are in-memory fixtures."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import titan_probe as probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.lamp = probe.patch_data(probe.PATCH)["fixtures"][0]
        self.player = dict(ok=True, playing=False, paused=False, preparing=False,
                           madrix_paused=False, downlight_mode="off")
        self.titan = dict(showName="ZT", connected=True, webApiAttached=True, writeOk=True,
                          cueList80Active=False, activeUns=[], activeFogLevel=0)
        self.fixture = dict(Id=2519, UserNumber=dict(userNumbers=[13], hashCode=13),
                            DmxAddress=dict(Output=0, Universe=0, Address=299),
                            FixtureModelModeId=dict(modelId=2516, modelModeId=2517),
                            AdditionalDimmers=[], Cells=[], SuperId=0, IsInContextProgrammer=False,
                            Programmers=[], PresetLevel=0, Intensity=0)
        self.show = "ZT"
        self.status = {"Titan/DmxOutputEnabled": True, "Masters/IsDeskBlackedOut": False}
        self.writes = []
        self.fail_on = False
        self.fail_off = 0
        self.enterContext(patch.object(probe.time, "sleep"))
        self.enterContext(patch.object(probe, "request", side_effect=self.simulate))

    def simulate(self, host, port, path):
        if path == "/api/live/status":
            return json.dumps(self.player)
        if path == "/api/live/downlights":
            return b'{"ok": true, "attached": true, "mode":"off"}'
        if path == "/state":
            return json.dumps(dict(titan=self.titan, openingShow=dict(playing=False)))
        self.assertEqual((host, port), ("192.168.22.88", 4430))
        if path == "/titan/get/2/Show/ShowName":
            return json.dumps(self.show)
        if path.startswith("/titan/get/2/"):
            return json.dumps(self.status[path.removeprefix("/titan/get/2/")])
        if path == "/titan/fixture/2519":
            return json.dumps(dict(Information=self.fixture))
        prefix = "/titan/script/2/Fixtures/SetPresetLevel?handle_titanId=2519&level="
        self.assertIn(path, (prefix + "0.04", prefix + "0", prefix + "1"))
        level = float(path[len(prefix):])
        self.writes.append(level)
        if level == 0 and self.fail_off:
            self.fail_off -= 1
            raise TimeoutError
        self.fixture.update(PresetLevel=level, Intensity=level)
        if level and self.fail_on:
            raise TimeoutError
        return b""

    def test_default_never_sends_a_level(self):
        with patch.object(sys, "argv", ["titan_probe.py"]), patch("builtins.print"):
            probe.main()
        self.assertEqual(self.writes, [])

    def test_pulse_is_one_dimmer_with_readback(self):
        result = probe.pulse(self.lamp)
        self.assertEqual(self.writes, [0.04, 0])
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["during"]["intensity"], 0.04)
        self.assertTrue(result["zero_readback"])
        self.assertTrue(result["level_readback"])

    def test_observation_holds_once_without_strobing_or_other_handles(self):
        with patch.object(probe.time, "monotonic", return_value=0):
            result = probe.pulse(self.lamp, observe=True)
        self.assertEqual(self.writes, [1, 0])
        self.assertTrue(result["level_readback"] and result["zero_readback"])
        self.assertEqual(max(call.args[0] for call in probe.time.sleep.call_args_list), 30)

    def test_abort_or_new_playback_cuts_short_and_releases(self):
        for cause in ("cancel", "show started"):
            self.writes = []
            def effect(*args):
                result = self.simulate(*args)
                if self.writes == [1]:
                    if cause == "cancel":
                        probe.stop_requested()
                    else:
                        self.player["playing"] = True
                return result
            with patch.object(probe, "STOP", False), patch.object(probe, "request", side_effect=effect):
                self.assertRaises((ValueError, RuntimeError), probe.pulse, self.lamp, observe=True)
            self.assertEqual(self.writes, [1, 0])
            self.assertEqual(self.fixture["Intensity"], 0)

    def test_http_200_is_not_proof_of_light(self):
        def no_effect(*args):
            r = self.simulate(*args)
            self.fixture.update(PresetLevel=0, Intensity=0)
            return r
        with patch.object(probe, "request", side_effect=no_effect):
            result = probe.pulse(self.lamp)
        self.assertFalse(result["level_readback"])
        self.assertTrue(result["zero_readback"])
        self.assertEqual(self.writes, [0.04, 0])

    def test_script_error_on_successful_http_still_resets(self):
        def error(*args):
            r = self.simulate(*args)
            return b"Error: faulted channel" if args[-1].endswith("=0.04") else r
        with patch.object(probe, "request", side_effect=error):
            self.assertRaisesRegex(ValueError, "控台返回异常", probe.pulse, self.lamp)
        self.assertEqual(self.writes, [0.04, 0])

    def test_timeout_never_repeats_nonzero(self):
        self.fail_on, self.fail_off = True, 1
        self.assertRaises(TimeoutError, probe.pulse, self.lamp)
        self.assertEqual(self.writes, [0.04, 0, 0])
        self.assertEqual(self.fixture["Intensity"], 0)

    def test_unconfirmed_release_is_an_error(self):
        self.fail_off = 2
        self.assertRaisesRegex(RuntimeError, "无法确认", probe.pulse, self.lamp)
        self.assertEqual(self.writes, [0.04, 0, 0])

    def test_wrong_target_show_or_live_desk_conditions_block_writes(self):
        self.assertRaises(ValueError, probe.pulse, {**self.lamp, "titan_id": 2521})
        self.show = "other"
        self.assertRaises(ValueError, probe.pulse, self.lamp)
        self.show = "ZT"
        for target, changes in (
            (self.status, {"Titan/DmxOutputEnabled": False, "Masters/IsDeskBlackedOut": True}),
            (self.player, dict(playing=True, preparing=True, paused=True, downlight_mode="monitor")),
            (self.titan, dict(activeUns=[80], activeFogLevel=1, writeOk=False, showName="",
                              cueList80Active=True, webApiAttached=False)),
            (self.fixture, dict(Id=2521, Cells=[1], PresetLevel=0.2, Intensity=1, Programmers=[2],
                                AdditionalDimmers=[1], IsInContextProgrammer=True)),
            (self.fixture["FixtureModelModeId"], dict(modelId=111, modelModeId=12)),
            (self.fixture["DmxAddress"], dict(Universe=1, Address=219, Output=1)),
        ):
            for key, value in changes.items():
                with self.subTest(key=key), patch.dict(target, {key: value}):
                    self.assertRaises(ValueError, probe.pulse, self.lamp)
        self.assertEqual(self.writes, [])
