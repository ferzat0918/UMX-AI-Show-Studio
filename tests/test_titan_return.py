"""In-memory E1.31 input only, including traces where there is no reliable return."""
import hashlib
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import titan_return as monitor
from umx_show_studio.titan import HEADER, ORDER, Profile, Track, sacn


def packet(seq, updates=None):
    slots = bytearray(512)
    for address, value in (updates or {}).items():
        slots[address - 1] = value
    return sacn(Profile(6012, 100, (), 255), b"T" * 16, seq, bytes(slots))


class ReturnTests(unittest.TestCase):
    def test_simulation_replaces_rgbd_and_preserves_nonzero_channels(self):
        obs = monitor.Observation(6012)
        base = {1: 49, 299: 35, 301: 255, 302: 255, 303: 255, 305: 128, 459: 7, 512: 32}
        for i in range(3):
            obs.add(monitor.DESK, packet(i, base), i/2)
        self.assertEqual(obs.report(1.1)["nonzero_protected"], 5)
        pixels = bytes([54, 120, 212, 43]) + bytes(72) + bytes([9, 8, 7, 6])
        raw = HEADER.pack(b"UMXDL001", 60, 1, 4, 5, *ORDER) + pixels
        track = Track(raw, hashlib.sha256(raw).hexdigest())
        result = monitor.compare_track(obs, track)
        expected = bytearray(packet(2, base)[126:])
        expected[299:303] = bytes([6, 9, 7, 8])
        expected[451:455] = bytes([43, 54, 212, 120])
        self.assertEqual(result["mixed_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertFalse(result["live_output"])
        self.assertEqual(result["fixtures_used"], 2)
        self.assertEqual(result["protected_values_checked"], 432)
        self.assertEqual(obs.frame, packet(2, base)[126:])
        obs.add(monitor.DESK, packet(3, {**base, 512: 33}), 1.5)
        self.assertRaisesRegex(ValueError, "稳定", monitor.compare_track, obs, track)

    def test_exact_addresses_ranges_and_protected_changes(self):
        window = monitor.Observation(6012)
        self.assertEqual(window.group, "239.255.23.124")
        self.assertEqual(monitor.multicast(63999), "239.255.249.255")
        levels = dict(enumerate([1, 2, 3, 4, 5, 128, 0, 0], 300))
        levels[452] = 99
        levels[459] = 7
        for i in range(3):
            window.add(monitor.DESK, packet(254+i, {**levels, 303: 4+i, 220: i % 2}), i/2)
        result = window.report(1.2)
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["protected_slots"], 432)
        self.assertEqual(result["changed_protected"], [220])
        self.assertFalse(result["physical_output_verified"])
        lamps = result["fixtures"]
        self.assertEqual(sorted(lamps), list(range(13, 33)))
        self.assertEqual(lamps[13]["last"], dict(dimmer=1, r=2, b=3, g=6, white=5, focus=128,
                                                shutter=0, colour_macro=0))
        self.assertEqual(lamps[13]["range"], {"g": [4, 6]})
        self.assertEqual(lamps[14]["nonzero_dimmer_rgbw"], [])
        self.assertEqual(lamps[32]["last"]["dimmer"], 99)
        self.assertEqual(lamps[32]["last"]["colour_macro"], 7)
        self.assertRaisesRegex(ValueError, "过期", window.report, 4.0)

    def test_missing_or_short_stream_is_never_treated_as_black(self):
        for uni in (0, 64000, 1.0, True):
            self.assertRaises(ValueError, monitor.multicast, uni)
        window = monitor.Observation(6012)
        self.assertRaisesRegex(ValueError, "未知", window.report, 3)
        window.add(monitor.DESK, packet(0), 0)
        self.assertRaisesRegex(ValueError, "不足", window.report, 0)
        for seq, now in ((0, 1), (2, 1), (1, 3)):
            self.assertRaisesRegex(ValueError, "不连续", window.add, monitor.DESK, packet(seq), now)

    def test_wrong_peer_universe_and_invalid_frames(self):
        window = monitor.Observation(6012)
        window.add(monitor.DESK, packet(0), 0)
        raw = packet(1)
        self.assertRaises(ValueError, window.add, "192.168.22.199", raw, 1)
        self.assertRaises(ValueError, monitor.decode, raw, 6013)
        for altered in (raw[:-1], raw + b"!", bytes(638), raw[:22] + bytes(16) + raw[38:]):
            self.assertRaises(ValueError, window.add, monitor.DESK, altered, 1)
        for offset in (0, 16, 21, 22, 38, 43, 108, 109, 112, 114, 115, 117, 118, 120, 122, 124, 125):
            with self.subTest(offset=offset):
                altered = bytearray(raw)
                altered[offset] ^= 1
                self.assertRaises(ValueError, window.add, monitor.DESK, bytes(altered), 1)
        self.assertRaisesRegex(ValueError, "结束", window.add, monitor.DESK,
                               raw[:112] + b"\x40" + raw[113:], 1)

    def test_receiver_joins_one_group_and_never_transmits(self):
        with patch.object(monitor.socket, "socket") as factory, \
                patch.object(monitor.time, "monotonic", side_effect=[0, 0, 4]):
            receiver = factory.return_value.__enter__.return_value
            receiver.recvfrom.side_effect = TimeoutError
            self.assertRaisesRegex(ValueError, "未知", monitor.listen, 6012, 4)
            receiver.bind.assert_called_once_with(("239.255.23.124", 5568))
            receiver.setsockopt.assert_called_once_with(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                socket.inet_aton("239.255.23.124") + socket.inet_aton("192.168.22.199"))
            self.assertEqual([c[0] for c in receiver.method_calls],
                             ["bind", "setsockopt", "settimeout", "recvfrom"])
            factory.return_value.__exit__.assert_called_once()
