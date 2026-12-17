"""All sockets are loopback. Only a simulated universe is used, with the recorded SD1 slot order."""
import asyncio
import hashlib
import json
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import titan_relay as relay
from umx_show_studio.titan import HEADER, ORDER, PATCH_SHA256, PROTOCOL, Profile, Track, sacn

JOB = "show_20261217_000000_abcdef"
ART = "4" * 64
FAKE = dict(show="ZT", line=1, port="Quartz DMX A", mode="SD1 (User) 8CH", patch_sha256=PATCH_SHA256,
            merge="equal_priority_htp", universe=62000, desk_priority=100, dimmer_limit=128,
            unicast_verified=True, channel_functions_verified=True, desk_rgbd_zero_verified=True,
            other_slots_unchanged_verified=True, positions_verified=True, release_verified=True,
            white_zero_shutter_open_verified=True, shared_line_safety_verified=True)


def fake_track(n=61):
    head = HEADER.pack(b"UMXDL001", 60, n, 4, 5, *ORDER)
    return head + b"".join(bytes((j, i % 256, 101, 203)) for i in range(n) for j in ORDER)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class CodecTests(unittest.TestCase):
    def test_interpolation_matches_fseq(self):
        for n in (1, 2, 9, 10, 61, 62):
            data = fake_track(n)
            track = Track(data, digest(data))
            self.assertEqual(track.steps, (n * 5 + 8) // 9)
            for i in range(track.steps):
                frame = track.sample(i * 30)
                self.assertEqual(frame[0::4], bytes(ORDER))
                self.assertEqual(frame[1::4], bytes([min(n-1, round(i * 1.8))]) * 20)
            self.assertRaises(ValueError, track.sample, -1)
            self.assertRaises(ValueError, track.sample, track.steps * 30)

    def test_bad_tracks(self):
        raw = fake_track()
        self.assertRaises(ValueError, Track, raw, "0" * 64)
        for b in (raw[:43], raw[:-1], raw + b'x', b'x' + raw[1:], raw[:24]+b'x'+raw[25:],
                  raw[:8]+b'\x19'+raw[9:], raw[:20]+b'\x04'+raw[21:]):
            self.assertRaises(ValueError, Track, b, digest(b))

    def test_no_channel_guesses_or_priority_takeover(self):
        for k in FAKE:
            bad = FAKE.copy()
            del bad[k]
            self.assertRaises(ValueError, Profile.verified, bad, relay.PATCH)
        for key, val in (("desk_priority", 201), ("universe", 0), ("dimmer_limit", 256),
                         ("merge", "ltp"), ("unicast_verified", 1), ("positions_verified", False),
                         ("port", "Quartz DMX B"), ("mode", "Other"), ("desk_priority", 101), ("line", True)):
            self.assertRaises(ValueError, Profile.verified, {**FAKE, key: val}, relay.PATCH)

    def test_a_single_unapproved_slot_anywhere_fails_check(self):
        raw = fake_track()
        track = Track(raw, digest(raw))
        p = Profile.offline(relay.PATCH)
        frames = [p.dmx(track.sample(i*30)) for i in range(track.steps)]
        frames[3] = frames[3][:219] + b"\x01" + frames[3][220:]
        with patch.object(Profile, "dmx", side_effect=frames):
            self.assertRaises(ValueError, track.check, p)

    def test_wire_addresses_lengths_and_termination(self):
        profile = Profile.verified(FAKE, relay.PATCH)
        values = profile.dmx(fake_track(1)[44:])
        for i in range(20):
            base = 299 + i * 8
            self.assertEqual(values[base:base+8], bytes([102, 13+i, 101, 0, 0, 0, 0, 0]))
        self.assertFalse(any(values[:299] + values[459:]))
        offline = Profile.offline(relay.PATCH)
        self.assertRaises(ValueError,sacn,offline,b"a"*16,1,values)
        self.assertEqual(offline.dmx(bytes([2, 3, 4, 1])*20)[299:307],bytes([1,2,4,3,0,0,0,0]))
        self.assertEqual(offline.dmx(bytes([2, 3, 4, 1])*20)[451:459],bytes([1,2,4,3,0,0,0,0]))
        for term in (False, True):
            packet = sacn(profile, b"a"*16, 257, values, term)
            self.assertEqual(len(packet), 638)
            self.assertEqual(packet[:16], b"\x00\x10\0\0ASC-E1.17\0\0\0")
            for start in (16,38,115):
                self.assertEqual(struct.unpack_from(">H",packet,start)[0], 0x7000 | (638-start))
            self.assertEqual(packet[18:38], struct.pack(">I", 4) + b"a"*16)
            self.assertEqual(packet[40:44], struct.pack(">I", 2))
            self.assertEqual(packet[108:115],struct.pack(">BHBBH",100,0,1,64 if term else 0,62000))
            self.assertEqual(packet[117:126], bytes.fromhex("02 a1 00 00 00 01 02 01 00"))
            self.assertEqual(packet[126:],values)


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.r = relay.Relay()
        self.server = await asyncio.start_server(self.r.handle, "127.0.0.1", 0, limit=1024)
        self.port = self.server.sockets[0].getsockname()[1]
        self.enterContext(patch.object(relay, "STUDIO", "127.0.0.1"))
        self.enterContext(patch.object(relay, "PLAYER", "127.0.0.1"))
        self.sender = self.enterContext(patch.object(relay, "Sender"))
        self.enterContext(patch.object(relay, "TIMEOUT", 0.12))

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        if self.r.stream_task:
            await self.r.stream_task

    async def request(self, line, data=b""):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(line.encode() + b"\n" + data)
        await writer.drain()
        return reader, writer

    async def track(self, mode, raw=None):
        data = fake_track() if raw is None else raw
        head = f"TRACK {mode} {JOB} {ART} {digest(data)} {len(data)}"
        reader, writer = await self.request(head,data)
        result = json.loads(await reader.readline())
        writer.close()
        return result

    async def connect(self, session, mode="monitor", art=ART):
        msg = f"{PROTOCOL} {mode} {session['ticket']} {JOB} {art} {session['steps']}"
        rd, wr = await self.request(msg)
        return rd,wr,await rd.read(1)

    async def test_check_does_not_arm(self):
        self.assertFalse((await self.track("titan"))["ok"])
        self.assertFalse((await self.track("monitor",fake_track()[:-1]))["ok"])
        ok = await self.track("check")
        self.assertEqual((ok["steps"],ok["live_output"],ok["fixtures_used"]), (34,False,20))
        self.assertEqual(ok["protected_slots"],432)
        self.assertIsNone(self.r.pending)
        self.sender.assert_not_called()

    async def test_monitor_pause_seek_replay_and_wrong_file(self):
        result = await self.track("monitor")
        for mode, art in (("titan",ART),("monitor","0"*64)):
            rd,wr,ack = await self.connect(result, mode, art)
            self.assertNotEqual(ack,b"+")
            wr.close()
        rd,wr,ack = await self.connect(result)
        self.assertEqual(ack,b"+")
        self.assertFalse((await self.track("monitor"))["ok"])
        for i,ms in enumerate((0,30,30,990,60)):
            wr.write(relay.CLOCK.pack(ms,i*10))
            self.assertEqual(await rd.readexactly(1),b"+")
            self.assertEqual(self.r.position,ms)
        wr.write(relay.CLOCK.pack(0xffffffff,0))
        self.assertEqual(await rd.read(),b"")
        wr.close()
        self.assertIsNone(self.r.active)
        self.assertEqual(self.r.frames,5)
        track = Track(fake_track(),digest(fake_track()))
        expected = b"".join(self.r.offline.dmx(track.sample(ms)) for ms in (0,30,30,990,60))
        self.assertEqual(self.r.last_monitor,dict(job_id=JOB, frames=5, dmx_sha256=digest(expected),live_output=False))
        self.assertFalse(self.r.last_error)
        _,wr,ack = await self.connect(result)
        self.assertNotEqual(ack,b"+")
        wr.close()
        self.sender.assert_not_called()

    async def test_expiry_and_wrong_host(self):
        result = await self.track("monitor")
        self.r.pending.expires = 0
        _,wr,ack = await self.connect(result)
        self.assertNotEqual(ack,b"+")
        wr.close()
        with patch.object(relay,"STUDIO","192.0.2.1"),patch.object(relay,"PLAYER","192.0.2.2"):
            rd,wr = await self.request("STATUS")
            try:
                self.assertEqual(await rd.read(), b"")
            except ConnectionResetError:
                pass
            wr.close()

    async def test_track_check_does_not_displace_prepared_clock(self):
        result = await self.track("monitor")
        started = asyncio.Event()
        done = asyncio.Event()
        async def slow_check(*args):
            started.set()
            await done.wait()
            return {"live_output": False}
        with patch.object(relay.asyncio, "to_thread", side_effect=slow_check):
            check = asyncio.create_task(self.track("check"))
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
                rd, wr, ack = await self.connect(result)
                self.assertEqual(ack, b"+")
                wr.write(relay.CLOCK.pack(0xffffffff, 0))
                self.assertEqual(await rd.read(), b"")
                wr.close()
            finally:
                done.set()
                self.assertTrue((await check)["ok"])
        self.sender.assert_not_called()

    async def test_profile_revoked_during_live_release_and_stays_locked(self):
        profile = self.r.profile = Profile.verified(FAKE, relay.PATCH)
        self.enterContext(patch.object(relay, "attached", return_value=True))
        read_profile = self.enterContext(patch.object(relay, "profile_from_disk", return_value=profile))
        await self.r.refresh_desk()
        session = await self.track("titan")
        rd, wr, ack = await self.connect(session, "titan")
        self.assertEqual(ack, b"+")
        wr.write(relay.CLOCK.pack(30, 0))
        self.assertEqual(await rd.readexactly(1), b"+")
        read_profile.side_effect = FileNotFoundError
        await self.r.refresh_desk()
        self.assertFalse(self.r.ready())
        self.assertEqual(await rd.read(), b"")
        wr.close()
        self.assertIsNone(self.r.active)
        self.assertEqual([c.args for c in self.sender.return_value.send.call_args_list[1:]],
                         [(bytes(512), v) for v in (False, True, True, True)])
        read_profile.side_effect = None
        await self.r.refresh_desk()
        self.assertFalse((await self.track("titan"))["ok"])

    async def test_titan_requires_attachment_and_releases(self):
        self.r.profile = profile = Profile.verified(FAKE,relay.PATCH)
        self.assertFalse((await self.track("titan"))["ok"])
        self.r.desk_ok = True
        self.r.last_check = relay.time.monotonic()
        self.enterContext(patch.object(relay,"profile_from_disk",return_value=profile))
        out = self.sender.return_value.send
        for ending in ("stop","drop","timeout","bad_position","stale","desk_lost"):
            self.r.desk_ok = True
            out.reset_mock()
            session = await self.track("titan")
            rd,wr,ack = await self.connect(session,"titan")
            self.assertEqual(ack,b"+")
            wr.write(relay.CLOCK.pack(60,0))
            self.assertEqual(await rd.readexactly(1),b"+")
            if ending == "stop":
                wr.write(relay.CLOCK.pack(0xffffffff,0))
            elif ending == "drop":
                wr.close()
            elif ending == "bad_position":
                wr.write(relay.CLOCK.pack(2000,10))
            elif ending == "stale":
                wr.write(relay.CLOCK.pack(90,800))
            elif ending == "desk_lost":
                self.r.desk_ok = False
                wr.write(relay.CLOCK.pack(90,30))
            if self.r.stream_task:
                await self.r.stream_task
            wr.close()
            self.assertIsNone(self.r.active)
            self.assertEqual(out.call_count,5,ending)
            self.assertEqual(out.call_args_list[0].args[0],profile.dmx(Track(fake_track(), digest(fake_track())).sample(60)))
            self.assertEqual([c.args for c in out.call_args_list[1:]],[(bytes(512),v) for v in (False,True,True,True)])
            self.assertEqual(bool(self.r.last_error),ending != "stop")
