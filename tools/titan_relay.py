"""CT155. Receive a validated track once and drive it only from the player's frame clock."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import secrets
import signal
import socket
import stat
import struct
import sys
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from umx_show_studio.titan import (
    MAX_TRACK, PLAYER, PORT, PROTOCOL, RELAY, STUDIO, Profile, Track, sacn,
)

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "context/downlights_zt.json"
PROFILE = Path("/etc/umx-titan-relay/verified.json")
CLOCK = struct.Struct("<II")  # position ms, sender monotonic elapsed ms
TIMEOUT = 0.85
PREPARE_TTL = 100
MIN_INTERVAL = 0.023  # Keep delayed or adjacent clock events from causing UDP bursts.
CID = uuid.UUID("0ea847f7-8499-4cb6-9930-e315182dd3d2").bytes


def attached() -> bool:
    """Read only the existing bridge cache. Never query or program the desk."""
    try:
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open("http://127.0.0.1:8090/state", timeout=0.6) as response:
            t = json.load(response)["titan"]
        return t["connected"] is True and t["webApiAttached"] is True and t["showName"] == "ZT"
    except (OSError, ValueError, TypeError, KeyError):
        return False


def profile_from_disk() -> Profile:
    info = PROFILE.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise ValueError("需要受保护的配接记录")
    return Profile.verified(json.loads(PROFILE.read_text(encoding="utf-8")), PATCH)


class Sender:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.seq = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("192.168.22.199", 0))
            self.sock.connect(("192.168.22.88", 5568))
            self.sock.setblocking(False)
        except BaseException:
            self.sock.close()
            raise

    def send(self, data: bytes, terminated: bool = False) -> None:
        packet = sacn(self.profile, CID, self.seq, data, terminated)
        self.sock.send(packet)
        self.seq = (self.seq + 1) & 255

    def close(self):
        self.sock.close()


@dataclass
class Session:
    ticket: str
    job: str
    mode: str
    art_hash: str
    track: Track
    expires: float


class Relay:
    def __init__(self, profile: Profile | None = None):
        self.profile = profile
        self.offline = Profile.offline(PATCH)
        self.pending: Session | None = None
        self.active: Session | None = None
        self.working = False
        self.sender = None
        self.desk_ok = False
        self.last_check = 0.0
        self.frames = self.position = self.lit = 0
        self.last_error = ""
        self.stream_task = None
        self.last_monitor = None
        self.releasing = False
        self.sent_at = 0.0

    async def refresh_desk(self):
        self.desk_ok = await asyncio.to_thread(attached)
        if self.profile is not None:
            try:
                unchanged = await asyncio.to_thread(profile_from_disk) == self.profile
            except (OSError, ValueError, TypeError, KeyError):
                unchanged = False
            if not unchanged:
                # A new or restored file must never re-enable a running service.
                self.profile = None
                self.last_error = "现场配接记录已更改，实灯已锁定"
        self.last_check = time.monotonic()
        if self.pending and (self.pending.expires < self.last_check
                             or (self.pending.mode == "titan" and not self.ready())):
            self.pending = None
        if (self.active and self.active.mode == "titan" and not self.ready()
                and not self.releasing and not self.stream_task.cancelling()):
            self.last_error = "ZT 连接或配接失效，已停止筒灯输出"
            self.stream_task.cancel()

    async def watch_desk(self):
        while True:
            await self.refresh_desk()
            await asyncio.sleep(2.0)

    def ready(self):
        return self.profile is not None and self.desk_ok and time.monotonic() - self.last_check < 5

    def status(self):
        return dict(ok=True, protocol=PROTOCOL, attached=self.desk_ok, verified=bool(self.profile),
                    ready=self.ready(), mode=self.active.mode if self.active else "off",
                    job_id=self.active.job if self.active else "", frames=self.frames,
                    position_ms=self.position, lit=self.lit, last_error=self.last_error,
                    last_monitor=self.last_monitor)

    async def prepare(self, header: list[str], reader: asyncio.StreamReader) -> dict:
        if self.active or self.working:
            raise ValueError("筒灯网关正在使用")
        _, mode, job, art_hash, track_hash, size = header
        if (mode not in ("check", "monitor", "titan")
                or not re.fullmatch(r"show_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}", job)
                or not re.fullmatch(r"[0-9a-f]{64}", art_hash)
                or not re.fullmatch(r"[0-9a-f]{64}", track_hash)
                or not size.isdecimal() or not 0 < int(size) <= MAX_TRACK):
            raise ValueError("无效筒灯请求")
        if mode == "titan" and not self.ready():
            raise ValueError("实灯未启用或 ZT 未连接")
        if mode != "check":
            # Retire the previous ticket before yielding. An unrelated read-only
            # check, however, must not invalidate or delay a prepared clock.
            self.pending = None
        self.working = True
        try:
            data = await asyncio.wait_for(reader.readexactly(int(size)), timeout=6)
            track = Track(data, track_hash)
            if mode == "check":
                return dict(ok=True, protocol=PROTOCOL, **await asyncio.to_thread(track.check, self.offline))
            # One-use capability bound to this job, exact membrane file and mode.
            ticket = secrets.token_hex(32)
            self.pending = Session(ticket, job, mode, art_hash, track, time.monotonic() + PREPARE_TTL)
            return dict(ok=True, protocol=PROTOCOL, ticket=ticket, steps=track.steps)
        finally:
            self.working = False

    async def stream(self, header: list[str], reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        _, mode, ticket, job, art_hash, steps = header
        session = self.pending
        if (not session or self.active or session.expires < time.monotonic()
                or not secrets.compare_digest(ticket, session.ticket)
                or (mode, job, art_hash, steps) != (session.mode, session.job, session.art_hash, str(session.track.steps))):
            raise ValueError("过期或不匹配的播放请求")
        self.pending = None
        if mode == "titan":
            if not self.ready() or self.profile != profile_from_disk():
                raise ValueError("请重新核对 ZT")
            if self.sender is None:
                self.sender = Sender(self.profile)
        self.active = session
        self.stream_task = asyncio.current_task()
        self.frames = self.position = self.lit = 0
        self.last_error = ""
        origin = None
        previous = -1
        monitored = hashlib.sha256() if mode == "monitor" else None
        try:
            writer.write(b"+")
            await writer.drain()
            while True:
                raw = await asyncio.wait_for(reader.readexactly(CLOCK.size), timeout=TIMEOUT)
                ms, elapsed = CLOCK.unpack(raw)
                if ms == 0xffffffff:
                    if monitored is not None and self.frames:
                        self.last_monitor = dict(job_id=job, frames=self.frames,
                                                 dmx_sha256=monitored.hexdigest(), live_output=False)
                    break
                now = time.monotonic()
                if origin is None:
                    origin = now
                if (elapsed < previous or abs(now - origin - elapsed / 1000) > max(0.25, elapsed * 0.0000002)
                        or ms % 30 or ms >= session.track.steps * 30):
                    raise ValueError("播放时钟异常")
                previous = elapsed
                if mode == "titan":
                    gap = MIN_INTERVAL - (now - self.sent_at)
                    if gap > 0:
                        await asyncio.sleep(gap)
                    if not self.ready():
                        raise ValueError("ZT 未连接")
                frame = session.track.sample(ms)
                profile = self.profile if mode == "titan" else self.offline
                dmx = profile.dmx(frame)
                self.lit = sum(dmx[slot] * max(dmx[slot+1:slot+4]) >= 128 for slot in profile.slots[3::4])
                if mode == "titan":
                    self.sender.send(dmx)
                    self.sent_at = time.monotonic()
                else:
                    monitored.update(dmx)
                self.frames += 1
                self.position = ms
                writer.write(b"+")
                await asyncio.wait_for(writer.drain(), timeout=0.25)
        except (OSError, ValueError, asyncio.IncompleteReadError) as exc:
            self.last_error = "筒灯时钟中断，已解除联动"
            logging.warning("Clock closed: %s", type(exc).__name__)
        finally:
            try:
                if mode == "titan" and self.frames:
                    self.releasing = True
                    # Zero is neutral only in the field-verified equal-priority HTP configuration.
                    for terminated in (False, True, True, True):
                        await asyncio.sleep(0.03)
                        try:
                            self.sender.send(bytes(512), terminated)
                            self.sent_at = time.monotonic()
                        except OSError:
                            self.last_error = "筒灯释放包发送失败，请在控台核对"
            finally:
                self.releasing = False
                self.active = self.stream_task = None

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        ip = writer.get_extra_info("peername")[0]
        try:
            if ip not in (STUDIO, PLAYER):
                return
            line = await asyncio.wait_for(reader.readline(), timeout=2)
            fields = line.decode("ascii").strip().split()
            if ip == PLAYER and len(fields) == 6 and fields[0] == PROTOCOL:
                await self.stream(fields, reader, writer)
                return
            if ip == STUDIO and fields == ["STATUS"]:
                result = self.status()
            elif ip == STUDIO and len(fields) == 6 and fields[0] == "TRACK":
                result = await self.prepare(fields, reader)
            else:
                return
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        except (ValueError, OSError, asyncio.IncompleteReadError) as exc:
            logging.warning("Rejected %s request: %s", "clock" if ip == PLAYER else "track", type(exc).__name__)
            if ip == STUDIO:
                writer.write(b'{"ok":false}\n')
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()


async def main():
    if sys.argv[1:] not in ([], ["--enable-titan"]):
        raise SystemExit("Invalid relay arguments")
    relay = Relay(profile_from_disk() if sys.argv[1:] else None)
    stop = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    server = await asyncio.start_server(relay.handle, RELAY, PORT, limit=1024)
    watch = asyncio.create_task(relay.watch_desk())
    logging.warning("UMX downlight relay: %s", "verified" if relay.profile else "monitor only")
    async with server:
        await stop.wait()
    watch.cancel()
    if relay.stream_task:
        task = relay.stream_task
        if not relay.releasing and not task.cancelling():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    if relay.sender:
        relay.sender.close()


if __name__ == "__main__":
    asyncio.run(main())
