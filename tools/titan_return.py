"""Short, receive-only capture of a Titan *logical* DMX line mirrored to sACN.

Run on CT 155. Never contacts WebAPI, configures a desk, or sends DMX. A
network copy is upstream of the socket merge. It cannot certify a fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import sys
import time
from pathlib import Path

from umx_show_studio.titan import MAX_TRACK, Profile, SD1, Track, patch_data

PATCH = Path(__file__).resolve().parents[1] / "context" / "downlights_zt.json"
DESK = "192.168.22.88"
INTERFACE = "192.168.22.199"


def multicast(universe: int) -> str:
    if type(universe) is not int or not 1 <= universe <= 63999:
        raise ValueError("sACN 域号超出范围")
    return f"239.255.{universe >> 8}.{universe & 255}"


def decode(raw: bytes, universe: int) -> tuple[bytes, int, int, bytes]:
    """Require all 512 slots. A shortened universe cannot establish zeros."""
    if (len(raw) != 638 or raw[:16] != b"\x00\x10\x00\x00ASC-E1.17\0\0\0"
            or struct.unpack_from("!HI", raw, 16) != (0x7000 | 622, 4)
            or struct.unpack_from("!HI", raw, 38) != (0x7000 | 600, 2)
            or struct.unpack_from("!H", raw, 113)[0] != universe
            or struct.unpack_from("!HBBHHHB", raw, 115) != (0x7000 | 523, 2, 0xa1, 0, 1, 513, 0)
            or not any(raw[22:38]) or raw[108] > 200):
        raise ValueError("收到的包不是指定域的完整 512 路 sACN 灯光数据")
    if raw[112] & 0x40:
        raise ValueError("控台已结束回传，不沿用上一帧")
    if raw[112] or raw[109:111] != b"\0\0":
        raise ValueError("暂不采信预览、同步或含未知标志的回传")
    return raw[22:38], raw[108], raw[111], raw[126:]


class Observation:
    """One source, one universe, finite window. Retain only the last frame and ranges."""

    def __init__(self, universe: int):
        self.group = multicast(universe)
        self.universe = universe
        self.frames = 0
        self.first = self.last = 0.0
        self.frame = b""
        self.low = bytearray([255]) * 512
        self.high = bytearray(512)
        self.protected = sorted(set(range(512)) - set(Profile.offline(PATCH).slots))

    def add(self, ip: str, raw: bytes, now: float) -> None:
        if ip != DESK:
            raise ValueError("此域还有其他发送端，停止核对")
        cid, priority, seq, data = decode(raw, self.universe)
        if self.frames:
            if (cid, priority) != (self.cid, self.priority):
                raise ValueError("回传源或优先级发生变化")
            if seq != (self.seq + 1) % 256 or not 0 <= now - self.last < 2.5:
                raise ValueError("回传序号或时间不连续，请重新取样")
        else:
            self.cid, self.priority, self.first = cid, priority, now
        self.seq, self.frame, self.last = seq, data, now
        self.frames += 1
        for i, value in enumerate(data):
            if value < self.low[i]:
                self.low[i] = value
            if value > self.high[i]:
                self.high[i] = value

    def report(self, now: float) -> dict:
        if not self.frames:
            raise ValueError("没有收到控台回传，所有通道数值未知")
        if self.frames < 3 or self.last - self.first < 1 or not 0 <= now - self.last < 2.5:
            raise ValueError("有效回传不足或已过期，不显示旧数值")
        lamps = {}
        for lamp in patch_data(PATCH)["fixtures"]:
            i = lamp["start"] - 1
            lamps[lamp["number"]] = {
                "start": i + 1, "last": dict(zip(SD1, self.frame[i:i+8])),
                "range": {k: [self.low[i+j], self.high[i+j]] for j, k in enumerate(SD1)
                          if self.low[i+j] != self.high[i+j]},
                "nonzero_dimmer_rgbw": [k for j, k in enumerate(SD1[:5]) if self.high[i+j]],
            }
        return {
            "source": DESK, "universe": self.universe, "priority": self.priority,
            "scope": "logical_mirror_only", "physical_output_verified": False,
            "frames": self.frames, "span_seconds": round(self.last - self.first, 3),
            "protected_slots": len(self.protected),
            "nonzero_protected": sum(bool(self.frame[i]) for i in self.protected),
            "changed_protected": [i+1 for i in self.protected if self.low[i] != self.high[i]],
            "last_protected_sha256": hashlib.sha256(bytes(self.frame[i] for i in self.protected)).hexdigest(),
            "fixtures": lamps,
        }


def compare_track(window: Observation, track: Track) -> dict:
    """Offline only. Check all 30 ms samples against a single stable desk snapshot."""
    baseline = window.frame
    if len(baseline) != 512 or window.low != window.high:
        raise ValueError("控台底值尚未稳定，不能选取静态对照帧")
    profile = Profile.offline(PATCH)
    # A separate address calculation checks the encoder, including SD1's B/G order.
    fixtures = sorted(patch_data(PATCH)["fixtures"], key=lambda f: f["number"], reverse=True)
    expected = {f["start"] - 1 + j for f in fixtures for j in range(4)}
    if set(profile.slots) != expected or set(window.protected) != set(range(512)) - expected:
        raise ValueError("轨道与控台的保护地址不一致")
    digest = hashlib.sha256()
    lit = set()
    for i in range(track.steps):
        rgbd = track.sample(i * 30)
        encoded = profile.dmx(rgbd)
        mixed = bytearray(baseline)
        for slot in profile.slots:
            mixed[slot] = encoded[slot]
        if any(mixed[k] != baseline[k] for k in window.protected):
            raise ValueError("模拟合成影响了其他通道")
        for j, f in enumerate(fixtures):
            a = f["start"] - 1
            r, g, b, dimmer = rgbd[4*j:4*j+4]
            if mixed[a:a+4] != bytes((dimmer, r, b, g)):
                raise ValueError("模拟合成的灯序或颜色通道有误")
            if dimmer and (r or g or b):
                lit.add(f["number"])
        digest.update(mixed)
    return dict(basis="static_snapshot", live_output=False, steps=track.steps,
                protected_values_checked=track.steps * len(window.protected),
                fixtures_used=len(lit), changed_protected=0, mixed_sha256=digest.hexdigest())


def listen(universe: int, seconds: int, track: Track | None = None) -> dict:
    if not 4 <= seconds <= 60:
        raise ValueError("取样时长须在 4 到 60 秒之间")
    window = Observation(universe)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        # Linux binds only this group's address. No wildcard or competing unicast bind.
        receiver.bind((window.group, 5568))
        receiver.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                            socket.inet_aton(window.group) + socket.inet_aton(INTERFACE))
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            receiver.settimeout(left)
            try:
                raw, peer = receiver.recvfrom(2048)
            except TimeoutError:
                break
            window.add(peer[0], raw, time.monotonic())
    report = window.report(time.monotonic())
    if track is not None:
        report["simulation"] = compare_track(window, track)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅接收 ZT 线路的 sACN 组播副本，无法确认 A 口合并结果")
    parser.add_argument("--universe", type=int, required=True, help="单独分配给控台回传的域号")
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--compare", nargs=2, metavar=("TRACK", "SHA256"),
                        help="使用已校验的轨道和稳定回传，在内存中比较整曲，不发送数据")
    args = parser.parse_args()
    try:
        track = None
        if args.compare:
            with Path(args.compare[0]).open("rb") as source:
                track = Track(source.read(MAX_TRACK + 1), args.compare[1])
        print(json.dumps(listen(args.universe, args.seconds, track), ensure_ascii=False))
    except (OSError, ValueError) as exc:
        sys.exit(f"无法核对回传 · {exc}")
