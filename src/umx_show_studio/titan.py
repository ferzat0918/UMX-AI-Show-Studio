"""Pure ZT track, patch and E1.31 encoding shared by Studio and the isolated relay.

This module has no network access or dependencies on the rendering stack.
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

PATCH_SHA256 = "f20045b17fd03048d0daddfad10baf7eec72122d547c7bdb9d63a92fe931ba6f"
TRACK_NAME = "downlights_60fps.bin"
HEADER = struct.Struct("<8sIIII20B")
ORDER = tuple(range(32, 12, -1))
COMPONENTS = ("r", "g", "b", "dimmer")
# ZT Fixture View, SD1 (User), 8CH. The desk's blue and green offsets are reversed.
SD1 = ("dimmer", "r", "b", "g", "white", "focus", "shutter", "colour_macro")
DESK_PRIORITY = 100
MAX_FRAMES = 60 * 3600
MAX_TRACK = HEADER.size + 80 * MAX_FRAMES
PROTOCOL = "UMXCLK01"
PORT = 8097
RELAY = "192.168.1.233"
STUDIO = "192.168.1.223"
PLAYER = "192.168.1.35"


def patch_data(path: Path) -> dict:
    patch = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(patch, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != PATCH_SHA256:
        raise ValueError("筒灯配接表与已核对的 ZT 工程不一致，请重新核对。")
    return patch


class Track:
    def __init__(self, raw: bytes, digest: str):
        if not HEADER.size < len(raw) <= MAX_TRACK or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("筒灯文件长度或校验值不符")
        magic, fps, count, rows, cols, *numbers = HEADER.unpack_from(raw)
        if ((magic, fps, rows, cols, tuple(numbers)) != (b"UMXDL001", 60, 4, 5, ORDER)
                or not 1 <= count <= MAX_FRAMES or len(raw) != HEADER.size + 80 * count):
            raise ValueError("筒灯格式、帧数或灯号顺序不符")
        self.raw, self.count = raw, count
        self.steps = (count * 5 + 8) // 9  # same ceiling as XSequence.Write

    def sample(self, ms: int) -> bytes:
        # 60 Hz divided by 1,000. Integer interpolation matches FSEQ at every 30 ms.
        if not 0 <= ms <= (self.steps - 1) * 30:
            raise ValueError("时间超出筒灯轨道")
        i, weight = divmod(ms * 3, 50)
        pos = HEADER.size + 80 * i
        a = self.raw[pos:pos+80]
        if not weight or i == self.count - 1:
            return a
        b = self.raw[pos+80:pos+160]
        return bytes((x * (50 - weight) + y * weight + 25) // 50 for x, y in zip(a, b))

    def check(self, profile: Profile) -> dict:
        used = set()
        digest = hashlib.sha256()
        protected = set(range(512)).difference(profile.slots)
        occupied = 0
        for frame in range(self.steps):
            data = self.sample(frame * 30)
            dmx = profile.dmx(data)
            digest.update(dmx)
            occupied |= int.from_bytes(dmx, "little")
            for i in range(0, 80, 4):
                if data[i+3] * max(data[i:i+3]) >= 128:
                    used.add(ORDER[i//4])
        combined = occupied.to_bytes(512, "little")
        if any(combined[i] for i in protected):
            raise ValueError("筒灯数据超出授权通道")
        return dict(frames=self.count, steps=self.steps, fixtures_used=len(used),
                    protected_slots=len(protected), dmx_sha256=digest.hexdigest(), live_output=False)


@dataclass(frozen=True)
class Profile:
    universe: int
    priority: int
    slots: tuple[int, ...]
    dimmer_limit: int

    @classmethod
    def offline(cls, patch: Path) -> Profile:
        starts = {f["number"]: f["start"] for f in patch_data(patch)["fixtures"]}
        slots = tuple(starts[n] - 1 + SD1.index(k) for n in ORDER for k in COMPONENTS)
        if len(set(slots)) != 80 or min(slots) < 299 or max(slots) >= 459:
            raise ValueError("DMX 地址范围或重叠错误")
        # Universe 0 cannot be sent by the E1.31 encoder.
        return cls(0, DESK_PRIORITY, slots, 255)

    @classmethod
    def verified(cls, config: dict, patch: Path) -> Profile:
        # Root-provisioned physical facts only. No channel defaults, no line takeover.
        if (not isinstance(config, dict) or config.get("patch_sha256") != PATCH_SHA256
                or config.get("show") != "ZT" or type(config.get("line")) is not int or config["line"] != 1
                or config.get("port") != "Quartz DMX A" or config.get("mode") != "SD1 (User) 8CH"
                or config.get("merge") != "equal_priority_htp"
                or any(config.get(key) is not True for key in (
                    "unicast_verified", "channel_functions_verified", "desk_rgbd_zero_verified",
                    "other_slots_unchanged_verified", "positions_verified", "release_verified",
                    "white_zero_shutter_open_verified", "shared_line_safety_verified"))):
            raise ValueError("尚未核对 ZT 输出口、合并、实灯位置与通道")
        uni, priority, limit = (config.get(k) for k in ("universe", "desk_priority", "dimmer_limit"))
        if (type(uni) is not int or not 1 <= uni <= 63999 or type(priority) is not int
                or priority != DESK_PRIORITY or type(limit) is not int or not 1 <= limit <= 255):
            raise ValueError("无效的 sACN 域、等优先级或调光上限")
        return cls(uni, priority, cls.offline(patch).slots, limit)

    def dmx(self, frame: bytes) -> bytes:
        if len(frame) != 80:
            raise ValueError("无效筒灯帧")
        # In equal-priority HTP, zero must be neutral for every other fixture.
        data = bytearray(512)
        for i, slot in enumerate(self.slots):
            data[slot] = frame[i] if i % 4 != 3 else (frame[i] * self.dimmer_limit + 127) // 255
        return bytes(data)


def sacn(profile: Profile, cid: bytes, seq: int, data: bytes, terminated: bool = False) -> bytes:
    """E1.31 unicast data packet, DMX start code zero. No discovery or multicast."""
    if (not 1 <= profile.universe <= 63999 or profile.priority != DESK_PRIORITY
            or len(cid) != 16 or len(data) != 512):
        raise ValueError("无效 sACN 帧")
    return (struct.pack("!HH12sHI16s", 16, 0, b"ASC-E1.17\0\0\0", 0x7000 | 622, 4, cid)
            + struct.pack("!HI64sBHBBH", 0x7000 | 600, 2, b"UMX Show Studio / ZT Downlights",
                          profile.priority, 0, seq & 255, 0x40 if terminated else 0, profile.universe)
            + struct.pack("!HBBHHHB", 0x7000 | 523, 2, 0xa1, 0, 1, 513, 0) + data)
