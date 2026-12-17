"""Operator tool on CT 155. Read-only unless given an explicit single-dimmer action.

No listener, programmer, playback, MIDI, sACN, or configurable write target.
The probe tests the desk's *fixture dimmer*, not its external merge receiver.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import signal
import sys
import time
from pathlib import Path

from umx_show_studio.titan import STUDIO, patch_data

PATCH = Path(__file__).resolve().parents[1] / "context" / "downlights_zt.json"
DESK = "192.168.22.88"
FIXTURE = 2519
# SetPresetLevel is absolute and independent of fader pickup. In particular,
# the return to zero must not be subject to the hardware's matching state.
SET = f"/titan/script/2/Fixtures/SetPresetLevel?handle_titanId={FIXTURE}&level="
LOW = "0.04"
STOP = False


def request(host: str, port: int, path: str) -> bytes:
    # One HTTP transaction, without a proxy, redirect or implicit retry.
    conn = http.client.HTTPConnection(host, port, timeout=1.5)
    try:
        conn.request("GET", path, headers={"Connection": "close", "Cache-Control": "no-store"})
        response = conn.getresponse()
        if response.status not in (200, 204):
            raise ValueError(f"设备响应 HTTP {response.status}")
        raw = response.read(131073)
        if len(raw) > 131072:
            raise ValueError("设备响应长度异常")
        return raw
    finally:
        conn.close()


def idle() -> None:
    player = json.loads(request(STUDIO, 8095, "/api/live/status"))
    relay = json.loads(request(STUDIO, 8095, "/api/live/downlights"))
    state = json.loads(request("127.0.0.1", 8090, "/state"))
    t = state["titan"]
    if not (player.get("ok") is True and all(player.get(k) is False for k in
                                            ("playing", "paused", "preparing", "madrix_paused"))
            and player.get("downlight_mode") == "off" and relay.get("ok") is True
            and relay.get("mode") == "off" and relay.get("attached") is True
            and state["openingShow"].get("playing") is False
            and t.get("showName") == "ZT" and t.get("connected") is True
            and t.get("webApiAttached") is True and t.get("writeOk") is True
            and t.get("activeUns") == [] and t.get("activeFogLevel") == 0
            and t.get("cueList80Active") is False):
        raise ValueError("播放中、控台未稳定连接 ZT 或存在其他回放")


def inspect(lamp: dict) -> dict:
    raw = request(DESK, 4430, f"/titan/fixture/{lamp['titan_id']}")
    f = json.loads(raw)["Information"]
    address, model = f["DmxAddress"], f["FixtureModelModeId"]
    if not (f["Id"] == lamp["titan_id"] and f["UserNumber"]["userNumbers"] == [lamp["number"]]
            and f["UserNumber"]["hashCode"] == lamp["number"]
            and (address["Output"], address["Universe"], address["Address"]) == (0, 0, lamp["start"] - 1)
            and (model["modelId"], model["modelModeId"]) == (2516, 2517)
            and f["AdditionalDimmers"] == [] and f["Cells"] == [] and f["SuperId"] == 0
            and f["IsInContextProgrammer"] is False and f["Programmers"] == []
            and all(type(f[k]) in (float, int) and 0 <= f[k] <= 1 for k in ("PresetLevel", "Intensity"))):
        raise ValueError(f"{lamp['number']} 号灯配接、调光或编程器状态异常")
    return {"number": lamp["number"], "start": lamp["start"],
            "preset": f["PresetLevel"], "intensity": f["Intensity"]}


def restored(values: dict) -> bool:
    return values["preset"] == values["intensity"] == 0


def set_dimmer(level: str) -> None:
    if level not in ("0", LOW, "1"):
        raise ValueError("不支持的单灯测试档位")
    reply = request(DESK, 4430, SET + level)
    if re.search(rb"faulted channel|object reference not set|^\s*(?:error\b|<|false\b)",
                 reply, re.IGNORECASE):
        raise ValueError("控台返回异常，不能按 HTTP 状态判定调光成功")


def check_stop() -> None:
    if STOP:
        raise RuntimeError("中止单灯检查")


def pulse(lamp: dict, *, observe: bool = False) -> dict:
    if (lamp["number"], lamp["titan_id"], lamp["start"]) != (13, FIXTURE, 300):
        raise ValueError("只允许测试 ZT 的 13 号灯")
    idle()
    for key, expected in (("Titan/DmxOutputEnabled", True), ("Masters/IsDeskBlackedOut", False),
                          ("Show/ShowName", "ZT")):
        value = json.loads(request(DESK, 4430, "/titan/get/2/" + key))
        if type(value) is not type(expected) or value != expected:
            raise ValueError("控台输出关闭、遮光或演出已切换")
        time.sleep(1)
    before = inspect(lamp)
    if not restored(before):
        raise ValueError("13 号灯已经有亮度，保留现场状态")
    time.sleep(1)
    idle()
    check_stop()
    level = "1" if observe else LOW
    try:
        # Even a timed-out response may have changed the dimmer. Never repeat it.
        set_dimmer(level)
        started = time.monotonic()
        time.sleep(2)
        check_stop()
        during = inspect(lamp)
        if not all(0 <= during[k] <= float(level) + 1/255 for k in ("preset", "intensity")):
            raise ValueError("读回亮度超过测试上限")
        for second in range(3, (30 if observe else 5) + 1):
            check_stop()
            if observe and second % 5 == 0 and second < 30:
                idle()  # Cached bridge and playback status only. No additional desk writes.
            check_stop()
            time.sleep(max(0.0, started + second - time.monotonic()))
    finally:
        # Only retry an absolute zero. Do not clear, release or change any other handle.
        for attempt in range(2):
            try:
                set_dimmer("0")
                time.sleep(1)
                after = inspect(lamp)
                if restored(after):
                    break
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
                pass
            if attempt == 0:
                time.sleep(1)
        else:
            raise RuntimeError("无法确认 13 号已归零，请立即在控台核对 1.300") from None
    return {"before": before, "during": during, "after": after, "requested": float(level),
            "level_readback": all(abs(during[k] - float(level)) <= 1 / 255
                                  for k in ("preset", "intensity")),
            "zero_readback": restored(after)}


def stop_requested(*_) -> None:
    # Cancellation should shorten the hold and must never interrupt the zero write.
    global STOP
    STOP = True


def main() -> None:
    parser = argparse.ArgumentParser(description="ZT 筒灯只读检查，实测须现场人员观察")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="间隔 19 秒逐灯核对配接和调光状态")
    group.add_argument("--pulse-13", action="store_true", help="仅 13 号调光至 4%% 约 5 秒并归零")
    group.add_argument("--observe-13", action="store_true",
                       help="限现场确认后，13 号调光至 100%% 约 30 秒并归零，快门不变")
    args = parser.parse_args()
    lamps = patch_data(PATCH)["fixtures"]
    lamp = next(f for f in lamps if f["number"] == 13)
    if args.pulse_13 or args.observe_13:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop_requested)
        import fcntl
        with Path(__file__).open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(json.dumps(pulse(lamp, observe=args.observe_13)), flush=True)
    else:
        for i, fixture in enumerate(lamps if args.all else [lamp]):
            if i:
                time.sleep(19)
            idle()
            print(json.dumps(inspect(fixture)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError, RuntimeError) as exc:
        sys.exit(f"核对已停止 · {exc}")
