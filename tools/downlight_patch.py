"""Build the ZT downlight audit from saved Titan responses. Offline, standard library only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "context" / "downlights_zt.json"
REPORT = ROOT / "reports" / "筒灯配接核对.html"
TABLE = REPORT.with_suffix(".csv")
FIELD = REPORT.with_name("zt-observations.json")
GROUP_ID = 4620
PROFILE = (2516, 2517)
NUMBERS = set(range(13, 33))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def import_snapshot(folder: Path) -> dict:
    """Join three independent desk views by Titan ID. Never fill gaps by interpolation."""
    group = read_json(folder / "spot-group.json")["Information"]
    require(group["Id"] == GROUP_ID and group["Legend"] == "射灯", "不是 ZT 射灯组")
    handles = read_json(folder / "handles.json")
    spots = [h for h in handles if h["titanId"] == GROUP_ID and h["type"] == "groupHandle"]
    require(any(h["legend"] == group["Legend"] for h in spots), "灯组与句柄表不符")
    fixtures = []
    for location in group["FixtureLocations"]:
        tid, point = location["Key"], location["Value"]
        require(type(tid) is int and tid == point["Id"], "灯组成员 ID 异常")
        matches = [h for h in handles if h["type"] == "fixtureHandle" and h["titanId"] == tid
                   and h["handleLocation"]["group"] == "Fixtures"]
        require(len(matches) == 1, f"Titan ID {tid} 缺少唯一灯具句柄")
        handle = matches[0]
        source = folder / f"fixture-{tid}.json"
        info = read_json(source)["Information"]
        require(info["Id"] == tid and info["UserNumber"] == handle["userNumber"],
                f"Titan ID {tid} 的配接记录与句柄不符")
        numbers = info["UserNumber"]["userNumbers"]
        require(len(numbers) == 1 and numbers[0] == info["UserNumber"]["hashCode"],
                f"Titan ID {tid} 的用户编号异常")
        require(info["Cells"] == [] and info["AdditionalDimmers"] == [],
                f"Titan ID {tid} 的通道结构需要复核")
        addr, model = info["DmxAddress"], info["FixtureModelModeId"]
        fixtures.append({
            "number": numbers[0], "titan_id": tid,
            "x": point["XPosition"], "y": point["YPosition"],
            "handle_page": handle["handleLocation"]["page"],
            "handle_index": handle["handleLocation"]["index"],
            "model_id": model["modelId"], "mode_id": model["modelModeId"],
            "output_raw": addr["Output"], "universe_raw": addr["Universe"],
            "address_raw": addr["Address"],
            "line": addr["Universe"] + 1, "start": addr["Address"] + 1,
            "physical_position": None,
        })
    data = {
        "schema": "umx.downlights.zt.v1",
        "show": "ZT", "group_id": GROUP_ID, "group_name": group["Legend"],
        "width": group["Width"], "height": group["Height"],
        "coordinates": "Titan FixtureLocations, zero-based. Physical orientation unverified.",
        "captured_utc": "2026-12-15",
        "physical_shape": {"rows": 4, "columns": 5, "source": "owner"},
        "channel_functions": None,
        "fixtures": sorted(fixtures, key=lambda f: f["number"]),
    }
    validate(data)
    return data


def validate(data: dict) -> None:
    """Check the observed ZT layout. A changed show requires a new review."""
    require(data["schema"] == "umx.downlights.zt.v1" and data["show"] == "ZT"
            and data["group_id"] == GROUP_ID and data["group_name"] == "射灯", "错误的控台工程或组")
    require((data["width"], data["height"]) == (5, 4), "控台灯组尺寸有变")
    require(data["physical_shape"] == {"rows": 4, "columns": 5, "source": "owner"},
            "实灯排数或列数与现场确认值不符")
    require(data["channel_functions"] is None, "未取得灯库，不能认定通道功能")
    fixtures = data["fixtures"]
    require(len(fixtures) == len(NUMBERS), "未读齐 20 盏灯")
    for f in fixtures:
        for key in ("number", "titan_id", "x", "y", "handle_page", "handle_index",
                    "model_id", "mode_id", "output_raw", "universe_raw", "address_raw", "line", "start"):
            require(type(f[key]) is int, f"{key} 需要整数")
        require((f["model_id"], f["mode_id"]) == PROFILE, "灯具型号或模式有变")
        require(f["output_raw"] == 0 and f["line"] == f["universe_raw"] + 1 == 1
                and 1 <= f["start"] == f["address_raw"] + 1 <= 512, "DMX 线号或地址换算异常")
        require(f["physical_position"] is None, "控台坐标不可用作实灯记录")
        require(0 <= f["x"] < 5 and 0 <= f["y"] < 4, "控台坐标越界")
        require(f["handle_page"] == 0 and f["handle_index"] == 66 + 20*f["y"] + 2*f["x"],
                "灯具窗口与灯组坐标不一致")
        require(f["number"] == 32 - 5*f["y"] - f["x"], "灯号与现有 ZT 排列不符")
    require({f["number"] for f in fixtures} == NUMBERS, "灯号缺失或重复")
    for key in ("titan_id", "start", "handle_index"):
        require(len({f[key] for f in fixtures}) == 20, f"{key} 重复")
    ordered = sorted(fixtures, key=lambda f: f["number"])
    require([f["titan_id"] for f in ordered] == [2519, *range(2521, 2540)],
            "灯具 ID 与已核对的 ZT 记录不符")
    require([f["start"] for f in ordered] == list(range(300, 453, 8)), "地址跳号、错位或配接有变")


def serialize(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data: dict) -> str:
    return hashlib.sha256(serialize(data).encode("utf-8")).hexdigest()


def recorded_positions(data: dict, record: dict) -> dict[tuple[int, int], int]:
    """Read only explicitly recorded (row, column) → fixture number pairs, screen in front."""
    validate(data)
    require(record.get("schema") == "umx.zt.observations.v1"
            and record.get("patch_sha256") == digest(data), "实灯记录与当前配接版本不符")
    items = record.get("observations")
    require(isinstance(items, list) and len(items) <= len(NUMBERS), "实灯记录格式错误")
    seen = set()
    positions = {}
    for item in items:
        require(isinstance(item, dict), "实灯记录项格式错误")
        n, r, c = (item.get(key) for key in ("number", "row", "col"))
        require(all(type(value) is int for value in (n, r, c)), "灯号和位置需要整数")
        require(n in NUMBERS and 1 <= r <= data["height"] and 1 <= c <= data["width"],
                "实灯位置或灯号越界")
        require(n not in seen and (r, c) not in positions, "实灯位置或灯号重复")
        seen.add(n)
        positions[r, c] = n
    return positions


def field_entries(data: dict) -> dict[int, tuple[int, int]]:
    positions = recorded_positions(data, read_json(FIELD))
    return {number: (r, c) for (r, c), number in positions.items()}


def table(data: dict) -> bytes:
    locations = field_entries(data)
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["控台灯号", "Titan ID", "控台行（从1起）", "控台列（从1起）", "DMX 线",
                     "DMX 起始地址", "原始 Universe", "原始 Address", "灯具窗口索引",
                     "Model ID", "Mode ID", "实灯排（大屏起）", "实灯列（面向大屏从左起）", "核对状态"])
    for f in sorted(data["fixtures"], key=lambda f: f["number"]):
        entry = locations.get(f["number"])
        writer.writerow([f["number"], f["titan_id"], f["y"]+1, f["x"]+1, f["line"], f["start"],
                         f["universe_raw"], f["address_raw"], f["handle_index"], f["model_id"],
                         f["mode_id"], *(entry or ("", "")), "已记位置" if entry else "已核控台，实灯待核"])
    return out.getvalue().encode("utf-8-sig")


def render(template: str, data: dict) -> str:
    # The committed HTML is also the template. Only replace its data island.
    start, end = '<script id="patch" type="application/json">', "</script>"
    require(template.count(start) == 1, "找不到唯一配接数据区")
    before, inner = template.split(start)
    _, after = inner.split(end, 1)
    bundle = {"digest": digest(data), **data, "observations": [
        {"number": n, "row": r, "col": c} for n, (r, c) in field_entries(data).items()]}
    payload = serialize(bundle).replace("<", "\\u003c")
    return before + start + payload + end + after


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, help="已保存的 handles.json、spot-group.json 和 fixture-*.json")
    p.add_argument("--observations", type=Path, help="校验核对图导出的实灯记录，不修改原配接表")
    p.add_argument("--write", action="store_true", help="用已校验的数据更新本地 JSON、CSV 和离线核对图")
    args = p.parse_args()
    data = import_snapshot(args.snapshot) if args.snapshot else read_json(PATCH)
    validate(data)
    positions = recorded_positions(data, read_json(args.observations or FIELD))
    outputs = {
        PATCH: (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode(),
        TABLE: table(data),
        REPORT: render(REPORT.read_text(encoding="utf-8"), data).encode(),
    }
    for path, content in outputs.items():
        if args.write:
            path.write_bytes(content)
        else:
            require(path.read_bytes() == content, f"{path.name} 与配接记录不一致")
    print(f"已核对 {len(data['fixtures'])} 盏灯的控台配接，载入 {len(positions)} 条实灯位置记录。SHA-256 {digest(data)}")


if __name__ == "__main__":
    main()
