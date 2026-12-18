#!/usr/bin/env python3
"""Extract exact ceiling membrane 29-block topology, Art-Net patch, GPU BlockID mask, and frosted diffuser LUT."""

from __future__ import annotations

import gzip
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MSZ = ROOT / "data" / "samples" / "展厅.msz"
CONTEXT_DIR = ROOT / "context"

# Deterministic 29 atomic block IDs encoded into block_id_mask.png R channel (1..34)
ATOMIC_BLOCK_IDS: dict[str, int] = {
    **{f"Q{i}": i for i in range(1, 19)},       # 1..18  (前区 2x9 独立灯幕矩阵)
    **{f"Z{i}": 20 + i for i in range(1, 7)},   # 21..26 (中区 6 大块主横梁灯幕)
    "d1": 30,                                    # 30     (前缘 11 道竖向格栅灯条)
    "d2": 31,                                    # 31     (后缘 11 道竖向格栅灯条)
    "后": 32,                                     # 32     (尾厅整幅大灯幕)
    "L_WING": 33,                                # 33     (左翼贯通长廊灯带)
    "R_WING": 34,                                # 34     (右翼贯通长廊灯带)
}

MACRO_ZONES = {"前", "中", "后", "QQ1", "QQ2", "灯膜整体"}


def parse_msz(msz_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[int]], dict[int, dict[str, Any]]]:
    with gzip.open(msz_path, "rb") as f:
        root = ET.fromstring(f.read())

    ms = root.find(".//matrix_size")
    matrix_size = {
        "width": int(ms.attrib.get("x", 160)) if ms is not None else 160,
        "height": int(ms.attrib.get("y", 264)) if ms is not None else 264,
        "depth": int(ms.attrib.get("z", 1)) if ms is not None else 1,
    }

    uni_to_device: dict[int, dict[str, Any]] = {}
    for dev in root.findall(".//dmx_device"):
        u_el = dev.find("universe")
        if u_el is None:
            continue
        uni = int(u_el.attrib.get("value", 0))
        title_el = dev.find("title")
        ip_el = dev.find(".//artnet_ip")
        net_el = dev.find(".//artnet_port_net_switch")
        sub_el = dev.find(".//artnet_port_sub_switch")
        uni_to_device[uni] = {
            "universe": uni,
            "title": title_el.attrib.get("value", "").strip() if title_el is not None else "",
            "artnet_ip": ip_el.attrib.get("value", "") if ip_el is not None else "",
            "net": int(net_el.attrib.get("value", 0)) if net_el is not None else 0,
            "subnet": int(sub_el.attrib.get("value", 0)) if sub_el is not None else 0,
        }

    fixtures: list[dict[str, Any]] = []
    for fx in root.findall(".//fixture"):
        st = fx.find("fixture_settings")
        spec = fx.find("fixture_specification")
        if st is None:
            continue
        fid_el = st.find("fixture_id")
        pos_el = st.find("position")
        if fid_el is None or pos_el is None:
            continue
        fid = int(fid_el.attrib["value"])
        x = int(pos_el.attrib.get("x", 0))
        y = int(pos_el.attrib.get("y", 0))
        z = int(pos_el.attrib.get("z", 0))
        u_el = st.find("dmx_universe")
        c_el = st.find("dmx_channel")
        uni = int(u_el.attrib["value"]) if u_el is not None else 0
        ch = int(c_el.attrib["value"]) if c_el is not None else 0
        ch_count_el = spec.find("dmx_channel_count") if spec is not None else None
        ch_count = int(ch_count_el.attrib["value"]) if ch_count_el is not None else 4
        dev_info = uni_to_device.get(uni, {})
        fixtures.append({
            "fixture_id": fid,
            "x": x,
            "y": y,
            "z": z,
            "universe": uni,
            "dmx_offset": ch,
            "channels": "RGBW" if ch_count == 4 else f"CH{ch_count}",
            "artnet_ip": dev_info.get("artnet_ip", ""),
        })

    groups: dict[str, list[int]] = {}
    for g in root.findall(".//fixture_group"):
        name_el = g.find("display_name")
        if name_el is None:
            continue
        name = name_el.attrib.get("value", "").strip()
        fids = [int(el.attrib["value"]) for el in g.findall("fixture_id")]
        groups[name] = fids

    return matrix_size, fixtures, groups, uni_to_device


def _grid_coords_for_block(bname: str) -> tuple[str, int, int, int]:
    """Return (zone_name, zone_code, grid_row, grid_col) with strict left-to-right columns."""
    if bname.startswith("Q"):
        n = int(bname[1:])
        if 1 <= n <= 9:
            return "front_q_grid", 1, 0, n - 1
        # Snake row 1: Q18 is col 0 (left under Q1) .. Q10 is col 8 (right under Q9)
        return "front_q_grid", 1, 1, 18 - n
    if bname.startswith("Z"):
        n = int(bname[1:])
        return "center_z_beams", 2, n - 1, 0
    if bname == "后":
        return "rear_canopy", 3, 0, 0
    if bname == "d1":
        return "grille_bars", 4, 0, 0
    if bname == "d2":
        return "grille_bars", 4, 1, 0
    if bname == "L_WING":
        return "side_wings", 5, 0, 0
    if bname == "R_WING":
        return "side_wings", 5, 0, 1
    return "other", 5, 0, 0


def _build_panel_diffusion_lut(
    w: int,
    h: int,
    block_pixels: dict[str, list[dict[str, Any]]],
    scale: int = 3,
) -> dict[str, np.ndarray]:
    """
    Precompute high-res (w*scale x h*scale = 480x792) frosted stretch-membrane diffuser LUT.
    Every physical panel (and each of the 11 vertical bars in d1/d2) gets its own sealed interior
    and nearest-physical-LED lookup strictly clipped inside that panel — ZERO cross-seam light bleed.
    """
    H, W = h * scale, w * scale
    panel_mask = np.zeros((H, W), dtype=bool)
    seam_mask = np.zeros((H, W), dtype=bool)
    led_y_idx = np.zeros((H, W), dtype=np.int16)
    led_x_idx = np.zeros((H, W), dtype=np.int16)
    zone_map = np.zeros((H, W), dtype=np.uint8)

    def _fill_subpanel(pxs: list[dict[str, Any]], z_code: int, pad_px: int = 1) -> None:
        if not pxs:
            return
        xs = [p["x"] for p in pxs]
        ys = [p["y"] for p in pxs]
        x0 = max(0, min(xs) * scale - pad_px)
        x1 = min(W - 1, (max(xs) + 1) * scale - 1 + pad_px)
        y0 = max(0, min(ys) * scale - pad_px)
        y1 = min(H - 1, (max(ys) + 1) * scale - 1 + pad_px)

        sh, sw = y1 - y0 + 1, x1 - x0 + 1
        seed_mask = np.ones((sh, sw), dtype=bool)  # True = background for distance_transform_edt
        seed_led_x = np.zeros((sh, sw), dtype=np.int16)
        seed_led_y = np.zeros((sh, sw), dtype=np.int16)

        for p in pxs:
            lx = int(np.clip(p["x"] * scale + scale // 2 - x0, 0, sw - 1))
            ly = int(np.clip(p["y"] * scale + scale // 2 - y0, 0, sh - 1))
            seed_mask[ly, lx] = False
            seed_led_x[ly, lx] = p["x"]
            seed_led_y[ly, lx] = p["y"]

        _, (ny, nx) = distance_transform_edt(seed_mask, return_indices=True)
        led_x_idx[y0 : y1 + 1, x0 : x1 + 1] = seed_led_x[ny, nx]
        led_y_idx[y0 : y1 + 1, x0 : x1 + 1] = seed_led_y[ny, nx]

        sub_mask = np.ones((sh, sw), dtype=bool)
        panel_mask[y0 : y1 + 1, x0 : x1 + 1] = True
        zone_map[y0 : y1 + 1, x0 : x1 + 1] = z_code
        eroded = binary_erosion(sub_mask, border_value=0)
        border = sub_mask & (~eroded)
        seam_mask[y0 : y1 + 1, x0 : x1 + 1] |= border

    for bname, pxs in block_pixels.items():
        _, z_code, _, _ = _grid_coords_for_block(bname)
        if bname in ("d1", "d2"):
            # Split into individual vertical grille light bars by x-clusters (gap >= 3 matrix cells)
            by_x: dict[int, list[dict[str, Any]]] = {}
            for p in pxs:
                by_x.setdefault(p["x"], []).append(p)
            sorted_xs = sorted(by_x.keys())
            clusters: list[list[dict[str, Any]]] = []
            for x in sorted_xs:
                if not clusters or x - clusters[-1][-1]["x"] > 2:
                    clusters.append(list(by_x[x]))
                else:
                    clusters[-1].extend(by_x[x])
            for cl in clusters:
                _fill_subpanel(cl, z_code, pad_px=1)
        else:
            _fill_subpanel(pxs, z_code, pad_px=1)

    return {
        "scale": np.int32(scale),
        "panel_mask": panel_mask,
        "seam_mask": seam_mask,
        "led_y_idx": led_y_idx,
        "led_x_idx": led_x_idx,
        "zone_map": zone_map,
    }


def generate_topology_assets(msz_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_size, fixtures, groups, uni_to_device = parse_msz(msz_path)
    w, h = matrix_size["width"], matrix_size["height"]
    if matrix_size["depth"] != 1 or any(fx["z"] != 0 for fx in fixtures):
        raise RuntimeError(f"Unexpected 3D fixture z-plane in {msz_path}: depth={matrix_size['depth']}")

    fx_by_id = {fx["fixture_id"]: fx for fx in fixtures}

    atomic_assignment: dict[int, str] = {}
    atomic_order = [f"Q{i}" for i in range(1, 19)] + [f"Z{i}" for i in range(1, 7)] + ["d1", "d2", "后"]
    for bname in atomic_order:
        for fid in groups.get(bname, []):
            if fid in fx_by_id and fid not in atomic_assignment:
                atomic_assignment[fid] = bname

    # Split remaining perimeter pixels into true physical Left & Right side runway wings
    for fid, fx in fx_by_id.items():
        if fid not in atomic_assignment:
            atomic_assignment[fid] = "L_WING" if fx["x"] < (w // 2) else "R_WING"

    block_pixels: dict[str, list[dict[str, Any]]] = {}
    for fid, bname in atomic_assignment.items():
        block_pixels.setdefault(bname, []).append(fx_by_id[fid])

    fid_macros: dict[int, list[str]] = {}
    for mname in MACRO_ZONES:
        for fid in groups.get(mname, []):
            fid_macros.setdefault(fid, []).append(mname)

    full_order = atomic_order + ["L_WING", "R_WING"]
    blocks_meta: list[dict[str, Any]] = []
    for bname in full_order:
        pxs = block_pixels.get(bname, [])
        if not pxs:
            continue
        xs = [p["x"] for p in pxs]
        ys = [p["y"] for p in pxs]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        macros = sorted({m for p in pxs for m in fid_macros.get(p["fixture_id"], [])})
        z_name, z_code, g_row, g_col = _grid_coords_for_block(bname)
        if bname.startswith("Z"):
            surface_plane, priority_rank = "ceiling_center_hero", 1
        elif bname in ("L_WING", "R_WING"):
            surface_plane, priority_rank = "ceiling_corridor_wings", 2
        elif bname.startswith("Q"):
            surface_plane, priority_rank = "front_stage_wall", 2
        elif bname == "后":
            surface_plane, priority_rank = "rear_elevation_wall", 3
        elif bname == "d1":
            surface_plane, priority_rank = "front_cove_aux", 4
        else:
            surface_plane, priority_rank = "rear_cove_aux", 4
        meta: dict[str, Any] = {
            "block_id": ATOMIC_BLOCK_IDS[bname],
            "name": bname,
            "zone_name": z_name,
            "zone_code": z_code,
            "surface_plane": surface_plane,
            "priority_rank": priority_rank,
            "grid_row": g_row,
            "grid_col": g_col,
            "macro_zones": macros,
            "pixel_count": len(pxs),
            "bbox": [x0, y0, x1, y1],
            "size_px": [x1 - x0 + 1, y1 - y0 + 1],
            "centroid_px": [round(cx, 2), round(cy, 2)],
            "centroid_norm": [round(cx / max(1, w - 1), 4), round(cy / max(1, h - 1), 4)],
        }
        if bname in ("d1", "d2"):
            meta["strip_count"] = 9
        blocks_meta.append(meta)

    for b in blocks_meta:
        cx, cy = b["centroid_px"]
        dists = []
        for other in blocks_meta:
            if other["block_id"] == b["block_id"]:
                continue
            ox, oy = other["centroid_px"]
            dists.append((math.hypot(cx - ox, cy - oy), other["name"]))
        dists.sort()
        b["nearest_neighbors"] = [name for _, name in dists[:4]]

    # 160x264 RGBA BlockID mask PNG for GLSL shaders
    mask_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mask_px = mask_img.load()
    bbox_by_name = {b["name"]: b["bbox"] for b in blocks_meta}
    for fid, fx in fx_by_id.items():
        bname = atomic_assignment[fid]
        bid = ATOMIC_BLOCK_IDS[bname]
        x0, y0, x1, y1 = bbox_by_name[bname]
        lu = int(round(((fx["x"] - x0) / max(1, x1 - x0)) * 255))
        lv = int(round(((fx["y"] - y0) / max(1, y1 - y0)) * 255))
        mask_px[fx["x"], fx["y"]] = (bid, lu, lv, 255)
    mask_img.save(out_dir / "block_id_mask.png")

    # Precompute 3x (480x792) frosted stretch-membrane diffuser LUT
    lut = _build_panel_diffusion_lut(w, h, block_pixels, scale=3)
    np.savez_compressed(out_dir / "panel_diffusion_lut.npz", **lut)

    # Annotated topology_map_preview.png (6x scale = 960 x 1584)
    scale = 6
    prev_img = Image.new("RGB", (w * scale, h * scale), (8, 10, 14))
    draw = ImageDraw.Draw(prev_img)
    palette = [
        (218, 252, 8), (114, 1, 255), (0, 212, 255), (255, 82, 119),
        (255, 184, 0), (48, 224, 150), (96, 165, 250), (244, 114, 182),
    ]
    color_by_bid = {b["block_id"]: palette[i % len(palette)] for i, b in enumerate(blocks_meta)}

    for gx in range(0, w, 20):
        draw.line([(gx * scale, 0), (gx * scale, h * scale)], fill=(22, 26, 34), width=1)
    for gy in range(0, h, 20):
        draw.line([(0, gy * scale), (w * scale, gy * scale)], fill=(22, 26, 34), width=1)

    for fid, fx in fx_by_id.items():
        bid = ATOMIC_BLOCK_IDS[atomic_assignment[fid]]
        c = color_by_bid[bid]
        px0, py0 = fx["x"] * scale, fx["y"] * scale
        draw.rectangle([px0, py0, px0 + scale - 2, py0 + scale - 2], fill=c)

    font = ImageFont.load_default()
    for b in blocks_meta:
        x0, y0, x1, y1 = b["bbox"]
        c = color_by_bid[b["block_id"]]
        draw.rectangle(
            [x0 * scale - 1, y0 * scale - 1, (x1 + 1) * scale, (y1 + 1) * scale],
            outline=c,
            width=2,
        )
        cx, cy = b["centroid_px"]
        label = f"#{b['block_id']} {b['name']} ({b['pixel_count']})"
        tx = max(4, min(w * scale - 150, int(cx * scale) - 46))
        ty = max(4, min(h * scale - 18, int(cy * scale) - 8))
        draw.rectangle([tx - 3, ty - 2, tx + len(label) * 7 + 4, ty + 14], fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    # Annotate physical LED Screen Slot (y=31..41 between Q1..Q9 and Q18..Q10) & 3D Architectural Planes
    draw.rectangle([12 * scale, 32 * scale, 152 * scale, 40 * scale], outline=(0, 229, 255), width=2)
    draw.text((52 * scale, 35 * scale), "FRONT WALL LED SCREEN SLOT (BETWEEN Q1..Q9 & Q18..Q10)", fill=(0, 229, 255), font=font)
    draw.text((48 * scale, 74 * scale), "[#1 HERO STAGE] CENTER CEILING MEMBRANE Z1..Z6 (CENTER X=81)", fill=(218, 252, 8), font=font)
    draw.text((48 * scale, 198 * scale), "[#3 REAR STAGE] REAR ELEVATION WALL #32 (CENTER X=80)", fill=(96, 165, 250), font=font)
    draw.text((56 * scale, 2 * scale), "[AUX] d1 FRONT COVE (9 BARS)", fill=(200, 200, 200), font=font)
    draw.text((56 * scale, 258 * scale), "[AUX] d2 REAR COVE (9 BARS)", fill=(200, 200, 200), font=font)

    prev_img.save(out_dir / "topology_map_preview.png")

    topology = {
        "source_file": msz_path.name,
        "matrix_size": matrix_size,
        "total_patched_pixels": len(fixtures),
        "total_atomic_blocks": len(blocks_meta),
        "total_madrix_groups": len(groups),
        "total_artnet_devices": len(uni_to_device),
        "architectural_instruments": {
            "1_center_ceiling_hero": "Z1..Z6 (block_id=21..26, 1,974 px, exact center X=81): 舞台正中央天花板主灯膜 — 最核心主照明与主秀舞台，权重最高（#1 Hero）",
            "2_corridor_ceiling_wings": "L_WING (block_id=33, 左走廊窗帘侧) & R_WING (block_id=34, 右走廊落地窗侧, mirror axis X=82): 左右走廊天花板灯膜，严格左右镜像对称延展中央天花板",
            "3_front_stage_wall": "Q1..Q18 (block_id=1..18, 630 px, exact center Q5/Q14 X=82): 正对舞台的正面立面墙 18 块独立灯膜；上排 Q1..Q9 与下排 Q18..Q10 中间留空处即为 LED 大屏位置",
            "4_rear_elevation_wall": "后 (block_id=32, 720 px, exact center X=80): 舞台背面立面整块大灯膜，与正面墙及中央天花板前后呼应",
            "5_front_cove_aux": "d1 (block_id=30, 9 double-row strips 0..8, center strip 4 X=83): 正面 LED 屏正上方吊顶暗藏辅助氛围灯带（难直接看到，仅做低权重辅助氛围，随正面墙联动）",
            "6_rear_cove_aux": "d2 (block_id=31, 9 double-row strips 0..8, center strip 4 X=83): 背面大灯膜正上方吊顶暗藏辅助氛围灯带（仅做低权重辅助，专门与背面立面大灯膜 #32 后 联动）",
        },
        "block_id_mask_encoding": {
            "file": "block_id_mask.png",
            "R": "atomic_block_id (1..18=Q1..Q18, 21..26=Z1..Z6, 30=d1, 31=d2, 32=后, 33=L_WING, 34=R_WING, 0=void)",
            "G": "intra-block local_u (0..255)",
            "B": "intra-block local_v (0..255)",
            "A": "255 if physical LED exists else 0",
        },
        "atomic_blocks": blocks_meta,
    }

    (out_dir / "spatial_topology.json").write_text(
        json.dumps(topology, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    artnet_patch = {
        "matrix_size": matrix_size,
        "total_pixels": len(fixtures),
        "devices": list(uni_to_device.values()),
        "pixels": [
            [
                fx["fixture_id"],
                fx["x"],
                fx["y"],
                fx["universe"],
                fx["dmx_offset"],
                fx["artnet_ip"],
                ATOMIC_BLOCK_IDS[atomic_assignment[fx["fixture_id"]]],
            ]
            for fx in fixtures
        ],
        "pixel_fields": ["fixture_id", "x", "y", "universe", "dmx_offset_0based", "artnet_ip", "atomic_block_id"],
    }
    (out_dir / "artnet_patch.json").write_text(
        json.dumps(artnet_patch, ensure_ascii=False), encoding="utf-8"
    )
    return topology


def main() -> None:
    msz_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MSZ
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else CONTEXT_DIR
    topo = generate_topology_assets(msz_path, out_dir)
    print(
        f"Extracted {topo['total_patched_pixels']} RGBW pixels across "
        f"{topo['total_atomic_blocks']} atomic blocks ({topo['matrix_size']['width']}x{topo['matrix_size']['height']}) "
        f"+ panel_diffusion_lut.npz."
    )
    for b in topo["atomic_blocks"]:
        print(
            f"  ID {b['block_id']:2d} | {b['name']:6s} | zone={b['zone_name']:14s} | "
            f"row={b['grid_row']} col={b['grid_col']} | px={b['pixel_count']:4d} | bbox={b['bbox']}"
        )


if __name__ == "__main__":
    main()
