"""Parallel Section Programmer Node: writes 4 modular, 100% center-symmetric, anti-twitch 3D surface GLSL shaders."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..config import MODEL_PROGRAMMER
from ..context_bundle import build_programmer_context_bundle, get_membrane_audio_attachments
from ..glsl_lib import assemble_surface_glsl
from ..llm_utils import invoke_structured
from ..membrane_routing import MEMBRANE_RULE, membrane_section
from ..state import GeneratedSectionProgram

logger = logging.getLogger(__name__)


def _strip_code_fences(src: str) -> str:
    s = (src or "").strip()
    s = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def program_section_node(payload: dict[str, Any]) -> dict[str, Any]:
    """LangGraph Send target: writes 4 dedicated, center-symmetric GLSL functions (Ceiling, Front Wall, Rear Wall, Aux Coves)."""
    section = membrane_section(payload["section"])
    prev_error = payload.get("compile_error", "")
    attempt = int(payload.get("attempt", 1))
    sid = section["section_id"]
    if not section["active_stems"]:
        # No clock pulses in an instrumental rest. Keep the normal crossfade
        # into and out of the phrase while the original song keeps playing.
        def static_surface(name: str) -> str:
            return f"vec4 {name}(BlockInfo blk, SurfaceCoords sc) {{ return vec4(0.015 * u_primaryColor, 0.0); }}"

        surfaces = [static_surface(name) for name in (
            "renderCeiling", "renderFrontWall", "renderRearWall", "renderAuxCoves"
        )]
        rest = GeneratedSectionProgram(
            section_id=sid, ceiling_glsl=surfaces[0], front_wall_glsl=surfaces[1],
            rear_wall_glsl=surfaces[2], cove_aux_glsl=surfaces[3],
            membrane_glsl_body=assemble_surface_glsl(*surfaces),
            rationale="器乐休止，保持低亮静态留白。", attempt=attempt,
        )
        return {
            "section_programs": {sid: rest.model_dump()},
            "logs": [f"[SectionProgrammer] {sid}: instrumental rest"],
        }

    sys_prompt = """你是世界顶级的 3D 建筑灯光 GLSL 编程大师。你要为当前 **`四八拍`（~8小节）乐句** 编写展厅 **4 个独立三维空间** 的 GLSL 函数，做到 **100% 忠实联动实时 Demucs 分离出的伴奏声部、精准按块分配乐器、情绪递进分明、均衡美观且极致丝滑**（系统已自动注入 `#version 330 core`、所有 Uniform、`BlockInfo`、`SurfaceCoords`、29 块灯膜常量 `BLK_*` 与 `main()` 分发，**绝对不要重复写 `#version`、`uniform`、`struct`、`void main()`！**）：

### 0. 伴奏与器乐数据
- 音频附件只含伴奏。全曲用于把握情绪、段落对比和高潮，当前乐句片段从 start_sec 开始，重点听配器、和弦、鼓点和器乐尾音。
- JSON 提供曲风、全曲结构与器乐数据、29 块灯膜拓扑、前后段衔接契约和本段逐小节 section_60fps_telemetry。
- 对照实际乐器峰值、均值和底鼓/军鼓触发秒点编写四面的 GLSL。器乐休止时回落到暗底，避免用计时器模拟发声。

### 1. 必须分别编写这 4 个独立函数
1. `ceiling_glsl`: **`vec4 renderCeiling(BlockInfo blk, SurfaceCoords sc)`** — **【#1 核心主舞台】**
   - `!sc.isWing` 为**中央天花板主灯膜 `Z1..Z6`**（`blk.gridRow` `0=Z1最前 .. 5=Z6最后`，可用 `callZBeam(blk, 1..6)` 或 `callBlock(blk, BLK_Z1..BLK_Z6)` 精准把单块或对称梁组分配给不同乐器！）。
   - `sc.isWing` 为**左右走廊天花板灯膜 `L_WING / R_WING`**（`sc.inwardX` 已自动左右镜像，`sc.v` `0.0`前→`1.0`后）。
2. `front_wall_glsl`: **`vec4 renderFrontWall(BlockInfo blk, SurfaceCoords sc)`** — **【#2 正面舞台立面墙】**
   - `Q1..Q9`（`blk.gridRow == 0`，LED 大屏上方）+ `Q18..Q10`（`blk.gridRow == 1`，LED 大屏下方）；`sc.mirrorIdx`（`0=中心 Q5/Q14 .. 4=最外侧`）、`sc.fromScreenY`（`0.0` 贴紧 LED 屏 → `1.0` 外缘）。
3. `rear_wall_glsl`: **`vec4 renderRearWall(BlockInfo blk, SurfaceCoords sc)`** — **【#3 背面立面整块大灯膜 `#32 后`】**
   - 与正面墙及天花板做前后空间呼应（如 `u_stemSnareEcho` / `u_stemPianoEcho` / `u_rearKickEcho`）。
4. `cove_aux_glsl`: **`vec4 renderAuxCoves(BlockInfo blk, SurfaceCoords sc)`** — **【#4 暗藏辅助灯带 `d1` & `d2`】**
   - `blk.gridRow == 0` 是 `d1`（正面辅光 `0.12–0.38`），`blk.gridRow == 1` 是 `d2`（背面辅光 `0.12–0.42`），**严禁比 `Z1..Z6` 更亮**！

### 2. 核心铁律：实时器乐 乘法门控（质检器硬拦截 `live_stem_coupling < 0.44` 或 `temporal_mod_depth < 0.40`！）
你必须严格落实 `director_contract["stem_block_bindings"]` 的每一条乐器-灯块分配，且 **只能使用 `section_acoustic["active_stems"]` 中实际发声的实时干信号**！
- **所有可用的实时器乐 Uniform 与原语（该乐器不响时严格为 `0.0`，发声时跃升至 `0.60..1.00`）**：
  - **钢琴 / 合成器 (`piano_synth`)**: `u_stemPiano`、`u_pianoVoices`、`pianoVoice(0..3)`、`qPianoChordPairs(blk.gridRow, sc.mirrorIdx)`、`zPianoSymmetric(blk.gridRow)`、`u_stemPianoEcho`（0.25s 空间回声）
  - **贝斯律动 (`bass_groove`)**: `u_stemBass`（纯贝斯干实时包络）
  - **底鼓 (`drums_kick`)**: `u_stemKick`、`zKickWave(blk.gridRow)`（真实底鼓触发的 `Z1→Z6` 物理冲击波！）、`u_rearKickEcho`（0.215s 抵达背面墙 `#32 后`！）
  - **军鼓/拍手 (`drums_snare`)**: `u_stemSnare`、`u_stemSnareEcho`（0.18s 回声）
  - **踩镲高频 (`drums_hihat`)**: `u_stemHihat`
  - **通用门控辅助**: `stemGate(stemVal, 0.025)`
- **乘法门控公式（必须遵守！）**：
  - 被分配给某乐器的灯块，其亮度 **必须写成 `darkFloor + geomShape * liveStemSignal`**（其中 `darkFloor <= 0.035`）！
  - 例（前奏钢琴正面墙 + 中央天花和弦呼应）：
    - `renderFrontWall`: 仅内侧对称对 `sc.mirrorIdx <= 2` 响应 `float p = qPianoChordPairs(blk.gridRow, sc.mirrorIdx); vec3 col = u_primaryColor * (0.02 + 0.98 * p * panelSoftbox(blk.localUV, 0.14));`（钢琴停顿瞬间柔和回落到暗底，钢琴和弦敲下瞬间亮到 `0.95`！）
    - `renderCeiling`: `Z3/Z4` 响应 `float v = zPianoSymmetric(blk.gridRow); vec3 col = u_secondaryColor * (0.025 + 0.975 * v);`，而未分配的 `Z1/Z6` 和 `L_WING/R_WING` 在 `Stage 1..2` 保持 `0.015` 深暗留白，为后续 `四八拍` 留足情绪递进空间！
    - `renderCeiling`（Drop 副歌）：`float kWave = zKickWave(blk.gridRow); float geom = symDualDiamonds(sc.symX, sc.v, 0.5, u_secBeat * 0.25, 2.2); float drive = sat(max(kWave * (0.45 + 0.55 * geom), u_stemPiano * geom * 0.85) + 0.18 * u_stemBass * geom);`（每个真实底鼓与合成器重音剧烈冲击 `0.95..1.00`，拍间明显回落形成震撼泵感！）
    - `renderCeiling`（Buildup 铺垫）：`float stack = beamAdditiveStack(blk.gridRow, u_secProgress); float pulse = 0.22 + 0.78 * max(u_stemSnare, max(u_stemKick, u_stemPiano));`（逐梁堆叠且每一下真实军鼓/合成器都在脉冲推升！）
- **严厉禁止（触发即打回重写！）**：
  1. **严禁高常亮托底**：如 `0.75 + 0.25 * u_kick`、`0.65 + 0.35 * u_stemPiano` 或 `1.0 - 0.05 * u_kick`！
  2. **严禁脱离乐器的纯时钟亮度动画**：禁止用纯 `cos(u_secBeat)` 决定亮度而不乘真实乐器干信号！
  3. **严禁乐句内硬切与音节取模抽搐**：禁止 `int(u_noteIndex)`、`int(u_chordIndex)`、`int(u_kickIndex)`、`u_notePitch` 取模切块，**也禁止在 shader 内写 `int move = int(mod(u_phrase2Bar, ...))` 离散 `if/else` 1 帧硬切**！本 `四八拍` 内部演变一律用连续平滑的 `u_secProgress` 渐变；跨 `四八拍` 切换已由 GPU 双帧缓冲自动丝滑叠化！

### 3. 对称均衡几何、软膜饱满面光与 3D 留白规范 (`spatial_balance >= 0.88`)
- 在 4 种高级均衡构图中编排：① 轴对称（`sc.symX`, `sc.mirrorIdx`, `symDiamond`, `symDualDiamonds`, `symChevron`, `symStarFan`, `symCrossLattice`）② 180° 中心旋转对称（`pointSymVortex`）③ 全宽往返横扫（`pingPongSweep`）④ 左右交替呼应（`lrCallResponse`）。严禁偏轴歪斜或半边常黑！
- **物理软膜灯箱饱满面光铁律（严禁细丝窄缝！）**：`Q1..Q18` 每块仅 `7×5` 像素，`Z1..Z6` 每块仅 `7` 行像素，它们是**匀光软膜灯箱**而非高分显示屏！**绝对禁止**在已点亮灯块内抠出 `width < 0.35` 的细丝/眼线（如 `smoothstep(0.04, 0.18, abs(y - ridge))`，会导致面板 85% 面积黑死被 `IDLE_DARK` 打回）！每块被启用的 `Q` 面板或 `Z` 主梁必须使用 `panelSoftbox(blk.localUV, 0.12)` 或宽阔渐变饱满填满该块 **65%–100%** 面积！
- **遵循 `progression_stage` (`1..10`) 克制与爆发**：`Stage 1..2`（前奏/间奏第一句）通过**减少参与灯块数量**（例如整梁饱满点亮 `Z3+Z4` + 饱满点亮 `Q2..Q8/Q17..Q11`，外圈 `Z1,Z6,L_WING,R_WING` 压暗到 `0.015`）来留白，**绝不要把已启用的灯块抠成细线**。在只有钢琴的乐句中，中央天花可以跟随钢琴和弦展开，背面墙用延迟的钢琴回声衔接。`Stage 8..10` 全厅爆发，`Stage 9..10` Drop 中 `W = pow(clamp(max(zKickWave(blk.gridRow), u_stemKick), 0.0, 1.0), 1.45) * (0.55 + 0.40 * u_isUltimateClimax) * crestMask`。
- **RGBW 第 4 分量红线**：返回值 `vec4(R, G, B, W)` 的第 4 分量是**独立白光通道 `W`（不是透明度 Alpha！）**。常规彩光及暗底**必须返回 `vec4(rgb, 0.0)`**，绝对禁止写 `return vec4(rgb, 1.0);`（否则全厅会变 100% 惨白死亮）！仅在 Drop 重拍波峰处设置 `W > 0.0`。
- 禁止手动 `pow(color, 2.2/2.4)` 压黑；所有 float 常量必须带 `.0`。"""

    user_req = build_programmer_context_bundle(payload)
    acoustic_meta = payload.get("acoustic") or {}
    audio_attachments = get_membrane_audio_attachments(
        payload.get("output_dir"),
        acoustic_meta.get("duration_sec"),
        section,
    )

    prog = invoke_structured(
        model_name=MODEL_PROGRAMMER,
        schema=GeneratedSectionProgram,
        system_prompt=MEMBRANE_RULE + sys_prompt,
        user_content=json.dumps(user_req, ensure_ascii=False, indent=2),
        temperature=0.30 if not prev_error else 0.15,
        timeout=420,
        section_id=sid,
        audio_attachments=audio_attachments,
    )
    prog.section_id = sid
    prog.ceiling_glsl = _strip_code_fences(prog.ceiling_glsl)
    prog.front_wall_glsl = _strip_code_fences(prog.front_wall_glsl)
    prog.rear_wall_glsl = _strip_code_fences(prog.rear_wall_glsl)
    prog.cove_aux_glsl = _strip_code_fences(prog.cove_aux_glsl)
    prog.membrane_glsl_body = assemble_surface_glsl(
        prog.ceiling_glsl, prog.front_wall_glsl, prog.rear_wall_glsl, prog.cove_aux_glsl
    )
    prog.attempt = attempt
    prog.compile_ok = False
    prog.compile_error = ""

    return {
        "section_programs": {sid: prog.model_dump()},
        "logs": [
            f"[SectionProgrammer] Generated 4-surface Center-Symmetric GLSL for '{sid}' "
            f"(attempt {attempt}, model={MODEL_PROGRAMMER}, audio_clips={len(audio_attachments)})"
        ],
    }
