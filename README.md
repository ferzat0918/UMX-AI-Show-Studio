# UMX-AI-Show-Studio — 技术架构与运维手册

> **版本状态**：2026-12-15（已全面升级至 `gpt-6.3-astra` + `reasoning={"effort":"max"}` + OpenAI Responses API 原生双音频多模态 + 全量上游上下文打包）  
> **生产部署**：CT 142 `ai-gpu-lxc`（`http://192.168.1.223:8095`）+ Windows 中控机 Live Agent（`http://192.168.1.35:8096`）  
> **物理目标**：UMX 展厅软膜天花 3D 灯光矩阵（`160 × 264`，`29` 个原子逻辑板块，`4,459` 颗 RGBW 灯珠，`40` 个 Art-Net wire universes，控制器 `H807SA @ 10.1.1.10:6454`）

---

## 1. 系统架构与 8 节点 LangGraph 流水线

系统接收一首音频文件（MP3/WAV 等），通过 8 节点 LangGraph 状态机自动完成音频解构、文化背景调研、宏观视觉总谱编排、分段落并行 GLSL 编程、真实 GPU 离屏光学仿真与审美评审，最终打包生成可直接用于 Web 3D 预览和展厅软膜真机 Art-Net 推流的灯光秀。

```text
音频上传 (FastAPI :8095)
  │
  ▼
[1] acoustic_mir          (nodes/acoustic_analyzer.py)
    └─ 60fps 4-stem 分离与声学特征 -> features_60fps.npz、节拍/BPM/段落切分
  │
  ▼
[2] identify_and_lyrics   (nodes/identity_and_lyrics.py)
    └─ 曲目识别 + 带时间戳歌词提取
  │
  ▼
[3] web_music_researcher  (nodes/music_researcher.py)
    └─ gpt-6.3-astra (max) + 整曲原生音频 -> 10 字段 cultural_dossier
  │
  ▼
[4] master_director       (nodes/master_director.py)
    └─ gpt-6.3-astra (max) + 整曲原生音频 + 29 块拓扑 -> master_visual_score（全曲总谱与段间契约）
  │
  ▼  (LangGraph Send 并发分发各段落)
[5] program_section       (nodes/section_programmer.py)
    └─ gpt-6.3-astra (max) + 双音频(整曲 + 本段切片) + 12 键完整上游上下文包
       -> 生成 4-surface GLSL Shader（主软膜 RGB + 白光 W / 物理扩散）
  │
  ▼
[6] compile_and_simulate  (nodes/compiler_and_critic.py + renderer.py)
    └─ Radeon 8060S headless ModernGL EGL 编译 + 60fps 物理软膜扩散光学仿真
       (编译失败 -> 自动回退 program_section 修复)
  │
  ▼
[7] aesthetic_critic      (nodes/compiler_and_critic.py)
    └─ gpt-6.3-astra (max) + 渲染光学指标/预览评估
       (未达标且未超重试上限 -> 带 previous_optical_metrics & previous_glsl_attempt 回退重试)
  │
  ▼
[8] package_show          (nodes/packager.py)
    └─ 拼接全曲 60fps 软膜视频 (`membrane_160x264_60fps.mp4`)、导演预览视频、
       Art-Net 推流元数据与 `show_manifest.json`
```

---

## 2. 物理空间与软膜拓扑（`context/`）

- **矩阵尺寸**：`160 × 264`（像素映射提取自 `data/samples/展厅.msz`，脚本见 `tools/extract_msz_topology.py`）。
- **29 个原子板块**：
  - `Q1..Q18`（18 块核心天花软膜）
  - `Z1..Z6`（6 块柱/中轴软膜）
  - `d1`, `d2`（2 块顶部/局部板块）
  - `后`（`#32` 后部软膜）
  - `L_WING`, `R_WING`（左右翼软膜）
- **灯珠与协议**：`4,459` 颗 `!generic RGBW light`（每颗 4 通道 `R, G, B, W`，`dmx_offset % 4 == 0`），分布在 `40` 个 Art-Net wire universes（`3,6,9,12,13,15,16,18..23,27,30,33,48..71`），直连控制器 `H807SA`（`10.1.1.10:6454`）。
- **关键上下文资产**：
  - `context/artnet_patch.json`：40 个 Universe 与 4,459 灯珠精确映射表。
  - `context/spatial_topology.json` & `context/block_id_mask.png`：29 块空间坐标与像素掩码。
  - `context/panel_diffusion_lut.npz`：软膜漫反射光学查找表。
  - `context/optical_and_stagecraft_rules.md`：舞台光学与编排硬约束规则。

---

## 3. 代码模块索引

| 文件 | 职责说明 |
|---|---|
| `src/umx_show_studio/config.py` | 全局模型、推理强度、原生音频参数与路径配置（默认 `gpt-6.3-astra`、`REASONING_EFFORT="max"`、`ENABLE_NATIVE_AUDIO_CONTEXT="1"`、`AUDIO_SAMPLE_RATE=24000`、`AUDIO_FULL_BITRATE="64k"`、`AUDIO_SLICE_BITRATE="96k"`） |
| `src/umx_show_studio/llm_utils.py` | OpenAI **Responses API (`/v1/responses`)** 统一封装：支持 `reasoning={"effort": "max"}`、原生音频 `{"type":"input_audio","audio_url":"data:audio/mpeg;base64,..."}`、Structured Function Calling (`tools` + `tool_choice`)，以及同模型 JSON 降级与去音频纯文本降级链（`gpt-6.2-astra` → `umx-agent-chat`） |
| `src/umx_show_studio/context_bundle.py` | 线程安全 FFmpeg MP3 缓存（`_llm_audio_cache/`）、整曲/段落双音频打包（`get_full_track_audio_attachment`、`get_section_audio_attachments`）、60fps 4-stem 遥测与精确 `kick/snare` 偏移提取（`extract_section_npz_telemetry`）、精简 29 块拓扑加载与 12 键编程上下文组装（`build_programmer_context_bundle`） |
| `src/umx_show_studio/graph.py` | LangGraph 8 节点状态图组装与 `_dispatch_sections` 并行分发逻辑 |
| `src/umx_show_studio/state.py` | LangGraph `TypedDict` 状态定义 |
| `src/umx_show_studio/glsl_lib.py` | GLSL 公共库、Uniform 约定与软膜物理后处理（含白光 `W` 通道门控逻辑，约第 494 行） |
| `src/umx_show_studio/renderer.py` | Headless ModernGL EGL 渲染器与 `validate_membrane_shader` 编译/光学校验 |
| `src/umx_show_studio/api.py` | FastAPI 服务（`:8095`）：任务提交、SSE/轮询状态、历史任务查询、代理调用 Windows Live Agent（`/api/live/*`） |
| `src/umx_show_studio/nodes/*.py` | 8 个 LangGraph 节点具体实现 |
| `web/index.html`, `web/app.js`, `web/styles.css` | 导演控制台前端 UI（含实时亮度 / LED Gamma / 真机播放控制） |
| `tools/UmxLiveShowAgent.cs` | Windows 中控机单文件 C# 真机推流服务（`:8096`），通过内核 WFP `fwpuclnt.dll` 静默屏蔽 MADRIX 发往 `10.1.1.10:6454` 的流量，按 33.3fps 推送 40 Universe Art-Net 并通过 CoreAudio 同步播放音频 |
| `tools/extract_msz_topology.py` | 从 `展厅.msz` 提取 `artnet_patch.json` 与 `spatial_topology.json` 的离线工具 |

---

## 4. `gpt-6.3-astra` 推理与原生音频 API 关键事实

1. **为什么推理强度使用 `max` 而非 `persistent`**：
   - Codex 规范中的“持续（Persistent）”在 Responses API 需省略 `effort` 并携带 `reasoning.experimental.persistent.deadline="24h"` + `tools=[{"type":"clock"}]`。
   - CT 142 实测 `chatgpt/gpt-6.3-astra` OAuth 网关拒绝 `{"type":"clock"}`（`400 Unsupported tool type: clock`）及 `effort="persistent"`（`400 Invalid value`）。
   - 当前网关支持的最高合法档位为 **`max`**（`none | minimal | low | medium | high | xhigh | max`）。
2. **原生音频 Schema 铁律**：
   - 仅 `/v1/responses` + `gpt-6.3-astra` 支持原生音频，且必须使用平铺 `audio_url` Data URI：
     ```json
     {"type": "input_audio", "audio_url": "data:audio/mpeg;base64,<BASE64>"}
     ```
   - 切勿退回 `/v1/chat/completions` 或嵌套 `{data, format}` 对象。

---

## 5. 运维与部署工作流

### 5.1 环境变量（CT 142 `/etc/default/umx-ai-show-studio`，权限 `0600`）
> **严禁打印该文件中的 API Key！** 仅列关键非敏感配置键：
- `UMX_MODEL_RESEARCHER=gpt-6.3-astra`
- `UMX_MODEL_DIRECTOR=gpt-6.3-astra`
- `UMX_MODEL_PROGRAMMER=gpt-6.3-astra`
- `UMX_MODEL_CRITIC=gpt-6.3-astra`
- `UMX_REASONING_EFFORT=max`
- `UMX_ENABLE_NATIVE_AUDIO=1`
- `UMX_LIVE_AGENT_URL=http://192.168.1.35:8096`

### 5.2 同步代码到 CT 142 并重启服务
> **注意**：严禁重启 `umx-litellm`（`:4000`）或 `umx-litellm-db`！

```bash
# 1. 同步本地代码到 CT 142
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude 'data/jobs' \
  "/Users/apple/Downloads/展厅灯光系统/UMX-AI-Show-Studio/" \
  pve-142-ai-gpu-lxc:/opt/umx-ai-show-studio/

# 2. 仅重启 umx-ai-show-studio.service
ssh pve-142-ai-gpu-lxc "systemctl restart umx-ai-show-studio.service && systemctl is-active umx-ai-show-studio.service"

# 3. 健康检查（Web UI + 代理真机状态）
curl -sf http://192.168.1.223:8095/api/live/status
```

- **回滚点**：CT 142 保留了 2026-12-15 升级前快照 `/opt/umx-ai-show-studio/backups/astra-6.3-audio-20261215T052018Z/`（权限 `0700`）。

### 5.3 更新并重编译 Windows 中控机 `UmxLiveShowAgent.exe`（`192.168.1.35:8096`）
> **注意**：Windows OpenSSH 默认 shell 为 `cmd.exe`，执行 PowerShell 命令建议使用 `powershell.exe -NoProfile -EncodedCommand <UTF-16LE Base64>`。**切勿触碰 `:8338` 或 `MADRIX`。**

```bash
# 1. 上传最新 C# 源码
scp "/Users/apple/Downloads/展厅灯光系统/UMX-AI-Show-Studio/tools/UmxLiveShowAgent.cs" \
  UMX@192.168.1.35:C:/UmxLiveShowAgent/UmxLiveShowAgent.cs

# 2. 停止旧进程 -> 原生 .NET 4.x csc.exe 重编译 -> 通过计划任务拉起（保持交互式桌面与 HIGHEST 权限）
ssh UMX@192.168.1.35 "taskkill /F /IM UmxLiveShowAgent.exe 2>nul & C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /optimize+ /out:C:\UmxLiveShowAgent\UmxLiveShowAgent.exe C:\UmxLiveShowAgent\UmxLiveShowAgent.cs && schtasks /Run /TN UmxLiveShowAgent"

# 3. 验证 :8096 状态
curl -sf http://192.168.1.35:8096/status
```

---

## 6. 当前活跃议题：真机亮度与 RGBW 色彩校准（2026-12-15 取证）

1. **已排除 UDP 并发/丢包**：实测 `10.1.1.2` 抓包显示 MADRIX 与我们发送完全一致的 40 Universe 与 `dmxLen`，且 MADRIX 突发更快（`33–60 µs` vs 我们 `100 µs`）。
2. **三大真实根因**：
   - `Gamma = 2.2` + `Brightness = 60%` 默认压暗并扭曲 RGB 色相比例（MADRIX 近似线性 `Gamma = 1.0`, `Master = 100%`）。
   - `W` 独立白光灯芯被 `glsl_lib.py:494` 硬门控（`u_energyTier < 4.5 || maxRGB < 0.15`）及 prompt 规则锁死为 `0`，损失 >50% 光通量。
   - 中高能段平均点亮占空比（`z_mean ≈ 0.228`）低于 MADRIX 宽波段铺满效果。
3. **待办改造方向（等待用户手调 `Brightness=100%` + `Gamma=1.0` 反馈后落地）**：
   - 调整 `web/index.html` 与 `tools/UmxLiveShowAgent.cs` 默认 `Gamma` 与 `Brightness`。
   - 对齐 MADRIX 线协议细节：`_pkt[13] = (byte)(wu & 3)` 与每帧双发 `ArtSync (0x5200)`。
   - 在 `UmxLiveShowAgent.cs` 或 `glsl_lib.py` 中合理释放 RGBW 的独立 `W` 通道。
   - **保留分区撞色自由度**（用户明确确认撞色是可以的）。
