# UMX-AI-Show-Studio — Agent 快速入口 (`AGENTS.md`)

> 完整技术架构、模块索引与部署命令请阅读同目录 [README.md](./README.md)；全工作区拓扑、历史升级与跨设备红线请阅读上级 [../AGENTS.md](../AGENTS.md)。

## 1. 必守红线
- **严禁泄露密钥**：不得读取/打印 CT 142 `/etc/default/umx-ai-show-studio` 原始值、本机 `/Users/apple/.config/codex/pve-umx.env` 或 `~/.ssh/*` 私钥。
- **CT 142 (`ssh pve-142-ai-gpu-lxc`)**：只能重启 `umx-ai-show-studio.service`（`:8095`），**严禁重启 `umx-litellm`（`:4000`）与 `umx-litellm-db`**。
- **Windows 中控机 (`ssh UMX@192.168.1.35`)**：只能维护 `C:\UmxLiveShowAgent\UmxLiveShowAgent.exe`（`:8096`，计划任务 `UmxLiveShowAgent`），**未经授权严禁触碰 `:8338` 控制台或 `MADRIX`（`:80`）**。
- **审美偏好**：用户已明确允许**分区撞色（contrasting colors）**，不要强制限制 Shader 为单色系。

## 2. 关键技术事实（切勿走弯路）
- **模型与推理**：默认全部使用 `gpt-6.3-astra` + `reasoning={"effort": "max"}`（CT 142 网关不支持 `persistent` 与 `{"type":"clock"}`，`max` 为当前最高合法档位）。
- **原生双音频**：仅 OpenAI Responses API (`/v1/responses`) 支持 `{"type":"input_audio","audio_url":"data:audio/mpeg;base64,..."}`；实现在 `src/umx_show_studio/llm_utils.py` 与 `src/umx_show_studio/context_bundle.py`。
- **代码同步**：本地 `/Users/apple/Downloads/展厅灯光系统/UMX-AI-Show-Studio` 与 CT 142 `/opt/umx-ai-show-studio` 当前完全同步；任何修改需 `rsync` 到 CT 142 并重启 `umx-ai-show-studio.service`；修改 `tools/UmxLiveShowAgent.cs` 需 `scp` 到 `192.168.1.35` 并用 `.NET 4.x csc.exe` 重编译后重启计划任务 `UmxLiveShowAgent`。

## 3. 当前交接状态（2026-12-15）
- **服务状态**：CT 142 `:8095`、`:4000` 与 Windows `:8096`、`:22` 全部在线健康。
- **活跃任务**：真机软膜亮度与 RGBW 色彩校准。抓包已排除 Art-Net 并发丢包，根因锁定为：
  1. 默认 `Gamma = 2.2` + `Brightness = 60%` 导致压暗与色相漂移；
  2. `W` 独立白光芯片被 `glsl_lib.py:494` 等门控锁死为 `0`；
  3. 段落占空比偏低。
- **下一步**：用户正在 Web UI 实测 `Brightness = 100%` + `LED GAMMA = 1.0`，待其反馈后按 [README.md](./README.md#6-当前活跃议题真机亮度与-rgbw-色彩校准2026-12-15-取证) 落地默认值调整、MADRIX 线协议微对齐及 RGBW `W` 通道释放。
