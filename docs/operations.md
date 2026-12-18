# Show Studio 开发与运维

[返回首页](../README.md) · [整曲编程](whole-song.md) · [xSchedule](xschedule.md) · [Titan](titan.md) · [历史工程](streaming.md)

本文描述仓库的默认配置和展厅部署方式。设备地址用于辨认各节点，在线状态以当次检查为准。

## 三个运行节点

| 节点 | 职责 | 何时参与 |
| --- | --- | --- |
| CT 142 · `192.168.1.223:8095` | FastAPI、LangGraph、模型会话、GPU 渲染和工程存储 | 从上传到预览 |
| Windows 中控 · `192.168.1.35:8096` | Live Agent 启动 xSchedule，同步音乐和灯膜，向 H807SA 发送 Art-Net | 现场播放 |
| CT 155 · `192.168.1.233:8097` | 筒灯网关，读取独立轨道、核对配接并接收播放时钟 | 单独校验或显式选择筒灯联动 |

**维护前先确认没有正在编排、准备、播放、暂停或交接的工程。** 保存待更新文件、工程状态及 SQLite 一致性备份。CT 142 只重启 `umx-ai-show-studio.service`，不要重启共享的 `umx-litellm` 或 `umx-litellm-db`。中控只维护自研 Live Agent，保留原控制台和 MADRIX。更新文档无需部署或重启。

## 运行环境

[pyproject.toml](../pyproject.toml) 声明 Python ≥ 3.11 和打包配置，尚未列出完整运行依赖。现有展厅环境使用 Python 3.12。仅执行 `pip install -e .` 不能配齐整套服务。

| 环节 | 需要准备 |
| --- | --- |
| API 与任务恢复 | FastAPI、Uvicorn、python-multipart、Pydantic、LangGraph 和 SQLite 检查点后端 |
| 分轨与分析 | FFmpeg、ffprobe、PyTorch、Demucs 的 `htdemucs` 权重、librosa、NumPy、SciPy、Mutagen |
| 识曲与资料 | HTTPX、Trafilatura。识曲、歌词和网页检索还可使用 ShazamIO、syncedlyrics、faster-whisper、duckduckgo_search |
| 编程与渲染 | OpenAI Python SDK、兼容 Responses 的模型网关、ModernGL、OpenGL 3.3、OpenCV、Pillow。展厅用 EGL 离屏渲染，FFmpeg 需支持 libx264 和 AAC |
| 浏览器与现场 | Web 工作台加载 WaveSurfer 7。网页回归用 Node.js 和 Playwright。现场播放另需 [Windows 运行文件](xschedule.md#运行文件) |

### 模型与路径

[config.py](../src/umx_show_studio/config.py) 读取进程环境。密钥仅由部署环境注入，不要写进仓库、终端输出或截图。原始音频、分轨、模型权重、检查点和生成的节目也不随仓库分发。

| 配置 | 默认行为 |
| --- | --- |
| `UMX_SHOW_STUDIO_ROOT` | 使用仓库根目录。读取 `context/` 与 `web/`，写入 `jobs/` 和 `data/langgraph_checkpoints.sqlite` |
| `LITELLM_BASE_URL`、`LITELLM_API_KEY` | 网关默认地址为 `http://127.0.0.1:4000/v1`，密钥需另行配置 |
| `UMX_MODEL_PROGRAMMER`、`UMX_REASONING_EFFORT` | 默认 `gpt-6.3-astra` 和 `max`。工程在首轮确定模型和推理档位 |
| `UMX_ENABLE_NATIVE_AUDIO` | 默认开启。设置为 `0` 时仅依据器乐数据编程。开启时，伴奏转码失败会中止请求 |
| `UMX_LIVE_AGENT_URL`、`UMX_STUDIO_LAN_URL` | 前者供 Studio 访问 Windows 代理，后者供代理下载 Studio 的节目文件 |

新工程调用 [invoke_program](../src/umx_show_studio/llm_utils.py)，使用流式 Responses 和 `store=false`。伴奏以 `input_audio` 的 `audio_url` 数据 URI 传入。模型按需调用 `lookup_music`，会话保存在本地检查点。请求超限时保留原始资料并报告错误。旧版分段工程的双音频、总导演与审美评审逻辑见[历史分段流程](streaming.md)。

## 空间与轨道

封面依据 [Art-Net 配接表](../context/artnet_patch.json) 中的灯珠坐标和[板块边界](../context/spatial_topology.json)绘制。它把各个表面展开到同一张图上，颜色仅作示意。点击[标号图](../context/topology_map_preview.png)可查看具体位置。

| 面向 LED 屏时的区域 | 板块 | 灯珠 |
| --- | --- | ---: |
| 中央天花，从前向后 | Z1–Z6 | 1,974 |
| 屏幕上方和下方的正面墙 | 上排 Q1–Q9，下排 Q18–Q10 | 630 |
| 窗帘侧与落地窗侧的走廊 | L_WING、R_WING | 450 |
| 后墙 | 后，编号 32 | 720 |
| 前、后暗藏灯带 | d1、d2 | 685 |
| **合计** | **29 块** | **4,459** |

[拓扑提取工具](../tools/extract_msz_topology.py) 从现场工程生成配接表、空间坐标、[像素掩码](../context/block_id_mask.png)与[漫射查找表](../context/panel_diffusion_lut.npz)。这些文件要配套使用。仓库已包含生成结果，查看和测试现有布局无需原始 MSZ 文件。

- **灯膜**　`renderShow` 为每颗灯珠返回 RGB，`setWhite` 单独控制白光。渲染器将 160 × 264 矩阵中的有效点映射到 40 个 Art-Net 域。现场目标为 `10.1.1.10:6454`。
- **筒灯**　`renderDownlight` 返回 RGB 和独立调光值。四排五列来自 [Titan 控台](../context/downlights_zt.json)。[现场位置记录](../reports/zt-observations.json)单独维护，目前只记录了 13 号。轨道不写入灯膜的 FSEQ。
- **同步**　[打包器](../src/umx_show_studio/nodes/packager.py)核对帧数后写入工程清单。启用跟随验算时，[播放时钟](../tools/DownlightClock.cs)依据 Windows 实际输出的帧号驱动筒灯网关。校验成功仍需单独完成[实灯验收](titan.md#现场验收前保持关闭)。

## 本地检查

只核对配接和位置记录时，在仓库根目录执行以下命令。测试不访问网络或设备。

```sh
python3 -B -m unittest discover -s tests -p 'test_downlight_patch.py'
```

在已配齐运行依赖的隔离测试环境中，可以继续执行完整回归。网页测试拦截请求，使用模拟工程。若使用系统安装的 Chromium，可用 `CHROME_BIN` 指定可执行文件。

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
node tests/program_progress.cjs
node tests/downlights.cjs
node tests/live_controls.cjs
node tests/titan_controls.cjs
```

需要调试服务时，使用独立的工程目录和隔离网络，保留该目录下的 `web/` 与 `context/`。工作台会查询播放器和网关状态，启动时还会恢复明确标记的工程。不要直接复用生产检查点。

```sh
PYTHONPATH=src python3 -m uvicorn umx_show_studio.api:app --host 127.0.0.1 --port 8095 --workers 1
```

另开终端运行 `curl -fsS http://127.0.0.1:8095/health`。返回的 `ok` 和 `jobs_count` 只反映 Studio 服务。验证整曲流程时，另查工程的 `pipeline` 是否为 `whole_song_v1`，再核对有声预览的首尾、轨道帧数和清单。

## 维护现有安装

### CT 142 · Studio

在仓库根目录预演文件同步。下列命令只列出差异。确认维护窗口、备份和变更清单后，再去掉 `--dry-run` 同步需要发布的目录。涉及配接变更时，单独核对受影响的工程与网关。

```sh
rsync -av --dry-run --relative --exclude '__pycache__/' --exclude '*.pyc' \
  src/umx_show_studio/ web/ context/ \
  pve-142-ai-gpu-lxc:/opt/umx-ai-show-studio/
```

同步后仅重启 Studio，先检查服务，再按需要读取播放器状态。

```sh
ssh pve-142-ai-gpu-lxc 'systemctl restart umx-ai-show-studio.service && systemctl is-active umx-ai-show-studio.service'
curl -fsS http://192.168.1.223:8095/health
curl -fsS http://192.168.1.223:8095/api/live/status
```

工程恢复只处理已核实的单个检查点，步骤见[部署和恢复](streaming.md#部署和恢复)。回退前确认本次备份可用。2026-12-15 的历史快照名为 `astra-6.3-audio-20261215T052018Z`，早于整曲和筒灯改造。

### Windows · Live Agent

[构建脚本](../tools/Build-LiveAgent.ps1) 同时编译 `UmxLiveShowAgent.cs`、`XSchedule.cs` 和 `DownlightClock.cs`。在 Windows 上将同一版本的三个文件和脚本放在同一目录，从其上级目录使用 PowerShell 构建到独立暂存目录。

```powershell
.\tools\Build-LiveAgent.ps1 -OutputDirectory .\staging\LiveAgent
```

核对产物 SHA-256，并按 [xSchedule 验证步骤](xschedule.md#验证)完成离线测试。只在中控空闲且已有备份时替换自研代理并重启其计划任务。若 Studio 和代理的启动校验协议同时有变更，回退时应恢复匹配版本。CT 155 的独立网关按 [Titan 维护说明](titan.md#复查和维护)处理。

## 灯膜亮度与 RGBW 校准

2026-12-15 的取样中，旧播放器使用 60% 亮度与 Gamma 2.2，暗部和中间色被明显压低。对比的两路 Art-Net 报文覆盖相同的 40 个域，DMX 长度一致。这个结论只适用于当次取样。

目前 [Web 控件](../web/index.html)与 [Live Agent](../tools/UmxLiveShowAgent.cs)的初始亮度为 **100%**，Gamma 为 **1.0**。播放期间以代理回读为准。检查偏色时，先对齐同一工程、同一秒点和同一板块，再分别核对 RGB 比例、W 通道和点亮面积。整曲程序的白光由 [setWhite](../src/umx_show_studio/whole_shader.py) 显式控制，旧分段着色器的白光限制不适用于新工程。分区撞色属于允许的编排选择。
