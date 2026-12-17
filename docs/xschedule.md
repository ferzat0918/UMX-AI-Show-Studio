# 现场灯膜播放器

Show Studio 默认用 xSchedule 2026.09 同步播放音频和 FSEQ。需要对照时，停止当前演出，在「现场播放」选择「原直推 · 备用」，再点击播放。故障时不会自动换播放器或重播。音量、静音、亮度、Gamma 都有独立控制，面板不会在播放时把初始值写回中控机。只有 xSchedule 支持[固定筒灯跟随](titan.md)，每次播放默认不联动。

## 输出和交接

1. Studio 核对节目和当前播放状态，把音频、灯光文件地址和 SHA-256 交给 Windows 代理。准备期间点击停止会取消这次启动。旧请求不能覆盖较新的停止操作。
2. 代理校验缓存，把 60 fps RGBW 数据按每 30 ms 一帧线性插值成无压缩 FSEQ v2。原始文件、预览和编程结果保持不变。每分钟约新增 36 MB 本地缓存。帧头后的 17,836 个有效通道对应 4,459 颗灯珠，末尾 12 字节仅用于校验帧号。
3. 每次开播单独启动 xSchedule，使用隔离的配置目录和仅针对该程序路径及临时 TCP 端口的动态本机访问限制。音频和 FSEQ 共用播放进度。DDP 仅发往 127.0.0.1 的 UDP 4048。播放器在内部静音预热，收到完整、校验通过且时间线已前进的帧后，将灯光和音频定位到指定起点再交接。准备耗时包括下载、校验、转换和播放器启动。
4. Windows 代理沿用原有 40 个 Art-Net 域的地址、实际长度、灯光校正与 ArtSync。遇到音频取样导致的相邻帧重复和跨帧，只在与播放器相差一帧以内时，按帧号读回对应的 FSEQ 原图。没有完整输入时不会自行推进。30 ms 是当前输出目标，尚未测定控制器的最高刷新率。
5. 播放中可以暂停、继续或跳到同一工程的预览秒点。暂停中跳转会刷新定格画面。停止、自然播完、播放器掉线或时间线持续停滞时，代理结束托管子进程并释放灯膜控制。现场的 MADRIX 工程和场景保持原样。

## 运行文件

中控机的 UmxLiveShowAgent 任务按需启动原目录下的代理。2026 年 12 月 17 日恢复的任务使用交互式账户和最高权限，未设自动触发器。编译需要同时包含 `tools/UmxLiveShowAgent.cs`、`tools/XSchedule.cs` 和 `tools/DownlightClock.cs`。将官方 [xSchedule 2026.09 Windows 发布版](https://github.com/xLightsSequencer/xSchedule/releases/tag/2026.09) 的运行文件放在代理程序旁的 xSchedule\2026.09 目录，保留同版 DLL、controllers 和许可证。不要覆盖 MADRIX 或替换系统运行库。

| 文件 | 已核对的 SHA-256 |
| --- | --- |
| xSchedule_2026_09.exe | 004320331a711286078811216677a666a6f71717fde8aa68fa0e4527c0a4eb1d |
| xSchedule.exe | b6d65f289e62b211afc643f544e864ef071fc6ec92e2b71ce013fd1715974f8d |

生产编译使用 Windows PowerShell 运行 tools\Build-LiveAgent.ps1 并指定 OutputDirectory 为暂存目录。也可直接使用 Framework64 的 csc.exe，参数与脚本相同。仅在中控机空闲且完成备份后替换自研代理并重启其计划任务。同步 Studio 后仅重启 umx-ai-show-studio.service。旧版代理与新版 Studio 的启动校验不同，若整版回滚请同时恢复两端。

## 验证

- API 测试使用 python -m unittest discover -s tests -v。前端测试使用装有 Playwright 的 Node 运行 node tests/live_controls.cjs，所有页面请求均由测试拦截。
- 在独立目录用 Build-LiveAgent.ps1 的 OfflineTests 开关编译 XScheduleSmoke.exe。目录中需要同样的 xSchedule\2026.09 运行文件。将灯光压缩文件复制到测试目录，测试会在它旁边生成 FSEQ。不要指向生产缓存。
- XScheduleSmoke.exe 无参数时检查转换和坏包处理，单独使用 --rgbw 检查四通道校正。提供灯光文件路径及模式时，--loopback 检查 DDP，--engine 核对 Art-Net 并测试暂停与跳转，--api 验证 HTTP 和并发取消，--offset 检查指定起点，--full 跑完整序列，后面可跟 44.1 kHz 音频的采样帧数。--end、--cancel、--fault 分别检查自然结束、取消和异常退出。测试版强制使用静音 WAV、SDL 模拟音频和本机 UDP 56456，禁用现场交接、旧版音频、系统音量写入和节目下载。
- 通过 /api/live/status 检查 engine、preparing、playing、paused、madrix_paused 和 last_error。artnet_fps 是代理的实际发送速率。corrected_frames 统计从 FSEQ 恢复的画面，skipped_frames 和 repeated_frames 统计恢复后播出的跳帧和重复帧，rejected_packets 统计丢弃的异常 DDP 数据。发送统计无法证明灯具实际显示或音响延时，仍需现场验收。
