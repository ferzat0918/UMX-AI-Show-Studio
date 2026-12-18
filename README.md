[![UMX AI Show Studio · 29 块灯膜，4,459 颗 RGBW 灯珠，20 盏固定筒灯](docs/images/show-studio.svg)](context/topology_map_preview.png)

# UMX 展厅灯光编程工作台

**[仅限非商业使用 · Noncommercial use only](LICENSE)**<br>
原版和改版均禁止商用，包括商业展厅、收费演出、客户交付和付费服务。非商业分享须附上完整许可并注明修改。

上传一首歌，AI 会为展厅的 **29 块灯膜和 20 盏固定筒灯** 编写一套贯穿全曲的灯光程序。你可以听着原曲看预览，停在任意一拍，逐灯查看颜色和亮度，也可以直接阅读整场演出的 GLSL 源码。

[整曲编程](docs/whole-song.md)  ·   [灯膜布置](context/topology_map_preview.png)  ·   [现场播放](docs/xschedule.md)  ·   [开发运维](docs/operations.md)

## 从一首歌到一场灯光秀

一段八拍的过门，可以这样编排。前四拍，中央天花随着贝斯的起伏，从前向后逐渐亮起。第五拍，军鼓一响，两翼换成对比色。最后一拍，灯膜渐暗，只留几盏筒灯接住钢琴的尾音。

灯膜与筒灯共用**同一条时间轴**。Studio 默认使用 GPT-6.3 Astra，结合整首伴奏和灯位布局，为每首歌设计配色、转场与留白。

1. **器乐分析**　系统分离人声与伴奏，提取节拍、和弦和乐器起音。灯光跟随器乐，预览保留原曲人声。
2. **整曲编程**　模型在同一次对话中按需查询 20 路器乐轨迹和 7 类音乐事件，完成全曲编排。即使跨过段落，光色和运动也可以自然延续。GPU 编译遇到错误时，诊断会送回原对话修正。
3. **逐帧渲染**　GPU 每秒计算 60 帧，为灯膜生成 RGBW 数据，为筒灯生成 RGB 和调光值。打包前，系统会核对两条轨道与音乐索引的帧数。

## 预览一首歌，细看一盏灯

打开[展厅内网工作台](http://192.168.1.223:8095/)，保留默认的「同时编排筒灯」，点击 **上传歌曲开始 AI 编排**。也可以选中已有工程，点击「从头重新编排」。新工程只沿用原始音频，旧版本会保留，方便对照。

渲染完成后，播放预览，展开 **固定筒灯 · 逐灯查看**。点选灯号，拖动色条定位到想看的那一拍，再用「上一帧」和「下一帧」检查亮灯时机。

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/downlight-inspector-mobile.png">
  <img src="docs/images/downlight-inspector.png" alt="逐灯查看界面，选中 13 号筒灯，显示整曲色条和第 2131 帧的颜色与调光值" width="100%">
</picture>

*离线示例轨道 · 35.500 秒*　此时 13 号灯的 RGB 为 `214, 252, 34`，调光为 **36%**。四排五列按 Titan 控台排列，现场位置以[逐灯核对记录](reports/zt-observations.json)为准。

## 预览、验算与现场播放

> [!IMPORTANT]
> 只想检查筒灯时，点 **校验筒灯轨道**。如果选择「跟随播放 · 仅验算」再点击现场播放，**展厅灯膜和音乐会启动**，仅筒灯处于验算模式。

| 工作台操作 | 现场灯膜与音乐 | 固定筒灯 |
| --- | --- | --- |
| 编排或预览 | 不启动 | 浏览器预览 |
| 校验筒灯轨道 | 不启动 | 逐帧验算 |
| 现场播放 · 不联动 | 同步播放 | 默认关闭 |
| 现场播放 · 仅验算 | 同步播放 | 跟随播放帧验算 |

现场默认由 **xSchedule** 同步音乐和灯膜。Windows 播放代理把 60 fps 的灯膜数据转换成每 30 毫秒一帧的 FSEQ，再通过 40 个 Art-Net 域输出，目标帧率约为 33.3 fps。筒灯使用独立轨道，实灯输出默认关闭，启用条件见 [Titan 现场验收](docs/titan.md)。

## 工程里有什么

渲染完成后，打开 `jobs/<工程编号>/output/`。工程清单 `show_manifest.json` 保存了整曲源码、渲染指标和文件索引。

- **导演预览**　`director_preview_60fps.mp4` 带原曲音轨，方便审看整场。
- **灯膜点阵**　`membrane_160x264_60fps.mp4` 用于检查 160 × 264 点阵上的灯光分布。
- **灯膜轨道**　`artnet_dmx_60fps.bin.gz` 保存 4,459 颗灯珠的 RGBW 帧数据，供现场播放代理读取。
- **筒灯轨道**　勾选筒灯时生成 `downlights_60fps.bin`，可在逐灯面板单独下载。

<details>
<summary><strong>开发者入口 · 离线自检与源码导航</strong></summary>

在仓库根目录使用 Python 3.11 或更高版本运行下面的检查。它只用标准库，核对筒灯编号、地址和现场记录，无需 GPU、模型密钥或现场设备。

```sh
python3 -B -m unittest discover -s tests -p 'test_downlight_patch.py'
```

| 想了解什么 | 从这里开始 |
| --- | --- |
| 新工程的七步流程 | [LangGraph 工作流](src/umx_show_studio/graph.py) · [整曲会话](src/umx_show_studio/nodes/whole_programmer.py) |
| 模型如何查乐器和灯位 | [器乐索引](src/umx_show_studio/music_index.py) · [整曲输入](src/umx_show_studio/whole_context.py) · [空间坐标](context/spatial_topology.json) |
| 一帧灯光如何生成 | [GLSL 接口](src/umx_show_studio/whole_shader.py) · [GPU 渲染](src/umx_show_studio/renderer.py) · [工程打包](src/umx_show_studio/nodes/packager.py) |
| 工作台与现场如何通信 | [Web 工作台](web/app.js) · [FastAPI](src/umx_show_studio/api.py) · [Windows 代理](tools/UmxLiveShowAgent.cs) · [筒灯网关](tools/titan_relay.py) |

完整运行环境见[开发与运维手册](docs/operations.md)。已有分段工程的进度与恢复方式见[历史分段流程](docs/streaming.md)。

</details>

<a name="6-当前活跃议题真机亮度与-rgbw-色彩校准2026-12-15-取证"></a>

[RGBW 校准记录](docs/operations.md#灯膜亮度与-rgbw-校准)　·　[筒灯核对表 PDF](output/pdf/筒灯实灯核对表.pdf)
