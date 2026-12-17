const WHOLE_SONG = "whole_song_v1";
const SONG_STEPS = [
  ["acoustic_mir", "1. 器乐分析"],
  ["identify_and_lyrics", "2. 识曲与歌词"],
  ["collect_references", "3. 检索乐评"],
  ["prepare_context", "4. 汇集整曲资料"],
  ["program_show", "5. AI 整曲编程"],
  ["compile_show", "6. GPU 编译"],
  ["package_show", "7. 渲染与打包"],
];
const LEGACY_STEPS = [
  ["acoustic_mir", "1. 四轨声学拆解"],
  ["identify_and_lyrics", "2. 识曲与逐字歌词"],
  ["web_music_researcher", "3. 检索与音乐研究"],
  ["master_director", "4. 总导演编排"],
  ["program_section", "5. 逐段编程"],
  ["compile_and_simulate", "6. GPU 编译仿真"],
  ["aesthetic_critic", "7. 审美质检闭环"],
  ["package_show", "8. 60fps 打包"],
];

const ROLE_COLORS = {
  intro: "rgba(0, 212, 255, 0.22)",
  verse: "rgba(96, 165, 250, 0.22)",
  pre_chorus: "rgba(167, 139, 250, 0.28)",
  buildup_riser: "rgba(255, 184, 0, 0.32)",
  pre_drop_silence: "rgba(255, 68, 68, 0.45)",
  drop_chorus: "rgba(218, 252, 8, 0.34)",
  breakdown: "rgba(48, 224, 150, 0.22)",
  bridge: "rgba(114, 1, 255, 0.28)",
  outro: "rgba(148, 163, 184, 0.20)",
};

let activeJobId = null;
let eventSource = null;
let wavesurfer = null;
let currentManifest = null;
let progressSnapshot = null;
let disconnected = false;
function stepList(job) {
  return job.pipeline === WHOLE_SONG ? SONG_STEPS : LEGACY_STEPS;
}
function stepLabel(job) {
  return stepList(job).find(([id]) => id === job.current_node)?.[1].slice(3);
}
const PHASE_LABEL = {
  waiting: "等待模型响应", processing: "模型处理中", reasoning: "正在推理",
  generating: "正在生成", validating: "正在校验", lookup: "查询器乐数据", interrupted: "本次请求中断",
};

function jobMeta(job) {
  if (job.status === "interrupted") return "已中断 · " + (stepLabel(job) || "未完成");
  if (job.status === "completed" && job.artifacts?.downlight_stream_url) return "已完成 · 灯膜 + 筒灯";
  if (job.status === "completed") return job.pipeline === WHOLE_SONG ? "已完成 · 整曲" : "已完成";
  return [job.status.toUpperCase(), stepLabel(job)].filter(Boolean).join(" · ");
}

async function refreshJobs() {
  const res = await fetch("/api/jobs");
  const data = await res.json();
  const list = document.getElementById("jobList");
  list.innerHTML = "";
  for (const j of data.jobs || []) {
    const el = document.createElement("div");
    el.className = "job-item" + (j.job_id === activeJobId ? " active" : "");
    el.dataset.jobId = j.job_id;
    const name = document.createElement("div");
    name.className = "jname";
    name.textContent = j.filename || j.job_id;
    const meta = document.createElement("div");
    meta.className = "jmeta";
    meta.textContent = jobMeta(j);
    el.append(name, meta);
    el.onclick = () => selectJob(j.job_id);
    list.appendChild(el);
  }
  if (!activeJobId && data.jobs && data.jobs.length > 0) {
    const linked = new URLSearchParams(location.search).get("job");
    selectJob(data.jobs.find(job => job.job_id === linked)?.job_id || data.jobs[0].job_id);
  }
}

async function selectJob(jobId) {
  activeJobId = jobId;
  const selected = new URL(location.href);
  selected.searchParams.set("job", jobId);
  history.replaceState(null, "", selected);
  progressSnapshot = null;
  disconnected = false;
  document.getElementById("jobProgress").classList.add("hidden");
  currentManifest = null;
  resetDownlights();
  document.getElementById("previewVideo").pause();
  document.getElementById("studioBody").classList.add("hidden");
  document.getElementById("reprogram").classList.add("hidden");
  renderLiveControls();
  if (eventSource) { eventSource.close(); eventSource = null; }
  const res = await fetch(`/api/jobs/${jobId}`);
  const job = await res.json();
  if (jobId !== activeJobId) return;
  renderJobStatus(job);
  if (job.manifest) {
    renderManifest(job.manifest);
  } else {
    document.getElementById("studioBody").classList.add("hidden");
  }
  if (job.status === "queued" || job.status === "running") {
    const source = new EventSource(`/api/jobs/${jobId}/events`);
    eventSource = source;
    source.onerror = () => {
      if (eventSource !== source) return;
      disconnected = true;
      renderProgress();
    };
    source.onmessage = async (ev) => {
      if (eventSource !== source || activeJobId !== jobId) return;
      disconnected = false;
      const upd = JSON.parse(ev.data);
      renderJobStatus(upd);
      if (upd.status === "completed") {
        source.close();
        eventSource = null;
        const full = await (await fetch(`/api/jobs/${jobId}`)).json();
        if (jobId === activeJobId && full.manifest) renderManifest(full.manifest);
        refreshJobs();
      } else if (upd.status !== "running" && upd.status !== "queued") {
        source.close();
        eventSource = null;
        refreshJobs();
      }
    };
  }
  refreshJobs();
}

function renderProgress() {
  if (!progressSnapshot) return;
  const { job, received } = progressSnapshot;
  const progress = job.progress;
  const now = (job.server_time || received / 1000) + (Date.now() - received) / 1000;
  const elapsed = start => Math.max(0, Math.floor(now - start));
  const calls = Object.values(progress?.calls || {});
  const node = job.current_node;
  const title = stepLabel(job) || "等待编排";
  const label = node === "program_section" && progress?.sections_total
    ? `${title} · 本轮完成 ${progress.sections_done} / ${progress.sections_total} 段`
    : node === "web_music_researcher" ? (calls.length ? "AI 整理曲风与情绪分析" : "检索歌曲资料") : title;
  const whole = job.pipeline === WHOLE_SONG;
  const context = job.context_info;
  const summary = [];
  if (whole && context) {
    summary.push(context.has_audio ? "完整伴奏" : "器乐数据", context.tracks + (context.indexed ? " 路器乐索引" : " 路轨迹"),
      context.blocks + " 块灯膜");
    if (context.downlights) summary.push(context.downlights + " 盏固定筒灯");
    summary.push(context.markers + " 个声学参考标记");
    if (context.indexed) {
      summary.push("按需查询 " + context.lookups + " 次");
      if (context.lookup_errors) summary.push("查询参数需修正 " + context.lookup_errors + " 次");
    }
    if (Number.isFinite(context.input_tokens)) {
      summary.push("上一轮输入 " + context.input_tokens.toLocaleString("zh-CN") + " tokens");
    } else if (context.text_chars) {
      summary.push((context.indexed ? "首轮文本 " : "资料文本 ") + context.text_chars.toLocaleString("zh-CN") + " 字符");
    }
  }
  document.getElementById("contextSummary").textContent = summary.join("  ·  ");
  const heading = document.getElementById("progressTitle");
  let caption = label;
  if (node === "program_show") caption += " · 同一对话" + (job.repairs ? " · 编译修正 " + job.repairs + " 次" : "");
  if (whole && node === "package_show" && progress?.frames_total) {
    caption += progress.frames_done === progress.frames_total
      ? " · 正在编码视频"
      : " · 已渲染 " + progress.frames_done.toLocaleString("zh-CN") + " / " + progress.frames_total.toLocaleString("zh-CN") + " 帧";
  }
  if (heading.textContent !== caption) heading.textContent = caption;
  const timing = [];
  if (progress) timing.push(`本步 ${fmtMMSS(elapsed(progress.started_at))}`);
  if (job.created_at) timing.push(`总用时 ${fmtMMSS(elapsed(Date.parse(job.created_at) / 1000))}`);
  if (!whole) timing.push(`本步重试 ${progress?.retries || 0} 次`);
  document.getElementById("progressTiming").textContent = timing.join("  ·  ");

  const list = document.getElementById("modelCalls");
  const rows = calls.map(call => {
    const row = document.createElement("div");
    row.className = "model-call";
    const model = document.createElement("span");
    model.className = "call-model";
    model.textContent = [call.section_id, call.model, call.effort].filter(Boolean).join(" · ");
    const phase = document.createElement("span");
    phase.className = "call-phase";
    phase.textContent = PHASE_LABEL[call.phase] || "模型处理中";
    const info = document.createElement("span");
    const age = call.last_event_at ? elapsed(call.last_event_at) : null;
    const time = fmtMMSS(elapsed(call.started_at));
    const details = [
      call.turn ? `第 ${call.turn} 轮` : `第 ${call.attempt} 次请求`,
      call.deadline_sec ? `${time} / ${fmtMMSS(call.deadline_sec)}` : time,
    ];
    if (call.output_chars) details.push(`已接收 ${call.output_chars.toLocaleString("zh-CN")} 字符`);
    else if (call.events) details.push(`已接收 ${call.events} 个事件`);
    if (age !== null) details.push(age <= 2 ? "刚收到数据" : `${fmtMMSS(age)} 前收到数据`);
    info.textContent = details.join(" · ");
    row.append(model, phase, info);
    if (call.reason) {
      const message = document.createElement("span");
      message.className = "retry-reason";
      message.textContent = (call.phase === "interrupted" ? "本次" : "上次") + call.reason;
      row.appendChild(message);
    }
    return row;
  });
  list.replaceChildren(...rows);
  document.getElementById("progressNotice").textContent = disconnected
    ? "进度连接已断开，正在重连。以上为最近一次收到的状态。" : "";
}

setInterval(() => { if (progressSnapshot && !disconnected) renderProgress(); }, 1000);

function renderJobStatus(job) {
  document.getElementById("pipelineBanner").classList.remove("hidden");
  document.getElementById("jobTitle").textContent = `${job.filename || job.job_id}  (${job.job_id})`;
  const badge = document.getElementById("jobBadge");
  const running = ["queued", "running"].includes(job.status);
  document.getElementById("reprogram").classList.toggle("hidden", running || !job.audio_url);
  badge.textContent = job.status === "interrupted" ? "已中断" : (job.status || "IDLE").toUpperCase();
  badge.className = "badge " + (job.status === "completed" ? "green" : running ? "purple" : "danger");

  for (const item of document.querySelectorAll(".job-item")) {
    if (item.dataset.jobId === job.job_id) item.querySelector(".jmeta").textContent = jobMeta(job);
  }
  const doneSet = new Set(job.completed_nodes || []);
  const stepsEl = document.getElementById("pipelineSteps");
  stepsEl.innerHTML = stepList(job).map(([id, label]) => {
    const cls = running && job.current_node === id ? "active" : (doneSet.has(id) ? "done" : "");
    return `<span class="step-pill ${cls}">${label}</span>`;
  }).join("");

  document.getElementById("jobProgress").classList.toggle("hidden", !running);
  progressSnapshot = running ? { job, received: Date.now() } : null;
  renderProgress();
  const logs = document.getElementById("jobLogs");
  const text = (job.logs || []).join("\n");
  if (logs.textContent !== text) {
    const follow = logs.dataset.jobId !== job.job_id || logs.scrollHeight - logs.scrollTop <= logs.clientHeight + 12;
    logs.dataset.jobId = job.job_id;
    logs.textContent = text;
    if (follow) logs.scrollTop = logs.scrollHeight;
  }
}

// The inspector reads the logical track only. It never talks to a playback endpoint.
let deskSession;
const deskEl = id => document.getElementById(id);

function resetDownlights() {
  deskSession?.abort();
  deskSession = null;
  const panel = deskEl("downlightInspector");
  panel.open = false;
  panel.classList.add("hidden");
  deskEl("downlightBody").classList.add("hidden");
  deskEl("downlightNotice").classList.add("hidden");
  deskEl("downlightMode").value = "off";
  deskEl("titanCheck").textContent = "";
  deskEl("titanCheck").className = "";
  relayState = null;
  checkingTrack = false;
  deskEl("downlightDownload").removeAttribute("href");
  deskEl("deskGrid").replaceChildren();
}

function setupDownlights(manifest, video) {
  resetDownlights();
  const track = manifest.downlights;
  deskEl("previewHeading").textContent = track ? "PREVIEW // 灯膜 + 固定筒灯 · 60 fps" : "PREVIEW // 灯膜预览 · 60 fps";
  if (!track) return;
  deskEl("downlightNotice").classList.remove("hidden");
  pollRelay();
  const panel = deskEl("downlightInspector");
  panel.classList.remove("hidden");
  deskEl("downlightSummary").textContent = track.fixtures_used + " / 20 盏参与 · 控台视图";
  const session = deskSession = new AbortController();
  const { signal } = session;
  let started = false;
  panel.addEventListener("toggle", async () => {
    if (started || !panel.open) return;
    started = true;
    const status = deskEl("downlightStatus");
    status.textContent = "正在读取筒灯轨道…";
    try {
      const url = new URL(manifest.artifacts.downlight_stream_url, location.href);
      if (url.origin !== location.origin || url.pathname !== "/jobs/" + manifest.job_id + "/output/downlights_60fps.bin")
        throw new Error("工程地址不匹配");
      const response = await fetch(url, { signal });
      if (!response.ok) throw new Error("轨道文件不可用");
      const buffer = await response.arrayBuffer();
      if (signal.aborted) return;
      const header = new DataView(buffer);
      const numbers = track.layout.numbers.flat();
      const magic = new TextDecoder().decode(buffer.slice(0, 8));
      if (magic !== "UMXDL001" || track.format !== magic || numbers.length !== 20 ||
          header.getUint32(8, true) !== track.fps || track.fps !== 60 ||
          header.getUint32(12, true) !== track.frame_count || track.frame_count !== manifest.metrics.frame_count ||
          header.getUint32(16, true) !== 4 || header.getUint32(20, true) !== 5 ||
          numbers.some((n, i) => header.getUint8(24 + i) !== n) ||
          buffer.byteLength !== 44 + 80 * track.frame_count) throw new Error("灯号、格式或帧数不匹配");
      bindDesk(video, panel, signal, new Uint8Array(buffer, 44), numbers, track);
      deskEl("downlightDownload").href = url.href;
      deskEl("downlightBody").classList.remove("hidden");
      status.textContent = "";
    } catch (error) {
      if (signal.aborted) return;
      started = false;
      status.textContent = "筒灯轨道读取失败，收起再展开可重试。视频预览仍可用。";
    }
  }, { signal });
}

function bindDesk(video, panel, signal, samples, numbers, track) {
  const slider = deskEl("lampSeek");
  const last = track.frame_count - 1;
  slider.max = last;
  let selected = 0, frame = -1;
  const buttons = numbers.map((number, index) => {
    const button = document.createElement("button");
    button.textContent = number;
    button.setAttribute("aria-label", "控台 " + number + " 号筒灯");
    button.addEventListener("click", () => selectLamp(index), { signal });
    return button;
  });
  deskEl("deskGrid").replaceChildren(...buttons);
  function rgb(offset) {
    const scale = samples[offset + 3] / 255;
    return [0, 1, 2].map(i => Math.round(samples[offset + i] * scale));
  }
  function paint(index) {
    frame = Math.max(0, Math.min(last, index));
    slider.value = frame;
    let count = 0;
    buttons.forEach((button, i) => {
      const color = rgb(frame * 80 + i * 4);
      if (Math.max(...color)) count++;
      button.style.setProperty("--beam", "rgb(" + color.join(",") + ")");
    });
    const offset = frame * 80 + selected * 4;
    const color = samples.slice(offset, offset + 3).join(", ");
    deskEl("lampValue").textContent = "RGB " + color + " · 调光 " + Math.round(samples[offset + 3] / 2.55) + "%";
    deskEl("lampFrame").textContent = (frame / track.fps).toFixed(3) + " s · 第 " + (frame + 1) + " 帧 · " + count + " 盏亮";
    deskEl("prevFrame").disabled = frame === 0;
    deskEl("nextFrame").disabled = frame === last;
  }
  function selectLamp(i) {
    selected = i;
    buttons.forEach((btn, n) => btn.setAttribute("aria-pressed", String(n === i)));
    deskEl("lampNumber").textContent = "筒灯 " + numbers[i];
    const canvas = deskEl("lampTimeline");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // Preserve short hits by selecting the brightest frame in each horizontal bin.
    for (let x = 0; x < canvas.width; x++) {
      const start = Math.floor(x * track.frame_count / canvas.width);
      const end = Math.floor((x + 1) * track.frame_count / canvas.width);
      let color = rgb(start * 80 + i * 4);
      for (let f = start + 1; f < end; f++) {
        const next = rgb(f * 80 + i * 4);
        if (Math.max(...next) > Math.max(...color)) color = next;
      }
      const height = Math.round(canvas.height * Math.max(...color) / 255);
      ctx.fillStyle = "rgb(" + color.join(",") + ")";
      ctx.fillRect(x, canvas.height - height, 1, height);
    }
    paint(frame < 0 ? Math.floor(video.currentTime * track.fps) : frame);
  }
  function seek(index) {
    video.pause();
    paint(index);
    video.currentTime = frame / track.fps;
  }
  slider.addEventListener("input", () => seek(Number(slider.value)), { signal });
  deskEl("prevFrame").addEventListener("click", () => seek(frame - 1), { signal });
  deskEl("nextFrame").addEventListener("click", () => seek(frame + 1), { signal });
  function sync(time) {
    const current = Math.floor(time * track.fps + 0.0001);
    if (panel.open && frame !== current) paint(current);
  }
  for (const event of ["seeked", "ended", "loadedmetadata"]) {
    video.addEventListener(event, () => sync(video.currentTime), { signal });
  }
  panel.addEventListener("toggle", () => sync(video.currentTime), { signal });
  if (video.requestVideoFrameCallback) {
    let handle;
    const next = (_, meta) => {
      if (signal.aborted) return;
      if (!video.seeking && !video.paused) sync(meta.mediaTime);
      handle = video.requestVideoFrameCallback(next);
    };
    handle = video.requestVideoFrameCallback(next);
    signal.addEventListener("abort", () => video.cancelVideoFrameCallback(handle), { once: true });
  } else {
    video.addEventListener("timeupdate", () => sync(video.currentTime), { signal });
  }
  selectLamp(0);
}

function manifestLayout(whole) {
  const headings = {
    waveCaption: ["点击声学标记可跳转试听。整首歌共用一份程序。", "点击彩色段落块跳转，并查看该段灯膜源码"],
    dossierHeading: ["CONTEXT // 整曲资料", "CULTURAL DOSSIER // 联网乐评与歌曲情绪档案"],
    scoreHeading: ["DESIGN // 创作说明", "MASTER VISUAL SCORE // 天幕总导演建筑光影总谱"],
    codeHeading: ["GLSL // 整曲源码", "GLSL // 分段源码与导演契约"],
  };
  for (const [id, labels] of Object.entries(headings)) {
    document.getElementById(id).textContent = labels[whole ? 0 : 1];
  }
  for (const id of ["legacyContract", "sourceLabel", "sectionTabs"]) {
    document.getElementById(id).classList.toggle("hidden", whole);
  }
  document.getElementById("sourceGrid").classList.toggle("single-source", whole);
  document.getElementById("scoreBox").classList.toggle("song-notes", whole);
}

function showWholeProgram(m) {
  const program = m.whole_program;
  const ctx = m.context_info || {};
  const metrics = m.metrics || {};
  const details = document.createElement("dl");
  details.className = "song-details";
  const rows = [
    ["曲目", [m.song_identity?.title, m.song_identity?.artist].filter(Boolean).join(" · ") || "未识别"],
    ["输入", (ctx.has_audio ? "完整伴奏 · " : "") + ctx.tracks + (ctx.indexed ? " 路器乐索引" : " 路器乐轨迹")],
    ["渲染", ctx.frames?.toLocaleString("zh-CN") + " 帧 · 全曲连续"],
    ["空间", ctx.blocks + " 块灯膜 · 4,459 颗 RGBW 灯珠"],
    ["联动", (m.downlights ? "灯膜和筒灯" : "灯膜") + "使用器乐，人声与歌词留给 LED"],
    ["创作", [program.model, "同一对话 " + ctx.turns + " 轮", "编译修正 " + program.repairs + " 次"].join(" · ")],
  ];
  if (m.downlights) rows.splice(4, 0, ["筒灯", "4 排 × 5 列 · 固定方向 · 逐灯 RGB 和亮度"]);
  if (ctx.indexed) {
    rows.push(["按需查询", ctx.lookups + " 次 · 返回 " + ctx.lookup_chars.toLocaleString("zh-CN") + " 字符"]);
    if (ctx.turns > 1 && Number.isFinite(ctx.first_input_tokens)) {
      rows.push(["首轮输入", ctx.first_input_tokens.toLocaleString("zh-CN") + " tokens"]);
    }
  }
  if (Number.isFinite(ctx.input_tokens)) rows.push(["末轮输入", ctx.input_tokens.toLocaleString("zh-CN") + " tokens"]);
  for (const [name, value] of rows) {
    const key = document.createElement("dt");
    const text = document.createElement("dd");
    key.textContent = name;
    text.textContent = value;
    details.append(key, text);
  }
  document.getElementById("dossierBox").replaceChildren(details);
  document.getElementById("scoreBox").textContent = program.notes || "本次只提交了整曲源码。";
  document.getElementById("sectionTabs").replaceChildren();
  document.getElementById("sectionMeta").textContent = [
    m.downlights ? "灯膜和筒灯 GPU 编译通过" : "GPU 编译通过", "灯膜平均覆盖 " + metrics.spatial_coverage_mean_pct + "%",
    "平均亮度 " + (metrics.whole_ceiling_mean_luma * 100).toFixed(1) + "%",
    "平均帧间亮度变化 " + (metrics.mean_optical_flux * 100).toFixed(2) + "%",
  ].join("  ·  ");
  document.getElementById("membraneCode").textContent = program.source;
  document.getElementById("screenCode").textContent = "";
}

function renderManifest(m) {
  currentManifest = m;
  renderLiveControls();
  document.getElementById("studioBody").classList.remove("hidden");

  const whole = m.mode === WHOLE_SONG;
  manifestLayout(whole);
  const critic = m.critic_report || {};
  document.getElementById("criticBadge").textContent = whole
    ? `1 份整曲程序 · ${m.acoustic.sections.length} 个声学参考标记 · BPM ${m.acoustic.bpm}`
    : `CRITIC ${critic.overall_score ?? "-"}/10 · BPM ${m.acoustic?.bpm ?? "-"} · ${m.acoustic?.sections?.length ?? 0} SECTIONS`;

  const video = document.getElementById("previewVideo");
  video.src = m.artifacts.director_preview_url;
  setupDownlights(m, video);

  // Render WaveSurfer with colored Intro / Riser / Drop regions
  if (wavesurfer) { wavesurfer.destroy(); wavesurfer = null; }
  if (window.WaveSurfer) {
    const wsRegions = window.WaveSurfer.Regions ? window.WaveSurfer.Regions.create() : null;
    wavesurfer = window.WaveSurfer.create({
      container: "#waveform",
      waveColor: "#3a4052",
      progressColor: "#dafc08",
      cursorColor: "#7201ff",
      height: 86,
      media: video,
      plugins: wsRegions ? [wsRegions] : [],
    });
    wavesurfer.on("ready", () => {
      if (!wsRegions || m !== currentManifest) return;
      for (const s of m.acoustic?.sections || []) {
        const isUlt = !whole && !!s.is_ultimate_climax;
        const reg = wsRegions.addRegion({
          start: s.start_sec,
          end: s.end_sec,
          color: isUlt ? "rgba(255, 1, 114, 0.44)" : (ROLE_COLORS[s.role] || "rgba(255,255,255,0.15)"),
          content: whole ? undefined : isUlt
            ? `★ CLIMAX DROP (T${s.energy_tier ?? 5})`
            : `${s.role.toUpperCase()} (T${s.energy_tier ?? 3} · B${s.start_bar}-${s.end_bar})`,
          drag: false,
          resize: false,
        });
        reg.on("click", () => {
          if (m !== currentManifest) return;
          video.currentTime = s.start_sec;
          if (!whole) showSectionCode(s.section_id);
        });
      }
    });
  }

  if (whole) return showWholeProgram(m);

  // Cultural Dossier
  const d = m.cultural_dossier || {};
  document.getElementById("dossierBox").innerHTML = `
    <p><span class="tag">${d.genre_primary || "-"}</span><span class="tag">${d.genre_substyle || "-"}</span></p>
    <p><strong>情感内核：</strong>${d.emotional_core || "-"}</p>
    <p><strong>情绪演进：</strong>${d.emotional_arc || "-"}</p>
    <p><strong>歌词/叙事母题：</strong>${d.lyric_themes || "纯器乐叙事"}</p>
    <p><strong>色彩心理学建议：</strong>${d.color_psychology_notes || "-"}</p>
    <p><strong>全网听众高光共识：</strong>${(d.listener_consensus_highlights || []).join("；") || "-"}</p>
  `;

  // Master Visual Score
  const sc = m.master_visual_score || {};
  const palettesHtml = (sc.palettes || []).map(p =>
    `<span class="tag" style="border-left:8px solid ${p.primary_hex}">${p.name} (${p.primary_hex} / ${p.accent_hex})</span>`
  ).join(" ");
  document.getElementById("scoreBox").innerHTML = `
    ${m.audio_routing?.membrane === "instrumental_v1" ? "<p><strong>灯膜跟随器乐伴奏</strong> · 人声联动预留给 LED 大屏</p>" : ""}
    <p><strong>总导演视觉立意：</strong>${sc.director_thesis || "-"}</p>
    <p><strong>全曲克制色盘：</strong><br/>${palettesHtml}</p>
    <p><strong>审美质检评语：</strong>${critic.summary || "-"}</p>
  `;

  // Section Code Tabs
  const tabs = document.getElementById("sectionTabs");
  const secs = m.acoustic?.sections || [];
  tabs.innerHTML = secs.map((s, i) =>
    `<button class="tab-btn ${i === 0 ? "active" : ""}" data-sid="${s.section_id}">${s.section_id}</button>`
  ).join("");
  tabs.querySelectorAll(".tab-btn").forEach(btn => {
    btn.onclick = () => showSectionCode(btn.dataset.sid);
  });
  if (secs.length > 0) showSectionCode(secs[0].section_id);
}

function showSectionCode(sid) {
  if (!currentManifest) return;
  document.querySelectorAll("#sectionTabs .tab-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.sid === sid);
  });
  const sec = (currentManifest.acoustic?.sections || []).find(s => s.section_id === sid);
  const prog = (currentManifest.section_programs || {})[sid] || {};
  const met = (currentManifest.section_metrics || {})[sid] || {};
  const contract = (currentManifest.master_visual_score?.section_contracts || []).find(c => c.section_id === sid) || {};
  const peakVal = met.active_peak_luma ?? met.peak_luma ?? "-";
  const covVal = met.spatial_coverage_mean_pct != null ? `${met.spatial_coverage_mean_pct}% (峰 ${met.spatial_coverage_peak_pct}%)` : "-";
  const cumBlk = met.cumulative_block_participation_pct != null ? `${met.cumulative_block_participation_pct}%` : "-";
  const ctrVal = met.spatial_contrast ?? "-";
  const balVal = met.spatial_balance != null ? `${(met.spatial_balance * 100).toFixed(1)}%` : "-";
  const symVal = met.bilateral_symmetry != null ? `${(met.bilateral_symmetry * 100).toFixed(0)}%` : "-";
  const zPeak = met.ceiling_z_peak_luma ?? "-";
  const tierTxt = sec?.is_ultimate_climax ? `Tier ${sec.energy_tier} ★ULTIMATE CLIMAX` : `Tier ${sec?.energy_tier ?? "-"}`;
  document.getElementById("sectionMeta").textContent =
    `段落 ${sid} (${tierTxt}) | ${sec?.start_sec?.toFixed(2)}s - ${sec?.end_sec?.toFixed(2)}s | ` +
    `空间均衡度 ${balVal} (轴对称 ${symVal}) | 天花主舞台峰亮 ${zPeak} | 29块累计参与 ${cumBlk} | 对比度 ${ctrVal} | ` +
    `瞬时覆盖 ${covVal} | 光流 ${met.mean_optical_flux ?? "-"} | 抖动比 ${met.jerk_ratio ?? "-"} | 思路: ${prog.rationale || ""}`;
  document.getElementById("membraneCode").textContent = prog.membrane_glsl_body || "(none)";
  document.getElementById("screenCode").textContent =
    "// --- DIRECTOR ARCHITECTURAL CONTRACT ---\n" +
    JSON.stringify(contract, null, 2) +
    "\n\n// --- MEASURED OPTICAL TELEMETRY ---\n" +
    JSON.stringify(met, null, 2);
}

async function startShow(file) {
  const withLights = document.getElementById("includeDownlights").checked;
  if (!file && !confirm(`从原始音频重新分析并编排${withLights ? "灯膜和 20 盏固定筒灯" : "灯膜"}？将创建新工程，保留当前版本。不会启动现场播放。`)) return;
  const retry = document.getElementById("reprogram");
  const input = document.getElementById("audioInput");
  retry.disabled = input.disabled = true;
  try {
    const fd = new FormData();
    if (file) fd.append("file", file);
    fd.append("include_downlights", String(withLights));
    const path = file ? "/api/jobs" : `/api/jobs/${activeJobId}/reprogram`;
    const res = await fetch(path, { method: "POST", body: fd });
    const job = await res.json();
    if (!res.ok || !job.job_id) throw new Error(job.detail || "工程创建失败");
    await selectJob(job.job_id);
  } catch (error) {
    alert("请检查工程列表 · " + error.message);
  } finally {
    retry.disabled = input.disabled = false;
    input.value = "";
  }
}

document.getElementById("audioInput").addEventListener("change", e => {
  const file = e.target.files[0];
  if (file) startShow(file);
});
document.getElementById("reprogram").onclick = () => startShow();

document.getElementById("btnTopology").onclick = () => document.getElementById("topoModal").classList.remove("hidden");
document.getElementById("closeTopo").onclick = () => document.getElementById("topoModal").classList.add("hidden");

// The Windows player is authoritative. A transport request never rewrites volume,
// brightness or gamma. Only a deliberate change to a slider sends those values.
const liveElement = id => document.getElementById(id);
const engineSelect = liveElement("liveEngine");
const livePlay = liveElement("btnLivePlay");
const downlightMode = liveElement("downlightMode");
const checkTrack = liveElement("checkDownlights");
let relayState = null;
let checkingTrack = false;

async function pollRelay() {
  const job = activeJobId;
  if (!currentManifest?.downlights) return;
  try {
    const r = await fetch("/api/live/downlights", { cache: "no-store", signal: AbortSignal.timeout(1600) });
    const state = r.ok ? await r.json() : null;
    if (job === activeJobId) relayState = state;
  } catch {
    if (job === activeJobId) relayState = null;
  }
  renderLiveControls();
}

function renderRelay(st, busy, isXS) {
  const supported = st?.ok && st.downlight_protocol === "UMXCLK01" && isXS && st.xschedule_available;
  const actual = st?.playing && st.job_id === activeJobId ? st.downlight_mode : null;
  const running = actual && actual !== "off";
  const occupied = relayState?.ok && relayState.mode !== "off" && !running;
  const available = supported && relayState?.ok && !occupied;
  const verified = available && relayState.ready === true;
  if (actual) {
    downlightMode.value = actual;
    downlightMode.dataset.playback = "1";
  } else if (downlightMode.dataset.playback) {
    downlightMode.value = "off";
    delete downlightMode.dataset.playback;
  }
  const selection = downlightMode.value;
  const invalid = selection !== "off" && (!available || (selection === "titan" && !verified));
  downlightMode.disabled = busy || (!available && selection === "off") || checkingTrack;
  downlightMode.querySelector('[value="monitor"]').disabled = !available;
  downlightMode.querySelector('[value="titan"]').disabled = !verified;
  checkTrack.disabled = busy || !relayState?.ok || relayState.mode !== "off" || checkingTrack;
  checkTrack.textContent = checkingTrack ? "正在校验…" : "校验筒灯轨道";
  liveElement("titanCheck").classList.toggle("hidden", !!(busy || occupied));
  const state = liveElement("titanState");
  const matched = running && relayState?.mode === actual && relayState?.job_id === activeJobId;
  state.className = invalid || (running && !matched) ? "danger" : "";
  if (running) {
    state.textContent = matched ? (actual === "monitor" ? "同步验算中" : "老虎控台输出中") +
      " · 已收 " + relayState.frames.toLocaleString() + " 帧 · 当前 " + relayState.lit + " 盏" : "等待网关确认同步状态";
  } else if (!relayState?.ok) {
    state.textContent = "筒灯网关未连接";
  } else if (occupied) {
    state.textContent = relayState.mode === "monitor" ? "网关正在验算其他播放请求" : "网关正在联动其他播放请求";
  } else {
    const desk = relayState.attached ? "ZT 已连接" : "ZT 未连接";
    state.textContent = desk + (verified ? " · 实灯可用" : " · 实灯关闭");
    if (relayState.last_error) {
      state.textContent += " · " + relayState.last_error;
      state.className = "danger";
    }
  }
  liveElement("titanHint").textContent =
    running ? (actual === "monitor" ? "现场只播放灯膜和音乐，筒灯仅在网关验算。" : "固定筒灯与灯膜共用播放进度。") :
    invalid ? "当前模式不可用，请选择不联动或等待网关恢复。" :
    !isXS ? "筒灯同步需要 xSchedule。原直推仅播放灯膜和音乐。" :
    selection === "monitor" ? "现场播放会启动灯膜和音乐，筒灯只在网关验算。" :
    selection === "titan" ? "现场播放会启动灯膜、音乐和 20 盏固定筒灯。" :
    "单独校验不会播放音乐或开灯。现场播放默认只启动灯膜和音乐。";
  return invalid || checkingTrack;
}

checkTrack.onclick = async () => {
  if (checkTrack.disabled || !currentManifest?.downlights) return;
  const manifest = currentManifest;
  const result = liveElement("titanCheck");
  checkingTrack = true;
  result.className = "";
  result.textContent = "";
  renderLiveControls();
  try {
    const r = await fetch("/api/jobs/" + activeJobId + "/check-downlights", {
      method: "POST", signal: AbortSignal.timeout(18000),
    });
    const data = await r.json();
    if (currentManifest !== manifest) return;
    if (!r.ok || !data.ok || data.live_output !== false) throw new Error(data.detail || "未取得校验结果");
    result.textContent = "上次校验通过 · " + data.fixtures_used + "/20 盏参与 · " + data.frames.toLocaleString() +
      " 帧 → " + data.steps.toLocaleString() + " 个播放帧 · 其余 " + data.protected_slots + " 路保持为零 · 校验未发送灯光";
  } catch (e) {
    if (currentManifest !== manifest) return;
    result.className = "danger";
    result.textContent = "校验失败 · " + e.message;
  } finally {
    if (currentManifest === manifest) {
      checkingTrack = false;
      renderLiveControls();
    }
  }
};
downlightMode.onchange = () => { liveError = ""; renderLiveControls(); };
const livePause = liveElement("btnLivePause");
const liveSeek = liveElement("btnLiveSyncSeek");
const liveStop = liveElement("btnLiveStop");
const liveSettings = [
  { id: "Vol", route: "volume", field: "volume_pct" },
  { id: "Bri", route: "brightness", field: "brightness_pct" },
  { id: "Gamma", route: "gamma", field: "gamma" },
];
const editingSettings = new Set();
let liveStatus = null;
let liveError = "";
let pendingCommand = "";
let liveRevision = 0;
let pollingLive = false;

function fmtMMSS(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function settingLabel(id, value, muted) {
  if (id === "Gamma") return Number(value).toFixed(1);
  return muted ? "静音" : `${Math.round(value)}%`;
}

function renderLiveControls() {
  const st = liveStatus;
  const online = !!st?.ok;
  const preparing = !st?.playing && (st?.preparing || pendingCommand === "play");
  const active = !!(st?.playing || preparing || st?.madrix_paused);
  const busy = active || !!pendingCommand;
  const badge = liveElement("liveStatusBadge");
  const message = liveElement("liveMessage");
  const stopping = pendingCommand === "stop";
  if (active && (st?.playing || st?.preparing) && st.engine) engineSelect.value = st.engine;
  const isXS = engineSelect.value === "xschedule";
  const unavailable = online && isXS && !st.xschedule_available && !active;
  engineSelect.disabled = !online || busy;
  const invalidMode = currentManifest?.downlights && renderRelay(st, busy, isXS);
  livePlay.disabled = !online || busy || !activeJobId || !currentManifest || unavailable || !!invalidMode;
  livePause.disabled = !st?.playing || !!pendingCommand;
  liveSeek.disabled = livePause.disabled || st.job_id !== activeJobId || !currentManifest;
  liveStop.disabled = stopping || (online && !active && !pendingCommand);
  livePlay.textContent = preparing ? "正在准备…" : !currentManifest?.downlights ? "▶ 现场播放本秀" :
    downlightMode.value === "titan" ? "▶ 现场播放灯膜和筒灯" :
    downlightMode.value === "monitor" ? "▶ 现场播放灯膜 · 筒灯验算" : "▶ 现场仅播放灯膜";
  liveStop.textContent = stopping ? "正在停止…" : preparing ? "取消启动" : "停止并交还 MADRIX";
  livePause.textContent = st?.paused ? "继续" : "暂停";
  const player = isXS ? "xSchedule" : "原直推";
  let status = "就绪", style = "", hint = "";
  if (stopping) {
    status = "正在停止";
  } else if (!online) {
    status = "MASTER PC OFFLINE";
    style = "danger";
    hint = "未取得中控机状态，现场播放情况未知。";
  } else if (preparing) {
    status = `${player} · 准备中`;
    style = "purple";
    hint = "正在校验节目并启动播放器，首次转换可能需要几秒。";
  } else if (st.playing) {
    status = `${player} · ${st.paused ? "已暂停" : "现场播放中"}`;
    style = st.paused ? "purple" : "green";
    if (st.job_id !== activeJobId) hint = `现场正在播放其他工程 · ${st.job_id}`;
  } else if (st.madrix_paused) {
    status = "正在交还 MADRIX";
  } else if (!currentManifest) {
    hint = "请选择已完成的工程。";
  }
  const failure = liveError || (st?.downlight_error && !preparing ? "筒灯同步中断，本次已停止联动。" : "") || (unavailable ? "xSchedule 未就绪，可手动选择原直推。" :
    (!preparing && !stopping && st?.last_error ? `播放器提示 · ${st.last_error}` : ""));
  badge.textContent = status;
  badge.className = `badge ${style}`;
  message.textContent = failure || hint;
  message.className = failure ? "danger" : "";
  const fps = st?.playing && !st.paused && st.artnet_fps > 0 ? `${st.artnet_fps} fps` : "—";
  liveElement("liveTimeReadout").textContent =
    `${fmtMMSS(st?.playing ? st.position_sec : 0)} / ${fmtMMSS(st?.playing ? st.duration_sec : 0)} · 实发 ${fps}`;
  for (const { id, field } of liveSettings) {
    const slider = liveElement(`live${id}Slider`);
    slider.disabled = !online;
    if (!editingSettings.has(id) && st?.[field] != null) {
      slider.value = st[field];
      liveElement(`live${id}Val`).textContent = settingLabel(id, st[field], id === "Vol" && st.muted);
    }
  }
  document.querySelectorAll(".btn-mini[data-vol]").forEach(btn => { btn.disabled = !online; });
}

async function pollLiveStatus() {
  if (pollingLive) return;
  pollingLive = true;
  const revision = liveRevision;
  try {
    const response = await fetch("/api/live/status", { cache: "no-store", signal: AbortSignal.timeout?.(6500) });
    const st = response.ok ? await response.json() : null;
    if (revision === liveRevision) liveStatus = st;
  } catch {
    if (revision === liveRevision) liveStatus = null;
  } finally {
    pollingLive = false;
    renderLiveControls();
  }
}

async function postLive(route, body) {
  const response = await fetch(`/api/live/${route}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok || !data.ok) throw new Error(data.detail || data.error || `HTTP ${response.status}`);
  return data;
}

async function transport(route, body = {}) {
  if (pendingCommand && route !== "stop") return;
  const revision = ++liveRevision;
  pendingCommand = route;
  liveError = "";
  renderLiveControls();
  try {
    const result = await postLive(route, body);
    if (revision === liveRevision) liveStatus = result;
  } catch (error) {
    if (revision === liveRevision) liveError = `现场操作失败 · ${error.message}`;
  } finally {
    // A delayed play response must not undo a later stop or make the UI flash LIVE.
    if (revision === liveRevision) {
      liveRevision++;
      pendingCommand = "";
      renderLiveControls();
      pollLiveStatus();
    }
  }
}

engineSelect.onchange = () => { downlightMode.value = "off"; liveError = ""; renderLiveControls(); };
livePlay.onclick = () => {
  if (livePlay.disabled) return;
  const mode = currentManifest?.downlights ? downlightMode.value : "off";
  if (mode === "titan" && !confirm("将通过老虎控台联动 20 盏实灯，同时启动灯膜和音乐。确认现场可以播放？")) return;
  const body = { job_id: activeJobId, engine: engineSelect.value, start_sec: 0, play_generation: liveStatus.play_generation };
  if (mode !== "off") body.downlight_mode = mode;
  // Physical output always requires a fresh, deliberate selection on every play.
  if (mode === "titan") downlightMode.value = "off";
  return transport("play", body);
};
livePause.onclick = () => transport("pause");
liveSeek.onclick = () => transport("seek", { position_sec: liveElement("previewVideo").currentTime || 0 });
liveStop.onclick = () => transport("stop");

async function saveLiveSetting({ id, field, route }, value) {
  const body = { [field]: value };
  if (id === "Vol") body.muted = value === 0;
  const revision = liveRevision;
  editingSettings.add(id);
  try {
    const result = await postLive(route, body);
    if (revision === liveRevision) {
      liveStatus = result;
      liveError = "";
    }
  } catch (error) {
    liveError = `设置失败 · ${error.message}`;
  } finally {
    editingSettings.delete(id);
    renderLiveControls();
    pollLiveStatus();
  }
}

for (const setting of liveSettings) {
  const slider = liveElement(`live${setting.id}Slider`);
  slider.addEventListener("input", () => {
    editingSettings.add(setting.id);
    liveElement(`live${setting.id}Val`).textContent = settingLabel(setting.id, slider.value, false);
  });
  slider.addEventListener("change", () => saveLiveSetting(setting, Number(slider.value)));
}
document.querySelectorAll(".btn-mini[data-vol]").forEach(btn => {
  btn.disabled = true;
  btn.onclick = () => saveLiveSetting(liveSettings[0], Number(btn.dataset.vol));
});

setInterval(pollRelay, 2400);
setInterval(pollLiveStatus, 1800);
pollLiveStatus();
refreshJobs();
