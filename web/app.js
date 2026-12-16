const PIPELINE_ORDER = [
  ["acoustic_mir", "1. 四轨声学拆解"],
  ["identify_and_lyrics", "2. 识曲与逐字歌词"],
  ["web_music_researcher", "3. 联网乐评深挖"],
  ["master_director", "4. 主创视觉总谱"],
  ["program_section", "5. 并行分块编代码"],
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

async function refreshJobs() {
  const res = await fetch("/api/jobs");
  const data = await res.json();
  const list = document.getElementById("jobList");
  list.innerHTML = "";
  for (const j of data.jobs || []) {
    const el = document.createElement("div");
    el.className = "job-item" + (j.job_id === activeJobId ? " active" : "");
    el.innerHTML = `
      <div class="jname">${j.filename || j.job_id}</div>
      <div class="jmeta">${j.status.toUpperCase()} · ${j.current_node || ""}</div>
    `;
    el.onclick = () => selectJob(j.job_id);
    list.appendChild(el);
  }
  if (!activeJobId && data.jobs && data.jobs.length > 0) {
    selectJob(data.jobs[0].job_id);
  }
}

async function selectJob(jobId) {
  activeJobId = jobId;
  if (eventSource) { eventSource.close(); eventSource = null; }
  const res = await fetch(`/api/jobs/${jobId}`);
  const job = await res.json();
  renderJobStatus(job);
  if (job.manifest) {
    renderManifest(job.manifest);
  } else {
    document.getElementById("studioBody").classList.add("hidden");
  }
  if (job.status === "queued" || job.status === "running") {
    eventSource = new EventSource(`/api/jobs/${jobId}/events`);
    eventSource.onmessage = async (ev) => {
      const upd = JSON.parse(ev.data);
      renderJobStatus(upd);
      if (upd.status === "completed") {
        eventSource.close();
        const full = await (await fetch(`/api/jobs/${jobId}`)).json();
        if (full.manifest) renderManifest(full.manifest);
        refreshJobs();
      } else if (upd.status === "failed") {
        eventSource.close();
        refreshJobs();
      }
    };
  }
  refreshJobs();
}

function renderJobStatus(job) {
  document.getElementById("pipelineBanner").classList.remove("hidden");
  document.getElementById("jobTitle").textContent = `${job.filename || job.job_id}  (${job.job_id})`;
  const badge = document.getElementById("jobBadge");
  badge.textContent = (job.status || "IDLE").toUpperCase();
  badge.className = "badge " + (job.status === "completed" ? "green" : job.status === "failed" ? "danger" : "purple");

  const doneSet = new Set(job.completed_nodes || []);
  const stepsEl = document.getElementById("pipelineSteps");
  stepsEl.innerHTML = PIPELINE_ORDER.map(([id, label]) => {
    const cls = doneSet.has(id) ? "done" : (job.current_node === id ? "active" : "");
    return `<span class="step-pill ${cls}">${label}</span>`;
  }).join("");

  document.getElementById("jobLogs").textContent = (job.logs || []).join("\n");
}

function renderManifest(m) {
  currentManifest = m;
  document.getElementById("studioBody").classList.remove("hidden");

  const critic = m.critic_report || {};
  document.getElementById("criticBadge").textContent =
    `CRITIC ${critic.overall_score ?? "-"}/10 · BPM ${m.acoustic?.bpm ?? "-"} · ${m.acoustic?.sections?.length ?? 0} SECTIONS`;

  const video = document.getElementById("previewVideo");
  video.src = m.artifacts.director_preview_url;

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
      if (!wsRegions) return;
      for (const s of m.acoustic?.sections || []) {
        const isUlt = !!s.is_ultimate_climax;
        const reg = wsRegions.addRegion({
          start: s.start_sec,
          end: s.end_sec,
          color: isUlt ? "rgba(255, 1, 114, 0.44)" : (ROLE_COLORS[s.role] || "rgba(255,255,255,0.15)"),
          content: isUlt
            ? `★ CLIMAX DROP (T${s.energy_tier ?? 5})`
            : `${s.role.toUpperCase()} (T${s.energy_tier ?? 3} · B${s.start_bar}-${s.end_bar})`,
          drag: false,
          resize: false,
        });
        reg.on("click", () => {
          video.currentTime = s.start_sec;
          showSectionCode(s.section_id);
        });
      }
    });
  }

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

document.getElementById("audioInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/jobs", { method: "POST", body: fd });
  const job = await res.json();
  e.target.value = "";
  await refreshJobs();
  selectJob(job.job_id);
});

document.getElementById("btnTopology").onclick = () => document.getElementById("topoModal").classList.remove("hidden");
document.getElementById("closeTopo").onclick = () => document.getElementById("topoModal").classList.add("hidden");

// --- Live Showroom Stage Console Controls (Scheme A: Master PC 192.168.1.35:8096) ---
let liveVolDragging = false;
let liveBriDragging = false;
let liveGammaDragging = false;

function fmtMMSS(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function applyLiveStatusUI(st) {
  const badge = document.getElementById("liveStatusBadge");
  const readout = document.getElementById("liveTimeReadout");
  const volSlider = document.getElementById("liveVolSlider");
  const volVal = document.getElementById("liveVolVal");
  const briSlider = document.getElementById("liveBriSlider");
  const briVal = document.getElementById("liveBriVal");
  const gammaSlider = document.getElementById("liveGammaSlider");
  const gammaVal = document.getElementById("liveGammaVal");
  if (!badge) return;

  if (!st || !st.ok) {
    badge.textContent = "MASTER PC OFFLINE";
    badge.className = "badge danger";
    return;
  }
  if (st.playing) {
    badge.textContent = st.paused
      ? `PAUSED (${st.job_id})`
      : `LIVE ON CEILING · ${st.artnet_fps || 33.3} FPS`;
    badge.className = st.paused ? "badge purple" : "badge green";
  } else {
    badge.textContent = st.madrix_paused ? "HANDOFF..." : "READY · MADRIX NORMAL";
    badge.className = "badge";
  }
  readout.textContent = `${fmtMMSS(st.position_sec)} / ${fmtMMSS(st.duration_sec)} · ${st.artnet_fps || 0} fps · ${st.universes || 40}U`;

  if (!liveVolDragging && st.volume_pct != null) {
    const v = Math.round(st.volume_pct);
    volSlider.value = v;
    volVal.textContent = st.muted ? "MUTED" : `${v}%`;
  }
  if (!liveBriDragging && st.brightness_pct != null) {
    const b = Math.round(st.brightness_pct);
    briSlider.value = b;
    briVal.textContent = `${b}%`;
  }
  if (!liveGammaDragging && gammaSlider && st.gamma != null) {
    const g = Number(st.gamma).toFixed(1);
    gammaSlider.value = g;
    gammaVal.textContent = g;
  }
}

async function pollLiveStatus() {
  try {
    const r = await fetch("/api/live/status");
    if (!r.ok) { applyLiveStatusUI(null); return; }
    applyLiveStatusUI(await r.json());
  } catch {
    applyLiveStatusUI(null);
  }
}

async function setLiveVolume(pct, muted = false) {
  const r = await fetch("/api/live/volume", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ volume_pct: pct, muted }),
  });
  if (r.ok) applyLiveStatusUI(await r.json());
}

document.getElementById("btnLivePlay").onclick = async () => {
  if (!activeJobId) return;
  const badge = document.getElementById("liveStatusBadge");
  badge.textContent = "LOADING ART-NET STREAM...";
  badge.className = "badge purple";
  const vol = Number(document.getElementById("liveVolSlider").value || 10);
  const bri = Number(document.getElementById("liveBriSlider").value || 60);
  const gamma = Number(document.getElementById("liveGammaSlider")?.value || 2.2);
  const r = await fetch("/api/live/play", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: activeJobId, start_sec: 0.0, volume_pct: vol, muted: vol === 0, brightness_pct: bri, gamma }),
  });
  if (r.ok) {
    applyLiveStatusUI(await r.json());
  } else {
    const err = await r.text();
    alert("现场播放启动失败: " + err);
    pollLiveStatus();
  }
};

document.getElementById("btnLivePause").onclick = async () => {
  const r = await fetch("/api/live/pause", { method: "POST" });
  if (r.ok) applyLiveStatusUI(await r.json());
};

document.getElementById("btnLiveSyncSeek").onclick = async () => {
  const video = document.getElementById("previewVideo");
  const pos = video ? (video.currentTime || 0) : 0;
  const r = await fetch("/api/live/seek", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ position_sec: pos }),
  });
  if (r.ok) applyLiveStatusUI(await r.json());
};

document.getElementById("btnLiveStop").onclick = async () => {
  const r = await fetch("/api/live/stop", { method: "POST" });
  if (r.ok) applyLiveStatusUI(await r.json());
};

const volSliderEl = document.getElementById("liveVolSlider");
volSliderEl.addEventListener("input", () => {
  liveVolDragging = true;
  document.getElementById("liveVolVal").textContent = `${volSliderEl.value}%`;
});
volSliderEl.addEventListener("change", async () => {
  liveVolDragging = false;
  const v = Number(volSliderEl.value);
  await setLiveVolume(v, v === 0);
});
document.querySelectorAll(".btn-mini[data-vol]").forEach((btn) => {
  btn.onclick = async () => {
    const v = Number(btn.dataset.vol);
    await setLiveVolume(v, v === 0);
  };
});

const briSliderEl = document.getElementById("liveBriSlider");
briSliderEl.addEventListener("input", () => {
  liveBriDragging = true;
  document.getElementById("liveBriVal").textContent = `${briSliderEl.value}%`;
});
briSliderEl.addEventListener("change", async () => {
  liveBriDragging = false;
  const r = await fetch("/api/live/brightness", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ brightness_pct: Number(briSliderEl.value) }),
  });
  if (r.ok) applyLiveStatusUI(await r.json());
});

const gammaSliderEl = document.getElementById("liveGammaSlider");
if (gammaSliderEl) {
  gammaSliderEl.addEventListener("input", () => {
    liveGammaDragging = true;
    document.getElementById("liveGammaVal").textContent = Number(gammaSliderEl.value).toFixed(1);
  });
  gammaSliderEl.addEventListener("change", async () => {
    liveGammaDragging = false;
    const r = await fetch("/api/live/gamma", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gamma: Number(gammaSliderEl.value) }),
    });
    if (r.ok) applyLiveStatusUI(await r.json());
  });
}

setInterval(pollLiveStatus, 1800);
pollLiveStatus();
refreshJobs();
