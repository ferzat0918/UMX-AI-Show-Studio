// Isolated Chromium. All URLs are intercepted and no audio or lighting is started.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const origin = "http://studio.invalid";
const web = path.join(__dirname, "..", "web");
const base = 1800000000;
const main = {
  model: "gpt-6.3-astra", effort: "max", phase: "reasoning", started_at: base - 469,
  events: 8, last_event_at: base - 1, output_chars: 0, attempt: 1, deadline_sec: 1800,
};
const job = {
  job_id: "show_20261216_000001_abcdef", filename: "Sunny (Extended Mix).mp3", status: "running",
  current_node: "master_director", completed_nodes: ["acoustic_mir", "identify_and_lyrics", "web_music_researcher"],
  server_time: base, created_at: new Date((base - 762) * 1000).toISOString(),
  progress: { started_at: base - 470, calls: { main }, retries: 0 }, logs: ["[Studio] 从检查点继续 · master_director"],
};
const other = { ...job, job_id: "show_20261216_000002_abcdef", filename: "Track 2.mp3",
  current_node: "web_music_researcher", completed_nodes: ["acoustic_mir", "identify_and_lyrics"],
  progress: { started_at: base, calls: {}, retries: 0 } };

async function run() {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 910 }, serviceWorkers: "block" });
    page.setDefaultTimeout(5000);
    const errors = [], writes = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.addInitScript(() => {
      window.sources = [];
      window.EventSource = class {
        constructor(url) { this.url = url; window.sources.push(this); }
        close() { this.closed = true; }
      };
    });
    await page.route("**/*", route => {
      const url = new URL(route.request().url());
      if (route.request().method() !== "GET") writes.push(url.pathname);
      if (url.origin !== origin) return route.abort();
      const resource = url.pathname;
      if (["/", "/app.js", "/styles.css"].includes(resource))
        return route.fulfill({ path: path.join(web, resource === "/" ? "index.html" : resource.slice(1)) });
      if (resource === "/api/jobs") return route.fulfill({ json: { jobs: [job, other] } });
      for (const item of [job, other]) {
        if (resource === "/api/jobs/" + item.job_id) return route.fulfill({ json: item });
      }
      if (resource === "/api/live/status") return route.fulfill({ json: { ok: true, xschedule_available: true } });
      return route.abort();
    });
    await page.goto(origin);
    const emit = (source, record) => page.evaluate(([id, record]) =>
      window.sources[id].onmessage({ data: JSON.stringify(record) }), [source, record]);
    const panel = page.locator("#pipelineBanner");
    const text = id => page.locator(id).textContent();
    await page.waitForSelector(".call-phase");
    assert.equal(await text(".step-pill.active"), "4. 总导演编排");
    assert.equal(await page.locator(".step-pill.done").count(), 3);
    assert.match(await text("#jobProgress"), /正在推理/);
    assert.match(await text("#jobProgress"), /07:4\d \/ 30:00/);
    assert.match(await text("#progressTiming"), /重试 0 次/);
    const initial = await text("#progressTiming");
    await page.waitForFunction(prev => document.querySelector("#progressTiming").textContent !== prev, initial);
    if (process.env.UI_PROGRESS) await panel.screenshot({ path: process.env.UI_PROGRESS });
    await page.evaluate(() => window.sources[0].onerror());
    assert.match(await text("#progressNotice"), /重连/);
    const sections = {
      ...job, current_node: "program_section", completed_nodes: [...job.completed_nodes, "master_director"],
      progress: { started_at: base - 201, retries: 1, sections_total: 19, sections_done: 4,
        calls: Object.fromEntries([5, 6, 7].map(n => [String(n), {
          ...main, started_at: base - n * 5, section_id: "sec_0" + n + "_drop_chorus_p1",
          phase: n === 5 ? "generating" : n === 6 ? "reasoning" : "waiting",
          output_chars: n === 5 ? 2048 : 0, deadline_sec: null, attempt: n === 7 ? 2 : 1,
          reason: n === 7 ? "连接中断或响应未完成" : "",
          last_event_at: n === 7 ? null : base - 2, events: n === 7 ? 0 : 15,
        }])) },
    };
    await emit(0, sections);
    assert.equal(await text(".step-pill.active"), "5. 逐段编程");
    assert.equal(await text("#progressNotice"), "");
    assert.match(await text("#progressTitle"), /4 \/ 19/);
    assert.equal(await page.locator(".model-call").count(), 3);
    assert.match(await text("#modelCalls"), /已接收 2,048 字符/);
    assert.match(await text("#modelCalls"), /第 2 次请求/);
    assert.match(await text("#modelCalls"), /上次连接中断/);
    assert.match(await text(".job-item.active .jmeta"), /逐段编程/);
    await page.setViewportSize({ width: 390, height: 844 });
    const box = await panel.boundingBox();
    assert.ok(box.x + box.width <= 390, "progress panel overflows on phone");
    if (process.env.UI_PROGRESS_MOBILE) await panel.screenshot({ path: process.env.UI_PROGRESS_MOBILE });
    await page.locator(".job-item").nth(1).click();
    await page.waitForFunction(() => window.sources.length === 2);
    assert.equal(await text("#progressTitle"), "检索歌曲资料");
    assert.equal(await page.evaluate(() => window.sources[0].closed), true);
    await emit(0, job);
    assert.equal(await text("#progressTitle"), "检索歌曲资料");
    await emit(1, { ...other, progress: job.progress });
    assert.match(await text("#progressTitle"), /AI 整理/);
    await emit(1, { ...other, status: "failed" });
    assert.equal(await page.locator("#jobProgress").isVisible(), false);
    assert.equal(await page.locator(".step-pill.active").count(), 0);
    const context = { markers: 19, blocks: 29, tracks: 20, frames: 16955, has_audio: true, text_chars: 1042116 };
    const whole = {
      ...job, pipeline: "whole_song_v1", current_node: "program_show", context_info: context,
      created_at: new Date((base - 2981) * 1000).toISOString(),
      completed_nodes: ["acoustic_mir", "identify_and_lyrics", "collect_references", "prepare_context"],
      logs: ["[整曲] 19 个声学标记仅供参考，20 路器乐数据，16955 帧，29 块灯膜，含整曲伴奏"],
      progress: { started_at: base - 2700, calls: { main: { ...main, deadline_sec: null, started_at: base - 2700, turn: 1 } } },
    };
    await page.evaluate(j => renderJobStatus(j), whole);
    assert.equal(await text(".step-pill.active"), "5. AI 整曲编程");
    assert.equal(await page.locator(".step-pill").count(), 7);
    assert.equal(await page.locator(".model-call").count(), 1);
    assert.match(await text("#jobProgress"), /19 个声学参考标记/);
    assert.match(await text("#jobProgress"), /45:0[0-9]/);
    assert.doesNotMatch(await text("#pipelineBanner"), /30:00|逐段|审美|1 \/ 19|重试/);
    assert.match(await text("#contextSummary"), /资料文本 1,042,116 字符/);
    const indexed = { ...context, indexed: true, lookups: 0, text_chars: 55245, lookup_chars: 0, lookup_errors: 0 };
    await page.evaluate(j => renderJobStatus(j), { ...whole, context_info: indexed });
    assert.match(await text("#contextSummary"), /20 路器乐索引.*按需查询 0 次.*首轮文本 55,245 字符/);
    await page.evaluate(j => renderJobStatus(j), {
      ...whole, context_info: { ...indexed, lookups: 2, input_tokens: 33001 },
      progress: { started_at: base, calls: { main: { ...main, deadline_sec: null, phase: "lookup", turn: 2 } } },
    });
    assert.match(await text("#contextSummary"), /按需查询 2 次.*上一轮输入 33,001 tokens/);
    assert.match(await text(".call-phase"), /查询器乐数据/);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= 390));
    if (process.env.UI_WHOLE_MOBILE) await panel.screenshot({ path: process.env.UI_WHOLE_MOBILE });
    await page.setViewportSize({ width: 1360, height: 910 });
    if (process.env.UI_WHOLE) await panel.screenshot({ path: process.env.UI_WHOLE });
    await page.evaluate(j => renderJobStatus(j), {
      ...whole, repairs: 1, context_info: { ...context, input_tokens: 381234 },
      progress: { started_at: base, calls: { main: { ...main, deadline_sec: null, turn: 2 } } },
    });
    assert.match(await text("#progressTitle"), /编译修正 1 次/);
    assert.match(await text("#modelCalls"), /第 2 轮/);
    assert.match(await text("#contextSummary"), /381,234 tokens/);
    await page.evaluate(j => renderJobStatus(j), {
      ...whole, current_node: "package_show", progress: { started_at: base, calls: {}, frames_done: 360, frames_total: 16955 },
    });
    assert.match(await text("#progressTitle"), /360 \/ 16,955 帧/);
    const result = {
      mode: "whole_song_v1", artifacts: { director_preview_url: "/none" },
      song_identity: { title: "Sunny", artist: "Offline" },
      context_info: { ...indexed, turns: 3, lookups: 2, lookup_chars: 1024, first_input_tokens: 33001, input_tokens: 34200 },
      whole_program: { source: "vec3 renderShow(BlockInfo b, SurfaceCoords sc) { return vec3(0.); }",
        model: "gpt-6.3-astra", notes: "<b>Test</b>", compiled: true, repairs: 1 },
      metrics: { spatial_coverage_mean_pct: 40.5, whole_ceiling_mean_luma: 0.22, mean_optical_flux: 0.01 },
      acoustic: { bpm: 123, sections: Array.from({ length: 19 }, (_, i) => ({
        section_id: "ref_" + i, start_sec: i, end_sec: i + 1, role: "intro",
      })) },
    };
    await page.evaluate(m => {
      window.regionHandlers = [];
      window.WaveSurfer = {
        create: () => ({ on: (_, cb) => cb(), destroy() {} }),
        Regions: { create: () => ({ addRegion: () => ({ on: (_, cb) => window.regionHandlers.push(cb) }) }) },
      };
      renderManifest(m);
    }, result);
    assert.match(await text("#criticBadge"), /1 份整曲程序 · 19 个声学参考标记/);
    assert.equal(await text("#scoreBox"), "<b>Test</b>");
    assert.match(await text("#dossierBox"), /按需查询2 次 · 返回 1,024 字符/);
    assert.match(await text("#dossierBox"), /首轮输入33,001 tokens末轮输入34,200 tokens/);
    assert.equal(await page.locator("#scoreBox b").count(), 0);
    assert.equal(await page.locator("#sectionTabs button").count(), 0);
    assert.equal(await page.locator("#legacyContract").isVisible(), false);
    await page.evaluate(() => window.regionHandlers[18]());
    assert.equal(await text("#membraneCode"), result.whole_program.source);
    assert.doesNotMatch(await text("#sectionMeta"), /Tier|NaN|undefined|对称/);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= 390));
    await page.evaluate(m => renderManifest(m), {
      mode: "ceiling_membrane_focused", artifacts: result.artifacts, acoustic: result.acoustic,
      section_programs: { ref_0: { membrane_glsl_body: "legacy code" } },
    });
    assert.equal(await page.locator("#legacyContract").isVisible(), true);
    assert.equal(await page.locator("#sectionTabs button").count(), 19);
    assert.equal(await text("#membraneCode"), "legacy code");
    assert.deepEqual(errors, []);
    assert.deepEqual(writes, []);
    console.log("PASS whole-song + legacy progress, long turns, renders, markers, source, project switch, phone");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
