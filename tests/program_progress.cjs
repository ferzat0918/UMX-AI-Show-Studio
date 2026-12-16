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
    assert.deepEqual(errors, []);
    assert.deepEqual(writes, []);
    console.log("PASS studio progress, elapsed, retries, parallel calls, offline, stale events, phone");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
