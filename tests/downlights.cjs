// Playwright with a synthetic UMXDL001 track. No master PC, user profile or public network.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const origin = "http://studio.invalid";
const web = path.join(__dirname, "..", "web");
const id = "show_20261217_000000_abcdef";
const trackPath = "/jobs/" + id + "/output/downlights_60fps.bin";
const frames = 61;
const track = Buffer.alloc(44 + frames * 80);
track.write("UMXDL001");
[60, frames, 4, 5].forEach((v, i) => track.writeUInt32LE(v, 8 + i * 4));
const numbers = Array.from({ length: 20 }, (_, i) => 32 - i);
numbers.forEach((n, i) => {
  track[24+i] = n;
  for (let f = 0; f < frames; f++) {
    const off = 44 + 80 * f + 4 * i;
    track.set([n, 110, 240, Math.min(255, i + 4*f)], off);
  }
});
const joint = {
  job_id: id, filename: "Studio.wav", status: "completed", pipeline: "whole_song_v1", audio_url: "/original",
  completed_nodes: ["acoustic_mir", "identify_and_lyrics", "collect_references", "prepare_context",
    "program_show", "compile_show", "package_show"],
  artifacts: { director_preview_url: "/video", downlight_stream_url: trackPath },
};
const single = { ...joint, job_id: "show_20261217_000001_123456", artifacts: { director_preview_url: "/video" } };
function getManifest(job) {
  return {
    ...job, mode: job.pipeline, acoustic: { sections: [], bpm: 125 },
    metrics: { frame_count: frames, spatial_coverage_mean_pct: 20, whole_ceiling_mean_luma: .25, mean_optical_flux: .012 },
    whole_program: { source: "GLSL", model: "offline", repairs: 0 },
    context_info: { blocks: 29, frames, tracks: 20, turns: 1 },
    downlights: job === joint ? { format: "UMXDL001", frame_count: frames, fps: 60, fixtures_used: 20,
      layout: { numbers: Array.from({ length: 4 }, (_, row) => numbers.slice(row*5, row*5+5)) } } : undefined,
  };
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage({ viewport: { width: 1320, height: 910 }, serviceWorkers: "block" });
    page.setDefaultTimeout(5500);
    const errors = [], writes = [];
    let reads = 0, invalid = false;
    page.on("pageerror", e => errors.push(e.message));
    await page.route("**/*", route => {
      const req = route.request();
      const { pathname: p, origin: host } = new URL(req.url());
      if (host !== origin) return route.abort();
      if (req.method() !== "GET") writes.push(p);
      if (["/", "/styles.css", "/app.js"].includes(p))
        return route.fulfill({ path: path.join(web, p === "/" ? "index.html" : p.slice(1)) });
      if (p === "/api/jobs") return route.fulfill({ json: { jobs: [single, joint] } });
      for (const job of [joint, single])
        if (p === "/api/jobs/" + job.job_id)
          return route.fulfill({ json: { ...job, manifest: getManifest(job) } });
      if (p === "/api/live/status") return route.fulfill({ json: { ok: true, xschedule_available: true } });
      if (p === trackPath) {
        reads++;
        return route.fulfill({ body: invalid ? track.subarray(0, -1) : track, contentType: "application/octet-stream" });
      }
      if (p === "/video" && process.env.DESK_TEST_VIDEO)
        return route.fulfill({ path: process.env.DESK_TEST_VIDEO, contentType: "video/mp4" });
      if (p === "/api/jobs/" + id + "/reprogram") {
        assert.match(req.postData(), /name="include_downlights"\r\n\r\ntrue/);
        return route.fulfill({ json: single });
      }
      return route.abort();
    });
    await page.goto(origin + "/?job=" + id);
    const el = q => page.locator(q);
    const text = q => el(q).textContent();
    await el("#downlightNotice").waitFor();
    assert.equal(await el("#includeDownlights").isChecked(), true);
    assert.match(await text("#btnLivePlay"), /仅播放灯膜/);
    assert.equal(reads, 0);
    await el("summary").click();
    await el("#deskGrid button").first().waitFor();
    assert.deepEqual(await el("#deskGrid button").allTextContents(), numbers.map(String));
    await el("#deskGrid button").last().click();
    assert.match(await text("#lampNumber"), /13/);
    assert.match(await text("#lampValue"), /RGB 13, 110, 240 · 调光 7%/);
    await el("#nextFrame").click();
    assert.match(await text("#lampFrame"), /第 2 帧/);
    await el("#lampSeek").press("End");
    assert.match(await text("#lampFrame"), /1.000 s · 第 61 帧/);
    assert.equal(await el("#nextFrame").isDisabled(), true);
    assert.equal(await el("#downlightDownload").getAttribute("href"), origin + trackPath);
    if (process.env.DESK_TEST_DIR) await el("#downlightInspector").screenshot({ path: process.env.DESK_TEST_DIR + "/desk.png" });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (process.env.DESK_TEST_DIR) await el("#downlightInspector").screenshot({ path: process.env.DESK_TEST_DIR + "/phone.png" });
    await el(".job-item").first().click();
    await el("#downlightNotice").waitFor({ state: "hidden" });
    assert.equal(await el("#deskGrid button").count(), 0);
    assert.equal(await el("#downlightInspector").isVisible(), false);
    invalid = true;
    await el(".job-item").last().click();
    await el("summary").click();
    await page.waitForFunction(() => document.querySelector("#downlightStatus").textContent.includes("失败"));
    assert.equal(await el("#downlightBody").isVisible(), false);
    await el("summary").click();
    invalid = false;
    await el("summary").click();
    await el("#downlightBody").waitFor();
    assert.equal(reads, 3);
    assert.deepEqual(writes, []);
    page.once("dialog", d => d.accept());
    await el("#reprogram").click();
    await page.waitForURL("**/?job=" + single.job_id);
    assert.deepEqual(writes, ["/api/jobs/" + id + "/reprogram"]);
    assert.deepEqual(errors, []);
    console.log("PASS fixed grid, dimmer, seek, mobile, project switching, truncated track, fresh job, no live writes");
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
