// Run with Node + Playwright (optionally CHROME_BIN). All requests are intercepted.
// No running Studio, existing browser profile, control PC, media, or lighting required.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const origin = "http://studio.invalid";
const web = path.join(__dirname, "..", "web");
const job = { job_id: "show_20261215_105021_cb9f79", status: "completed", filename: "Sunny" };
const other = { ...job, job_id: "show_20261215_105021_cb9f70", filename: "Other" };
const idle = {
  ok: true, engine: "xschedule", xschedule_available: true, play_generation: 15, playing: false, preparing: false,
  paused: false, madrix_paused: false, volume_pct: 26, muted: true, gamma: 1, brightness_pct: 100,
};

async function run() {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 930 }, serviceWorkers: "block" });
    page.setDefaultTimeout(5000);
    let status = idle;
    let heldPlay;
    const calls = [], errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", async route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      const resource = url.pathname;
      if (["/", "/styles.css", "/app.js"].includes(resource))
        return route.fulfill({ path: path.join(web, resource === "/" ? "index.html" : resource.slice(1)) });
      if (resource === "/api/jobs") return route.fulfill({ json: { jobs: [job, other] } });
      for (const project of [job, other]) {
        if (resource === "/api/jobs/" + project.job_id)
          return route.fulfill({ json: { ...project, manifest: { artifacts: { director_preview_url: "/none" } } } });
      }
      if (resource === "/api/live/status") return route.fulfill({ json: status });
      if (!resource.startsWith("/api/live/")) return route.abort();
      const action = resource.split("/").pop();
      const body = route.request().postDataJSON();
      calls.push({ action, body });
      if (action === "play") {
        if (body.engine === "xschedule") {
          status = { ...idle, preparing: true };
          heldPlay = route;
          return;
        }
        status = { ...idle, engine: body.engine, job_id: job.job_id, playing: true, artnet_fps: 0 };
      } else if (action === "stop") status = idle;
      else if (action === "pause") status = { ...status, paused: !status.paused };
      else if (action === "volume") status = { ...status, ...body };
      return route.fulfill({ json: status });
    });
    await page.goto(origin);
    const byId = id => page.locator("#" + id);
    const play = byId("btnLivePlay"), stop = byId("btnLiveStop"), engine = byId("liveEngine");
    await page.waitForSelector("#btnLivePlay:enabled");
    assert.equal(await engine.inputValue(), "xschedule");
    assert.equal(await byId("liveVolVal").textContent(), "静音");
    assert.equal(await byId("liveBriVal").textContent(), "100%");
    assert.equal(await byId("liveGammaVal").textContent(), "1.0");
    if (process.env.UI_CAPTURE) await byId("liveStatusBadge").locator("../..").screenshot({ path: process.env.UI_CAPTURE });
    await play.click();
    await page.waitForFunction(() => document.querySelector("#btnLiveStop").textContent.includes("取消"));
    assert.equal(await engine.isDisabled(), true);
    assert.equal(await play.isDisabled(), true);
    assert.equal(await stop.isEnabled(), true);
    assert.deepEqual(calls, [{ action: "play", body: { job_id: job.job_id, engine: "xschedule", start_sec: 0, play_generation: 15 } }]);
    await stop.click();
    await page.waitForSelector("#btnLivePlay:enabled");
    await heldPlay.fulfill({ json: { ...idle, playing: true } });
    await page.evaluate(() => pollLiveStatus());
    assert.equal(await play.isEnabled(), true);
    assert.equal(calls[1].action, "stop");

    status = { ...idle, xschedule_available: false };
    await page.evaluate(() => pollLiveStatus());
    await page.waitForSelector("#btnLivePlay:disabled");
    assert.match(await byId("liveMessage").textContent(), /xSchedule/);
    assert.equal(await engine.inputValue(), "xschedule");
    await engine.selectOption("legacy");
    await play.click();
    await page.waitForSelector("#btnLivePause:enabled");
    assert.equal(calls[2].body.engine, "legacy");
    assert.match(await byId("liveTimeReadout").textContent(), /实发 —/);
    await byId("btnLivePause").click();
    await page.waitForFunction(() => document.querySelector("#btnLivePause").textContent === "继续");
    await page.locator(".job-item").nth(1).click();
    await page.waitForSelector("#btnLiveSyncSeek:disabled");
    assert.equal(await stop.isEnabled(), true);
    await stop.click();
    await page.waitForSelector("#btnLivePlay:enabled");
    assert.deepEqual(calls.map(c => c.action), ["play", "stop", "play", "pause", "stop"]);
    await page.setViewportSize({ width: 390, height: 844 });
    const panel = await page.locator(".live-card").boundingBox();
    assert.ok(panel.x + panel.width <= 390, "live panel exceeds phone width");
    if (process.env.UI_MOBILE) await page.locator(".live-card").screenshot({ path: process.env.UI_MOBILE });
    status = null;
    await page.evaluate(() => pollLiveStatus());
    await page.waitForSelector("#btnLivePlay:disabled");
    assert.match(await byId("liveStatusBadge").textContent(), /OFFLINE/);
    assert.equal(await stop.isEnabled(), true);
    assert.deepEqual(errors, []);
    console.log("PASS desktop/phone, no volume reset, cancellation, delayed response, explicit fallback, pause, project switch, offline");
  } finally {
    await browser.close();
  }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
