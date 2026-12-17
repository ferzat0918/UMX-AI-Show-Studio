// Intercept every HTTP request. No real agent, gateway, cookies, lights or audio.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");
const origin = "http://studio.invalid", web = path.join(__dirname, "..", "web");
const job = { job_id: "show_20261217_000000_abcdef", filename: "Just The Two Of Us", status: "completed" };
const manifest = {
  ...job, mode:"whole_song_v1", acoustic:{sections:[], bpm:94}, context_info:{frames:11581,tracks:20},
  whole_program:{source:"",model:"mock"}, metrics:{frame_count:11581},
  artifacts:{director_preview_url:"/none"}, downlights:{format:"UMXDL001", fixtures_used:20},
};
const idle = {ok:true, playing:false, prepared:false, play_generation:7, downlight_mode:"off",
  xschedule_available:true, engine:"xschedule", downlight_protocol:"UMXCLK01", brightness_pct:100, gamma:1 };
let st = idle;
let relay = {ok:true, mode:"off", attached:true, ready:false, verified:false};
const writes = [], errors = [];
(async () => {
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:900},serviceWorkers:"block"});
    page.setDefaultTimeout(5500);
    page.on("pageerror", e => errors.push(e.message));
    await page.route("**/*", r => {
      const req = r.request(), u = new URL(req.url()), p = u.pathname;
      if(u.origin !== origin) return r.abort();
      if(["/","/app.js","/styles.css"].includes(p))
        return r.fulfill({path:path.join(web,p==="/"?"index.html":p.slice(1))});
      if(p==="/api/jobs") return r.fulfill({json:{jobs:[job]}});
      if(p==="/api/jobs/"+job.job_id) return r.fulfill({json:{...job, manifest}});
      if(p==="/api/live/status") return r.fulfill({json:st});
      if(p==="/api/live/downlights") return r.fulfill({json:relay});
      if(req.method()==="POST"){
        writes.push(p);
        if(p.endsWith("/check-downlights")) return r.fulfill({json:{ok:true,frames:11581,
          steps:6434,fixtures_used:20,protected_slots:432,live_output:false}});
        if(p==="/api/live/play"){
          const body=req.postDataJSON();
          assert(!body.downlight_ticket);
          assert.equal(body.downlight_mode, relay.ready ? "titan" : "monitor");
          st={...idle,playing:true,job_id:job.job_id,downlight_mode:body.downlight_mode};
          relay={...relay,job_id:job.job_id,mode:body.downlight_mode,frames:27,lit:6};
        } else if(p==="/api/live/stop") {
          st=idle;
          relay={...relay,mode:"off"};
        }
        return r.fulfill({json:st});
      }
      return r.abort();
    });
    await page.goto(origin);
    const get = id=>page.locator("#"+id);
    const sel=get("downlightMode"), play=get("btnLivePlay"), stop=get("btnLiveStop");
    await page.waitForSelector("#downlightMode:enabled");
    assert.equal(await sel.inputValue(), "off");
    assert(await sel.locator('[value="titan"]').isDisabled());
    await get("checkDownlights").click();
    await page.getByText(/其余 432 路保持为零/).waitFor();
    assert.deepEqual(writes,["/api/jobs/"+job.job_id+"/check-downlights"]);
    if(process.env.TITAN_CAPTURE) await page.locator(".live-card").screenshot({path:process.env.TITAN_CAPTURE+"/check.png"});
    relay={...relay,mode:"monitor"};
    await page.evaluate(()=>pollRelay());
    assert(await sel.isDisabled());
    assert(await get("checkDownlights").isDisabled());
    assert(await get("titanCheck").isHidden());
    assert(await play.isEnabled());
    relay={...relay,mode:"off"};
    await page.evaluate(()=>pollRelay());
    await sel.selectOption("monitor");
    assert.match(await get("titanHint").textContent(),/现场播放会启动灯膜/);
    await get("liveEngine").selectOption("legacy");
    assert.equal(await sel.inputValue(),"off");
    assert(await sel.isDisabled());
    await get("liveEngine").selectOption("xschedule");
    await sel.selectOption("monitor");
    await play.click();
    await page.evaluate(()=>pollRelay());
    await page.getByText(/已收 27 帧 · 当前 6 盏/).waitFor();
    assert(await get("titanCheck").isHidden());
    await stop.click();
    await page.waitForSelector("#btnLivePlay:enabled");
    assert.equal(await sel.inputValue(),"off");
    relay={...relay,ready:true,verified:true};
    await page.evaluate(()=>pollRelay());
    await sel.selectOption("titan");
    page.once("dialog",d=>d.dismiss());
    await play.click();
    assert.equal(writes.length,3);
    page.once("dialog",d=>d.accept());
    await play.click();
    await page.evaluate(()=>pollRelay());
    await page.getByText(/老虎控台输出中/).waitFor();
    await stop.click();
    await page.waitForSelector("#btnLivePlay:enabled");
    assert.equal(await sel.inputValue(),"off");
    await page.evaluate(()=>pollRelay());
    await sel.selectOption("titan");
    relay=null;
    await page.evaluate(()=>pollRelay());
    assert(await play.isDisabled());
    await sel.selectOption("off");
    assert(await play.isEnabled());
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    if(process.env.TITAN_CAPTURE) await page.locator(".live-card").screenshot({path:process.env.TITAN_CAPTURE+"/offline-mobile.png"});
    assert.deepEqual(errors,[]);
    assert.equal(writes.length,5);
    console.log("PASS offline track check, monitor sync, guarded enable, stop reset, unavailable relay, phone");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
