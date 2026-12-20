// Record the README demo from the real dashboard: docs/img/demo.mp4, demo.gif and dashboard.png.
//   node scripts/record_dashboard.mjs        (--still: only the picture; --check: open every recording, a phone-sized screen and the details page, and report errors)
// Needs Google Chrome, ffmpeg and dashboard/video/A2.mp4. Silent; opens no window and no port.
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const root = join(dirname(fileURLToPath(import.meta.url)), ".."), tmp = mkdtempSync(join(tmpdir(), "liftlog-")), img = join(root, "docs/img");
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", ["--headless=new", "--remote-debugging-pipe", "--mute-audio", "--no-first-run",
  "--hide-scrollbars", `--user-data-dir=${tmp}/profile`, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
let id = 0, buf = ""; const wait = new Map();
chrome.stdio[4].on("data", d => { buf += d; let i; while ((i = buf.indexOf("\0")) >= 0) { const m = JSON.parse(buf.slice(0, i)); buf = buf.slice(i + 1); if (wait.has(m.id)) { const [ok, no] = wait.get(m.id); wait.delete(m.id); m.error ? no(new Error(m.error.message)) : ok(m.result); } } });
const send = (method, params = {}, sessionId) => new Promise((ok, no) => { wait.set(++id, [ok, no]); chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0"); });
chrome.on("exit", () => wait.forEach(([, no]) => no(new Error("Chrome stopped"))));
try {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" }), { sessionId: s } = await send("Target.attachToTarget", { targetId, flatten: true });
  const js = async e => { const r = await send("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true }, s); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails)); return r.result.value; };
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false }, s);
  await send("Page.navigate", { url: pathToFileURL(join(root, "dashboard/index.html")).href }, s);
  for (let i = 0; !(await js("!!window.liftlog && liftlog.ready()").catch(() => false)); i++) { if (i > 150) throw new Error("the dashboard did not load"); await new Promise(r => setTimeout(r, 100)); }
  if (process.argv[2] === "--check") {
    const errors = []; chrome.stdio[4].on("data", d => { for (const m of String(d).split("\0")) if (m.includes('"Runtime.exceptionThrown"')) errors.push(m.slice(0, 400)); });
    await send("Runtime.enable", {}, s);
    for (const v of await js("LIFTLOG_INDEX.videos.map(v => v.id).sort()")) {
      await js(`(() => { const p = document.getElementById("pick"); p.value = "${v}"; p.onchange(); })()`); await new Promise(r => setTimeout(r, 700));
      console.log(v, "|", await js(`[find.textContent, why.textContent, go.textContent, document.querySelectorAll(".lift").length + " lifts", liftlog.ready() ? "video ok" : "NO VIDEO", msg.hidden ? "" : "MESSAGE SHOWN", document.documentElement.scrollWidth > innerWidth ? "TOO WIDE" : ""].join(" | ")`));
    }
    const pic = async f => writeFileSync(f, Buffer.from((await send("Page.captureScreenshot", { format: "png" }, s)).data, "base64"));
    await js(`(() => { rate.value = 100; rate.oninput(); return cost.textContent; })()`);
    await send("Emulation.setDeviceMetricsOverride", { width: 393, height: 1250, deviceScaleFactor: 1, mobile: true }, s); await js(`(() => { const p = document.getElementById("pick"); p.value = "A2"; p.onchange(); })()`); await new Promise(r => setTimeout(r, 900));
    console.log("phone:", await js("document.documentElement.scrollWidth > innerWidth ? 'TOO WIDE' : 'fits'")); await pic(join(tmpdir(), "liftlog_phone.png"));
    await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false }, s);
    await send("Page.navigate", { url: pathToFileURL(join(root, "dashboard/details.html")).href + "#v=A2&m=claude_reader_current&play=0&tab=accuracy" }, s); await new Promise(r => setTimeout(r, 1800));
    console.log("details:", await js("document.title + ' | ' + document.getElementById('step-tiles').innerText.replace(/\\n+/g, ' / ').slice(0, 160)")); await pic(join(tmpdir(), "liftlog_details.png"));
    console.log(errors.length, "page errors", errors.join("\n")); process.exitCode = errors.length ? 1 : 0; throw "done";
  }
  await js(`document.head.append(Object.assign(document.createElement("style"), { textContent: "*{transition:none!important}" }))`);     // moments are far apart: no half-finished fades
  let n = 0; const shot = async (file, format = "jpeg") => writeFileSync(file, Buffer.from((await send("Page.captureScreenshot", { format, ...(format === "jpeg" ? { quality: 93 } : {}) }, s)).data, "base64"));
  const frame = async () => shot(`${tmp}/${String(n++).padStart(4, "0")}.jpg`);
  const L = await js("liftlog.lifts().map(x => [x.n, x.a, x.b, x.s, x.full])"), full = L.filter(x => x[4]), worst = full.reduce((a, b) => b[3] > a[3] ? b : a);
  const run = async ([, a, b], count) => { for (let i = 0; i < count; i++) { await js(`liftlog.seek(${a + (b - a) * i / (count - 1)})`); await frame(); } };
  if (process.argv[2] !== "--still") {
    await run(full[0], 110);                                             // one usual lift
    await js(`(() => { const c = document.createElement("div"); c.id = "cur"; c.style.cssText = "position:fixed;width:26px;height:26px;border-radius:50%;background:#ffffffaa;border:2px solid #10151c;z-index:9"; document.body.append(c); })()`);
    const [x, y] = await js(`(() => { const r = document.getElementById("go").getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
    for (let i = 1; i <= 12; i++) { const t = Math.min(1, i / 9); await js(`Object.assign(cur.style, { left: "${900 + (x - 900) * t - 13}px", top: "${600 + (y - 600) * t - 13}px", transform: "scale(${i > 10 ? .7 : 1})" })`); await frame(); }
    await js("cur.remove()"); await run(worst, 130);                      // then the slowest one
  }
  await js(`liftlog.seek(${worst[1] + (worst[2] - worst[1]) * .42})`); await shot(join(img, "dashboard.png"), "png");
  console.log(JSON.stringify(await js("liftlog.numbers()")), n, "frames");
  if (n) {
    const ff = a => execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-threads", "4", ...a]);
    ff(["-framerate", "12", "-i", `${tmp}/%04d.jpg`, "-vf", "tpad=stop_mode=clone:stop_duration=1.5", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", join(img, "demo.mp4")]);
    ff(["-i", join(img, "demo.mp4"), "-filter_complex", "fps=6,scale=880:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=112:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", join(img, "demo.gif")]);
  }
} catch (e) { if (e !== "done") { console.error(e); process.exitCode = 1; } } finally { const gone = new Promise(r => chrome.once("exit", r)); chrome.kill(); await Promise.race([gone, new Promise(r => setTimeout(r, 4000))]); rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); }
