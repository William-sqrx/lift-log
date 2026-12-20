/* The front page: what one recording says about the crane's time. Everything shown is worked out here from
   the saved answer of one method (METHOD) in data/<video>.js. The comparison with a person's labels is in details.html. */
(function () {
  "use strict";
  var METHOD = "claude_reader_current", FIRST = "A2";            // A2: the longest recording, with the most lifts
  var NAME = ["Waiting", "Hooking up", "Lifting", "Positioning", "Hook returning", "Not sure"];
  var COL = ["#8b949e", "#d28e05", "#338ced", "#e24d8b", "#00a888", "#4b535e"];
  var $ = function (id) { return document.getElementById(id); };
  var V, M, steps, lifts, slow, typical, extra, pos = 0, video = $("video");

  function el(tag, cls, text, style) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; if (style) e.style.cssText = style; return e; }
  function min(s) { return Math.round(s / 60); }
  function median(a) { var b = a.slice().sort(function (x, y) { return x - y; }), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; }
  function clock(s) { var p = function (n) { return (n < 10 ? "0" : "") + n; }; return Math.floor(s / 3600) + ":" + p(Math.floor(s % 3600 / 60)) + ":" + p(s % 60); }
  // frame ids skip the parts that were not recorded; positions count recorded seconds
  function posOf(f) { var k = f - V.first_frame; V.gaps.forEach(function (g) { if (f >= g[1]) k -= g[1] - g[0] - 1; }); return k; }
  function pc(k) { return 100 * k / V.seconds + "%"; }

  function read() {
    steps = new Int8Array(V.seconds);
    M.runs.forEach(function (r) { steps.fill(r[0], posOf(r[1]), posOf(r[2]) + 1); });
    lifts = M.lifts.map(function (L) { return { n: L.n, a: posOf(L.start), b: posOf(L.end), s: L.length, split: L.split, full: L.start_seen && L.end_seen }; });
    var full = lifts.filter(function (L) { return L.full; });
    typical = full.length >= 3 ? median(full.map(function (L) { return L.s; })) : null;
    slow = typical ? full.filter(function (L) { return L.s > typical; }) : [];
    extra = slow.reduce(function (t, L) { return t + L.s - typical; }, 0);
    return full;
  }

  function finding(full) {
    var tot = [0, 0, 0, 0, 0, 0]; steps.forEach(function (k) { tot[k]++; });
    var go = $("go"), target, worst;
    if (typical) {
      worst = full.reduce(function (a, b) { return b.s > a.s ? b : a; });
      var over = [0, 1, 2, 3, 4].map(function (k) {                // in which step were the slow lifts slower than usual?
        var usual = median(full.map(function (L) { return L.split[k]; }));
        return slow.reduce(function (t, L) { return t + Math.max(0, L.split[k] - usual); }, 0);
      }), sum = over.reduce(function (a, b) { return a + b; }, 0), k = over.indexOf(Math.max.apply(null, over));
      $("find").replaceChildren(el("b", "", min(extra)), " crane minutes went on slower-than-usual lifts");
      $("why").textContent = "A typical lift here takes " + min(typical) + " minutes. Lift " + worst.n + " took " + min(worst.s) + "." +
        (over[k] > sum / 2 ? " Most of the extra time was " + NAME[k].toLowerCase() + "." : "");
      target = worst; go.textContent = "Watch the slowest lift";
    } else {
      var top = tot.indexOf(Math.max.apply(null, tot));
      $("find").textContent = NAME[top] + " took " + Math.round(100 * tot[top] / V.seconds) + "% of the crane’s time";
      $("why").textContent = "This recording has too few complete lifts to say what a usual one takes.";
      target = full[0] || lifts[0]; go.textContent = "Watch lift " + target.n;
    }
    go.onclick = function () { seek(target.a); play(true); };
    var most = tot.indexOf(Math.max.apply(null, tot)), k5 = $("kpis"); k5.replaceChildren();
    [["Lifts", lifts.length, full.length + " filmed from start to end"],
     ["Typical lift", typical ? min(typical) + " min" : "–", typical ? "half are faster, half slower" : "too few complete lifts"],
     ["Crane speed", (lifts.length / (V.seconds / 3600)).toFixed(1) + " lifts an hour", "per recorded hour"],
     ["Bottleneck", NAME[most], Math.round(100 * tot[most] / V.seconds) + "% of the crane’s time", most],
     ["Waiting", min(tot[0]) + " min", "nothing on the hook"]].forEach(function (x) {
      var d = el("div"), b = el("b", "", x[1]); if (x[3] != null) b.prepend(el("i", "", null, "background:" + COL[x[3]])); d.append(el("small", "", x[0]), b, el("em", "", x[2])); k5.append(d);
    });
    $("all").textContent = (V.seconds / 3600).toFixed(1) + " hours recorded";
    $("total").replaceChildren(); $("mins").replaceChildren();
    tot.map(function (s, k) { return [s, k]; }).filter(function (x) { return x[0]; }).sort(function (a, b) { return b[0] - a[0]; }).forEach(function (x) {
      $("total").append(el("i", "", null, "flex:" + x[0] + ";background:" + COL[x[1]]));
      var m = el("span"); m.append(el("i", "", null, "background:" + COL[x[1]]), NAME[x[1]] + " ", el("b", "", min(x[0]) + " min")); $("mins").append(m);
    });
    $("costcard").hidden = !typical;
    $("cost-l").textContent = "What those " + min(extra) + " extra minutes cost"; cost();
  }
  function cost() { var r = parseFloat($("rate").value); $("cost").textContent = r > 0 ? Math.round(r * extra / 3600).toLocaleString("en") : "–"; }

  function list() {
    var box = $("lifts"), long = Math.max.apply(null, lifts.map(function (L) { return L.s; }));
    box.replaceChildren();
    $("typ").textContent = typical ? "dashed line: typical, " + min(typical) + " min" : "";
    lifts.forEach(function (L) {
      var b = el("button", "lift"), len = el("span", "len"), x = 0, m = el("span", "m", min(L.s) + " min");
      L.split.forEach(function (s, k) { if (s) len.append(el("u", "", null, "left:" + 100 * x / long + "%;width:calc(" + 100 * s / long + "% - 1px);background:" + COL[k] + (L.full ? "" : ";opacity:.45"))); x += s; });
      if (typical) len.append(el("span", "typ", null, "left:" + 100 * typical / long + "%"));
      if (!L.full) m.append(el("small", "", "cut off")); else if (typical && L.s > 1.25 * typical) m.append(el("em", "", "+" + min(L.s - typical)));
      b.append(el("span", "n", L.n), len, m); b.title = "Go to lift " + L.n; b.onclick = function () { seek(L.a); };
      L.row = b; box.append(b);
    });
  }

  function checkLine() {                                             // this recording against a person's timing, full lifts only
    var e = M.lifts.map(function (L) { var t = L.check && V.true.lifts.find(function (x) { return x.n === L.check.true; }); return t && t.start_seen && t.end_seen ? Math.abs(L.length - t.length) : null; }).filter(function (x) { return x != null; });
    $("check").textContent = e.length >= 3 ? "Checked against a person’s timing: a typical lift here is " + Math.round(median(e)) + " seconds off." : "";
  }

  function cranes() {
    var box = $("cranes"), all = (window.LIFTLOG_ACCURACY || {}).recordings; box.replaceChildren(); $("compare").hidden = !all; if (!all) return;
    var top = el("div", "crane top"); ["Recording", "Lifts", "Lifts an hour", "Typical lift", "Where the time went", "Bottleneck"].forEach(function (t) { top.append(el("span", "", t)); }); box.append(top);
    all.forEach(function (r) {
      var b = el("button", "crane" + (r.id === V.id ? " on" : "")), bar = el("span", "total"), last = el("span");
      r.seconds_per_step.map(function (s, k) { return [s, k]; }).filter(function (x) { return x[0]; }).sort(function (a, c) { return c[0] - a[0]; }).forEach(function (x) { bar.append(el("i", "", null, "flex:" + x[0] + ";background:" + COL[x[1]])); });
      last.append(el("i", "", null, "background:" + COL[r.bottleneck]), NAME[r.bottleneck] + " ", el("small", "", Math.round(r.bottleneck_percent) + "%"));
      b.append(el("span", "", "Site " + r.id[0] + ", " + r.id), el("span", "", r.lifts), el("span", "", r.lifts_per_hour.toFixed(1)), el("span", "", r.typical_min ? min(r.typical_min * 60) + " min" : "–"), bar, last);
      b.onclick = function () { open(r.id); window.scrollTo({ top: 0, behavior: "smooth" }); }; box.append(b);
    });
  }

  function timeline() {
    var segs = $("segs"), a = 0; segs.replaceChildren(); $("nums").replaceChildren(); V.segs = [];
    for (var i = 1; i <= V.seconds; i++) if (i === V.seconds || steps[i] !== steps[a]) {
      var s = el("div", "seg", null, "left:" + pc(a) + ";width:calc(" + pc(i - a) + " - 1px);background:" + COL[steps[a]]);
      segs.append(s); V.segs.push([a, s]); a = i;
    }
    V.gaps.forEach(function (g) { var d = el("div", "gap", null, "left:" + pc(posOf(g[1]))); d.title = "Not recorded for " + min(g[1] - g[0]) + " min"; segs.append(d); });
    lifts.forEach(function (L) { L.num = el("span", "", "Lift " + L.n, "left:" + pc((L.a + L.b) / 2)); if (L.b - L.a > V.seconds / 34) $("nums").append(L.num); });
    $("bar").setAttribute("aria-valuemax", V.seconds - 1);
  }

  // RF-DETR's own boxes, steadied over a few seconds. They are only drawn: the steps do not use them.
  function box(list, k) {
    var s = [0, 0, 0, 0], n = 0;
    if (!list || !list[k]) return null;
    for (var i = Math.max(0, k - 4); i <= Math.min(list.length - 1, k + 4); i++) if (list[i]) { n++; for (var j = 0; j < 4; j++) s[j] += list[i][j]; }
    return s.map(function (v) { return v / n; });
  }
  // The scene: the world stays dark and grey; the module is lit up in its own colours, with its path so far as a ribbon.
  function boxes(L) {
    var c = $("boxes"), d = Math.min(2, devicePixelRatio || 1), w = c.width = c.clientWidth * d, h = c.height = c.clientHeight * d, g = c.getContext("2d"), u = w / 960, col = COL[steps[pos]];
    if (!V.shapes || !video.videoWidth) return;
    var cr = box(V.shapes.crane, pos), m = L && box(V.shapes.module, pos);
    g.lineCap = g.lineJoin = "round";
    if (L) {
      var pts = [], far = 0;
      for (var k = L.a; k <= pos; k += 4) { var b = box(V.shapes.module, k); if (b) { pts.push([b[0] * w, b[1] * h]); far = Math.max(far, Math.hypot(b[0] * w - pts[0][0], b[1] * h - pts[0][1])); } }
      if (m && far > 30 * u) {
        g.beginPath(); pts.forEach(function (q, i) { i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); });
        g.strokeStyle = col; g.globalAlpha = .2; g.lineWidth = 20 * u; g.stroke(); g.globalAlpha = .85; g.lineWidth = 2 * u; g.shadowColor = col; g.shadowBlur = 12 * u; g.stroke(); g.shadowBlur = 0; g.globalAlpha = 1;
      }
    }
    if (cr) {                                                        // the crane: four thin corners
      var x = (cr[0] - cr[2] / 2) * w, y = (cr[1] - cr[3] / 2) * h, X = x + cr[2] * w, Y = y + cr[3] * h, l = 20 * u;
      g.beginPath(); [[x, y, 1, 1], [X, y, -1, 1], [X, Y, -1, -1], [x, Y, 1, -1]].forEach(function (q) { if (q[1] > .78 * h && Math.abs(q[0] - w / 2) < .24 * w) return; g.moveTo(q[0], q[1] + q[3] * l); g.lineTo(q[0], q[1]); g.lineTo(q[0] + q[2] * l, q[1]); });
      g.strokeStyle = "rgba(240,243,246,.75)"; g.lineWidth = 1.6 * u; g.stroke();
    }
    if (m) {
      var a = (m[0] - m[2] / 2) * w, e = (m[1] - m[3] / 2) * h, W = m[2] * w, H = m[3] * h;
      g.save(); g.beginPath(); g.roundRect(a, e, W, H, 7 * u); g.shadowColor = col; g.shadowBlur = 34 * u; g.fillStyle = col; g.fill(); g.shadowBlur = 0; g.clip();
      g.filter = "brightness(.82)"; g.drawImage(video, 0, 0, w, h); g.filter = "none"; g.globalAlpha = .36; g.fillRect(a, e, W, H); g.restore();
      g.beginPath(); g.roundRect(a, e, W, H, 7 * u); g.strokeStyle = col; g.lineWidth = 2.2 * u; g.stroke();
    }
  }

  function show() {
    var k = steps[pos], L = lifts.find(function (x) { return pos >= x.a && pos <= x.b; });
    document.documentElement.style.setProperty("--acc", COL[k]); $("now-s").textContent = NAME[k];
    $("now-l").textContent = L ? "Lift " + L.n + " · " + (min(pos - L.a) || "under 1") + " min" : "Between lifts";
    $("head").style.left = pc(pos); $("clock").textContent = clock(pos) + " / " + clock(V.seconds);
    V.segs.forEach(function (s, i) { s[1].classList.toggle("later", s[0] > pos); s[1].classList.toggle("cur", s[0] <= pos && (i + 1 === V.segs.length || V.segs[i + 1][0] > pos)); });
    lifts.forEach(function (x) { x.row.classList.toggle("on", x === L); x.num.className = x === L ? "on" : ""; });
    $("bar").setAttribute("aria-valuenow", pos); $("bar").setAttribute("aria-valuetext", NAME[k] + (L ? ", lift " + L.n : ""));
    boxes(L);
  }
  function seek(k) { pos = Math.max(0, Math.min(V.seconds - 1, Math.round(k))); video.currentTime = (pos + .5) / V.video.fps; show(); }
  function play(on) { if (on) { video.playbackRate = 2; var p = video.play(); if (p) p.catch(function () {}); } else video.pause(); }
  function tick() { if (!video.paused && V) { var k = Math.min(V.seconds - 1, Math.floor(video.currentTime * V.video.fps)); if (k !== pos) { pos = k; show(); } } requestAnimationFrame(tick); }

  var want;
  function open(id) {
    play(false); want = id;
    var go = function () {
      if (want !== id) return;                                        // another recording was picked while this one was loading
      V = window.LIFTLOG_VIDEOS[id]; M = V.methods[METHOD]; var full = read();
      finding(full); list(); checkLine(); cranes(); timeline(); $("msg").hidden = true;
      var packed = window.LIFTLOG_PACKED;                             // the single file carries its videos inside (scripts/make_single_file.py)
      if (packed && !packed[id]) { video.removeAttribute("src"); video.load(); $("msg").textContent = "The video of this recording is not in this file. The lift log works without it."; $("msg").hidden = false; }
      else video.src = packed ? URL.createObjectURL(new Blob([Uint8Array.from(atob(packed[id]), function (c) { return c.charCodeAt(0); })], { type: "video/mp4" })) : V.video.src; $("pick").value = id;
      $("boxnote").textContent = V.shapes ? "Boxes are drawn by RF-DETR for orientation only." : "";
      $("key").replaceChildren(); NAME.forEach(function (n, k) { if (k < 5) { var s = el("span"); s.append(el("i", "", null, "background:" + COL[k]), n); $("key").append(s); } });
      seek(lifts[0] ? (lifts.find(function (L) { return L.full; }) || lifts[0]).a : 0);
    };
    if (window.LIFTLOG_VIDEOS && window.LIFTLOG_VIDEOS[id]) return go();
    var s = document.createElement("script"); s.src = "data/" + id + ".js"; s.onload = go; document.head.append(s);
  }

  window.LIFTLOG_INDEX.videos.slice().sort(function (a, b) { return a.id < b.id ? -1 : 1; }).forEach(function (v) {
    var o = el("option", "", "Site " + v.site + ", recording " + v.id + " (" + (v.seconds / 3600).toFixed(1) + " h)"); o.value = v.id; $("pick").append(o);
  });
  $("pick").onchange = function () { open(this.value); };
  $("play").onclick = function () { play(video.paused); };
  $("rate").oninput = cost;
  video.onplay = function () { $("play").textContent = "Pause"; }; video.onpause = function () { $("play").textContent = "Play"; };
  video.onseeked = video.onloadeddata = function () { if (V) show(); }; video.onerror = function () { $("msg").hidden = false; };
  var bar = $("bar"), at = function (e) { var r = bar.getBoundingClientRect(); seek((e.clientX - r.left) / r.width * V.seconds); };
  bar.onpointerdown = function (e) { bar.setPointerCapture(e.pointerId); at(e); }; bar.onpointermove = function (e) { if (e.buttons) at(e); };
  bar.onkeydown = function (e) { var d = { ArrowRight: 10, ArrowLeft: -10 }[e.key]; if (d) { seek(pos + d * (e.shiftKey ? 6 : 1)); e.preventDefault(); } };
  window.onresize = function () { if (V) show(); };
  // used by scripts/record_dashboard.mjs to take one picture per moment
  window.liftlog = { seek: function (k) { return new Promise(function (ok) { video.addEventListener("seeked", function () { requestAnimationFrame(function () { requestAnimationFrame(ok); }); }, { once: true }); seek(k); }); },
    ready: function () { return !!V && video.readyState >= 2; }, lifts: function () { return lifts; },
    numbers: function () { return { video: V.id, lifts: lifts.length, full: lifts.filter(function (L) { return L.full; }).length, typical_min: typical / 60, extra_min: extra / 60 }; } };
  open((location.hash.match(/v=(\w+)/) || [])[1] || FIRST); tick();
})();
