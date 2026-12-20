/* Lift log dashboard. Plain JS, no libraries. Every number comes from data/*.js
   (scripts/export_dashboard.py). The Replay view only re-plays the system's saved
   answer: at moment t it shows what follows from the answer up to t. The shapes on the
   stage are the trained detector's own boxes (data/<video>.js "shapes"), never the
   dataset's. One canvas, one requestAnimationFrame loop that runs only while playing
   or while something is still easing. */
(function () {
  "use strict";

  var IDX = window.LIFTLOG_INDEX;
  var STEPS = IDX.steps.concat("Not sure");   // label 5: the method would not say; never counted as right
  var NOT_RUN = IDX.not_run;
  // step colours tuned for a dark stage (same values as --s-0..4 in details.html)
  var RGB = [[139, 148, 158], [210, 142, 5], [51, 140, 237], [226, 77, 139], [0, 168, 136], [96, 101, 110]];
  var COLORS = RGB.map(function (c) { return "rgb(" + c.join(",") + ")"; });
  var SPEEDS = [30, 60, 120];
  var DWELL_FULL_S = 600;                   // the current dot's line is full after 10 min in a step
  var METHODS = {};
  IDX.methods.forEach(function (m) { METHODS[m.key] = m; });

  var state = { vid: null, method: null, tab: "replay", truth: false, speed: 60 };
  var V = null, M = null;                   // video data, system entry (or null)
  var $ = function (id) { return document.getElementById(id); };
  var video = $("video");

  // ------------------------------------------------------------ formatting
  function pad(n) { return (n < 10 ? "0" : "") + n; }
  function clock(fid) {                          // recording time of a frame id
    var t = fid - 1, h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    return h ? h + ":" + pad(m) + ":" + pad(s) : m + ":" + pad(s);
  }
  function dur(sec) {
    var s = Math.round(sec), nb = "\u00a0";
    if (s < 60) return s + nb + "s";
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    if (h) return h + nb + "h " + m + nb + "min";
    return m + nb + "min" + (r ? " " + r + nb + "s" : "");
  }
  function signed(s) { return (s > 0 ? "+" : s < 0 ? "\u2212" : "") + Math.abs(s) + "\u00a0s"; }
  function pct(x) { return (x * 100).toFixed(1) + "%"; }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }
  function median(a) {
    if (!a.length) return null;
    var b = a.slice().sort(function (x, y) { return x - y; }), m = b.length >> 1;
    return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
  }
  function el(tag, attrs, kids) {
    var e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "class") e.className = attrs[k];
      else if (k === "style") e.setAttribute("style", attrs[k]);
      else e.setAttribute(k, attrs[k]);
    });
    (kids || []).forEach(function (c) { if (c != null) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function chip(k) { return el("span", { class: "chip", style: "background:" + COLORS[k], "aria-hidden": "true" }); }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function methodName() { return METHODS[state.method].name; }
  // a system lift against the author's lifts: {text, bad}, or null when there is nothing to say
  function verdict(c, lim) {
    if (!c) return null;
    if (c.true == null) return { text: "matches no true lift", bad: true };
    if (c.timed_right == null) return { text: "true lift partly seen, timing not judged", bad: false };
    if (c.timed_right) return { text: "timed right", bad: false };
    var parts = [];
    function part(name, d) { if (Math.abs(d) > lim) parts.push(name + " " + dur(Math.abs(d)) + (d > 0 ? " late" : " early")); }
    part("start", c.start); part("end", c.end);
    return { text: parts.join(", "), bad: true };
  }
  function limit() { return M ? M.scores.timed_within_s : 60; }

  // ------------------------------------------------------------ positions and frame ids
  // position k = k-th recorded second = video frame k; frame ids skip recording gaps
  function fidAt(k) {
    var f = V.first_frame + k;
    for (var i = 0; i < V.gaps.length; i++) { if (f > V.gaps[i][0]) f += V.gaps[i][1] - V.gaps[i][0] - 1; else break; }
    return f;
  }
  function posOf(f) {
    var k = f - V.first_frame;
    for (var i = 0; i < V.gaps.length; i++) if (f >= V.gaps[i][1]) k -= V.gaps[i][1] - V.gaps[i][0] - 1;
    return k;
  }
  function frameOf(t) { return Math.max(0, Math.min(V.seconds - 1, Math.floor(t * V.video.fps + 1e-4))); }
  function stepAt(runs, f) {
    var lo = 0, hi = runs.length - 1;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1, r = runs[mid];
      if (f < r[1]) hi = mid - 1; else if (f > r[2]) lo = mid + 1; else return mid;
    }
    return -1;
  }
  function liftAt(lifts, f) {
    for (var i = 0; i < lifts.length; i++) if (f >= lifts[i].start && f <= lifts[i].end) return lifts[i];
    return null;
  }

  // ------------------------------------------------------------ derived per video + method
  var D = null;   // { stepPos: Int8Array, events: [], liftsDone: [], ... }
  function finishFrame(L) {            // when a lift can be entered in the log
    return L.end + 1 <= V.last_frame ? L.end + 1 : L.end;
  }
  function prepare() {
    D = { events: [], stepPos: null };
    if (!M) return;
    var n = V.seconds, sp = new Int8Array(n);
    M.runs.forEach(function (r) { for (var f = r[1]; f <= r[2]; f++) sp[posOf(f)] = r[0]; });
    D.stepPos = sp;
    var liftStart = {};
    M.lifts.forEach(function (L) { liftStart[L.start] = L; });
    var ev = D.events, prev = null;
    M.runs.forEach(function (r, i) {
      if (i === 0) ev.push({ f: r[1], k: r[0], text: "Recording starts: " + STEPS[r[0]] });
      else if (prev[0] !== r[0] || prev[2] + 1 !== r[1]) {
        if (prev[2] + 1 !== r[1] && prev[0] === r[0]) { /* same step resumes after a gap */ }
        else if (liftStart[r[1]]) ev.push({ f: r[1], k: r[0], text: "Lift " + liftStart[r[1]].n + " started: " + STEPS[r[0]] });
        else ev.push({ f: r[1], k: r[0], text: STEPS[r[0]] + " started" });
      }
      prev = r;
    });
    V.gaps.forEach(function (g) {
      ev.push({ f: g[1], k: null, text: "Gap in the recording: " + dur(g[1] - g[0] - 1) + " not recorded" });
    });
    M.lifts.forEach(function (L) {
      var t;
      if (!L.end_seen) t = "Lift " + L.n + " cut off by " + (L.end === V.last_frame ? "the end of the recording" : "a gap in the recording") + ", " + dur(L.length) + " seen";
      else if (!L.start_seen) t = "Lift " + L.n + " finished, " + dur(L.length) + " seen (began before the recording)";
      else t = "Lift " + L.n + " finished, " + dur(L.length);
      var sh = !L.end_seen ? "Lift " + L.n + " cut off \u00b7 " + dur(L.length) + " seen" : "Lift " + L.n + " finished \u00b7 " + dur(L.length);
      ev.push({ f: finishFrame(L), k: null, text: t, lift: L.n, short: sh });
    });
    ev.sort(function (a, b) { return a.f - b.f; });
  }

  // ------------------------------------------------------------ loading
  function loadVideo(id, done) {
    var have = window.LIFTLOG_VIDEOS && window.LIFTLOG_VIDEOS[id];
    if (have) return done(have);
    var s = document.createElement("script");
    s.src = "data/" + id + ".js";
    s.onload = function () { done(window.LIFTLOG_VIDEOS[id]); };
    s.onerror = function () { $("stagemsg").hidden = false; $("stagemsg").textContent = "Could not load data/" + id + ".js. Run scripts/export_dashboard.py."; };
    document.body.appendChild(s);
  }

  // ------------------------------------------------------------ drawer timeline (system against truth)
  var span, f0;
  function x(f) { return (f - f0) / span * 100; }
  function seg(a, b, color, cls) {
    return el("div", { class: cls || "seg", style: "left:" + x(a) + "%;width:" + Math.max((b - a + 1) / span * 100, 0) + "%;" + (color ? "background:" + color + ";min-width:1px;" : "") });
  }
  function drawSteps(node, runs) {
    clear(node);
    if (!runs) { node.appendChild(el("div", { class: "small", style: "position:absolute;left:8px;top:2px;", text: NOT_RUN })); return; }
    runs.forEach(function (r) { node.appendChild(seg(r[1], r[2], COLORS[r[0]])); });
    V.gaps.forEach(function (g) { node.appendChild(seg(g[0] + 1, g[1] - 1, null, "gap")); });
  }
  function diffRuns(a, b) {
    var out = [], i = 0, j = 0;
    while (i < a.length && j < b.length) {
      var lo = Math.max(a[i][1], b[j][1]), hi = Math.min(a[i][2], b[j][2]);
      if (lo <= hi && a[i][0] !== b[j][0]) {
        if (out.length && out[out.length - 1][1] === lo - 1) out[out.length - 1][1] = hi; else out.push([lo, hi]);
      }
      if (a[i][2] < b[j][2]) i++; else j++;
    }
    return out;
  }
  // mark(L) -> {text, bad} or null: shown only while the truth switch is on
  function drawBrackets(node, lifts, mark) {
    clear(node);
    var w = $("tracks").clientWidth || 800, lastRight = -1e9;
    (lifts || []).forEach(function (L, i) {
      var m = state.truth && mark ? mark(L) : null, bad = m && m.bad;
      var nextLeft = i + 1 < lifts.length ? x(lifts[i + 1].start) / 100 * w - 4 : w;
      var b = seg(L.start, L.end, null, "bracket" + (L.partly_seen ? " partly" : "") + (bad ? " bad" : ""));
      var left = x(L.start) / 100 * w;
      var label = String(L.n), long = bad ? L.n + " \u00b7 " + m.text : label;
      var lw = function (t) { return 7 * t.length + 6; };
      if (bad && left >= lastRight && left + lw(long) <= Math.min(w, nextLeft)) label = long;
      if (left >= lastRight && left + lw(label) <= w) { b.appendChild(el("b", { text: label })); lastRight = left + lw(label); }
      b.title = "Lift " + L.n + ": " + clock(L.start) + " to " + clock(L.end) + ", " + dur(L.length) + (L.partly_seen ? " (partly seen)" : "") + (m ? "; " + m.text : "");
      node.appendChild(b);
    });
  }
  function drawAxis() {
    var node = $("t-axis"); clear(node);
    var w = $("tracks").clientWidth || 800, maxTicks = Math.max(2, Math.floor(w / 80));
    var every = [60, 120, 300, 600, 900, 1200, 1800, 3600, 7200].filter(function (s) { return span / s <= maxTicks; })[0] || 7200;
    for (var t = Math.ceil((V.first_frame - 1) / every) * every; t <= V.last_frame - 1; t += every) {
      var p = x(t + 1);
      node.appendChild(el("div", { class: "tick" + (p < 3 ? " first" : p > 97 ? " last" : ""), style: "left:" + p + "%", text: clock(t + 1) }));
    }
  }
  function renderTimeline() {
    f0 = V.first_frame; span = V.last_frame + 1 - f0;
    drawSteps($("t-sys"), M ? M.runs : null);
    drawSteps($("t-true"), V.true.runs);
    var d = $("t-diff"); clear(d);
    if (M) diffRuns(M.runs, V.true.runs).forEach(function (r) { d.appendChild(seg(r[0], r[1], "var(--differ)")); });
    drawBrackets($("t-syslifts"), M ? M.lifts : [], function (L) { return verdict(L.check, limit()); });
    drawBrackets($("t-truelifts"), V.true.lifts, function (L) {
      return M && M.missed_true.indexOf(L.n) >= 0 ? { text: "not found", bad: true } : null;
    });
    drawAxis();
    $("tl").classList.toggle("truth-on", state.truth);
    $("readout").hidden = !state.truth;
  }

  // ------------------------------------------------------------ drawer lists (events, lift cards, readout)
  var live = { k: -1, f: 0, step: undefined, lastText: 0, count: -1, nEvents: 0, nLifts: 0, liveLift: null, lastDom: 0, readout: "" };
  function setText(id, t) { var e = $(id); if (e.textContent !== t) e.textContent = t; }

  function feedItem(e, fresh) {
    var li = el("li", { class: fresh ? "new" : "" }, [el("span", { class: "when", text: clock(e.f) }),
      e.k != null ? chip(e.k) : null, el("span", { text: e.text })]);
    li.addEventListener("click", function () { seekTo(e.f); });
    return li;
  }
  function splitBar(L, label, upTo) {
    var split = L.split;
    if (upTo != null) {               // in-progress lift: split of the seconds so far
      split = [0, 0, 0, 0, 0, 0];
      for (var f = L.start; f <= upTo; f++) split[D.stepPos[posOf(f)]]++;
    }
    var total = split.reduce(function (a, b) { return a + b; }, 0) || 1;
    var bar = el("div", { class: "split", role: "img", "aria-label": label + ": " + split.map(function (s, k) { return s ? STEPS[k] + " " + dur(s) : null; }).filter(Boolean).join(", ") });
    bar.title = bar.getAttribute("aria-label");
    [1, 2, 3, 4, 0, 5].forEach(function (k) { if (split[k]) bar.appendChild(el("div", { style: "width:" + (split[k] / total * 100) + "%;background:" + COLORS[k] })); });
    return bar;
  }
  function liftCard(L, fresh, upTo) {
    var inProgress = upTo != null;
    var len = inProgress ? upTo - L.start + 1 : L.length;
    var v = !inProgress && state.truth ? verdict(L.check, limit()) : null;
    var card = el("div", { class: "card" + (inProgress ? " live" : "") + (fresh ? " new" : "") + (v && v.bad ? " bad" : "") }, [
      el("div", { class: "small" }, [inProgress ? "Lift " + L.n + " in progress" : "Lift " + L.n,
        !inProgress && L.partly_seen ? el("span", { class: "tag", text: "partly seen" }) : null]),
      v ? el("div", { class: "verdict" + (v.bad ? " bad" : ""), text: v.text }) : null,
      el("div", { class: "big", text: dur(len) }),
      splitBar(L, "Lift " + L.n, inProgress ? upTo : null),
      el("div", { class: "small", style: "margin-top:6px", text: clock(L.start) + " to " + (inProgress ? "now" : clock(L.end)) })]);
    card.addEventListener("click", function () { seekTo(L.start); });
    return card;
  }
  function renderLive(f, rebuild) {
    // event feed: newest on top
    var vis = D.events.filter(function (e) { return e.f <= f; });
    var feed = $("feed");
    if (rebuild || vis.length < live.nEvents) {
      clear(feed);
      vis.slice(-80).forEach(function (e) { feed.insertBefore(feedItem(e, false), feed.firstChild); });
      if (!M) feed.appendChild(el("li", { text: methodName() + ": " + NOT_RUN + " on " + V.id }));
    } else {
      for (var i = live.nEvents; i < vis.length; i++) feed.insertBefore(feedItem(vis[i], true), feed.firstChild);
      while (feed.children.length > 80) feed.removeChild(feed.lastChild);
    }
    live.nEvents = vis.length;
    // lift cards: finished lifts plus the one in progress
    var done = M ? M.lifts.filter(function (L) { return finishFrame(L) <= f; }) : [];
    var cur = M ? liftAt(M.lifts, f) : null;
    if (cur && finishFrame(cur) <= f) cur = null;
    var cards = $("cards");
    if (rebuild || done.length !== live.nLifts || (cur ? cur.n : null) !== live.liveLift || cur) {
      var fresh = !rebuild && done.length > live.nLifts;
      clear(cards);
      if (cur) cards.appendChild(liftCard(cur, false, f));
      done.slice().reverse().forEach(function (L, i) { cards.appendChild(liftCard(L, fresh && i === 0, null)); });
      if (!cards.firstChild) cards.appendChild(el("p", { class: "small", text: M ? "No lift finished yet." : NOT_RUN }));
      live.nLifts = done.length; live.liveLift = cur ? cur.n : null;
    }
  }
  function updateReadout(f) {
    if (!state.truth) return;
    var rs = M ? stepAt(M.runs, f) : -1, rt = stepAt(V.true.runs, f);
    var ks = rs >= 0 ? M.runs[rs][0] : null, kt = rt >= 0 ? V.true.runs[rt][0] : null;
    var key = ks + "/" + kt;
    if (key === live.readout) return;
    live.readout = key;
    var r = $("readout"); clear(r);
    r.appendChild(document.createTextNode("Right now: system says " + (ks == null ? NOT_RUN : STEPS[ks]) + ", true is " + STEPS[kt] + ". "));
    if (ks != null) r.appendChild(el("span", { class: ks === kt ? "" : "bad", text: ks === kt ? "Same." : "Differs." }));
  }

  // ------------------------------------------------------------ scores page (Accuracy), unchanged in substance
  function tile(label, value, lines) {
    return el("div", { class: "tile" }, [el("div", { class: "small", text: label }), el("div", { class: "big", text: value })].concat(
      lines.filter(Boolean).map(function (t) { return el("div", { class: "small", text: t }); })));
  }
  // the main score over all eight videos, the same whatever video or method is picked
  function renderStepScore() {
    var d = IDX.step_score, box = $("step-tiles"), body = $("step-table").querySelector("tbody"); clear(box); clear(body);
    var acc = window.LIFTLOG_ACCURACY;
    if (acc) {
      var lt = acc.lift_times, minute = acc.steps.filter(function (x) { return x.allowance_s === 60; })[0];
      box.appendChild(tile("Lift time, typical lift", pct(lt.typical_share_right), [lt.typical_error_s + " s off the author's timing", lt.within_60_s + " of " + lt.lifts + " lifts within a minute"]));
      box.appendChild(tile("Steps, one minute allowed", pct(minute.lifting_and_positioning_as_one), ["with lifting and positioning counted as one", "Always guessing Positioning: " + pct(minute.lifting_and_positioning_as_one_always_positioning)]));
    }
    box.appendChild(tile("Steps, strict", pct(d.share_right), ["every second counts, five steps"]));
    box.appendChild(tile("A second person", pct(d.second_person), ["agreed with the author, on the parts both labelled (" + d.hours.toFixed(1) + " of " + d.of_hours.toFixed(1) + " hours)"]));
    box.appendChild(tile("VLM reader, on those same parts", pct(d.reader_same_parts), ["agreed with the author"]));
    box.appendChild(tile("Always guess Positioning", pct(d.always_positioning), ["reference, no model"]));
    d.by_step.forEach(function (x, k) {
      var c = cell("Step", [chip(k), " " + STEPS[k]]); c.className = "head";
      body.appendChild(el("tr", null, [c, cell("Same step", pct(x.same)), cell("When it differs, mostly", x.mixed_with == null ? "-" : STEPS[x.mixed_with])]));
    });
  }
  function renderSummary() {
    var S = M ? M.summary : null, T = V.true.summary;
    var meta = IDX.videos.filter(function (v) { return v.id === V.id; })[0];
    $("sum-lead").textContent = V.id + ": site " + meta.site + ", " + meta.camera + " camera, " + dur(V.seconds) +
      " recorded. Big numbers: " + methodName() + ". \u201cTrue\u201d: the author's labels.";
    function typical(s) { return s.typical_s == null ? "no lift seen from start to end" : dur(s.typical_s); }
    function longest(s) { return s.longest ? dur(s.longest.s) : "no lift seen from start to end"; }
    var tiles = $("tiles"); clear(tiles);
    tiles.appendChild(tile("Lifts counted", S ? String(S.lifts) : NOT_RUN,
      [S ? (S.partly_seen ? S.partly_seen + " of them partly seen" : "all seen from start to end") : null, "True: " + T.lifts + (T.partly_seen ? " (" + T.partly_seen + " partly seen)" : "")]));
    tiles.appendChild(tile("Typical lift time", S ? typical(S) : NOT_RUN,
      [S && S.fully_seen ? (S.fully_seen === 1 ? "only 1 lift seen from start to end" : "middle value of " + S.fully_seen + " lifts seen from start to end") : null, "True: " + typical(T)]));
    tiles.appendChild(tile("Longest lift", S ? longest(S) : NOT_RUN,
      [S && S.longest ? "lift " + S.longest.lift : null, "True: " + longest(T) + (T.longest ? " (lift " + T.longest.lift + ")" : "")]));
    tiles.appendChild(tile("Crane waiting (Idling)", S ? dur(S.idle_s) : NOT_RUN,
      [S ? pct(S.idle_share) + " of the recording" : null, "True: " + dur(T.idle_s) + " (" + pct(T.idle_share) + ")"]));
  }
  function cell(label, main, sub, extra) {
    var td = el("td", { "data-label": label });
    td.appendChild(el("div", null, [].concat(main, sub ? [el("span", { class: "sub", text: sub })] : [], extra || [])));
    return td;
  }
  function renderLiftLog() {
    var body = $("liftlog").querySelector("tbody"); clear(body);
    var rows = M ? M.table : V.true.lifts.map(function (t) { return { system: null, true: t, diff: null }; });
    var longestN = M && M.summary.longest ? M.summary.longest.lift : null;
    $("log-lead").textContent = M
      ? "One row per lift found by " + methodName() + ", with the true lift it overlaps (\u201ctrue\u201d, and system minus true in seconds). Thick bar: system; thin bar: true. Click a row to watch it."
      : methodName() + ": " + NOT_RUN + " on " + V.id + ". The true lifts are listed.";
    rows.forEach(function (r) {
      var S = r.system, T = r.true, Dd = r.diff, A = S || T, tags = [];
      if ((S && S.partly_seen) || (T && T.partly_seen)) tags.push(el("span", { class: "tag", text: "partly seen" }));
      if (S && S.n === longestN) tags.push(el("span", { class: "tag", text: "longest" }));
      var own = S && M ? M.lifts.filter(function (L) { return L.n === S.n; })[0] : null;
      var vd = S ? verdict(own && own.check, limit()) : (M ? { text: "not found", bad: true } : null);
      if (vd) tags.push(el("span", { class: "tag" + (vd.bad ? " bad" : ""), text: vd.text }));
      var head = S ? cell("Lift", ["Lift " + S.n].concat(tags), T ? "true lift " + T.n : null)
        : cell("Lift", [M ? "Missed" : "True lift " + T.n].concat(tags), M ? "true lift " + T.n : null);
      head.className = "head";
      function trueSub(v, d, fmt) { return T && S ? "true " + fmt(v) + " \u00b7 " + signed(d) : null; }
      var tr = el("tr", { tabindex: "0" }, [head,
        cell("Start", clock(A.start), trueSub(T && T.start, Dd && Dd.start, clock)),
        cell("Lift-off", A.liftoff == null ? "not seen" : clock(A.liftoff),
          Dd && Dd.liftoff != null ? trueSub(T.liftoff, Dd.liftoff, clock) : null),
        cell("End", clock(A.end), trueSub(T && T.end, Dd && Dd.end, clock)),
        cell("Length", dur(A.length), trueSub(T && T.length, Dd && Dd.length, dur)),
        cell("Where the time went", [], null, [splitBar(A, S ? "System" : "True", null)].concat(S && T ? [splitBar(T, "True", null)] : [])),
        cell("Longest step", [chip(A.longest_step), " " + STEPS[A.longest_step] + ", " + dur(A.longest_step_s)],
          S && T ? "true: " + STEPS[T.longest_step] + ", " + dur(T.longest_step_s) : null)]);
      function go() { seekTo(A.start); window.scrollTo(0, 0); }
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
      body.appendChild(tr);
    });
  }
  function errCell(label, e) {
    if (!e || e.median_abs_s == null) return cell(label, "none", "no lift found and seen from start to end");
    return cell(label, dur(Math.round(e.median_abs_s)), "typical, over " + plural(e.n, "lift", "lifts"));
  }
  function headCell(name, sub) { var c = cell("Method", name, sub); c.className = "head"; return c; }
  function scoreCells(s) {
    return [
      cell("Seconds with the right step", pct(s.share_right), s.not_sure_s ? dur(s.not_sure_s) + " not sure, counted as wrong" : null),
      cell("Lifts timed right", s.timed_right + " of " + s.true_fully_seen, "start and end within " + s.timed_within_s + "\u00a0s"),
      cell("Lifts found", s.found + " of " + s.true_lifts),
      cell("Lifts invented", String(s.extra), s.extra ? "match no true lift" : null),
      errCell("Start error", s.start_err), errCell("End error", s.end_err)];
  }
  function renderCompare() {
    var body = $("compare").querySelector("tbody"); clear(body);
    var lim = V.true.lifts.length;
    $("cmp-lead").textContent = "On " + V.id + ": " + plural(lim, "true lift", "true lifts") + ", " +
      V.true.summary.fully_seen + " of them seen from start to end. Each method against the author's labels. Main score: seconds with the right step.";
    IDX.methods.forEach(function (meta) {
      var e = V.methods[meta.key];
      if (!e || e.status !== "ok") return;         // only methods with an answer on this video
      var s = e.scores, name = headCell(meta.name, meta.key === state.method ? "shown in the replay" : null);
      var tr = el("tr", null, [name].concat(scoreCells(s), [
        cell("Rests on", (e.role_label || (e.role ? e.role + " run" : "one run")) + " \u00b7 " + dur(V.seconds) + " of video",
          [e.role_note, meta.caveat].filter(Boolean).join(" ") || null)]));
      if (meta.key === state.method) tr.className = "picked";
      body.appendChild(tr);
    });
    var a = V.references.always_positioning, h = IDX.human;
    body.appendChild(el("tr", { class: "ref" }, [headCell("Always guess Positioning", "reference, no model")].concat(
      scoreCells(a), [cell("Rests on", "Positioning guessed for every second", "A lift needs Hooking, so it finds none.")])));
    body.appendChild(el("tr", { class: "ref" }, [headCell("A second person", "reference, not this video alone"),
      cell("Seconds with the right step", pct(h.share_right), "agreed with the author"),
      cell("Lifts timed right", "not measured"), cell("Lifts found", "not measured"), cell("Lifts invented", "not measured"),
      cell("Start error", "not measured"), cell("End error", "not measured"),
      cell("Rests on", h.windows + " re-labelled stretches in " + h.videos.length + " videos",
        "Short stretches, so lifts could not be compared.")]));
    var notes = $("cmp-notes"); clear(notes);
    var ex = IDX.share_can_hide, exText = null;
    if (ex) {
      var bits = [];
      if (ex.worst_start_s != null && Math.abs(ex.worst_start_s) > 60) bits.push("one lift starts " + dur(Math.abs(ex.worst_start_s)) + (ex.worst_start_s > 0 ? " late" : " early"));
      if (ex.invented) bits.push(ex.invented + (ex.invented === 1 ? " lift is" : " lifts are") + " invented");
      exText = "A high share of seconds can still hide badly timed or invented lifts. Example: on " + ex.video + ", " + ex.method_name +
        " has " + pct(ex.share_right) + " of seconds right, yet " + bits.join(" and ") + ".";
    }
    ["Seconds with the right step: the share of recorded seconds where the method gives the author's step. This is the main score since 20 Dec 2026; it was chosen after the results were seen. Before that it was lifts timed right.",
     "Lifts timed right: found, and its start and end both within " + limit() + " s of the true ones. Judged only on true lifts seen from start to end.",
     "Lifts found: true lifts that a system lift overlaps by at least half (shared time divided by the time the two lifts cover together). A lift can be found and still start many minutes late.",
     "Lifts invented: system lifts that match no true lift. Their overlap with every true lift is under one half, or the true lift they overlap was already matched to another system lift.",
     "Start and end error: the middle value of the per-lift differences, on found lifts seen from start to end. With so few lifts, one lift moves these a lot.",
     "A second person re-labelled " + h.windows + " stretches of the dataset (" + h.videos.length + " videos) and agreed with the author on " + pct(h.share_right) +
       " of seconds. The stretches are short, so this says how fuzzy the step boundaries are, not how well lifts can be logged.",
     exText
    ].filter(Boolean).forEach(function (t) { notes.appendChild(el("p", { text: t })); });
    var checked = IDX.methods.filter(function (meta) {
      var e = V.methods[meta.key];
      return e && ((e.checked_against && e.checked_against.same) || (e.pooled_check && e.pooled_check.same));
    }).map(function (meta) { return meta.name; });
    var differ = IDX.methods.filter(function (meta) {
      var e = V.methods[meta.key];
      return e && ((e.checked_against && !e.checked_against.same) || (e.pooled_check && e.pooled_check.file && !e.pooled_check.same));
    }).map(function (meta) { return meta.name; });
    if (checked.length) notes.appendChild(el("p", { text: "Recomputed by this page's exporter from each method's saved answer; the share of seconds matches the method's own score file for: " + checked.join("; ") + "." }));
    if (differ.length) notes.appendChild(el("p", { text: "Does NOT match the method's own score file: " + differ.join("; ") + "." }));
  }
  function renderFooter() {
    var o = V.original_size;
    $("foot-frames").textContent = "The replay video is reduced to " + V.video.w + "x" + V.video.h + " for display, one frame per recorded second. " +
      "The vision-language models read the original " + o[0] + "x" + o[1] + " frames; the trained detector read reduced copies. Shapes on the replay are the trained detector's own boxes.";
    $("foot-gen").textContent = "Data written by scripts/export_dashboard.py on " + IDX.generated + ".";
  }

  // ------------------------------------------------------------ the stage: shapes from the detector's own boxes
  var picture = $("picture"), scene = $("scene"), ctx = scene.getContext("2d");
  var SH = null;                     // smoothed boxes per video position, or null
  var HOLD_S = 3, SMOOTH_R = 3, SMOOTH_SIGMA = 1.5;
  function smoothTrack(raw) {        // Gaussian mean over +-3 s of the boxes found; held 3 s, then none
    var n = raw.length, out = new Array(n), last = null, held = 0, s2 = 2 * SMOOTH_SIGMA * SMOOTH_SIGMA;
    for (var k = 0; k < n; k++) {
      var sw = 0, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (var j = Math.max(0, k - SMOOTH_R); j <= Math.min(n - 1, k + SMOOTH_R); j++) {
        var b = raw[j]; if (!b) continue;
        var w = Math.exp(-(j - k) * (j - k) / s2);
        sw += w; a0 += w * b[0]; a1 += w * b[1]; a2 += w * b[2]; a3 += w * b[3];
      }
      if (sw >= 0.6) { out[k] = [a0 / sw, a1 / sw, a2 / sw, a3 / sw]; last = out[k]; held = 0; }
      else if (last && held < HOLD_S) { out[k] = last; held++; }
      else { out[k] = null; last = null; }
    }
    return out;
  }
  function prepareShapes() {
    SH = null;
    if (!V.shapes) return;
    if (!V._sh) V._sh = { crane: smoothTrack(V.shapes.crane || []), module: smoothTrack(V.shapes.module || []) };
    SH = V._sh;
  }

  var G = { dpr: 1, w: 0, h: 0, x0: 0, y0: 0, cw: 0, ch: 0, bar: 0 };
  function layout() {
    G.dpr = Math.min(2, window.devicePixelRatio || 1);
    G.w = picture.clientWidth; G.h = picture.clientHeight;
    scene.width = Math.round(G.w * G.dpr); scene.height = Math.round(G.h * G.dpr);
    var ar = V && V.video ? V.video.w / V.video.h : 16 / 9;
    G.cw = Math.min(G.w, G.h * ar); G.ch = G.cw / ar;
    G.x0 = (G.w - G.cw) / 2; G.y0 = (G.h - G.ch) / 2;
    G.bar = $("rail").clientWidth;
    placeHud();
    A.snap = true;
  }
  // where the step word and the line under it sit, in canvas pixels
  function placeHud() {
    var o = picture.getBoundingClientRect(), a = $("word").getBoundingClientRect(), b = $("sub").getBoundingClientRect();
    G.hud = [Math.min(a.left, b.left) - o.left - 6, a.top - o.top - 2, Math.max(a.right, b.right) - o.left + 6, b.bottom - o.top + 4];
  }
  function X(v) { return G.x0 + v * G.cw; }
  function Y(v) { return G.y0 + v * G.ch; }

  // animated state: eased boxes, opacities, accent colour
  var A = { crane: { b: null, op: 0 }, module: { b: null, op: 0 }, acc: RGB[0].slice(), accT: RGB[0].slice(),
            ribbonLift: null, ribbonOp: 0, snap: true };
  function interp(tr, p) {
    var k0 = Math.floor(p), t = p - k0, a = tr[k0], b = tr[Math.min(tr.length - 1, k0 + 1)];
    if (a && b) return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t];
    return t < 0.5 ? (a || null) : (b || a || null);
  }
  function ease(o, target, dt, tau) {
    var moving = false, g = 1 - Math.exp(-dt / tau);
    if (target) {
      if (!o.b || A.snap || o.op < 0.02) o.b = target.slice();
      else for (var i = 0; i < 4; i++) { var d = target[i] - o.b[i]; o.b[i] += d * g; if (Math.abs(d) > 2e-4) moving = true; }
    }
    var goal = target ? 1 : 0, gop = 1 - Math.exp(-dt / (target ? 140 : 260));
    o.op = A.snap ? goal : o.op + (goal - o.op) * gop;
    if (Math.abs(goal - o.op) > 0.01) moving = true; else o.op = goal;
    return moving;
  }
  function rgba(c, a) { return "rgba(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + "," + a.toFixed(3) + ")"; }
  function currentLift(f) {          // the lift in progress at f (not yet finished), from the answer
    if (!M) return null;
    var L = liftAt(M.lifts, f);
    return L && finishFrame(L) > f ? L : null;
  }
  function drawRibbon(L, pEnd, op, live) {
    var tr = SH.module, k0 = Math.max(0, posOf(L.start)), k1 = Math.min(V.seconds - 1, Math.floor(pEnd));
    var parts = [], cur = null, lastK = -1e9, wsum = 0, wn = 0;
    for (var k = k0; k <= k1; k += 2) {
      var b = tr[k]; if (!b) continue;
      if (!cur || k - lastK > 20) { cur = []; parts.push(cur); }
      cur.push([X(b[0]), Y(b[1])]); lastK = k; wsum += b[2]; wn++;
    }
    if (live && cur && A.module.b && A.module.op > 0.5) cur.push([X(A.module.b[0]), Y(A.module.b[1])]);
    if (!wn) return;
    var len = 0;                     // no ribbon until the load has actually travelled
    parts.forEach(function (pts) { for (var i = 1; i < pts.length; i++) len += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); });
    if (len < 12) return;
    var c = ctx;
    c.beginPath();
    parts.forEach(function (pts) {
      c.moveTo(pts[0][0], pts[0][1]);
      for (var i = 1; i < pts.length - 1; i++) {
        var mx = (pts[i][0] + pts[i + 1][0]) / 2, my = (pts[i][1] + pts[i + 1][1]) / 2;
        c.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
      }
      var e = pts[pts.length - 1]; c.lineTo(e[0], e[1]);
    });
    c.lineCap = "round"; c.lineJoin = "round";
    c.lineWidth = Math.max(8, Math.min(34, wsum / wn * G.cw * 0.42));
    c.strokeStyle = rgba(A.acc, 0.22 * op); c.stroke();
    c.lineWidth = 1.5; c.strokeStyle = rgba(A.acc, 0.5 * op); c.stroke();
  }
  function drawCrane(b, op) {
    var c = ctx, x = X(b[0] - b[2] / 2), y = Y(b[1] - b[3] / 2), w = b[2] * G.cw, h = b[3] * G.ch;
    var l = Math.max(6, Math.min(22, w * 0.22, h * 0.22));
    c.beginPath();
    [[x, y, 1, 1], [x + w, y, -1, 1], [x + w, y + h, -1, -1], [x, y + h, 1, -1]].forEach(function (q) {
      var ex = q[0] + q[2] * l, ey = q[1] + q[3] * l, t = G.hud;
      // a corner mark that would run through the step word is left out
      if (t && Math.max(q[0], ex) > t[0] && Math.min(q[0], ex) < t[2] && Math.max(q[1], ey) > t[1] && Math.min(q[1], ey) < t[3]) return;
      c.moveTo(q[0], ey); c.lineTo(q[0], q[1]); c.lineTo(ex, q[1]);
    });
    c.lineCap = "round"; c.lineJoin = "round"; c.lineWidth = 1.5;
    c.strokeStyle = "rgba(232,236,241," + (0.62 * op).toFixed(3) + ")"; c.stroke();
  }
  function drawLoad(b, op) {
    var c = ctx, x = X(b[0] - b[2] / 2), y = Y(b[1] - b[3] / 2), w = b[2] * G.cw, h = b[3] * G.ch;
    var r = Math.max(2, Math.min(10, w * 0.18, h * 0.18));
    c.beginPath();
    c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
    c.fillStyle = rgba(A.acc, 0.30 * op); c.fill();
    c.lineWidth = 1.75; c.strokeStyle = rgba(A.acc, 0.95 * op); c.stroke();
  }
  function render(p, dt) {
    var c = ctx, moving = false;
    c.setTransform(G.dpr, 0, 0, G.dpr, 0, 0);
    c.clearRect(0, 0, G.w, G.h);
    var ga = 1 - Math.exp(-dt / 180);
    for (var i = 0; i < 3; i++) { var d = A.accT[i] - A.acc[i]; A.acc[i] = A.snap ? A.accT[i] : A.acc[i] + d * ga; if (Math.abs(d) > 0.5) moving = true; }
    if (!SH || !V) { A.snap = false; return moving; }
    moving = ease(A.crane, interp(SH.crane, p), dt, 90) || moving;
    moving = ease(A.module, interp(SH.module, p), dt, 70) || moving;
    var L = currentLift(live.f);
    if (L) A.ribbonLift = L;
    var goal = L ? 1 : 0;
    A.ribbonOp = A.snap ? goal : A.ribbonOp + (goal - A.ribbonOp) * (1 - Math.exp(-dt / (L ? 140 : 420)));
    if (Math.abs(goal - A.ribbonOp) > 0.01) moving = true; else A.ribbonOp = goal;
    if (A.ribbonLift && A.ribbonOp > 0.01) drawRibbon(A.ribbonLift, L ? p : posOf(A.ribbonLift.end), A.ribbonOp, !!L);
    if (A.crane.b && A.crane.op > 0.01) drawCrane(A.crane.b, A.crane.op);
    if (A.module.b && A.module.op > 0.01) drawLoad(A.module.b, A.module.op);
    A.snap = false;
    return moving;
  }

  // ------------------------------------------------------------ readout, dots, corner count, bottom bar
  var word = $("word"), sub = $("sub"), count = $("count"), note = $("note"), fills = [], dots = [];
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function renderDots() {
    var box = $("dots"); clear(box); fills = []; dots = [];
    IDX.steps.forEach(function (s, k) { var b = el("b"); var i = el("i", { title: s }, [b]); box.appendChild(i); dots.push(i); fills.push(b); });
  }
  function setStep(step, animate) {
    var stage = $("stage");
    stage.style.setProperty("--accent", step == null ? COLORS[0] : COLORS[step]);
    A.accT = (step == null ? RGB[0] : RGB[step]).slice();
    word.textContent = !M ? "Not run yet" : step == null ? "No step" : STEPS[step];
    dots.forEach(function (d, j) { d.className = j === step ? "on" : ""; });
    if (animate && !reduceMotion && word.animate)
      word.animate([{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 420, easing: "cubic-bezier(.2,.7,.2,1)" });
  }
  function updateTexts(f) {
    if (!M) { setText("sub", methodName() + " has no answer for " + V.id); setText("count", ""); return; }
    var L = currentLift(f);
    setText("sub", L ? "Lift " + L.n + " \u00b7 " + dur(f - L.start + 1) : "Waiting");
    placeHud();
    var n = M.lifts.filter(function (x) { return finishFrame(x) <= f; }).length;
    if (n !== live.count) {
      var tick = live.count >= 0 && n === live.count + 1 && !video.paused;
      live.count = n;
      setText("count", n === 0 ? "No lifts yet" : plural(n, "lift", "lifts"));
      if (tick && !reduceMotion && count.animate) count.animate([{ opacity: 0.25 }, { opacity: 1 }], { duration: 500, easing: "ease-out" });
    }
    if ($("controls").classList.contains("show")) setText("ctime", clock(f) + " / " + clock(V.last_frame));
  }
  var noteTimer;
  function showNote(t) {
    note.textContent = t; note.classList.add("show");
    clearTimeout(noteTimer); noteTimer = setTimeout(function () { note.classList.remove("show"); }, 3800);
  }
  function renderRail() {
    var rail = $("rail"), later = $("later");
    Array.prototype.slice.call(rail.querySelectorAll(".seg, .gap")).forEach(function (n) { rail.removeChild(n); });
    f0 = V.first_frame; span = V.last_frame + 1 - f0;
    var frag = document.createDocumentFragment();
    if (M) M.runs.forEach(function (r) { frag.appendChild(seg(r[1], r[2], COLORS[r[0]])); });
    V.gaps.forEach(function (g) { frag.appendChild(seg(g[0] + 1, g[1] - 1, null, "gap")); });
    rail.insertBefore(frag, later);
    G.bar = rail.clientWidth;
  }
  function placeHead(p) {
    var k = Math.floor(p), x = (fidAt(Math.max(0, k)) - f0 + (p - k) + 0.5) / span;
    x = Math.max(0, Math.min(1, x));
    $("head").style.transform = "translateX(" + (x * G.bar).toFixed(1) + "px)";
    $("later").style.transform = "scaleX(" + (1 - x).toFixed(4) + ")";
  }

  // ------------------------------------------------------------ per recorded second
  function onSecond(k, force) {
    if (!V) return;
    if (k === live.k && !force) return;
    var prevF = live.f, back = k < live.k, jumped = force || back || Math.abs(k - live.k) > 30;
    live.k = k; live.f = fidAt(k);
    var f = live.f, ri = M ? stepAt(M.runs, f) : -1, step = ri >= 0 ? M.runs[ri][0] : null;
    if (step !== live.step) { live.step = step; setStep(step, !jumped && !video.paused); }
    if (step != null) fills[step].style.transform = "scaleX(" + Math.min(1, (f - M.runs[ri][1] + 1) / DWELL_FULL_S).toFixed(4) + ")";
    var now = performance.now();
    if (jumped || now - live.lastText > 120) { updateTexts(f); live.lastText = now; }
    if (!jumped && !video.paused && M) D.events.forEach(function (e) { if (e.short && e.f > prevF && e.f <= f) showNote(e.short); });
    if (drawerOpen) updateDrawer(f, jumped);
    var bar = $("bar");
    bar.setAttribute("aria-valuemin", "0"); bar.setAttribute("aria-valuemax", String(V.last_frame - 1));
    bar.setAttribute("aria-valuenow", String(f - 1)); bar.setAttribute("aria-valuetext", clock(f));
  }
  function updateDrawer(f, jumped) {
    var p = (f - f0 + 0.5) / span;
    $("headwrap").style.transform = "translateX(" + (p * 100) + "%)";
    $("future").style.transform = "scaleX(" + Math.max(0, 1 - p) + ")";
    updateReadout(f);
    var now = performance.now();
    if (jumped || now - live.lastDom > 250 || D.events.some(function (e) { return e.f > f - 3 && e.f <= f; })) {
      renderLive(f, jumped); live.lastDom = now;
    }
  }

  // ------------------------------------------------------------ one animation loop
  var running = false, lastT = 0, clk = { ct: -1, at: 0 };
  function mediaNow(now) {           // smooth media time between the element's updates
    var ct = video.currentTime;
    if (video.paused || video.seeking || ct !== clk.ct) { clk.ct = ct; clk.at = now; return ct; }
    return ct + Math.min(0.25, (now - clk.at) / 1000) * video.playbackRate;
  }
  function posNow(now) { return V ? Math.max(0, Math.min(V.seconds - 1, mediaNow(now) * V.video.fps - 0.5)) : 0; }
  function kick() { if (!running) { running = true; lastT = performance.now(); requestAnimationFrame(tick); } }
  function tick(now) {
    var dt = Math.max(0, Math.min(100, now - lastT)); lastT = now;
    var t0 = performance.now();
    if (!V) { running = false; return; }
    onSecond(frameOf(video.currentTime));
    var p = posNow(now);
    placeHead(p);
    var moving = render(p, dt);
    if (window.__trace) window.__trace.push({ now: now, p: p, k: live.k, x: A.module.b ? A.module.b[0] : null, y: A.module.b ? A.module.b[1] : null,
      op: A.module.op, ms: performance.now() - t0 });
    if ((!video.paused && !video.ended) || moving) requestAnimationFrame(tick); else running = false;
  }

  // ------------------------------------------------------------ controls, drawer, views
  var controls = $("controls"), ctlTimer, drawerOpen = false;
  function poke() {
    controls.classList.add("show");
    if (V) setText("ctime", clock(live.f || V.first_frame) + " / " + clock(V.last_frame));
    clearTimeout(ctlTimer);
    ctlTimer = setTimeout(function () {
      if (!video.paused && !controls.matches(":hover") && !controls.contains(document.activeElement)) controls.classList.remove("show");
      else poke();
    }, 2600);
  }
  function setDrawer(open) {
    drawerOpen = open;
    $("drawer").classList.toggle("open", open);
    if (open) $("caption").classList.add("gone");      // the first-load caption would run under the drawer
    $("open-details").setAttribute("aria-expanded", String(open));
    if (open && V) { renderTimeline(); live.readout = ""; updateDrawer(live.f, true); }
  }
  function renderHonest() {
    if (!V) return;
    var meta = IDX.videos.filter(function (v) { return v.id === V.id; })[0];
    var txt = "Replay of a recorded site video (" + V.id + ", site " + meta.site + ", " + meta.camera + " camera), " +
      state.speed + "x. The steps were computed beforehand by " + methodName() + "; this is not a live feed.";
    var how = IDX.methods.filter(function (m) { return m.key === state.method; })[0];
    if (how && how.how) txt += " How it works: " + how.how;
    if (M && M.role_note) txt += " " + M.role_note;
    if (IDX.default_note && V.id === IDX.default_video && state.method === IDX.default_method) txt += " " + IDX.default_note;
    $("honest").textContent = txt;
    $("acc-honest").textContent = "Scores for " + V.id + " (site " + meta.site + ", " + meta.camera + " camera): each method's saved answer against the author's labels." +
      (meta.scores_note ? " " + meta.scores_note : "");
    var sh = V.shapes, s;
    if (sh) {
      s = "Shapes: the trained detector's own output on " + V.id + ": the crane outline is its best crane box each second; " +
        (sh.kind === "tracked_load" ? "the filled shape is the module its tracker treats as the load (the one picked up), drawn only on seconds it was detected. "
                                    : "the filled shape is the module box it is most sure of, which is not always the module being lifted. ") +
        "Smoothed over a few seconds for display, held up to " + HOLD_S + " s when a detection is missing, then faded. The ribbon is the load's path during the current lift. " +
        (sh.seen_in_training === false ? "The detector never trained on site " + sh.site + " pictures. " :
         sh.seen_in_training === true ? "The detector trained on site " + sh.site + " pictures, so this is not a fresh site for it. " :
         sh.seen_in_training === "partly" ? "Some frames of this video were training images for the detector, so its boxes here are optimistic. " :
         "Whether the detector trained on site " + sh.site + " pictures is not stated. ") +
        "Steps come from " + methodName() + ".";
    } else s = "No positions on " + V.id + ": the trained detector has not been run on this video, and " + methodName() + " gives no positions, so no shapes are drawn.";
    $("shapes-note").textContent = s;
  }
  function setTab(tab) {
    state.tab = tab;
    var acc = tab === "accuracy";
    $("accuracy").hidden = !acc;
    $("stage").hidden = acc;
    document.body.classList.toggle("replay-on", !acc);
    if (acc) { video.pause(); setDrawer(false); window.scrollTo(0, 0); }
    else if (V) { layout(); renderRail(); A.snap = true; kick(); }
  }

  // ------------------------------------------------------------ playback
  function seekTo(fid) {
    if (!V) return;
    fid = Math.max(V.first_frame, Math.min(V.last_frame, fid));
    var k = posOf(fid);
    for (var i = 0; i < V.gaps.length; i++) if (fid > V.gaps[i][0] && fid < V.gaps[i][1]) k = posOf(V.gaps[i][1]);
    if (state.tab !== "replay") setTab("replay");
    video.currentTime = (k + 0.5) / V.video.fps;
    A.snap = true;
    onSecond(k, true);
    kick();
  }
  function togglePlay() { if (video.paused || video.ended) playNow(); else video.pause(); }
  function playNow() {
    if (video.ended) video.currentTime = 0;
    var p = video.play();
    if (p && p.catch) p.catch(function () { $("bigplay").hidden = false; poke(); });
  }
  function setSpeed(s) {
    state.speed = s;
    if (V) video.playbackRate = s / V.video.fps;
    Array.prototype.forEach.call($("speeds").children, function (b) { b.setAttribute("aria-checked", String(Number(b.dataset.s) === s)); });
    if (V) { renderHonest(); setCaption(); }
  }
  function setCaption() {
    $("caption").textContent = "Replay of a recorded site video, " + state.speed + "x \u00b7 steps computed beforehand by " + methodName() +
      (V && V.shapes ? " \u00b7 shapes are the detector's own boxes" : "");
  }

  function wire() {
    SPEEDS.forEach(function (s) {
      var b = el("button", { class: "speed", role: "radio", "data-s": String(s), "aria-checked": "false", text: s + "x" });
      b.addEventListener("click", function () { setSpeed(s); });
      $("speeds").appendChild(b);
    });
    $("play").addEventListener("click", togglePlay);
    $("bigplay").addEventListener("click", function () { $("bigplay").hidden = true; playNow(); });
    video.addEventListener("play", function () { $("play").textContent = "Pause"; $("play").setAttribute("aria-label", "Pause"); $("bigplay").hidden = true; poke(); kick(); });
    video.addEventListener("pause", function () { $("play").textContent = "Play"; $("play").setAttribute("aria-label", "Play"); poke(); kick(); });
    video.addEventListener("ended", function () { $("play").textContent = "Replay"; poke(); });
    video.addEventListener("seeked", function () { if (V) { onSecond(frameOf(video.currentTime), true); kick(); } });
    video.addEventListener("loadeddata", function () { if (V) { video.playbackRate = state.speed / V.video.fps; kick(); } });
    video.addEventListener("error", function () {
      var m = $("stagemsg"); m.hidden = false;
      m.textContent = "The replay video for " + (V ? V.id : "") + " is not made yet. Run scripts/export_dashboard.py.";
    });
    $("truth").addEventListener("change", function () {
      state.truth = this.checked; live.readout = "";
      renderTimeline(); updateDrawer(live.f, true);
    });
    $("open-details").addEventListener("click", function () { setDrawer(!drawerOpen); });
    $("close-details").addEventListener("click", function () { setDrawer(false); $("open-details").focus({ preventScroll: true }); });
    $("open-scores").addEventListener("click", function () { setTab("accuracy"); });
    $("back-replay").addEventListener("click", function () { setTab("replay"); });

    var stage = $("stage");
    stage.addEventListener("mousemove", poke);
    stage.addEventListener("pointerdown", function (ev) {
      if (ev.target.closest && ev.target.closest("button, .bar, .controls")) return;
      if (drawerOpen) { setDrawer(false); return; }
      if (ev.pointerType === "mouse") { togglePlay(); return; }
      if (controls.classList.contains("show")) controls.classList.remove("show"); else poke();
    });

    // scrubbing: the bottom bar and the drawer's timeline
    function scrubber(node, active) {
      var down = false;
      function fid(ev) { var r = node.getBoundingClientRect(); return f0 + Math.floor(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * span); }
      node.addEventListener("pointerdown", function (ev) {
        down = true; if (active) node.classList.add("active");
        try { node.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic events */ }
        seekTo(fid(ev)); poke();
      });
      node.addEventListener("pointermove", function (ev) { if (down) seekTo(fid(ev)); });
      ["pointerup", "pointercancel", "lostpointercapture"].forEach(function (n) {
        node.addEventListener(n, function () { down = false; node.classList.remove("active"); });
      });
    }
    scrubber($("bar"), true);
    scrubber($("tracks"), false);

    document.addEventListener("keydown", function (ev) {
      if (!V || state.tab !== "replay" || ev.altKey || ev.ctrlKey || ev.metaKey) return;
      if (ev.key === "Escape" && drawerOpen) { setDrawer(false); return; }
      var tag = ev.target.tagName, inControl = tag === "BUTTON" || tag === "INPUT" || tag === "A";
      poke();
      if (ev.key === " " && !inControl) { togglePlay(); ev.preventDefault(); return; }
      if (ev.target.closest && ev.target.closest(".choices, .speeds")) return;
      var stepS = ev.shiftKey ? 1 : 10;
      if (ev.key === "ArrowRight") { seekTo(live.f + stepS); ev.preventDefault(); }
      else if (ev.key === "ArrowLeft") { seekTo(live.f - stepS); ev.preventDefault(); }
      else if (ev.key === "Home") { seekTo(V.first_frame); ev.preventDefault(); }
      else if (ev.key === "End") { seekTo(V.last_frame); ev.preventDefault(); }
    });
    var timer;
    window.addEventListener("resize", function () {
      clearTimeout(timer);
      timer = setTimeout(function () { if (V && state.tab === "replay") { layout(); renderRail(); if (drawerOpen) renderTimeline(); kick(); } }, 120);
    });
  }

  // ------------------------------------------------------------ pickers
  function renderPickers() {
    var run = IDX.videos.filter(function (v) { return v.id === state.vid; })[0].methods_run;
    Array.prototype.forEach.call(document.querySelectorAll('[data-pick="videos"]'), function (vbox) {
      clear(vbox);
      IDX.videos.forEach(function (v) {
        var b = el("button", { class: "choice", role: "radio", "aria-checked": String(v.id === state.vid),
          title: "site " + v.site + ", " + v.camera + " camera, " + dur(v.seconds) }, [v.id]);
        b.addEventListener("click", function () { selectVideo(v.id); });
        vbox.appendChild(b);
      });
    });
    Array.prototype.forEach.call(document.querySelectorAll('[data-pick="methods"]'), function (mbox) {
      clear(mbox);
      IDX.methods.forEach(function (m) {
        if (run.indexOf(m.key) < 0) return;          // no answer on this video: not offered
        var b = el("button", { class: "choice", role: "radio", "aria-checked": String(m.key === state.method) }, [m.name]);
        b.addEventListener("click", function () { selectMethod(m.key); });
        mbox.appendChild(b);
      });
    });
  }

  // ------------------------------------------------------------ selection
  function renderAll(startFid, autoplay) {
    renderPickers(); renderHonest(); setCaption(); renderDots();
    renderStepScore(); renderSummary(); renderLiftLog(); renderCompare(); renderFooter();
    prepare(); prepareShapes();
    live = { k: -1, f: V.first_frame, step: undefined, lastText: 0, count: -1, nEvents: 0, nLifts: 0, liveLift: null, lastDom: 0, readout: "" };
    A.crane = { b: null, op: 0 }; A.module = { b: null, op: 0 }; A.ribbonLift = null; A.ribbonOp = 0; A.snap = true;
    layout(); renderRail();
    if (drawerOpen) renderTimeline();
    var k = startFid != null ? posOf(startFid) : 0;
    $("stagemsg").hidden = true;
    var src = V.video.src;
    var go = function () {
      video.playbackRate = state.speed / V.video.fps;
      video.currentTime = (k + 0.5) / V.video.fps;
      onSecond(k, true); kick();
      if (autoplay) playNow();
    };
    if (video.getAttribute("src") !== src) {
      video.setAttribute("src", src);
      video.addEventListener("loadedmetadata", function once() { video.removeEventListener("loadedmetadata", once); go(); });
      onSecond(k, true); kick();
    } else go();
  }
  function selectMethod(key) {
    var at = live.f || null, playing = !video.paused;
    state.method = key; M = V.methods[key] && V.methods[key].status === "ok" ? V.methods[key] : null;
    renderAll(at, playing);
  }
  function selectVideo(id, at, autoplay) {
    video.pause();
    loadVideo(id, function (data) {
      V = data; state.vid = id;
      var run = IDX.videos.filter(function (v) { return v.id === id; })[0].methods_run;
      if (run.indexOf(state.method) < 0) state.method = run[0] || IDX.methods[0].key;
      M = V.methods[state.method] && V.methods[state.method].status === "ok" ? V.methods[state.method] : null;
      renderAll(at, autoplay !== false);
    });
  }

  // link to a view: details.html#v=C2&m=detector_C_960&t=600&speed=60&truth=1&play=0&details=1 (or tab=accuracy)
  function fromHash() {
    var q = {};
    location.hash.replace(/^#/, "").split("&").forEach(function (kv) {
      var p = kv.split("="); if (p[0]) q[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || "");
    });
    return q;
  }
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  renderDots();
  wire();
  window.addEventListener("hashchange", function () { location.reload(); });
  if (!IDX.videos.length) { $("stagemsg").hidden = false; $("stagemsg").textContent = "No video has any method result yet."; return; }
  var q = fromHash();
  if (q.trace === "1") window.__trace = [];
  var start = IDX.videos.filter(function (v) { return v.id === q.v; })[0] ||
    IDX.videos.filter(function (v) { return v.id === IDX.default_video; })[0] || IDX.videos[0];
  state.method = (q.m && METHODS[q.m]) ? q.m : IDX.default_method;
  state.truth = q.truth === "1"; $("truth").checked = state.truth;
  setSpeed(SPEEDS.indexOf(Number(q.speed)) >= 0 ? Number(q.speed) : 60);
  if (q.tab === "accuracy") setTab("accuracy");
  if (q.details === "1") setDrawer(true);
  poke();
  setTimeout(function () { $("caption").classList.add("gone"); }, 8000);
  selectVideo(start.id, q.t != null && q.t !== "" ? Number(q.t) + 1 : null, q.play !== "0" && q.tab !== "accuracy");
  window.__liftlog = { state: state, A: A, G: G, live: function () { return live; } };
})();
