import { Clock, episodesPerLevel, latestOnly } from "./playback.js";
import { Replay } from "./scene.js";

const DATA = "./data";
const FPS = 20; // LIBERO's control rate: one recorded step per 1/20 s
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

const state = { atlas: null, run: null, episode: null, meta: null, step: 0, playing: false, level: null };
const replay = new Replay($("three-canvas"));
const clock = new Clock(FPS);
// a slower, older request must not replace a newer one
const beginRun = latestOnly(), beginEpisode = latestOnly(), beginPlay = latestOnly();

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

const pct = (x) => `${Math.round(x * 100)}%`;

// ---------- atlas chart: success rate per level, with 95% Wilson intervals ----------
function drawRateChart(run) {
  const svg = $("rate-chart");
  svg.innerHTML = "";
  const W = svg.clientWidth || 600, H = svg.clientHeight || 280;
  const m = { l: 44, r: 12, t: 12, b: 40 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const levels = run.levels;
  const x = (i) => m.l + ((i + 0.5) * (W - m.l - m.r)) / levels.length;
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: v === 0 ? "axis" : "grid" }, svg);
    const t = el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg);
    t.textContent = pct(v);
  }
  const tip = $("chart-tip");
  levels.forEach((L, i) => {
    const cx = x(i);
    const lab = el("text", { x: cx, y: H - m.b + 18, "text-anchor": "middle", class: L.stock ? "title" : "" }, svg);
    lab.textContent = L.label + (L.stock ? " (stock)" : "");
    el("line", { x1: cx, x2: cx, y1: y(L.ci95[0]), y2: y(L.ci95[1]), class: "ci" }, svg);
    for (const v of L.ci95) el("line", { x1: cx - 5, x2: cx + 5, y1: y(v), y2: y(v), class: "ci" }, svg);
    if (L.n) el("circle", { cx, cy: y(L.rate), r: 6, class: `dot${state.level === L.level ? " sel" : ""}` }, svg);
    const hit = el("rect", { x: cx - 28, y: m.t, width: 56, height: H - m.t - m.b, class: "hit", tabindex: 0 }, svg);
    const show = () => {
      tip.hidden = false;
      tip.innerHTML = `<b>${run.factor} ${L.label}</b><br>` + (L.n
        ? `${L.successes} of ${L.n} episodes succeeded (${pct(L.rate)})<br>95% Wilson interval ${pct(L.ci95[0])}–${pct(L.ci95[1])}`
        : "no episodes (the run stopped before this level)");
      const r = svg.getBoundingClientRect();
      tip.style.left = `${Math.min(cx + 14, r.width - 230)}px`;
      tip.style.top = `${y(L.rate ?? 0.5) - 20}px`;
    };
    hit.addEventListener("mouseenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("mouseleave", () => (tip.hidden = true));
    hit.addEventListener("blur", () => (tip.hidden = true));
    hit.addEventListener("click", () => {
      state.level = state.level === L.level ? null : L.level;
      drawRateChart(run);
      drawMatrix(run);
    });
  });
  const xl = el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svg);
  xl.textContent = run.axis_label ?? run.factor;
  $("rate-chart-title").textContent =
    `Success rate of ${run.policy_label} on “${run.instruction}”, by ${run.factor}. ` +
    `${episodesPerLevel(run.levels)}; whiskers are 95% Wilson intervals` +
    (run.cells?.some((c) => c.n > 1) ? ` (pooled over initial states and seeds, which are not independent).` : ".");
}

// ---------- paired matrix: initial state x level ----------
function drawMatrix(run) {
  const table = $("matrix");
  table.innerHTML = "";
  const head = table.insertRow();
  const corner = document.createElement("th");
  corner.textContent = "init";
  corner.className = "row-h";
  head.appendChild(corner);
  for (const L of run.levels) {
    const th = document.createElement("th");
    th.textContent = L.label;
    if (L.stock) th.className = "col-stock";
    head.appendChild(th);
  }
  const inits = [...new Set(run.episodes.map((e) => e.init_state))].sort((a, b) => a - b);
  for (const init of inits) {
    const row = table.insertRow();
    const th = document.createElement("th");
    th.className = "row-h";
    th.textContent = `#${init}`;
    row.appendChild(th);
    for (const L of run.levels) {
      const td = row.insertCell();
      // every seed of this (initial state, level) cell, in seed order
      const eps = run.episodes
        .filter((e) => e.init_state === init && e.level === L.level)
        .sort((a, b) => (a.repeat ?? 0) - (b.repeat ?? 0));
      if (!eps.length) continue;
      const many = eps.length > 1;
      const box = document.createElement("div");
      box.className = many ? "cell-group" : "";
      if (state.level !== null && state.level !== L.level) box.style.opacity = 0.35;
      for (const ep of eps) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `cell${many ? " mini" : ""} ${ep.success ? "ok" : "fail"}${state.episode === ep.id ? " sel" : ""}`;
        b.textContent = ep.success ? "✓" : "✗";
        b.title = `${ep.id} (seed ${ep.seed ?? "?"}): ${ep.success ? `success at step ${ep.success_step}` : `failed (stopped at step ${ep.n_steps})`}`;
        b.setAttribute("aria-label", b.title);
        b.addEventListener("click", () => openEpisode(run, ep.id));
        box.appendChild(b);
      }
      if (many) {
        const c = (run.cells ?? []).find((x) => x.init_state === init && x.level === L.level);
        const k = eps.filter((e) => e.success).length;
        const cap = document.createElement("div");
        cap.className = "cell-count";
        cap.textContent = c ? `${k}/${eps.length} · ${pct(c.ci95[0])}–${pct(c.ci95[1])}` : `${k}/${eps.length}`;
        cap.title = "successes / seeds, and the cell's 95% Wilson interval";
        box.appendChild(cap);
      }
      td.appendChild(box);
    }
  }
}

// ---------- action charts ----------
function drawActions(meta) {
  const A = meta.actions;
  const T = A.length;
  const draw = (svg, dims, lo, hi, labels) => {
    svg.innerHTML = "";
    const W = svg.clientWidth || 300, H = svg.clientHeight || 100;
    const m = { l: 34, r: 30, t: 6, b: 6 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const x = (t) => m.l + (t / Math.max(1, T - 1)) * (W - m.l - m.r);
    const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    el("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "axis" }, svg);
    for (const v of [lo, hi]) {
      const t = el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg);
      t.textContent = v;
    }
    dims.forEach((d, k) => {
      const pts = A.map((a, t) => `${x(t).toFixed(1)},${y(Math.max(lo, Math.min(hi, a[d]))).toFixed(1)}`).join(" ");
      el("polyline", { points: pts, class: `line s${k + 1}` }, svg);
      const last = A[T - 1][d];
      const lab = el("text", { x: W - m.r + 4, y: y(Math.max(lo, Math.min(hi, last))) + 4 }, svg);
      lab.textContent = labels[k];
    });
    const cur = el("line", { x1: x(0), x2: x(0), y1: m.t, y2: H - m.b, class: "cursor" }, svg);
    return (t) => {
      const cx = x(Math.min(t, T - 1));
      cur.setAttribute("x1", cx);
      cur.setAttribute("x2", cx);
    };
  };
  const a = draw($("action-chart"), [0, 1, 2], -1, 1, ["dx", "dy", "dz"]);
  const g = draw($("gripper-chart"), [6], -1, 1, ["grip"]);
  return (t) => { a(t); g(t); };
}

// ---------- episode playback ----------
let moveCursor = () => {};

function stopPlayback() {
  state.playing = false;
  $("play").textContent = "▶";
  $("policy-video").pause();
}

async function openEpisode(run, id) {
  const current = beginEpisode();
  state.episode = id;
  stopPlayback();
  drawMatrix(run);
  const base = `${DATA}/runs/${run.run_id}/episodes/${id}`;
  const [meta, poses] = await Promise.all([
    fetch(`${base}/meta.json`).then((r) => r.json()),
    fetch(`${base}/poses.bin`).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
  ]);
  if (!current()) return;
  stopPlayback(); // play pressed while this was loading
  state.meta = meta;
  const ci = meta.factor === "camera" ? meta.factor_info : null;
  replay.setCameraPose(ci?.pos ?? null, ci?.quat ?? null); // before setEpisode, which renders step 0
  replay.setEpisode(poses, meta.nbody);
  replay.setLightScale(meta.factor === "lighting" ? meta.level : 1.0);
  if (state.colourMats) replay.setMaterialColour(state.colourMats, null); // undo the previous episode's colour
  state.colourMats = meta.factor === "colour" ? meta.factor_info?.materials : null;
  if (state.colourMats) replay.setMaterialColour(state.colourMats, meta.factor_info.rgb ?? null);
  const video = $("policy-video");
  video.src = `${base}/agentview.mp4`;
  video.addEventListener("loadeddata", () => { video.currentTime = (state.step + 0.5) / FPS; }, { once: true });
  const label = run.levels.find((L) => L.level === meta.level)?.label ?? String(meta.level);
  $("episode-name").textContent =
    `${meta.factor} ${label}, initial state #${meta.init_state}, seed ${meta.seed}` + (meta.repeat ? ` (repeat ${meta.repeat})` : "");
  $("instruction").textContent = `“${meta.instruction}”`;
  $("outcome").innerHTML = meta.success
    ? `<span class="ok">✓ Success</span> at step ${meta.success_step} of at most ${meta.max_steps}`
    : `<span class="fail">✗ Failure</span>: no success within ${meta.n_steps} steps`;
  moveCursor = drawActions(meta);
  const scrub = $("scrub");
  scrub.max = String(meta.n_steps);
  setStep(0);
}

function setStep(t) {
  if (!state.meta) return;
  state.step = t;
  replay.setStep(t);
  moveCursor(t);
  $("scrub").value = String(t);
  const sec = (t / FPS).toFixed(1);
  const succ = state.meta.success && t >= state.meta.success_step ? " · ✓ success" : "";
  $("step-label").textContent = `step ${t} / ${state.meta.n_steps} · ${sec} s${succ}`;
  const v = $("policy-video");
  if (v.readyState >= 1 && !state.playing) v.currentTime = (t + 0.5) / FPS;
}

$("scrub").addEventListener("input", (e) => {
  const t = Number(e.target.value);
  setStep(t);
  if (state.playing) { // carry on from here
    clock.start(t, performance.now());
    $("policy-video").currentTime = (t + 0.5) / FPS;
  }
});
$("play").addEventListener("click", () => {
  if (!state.meta) return;
  const v = $("policy-video");
  if (!state.playing) {
    state.playing = true;
    $("play").textContent = "❚❚";
    if (state.step >= state.meta.n_steps) setStep(0);
    v.currentTime = (state.step + 0.5) / FPS;
    v.play().catch(() => {});
    clock.start(state.step, performance.now());
    const play = beginPlay();
    const tick = (now) => {
      if (!state.playing || !play()) return;
      const t = clock.step(now, state.meta.n_steps);
      state.step = t;
      replay.setStep(t);
      moveCursor(t);
      $("scrub").value = String(t);
      const succ = state.meta.success && t >= state.meta.success_step ? " · ✓ success" : "";
      $("step-label").textContent = `step ${t} / ${state.meta.n_steps} · ${(t / FPS).toFixed(1)} s${succ}`;
      if (t >= state.meta.n_steps) {
        stopPlayback();
        return;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  } else {
    stopPlayback();
  }
});
for (const [id, mode] of [["view-orbit", "orbit"], ["view-policy", "policy"]]) {
  $(id).addEventListener("click", () => setView(mode));
}

// ---------- boot ----------
const NOTE_ORBIT =
  "3D replay from recorded body poses. Lighting here is an approximation of the simulator's; the camera image on the right is the exact frame the policy saw.";
const NOTE_POLICY =
  "The policy camera's pose, mirrored left-right to match the policy's image: LIBERO turns MuJoCo's upside-down render by 180°, so the policy is trained and run on mirrored images. The orbit view is not mirrored.";

// Deep links: ?run=<run_id>&episode=<episode_id>&view=policy|orbit
const params = new URLSearchParams(location.search);

function setView(mode) {
  replay.setMode(mode);
  // LIBERO rotates MuJoCo's upside-down render by 180 degrees, which leaves the policy's image
  // mirrored left-right. Mirror the 3D view the same way so the two match side by side.
  $("three-canvas").classList.toggle("mirrored", mode === "policy");
  $("stage-note").textContent = mode === "policy" ? NOTE_POLICY : NOTE_ORBIT;
  $("view-orbit").classList.toggle("on", mode === "orbit");
  $("view-policy").classList.toggle("on", mode === "policy");
}

async function selectRun(runId, episodeId = null) {
  const current = beginRun();
  beginEpisode(); // an episode of the previous run that is still loading does not fit the new scene
  stopPlayback();
  const run = state.atlas.runs.find((r) => r.run_id === runId) ?? state.atlas.runs[0];
  $("run-select").value = run.run_id; // also when ?run= names no run
  state.run = run;
  state.level = null;
  $("factor-desc").textContent = run.factor_description;
  $("provenance").textContent = run.provenance;
  $("footer-notes").textContent = run.notes;
  await replay.load(`${DATA}/${run.scene}`);
  if (!current()) return;
  drawRateChart(run);
  drawMatrix(run);
  const first = run.episodes.find((e) => e.id === episodeId) ?? run.episodes.find((e) => e.success) ?? run.episodes[0];
  await openEpisode(run, first.id);
}

async function boot() {
  try {
    state.atlas = await fetch(`${DATA}/atlas.json`).then((r) => {
      if (!r.ok) throw new Error(`${r.status} for atlas.json`);
      return r.json();
    });
  } catch (e) {
    $("provenance").textContent = `No atlas data found (${e.message}). Run scripts/summarize.py RUN_ID --viewer first.`;
    return;
  }
  const sel = $("run-select");
  for (const r of state.atlas.runs) {
    const o = document.createElement("option");
    o.value = r.run_id;
    o.textContent = `${r.factor}: ${r.run_id}`;
    sel.appendChild(o);
  }
  sel.addEventListener("change", () => selectRun(sel.value));
  const runId = params.get("run") ?? state.atlas.runs[0].run_id;
  await selectRun(runId, params.get("episode"));
  if (params.get("view") === "policy") setView("policy");
  window.addEventListener("resize", () => state.run && drawRateChart(state.run));
}

boot();
