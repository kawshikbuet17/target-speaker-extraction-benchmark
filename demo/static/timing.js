"use strict";
// Timing history: every model step and every Whisper call of the current run, as stats, two charts and a table.
// Model = the loaded model (diarizer / separator / ...); STT = the Whisper live transcript worker.
const T = { rows: [], warm: null, dirty: false, hover: { chCompute: null, chLag: null }, t0: 0 };

const Timing = {
  reset() { T.rows = []; T.t0 = performance.now(); T.dirty = true; },
  warm(ev) { T.warm = ev; T.dirty = true; },
  model(ev, audioIn, lagS) {  // one model reply that carries a compute time
    const note = [];
    if (ev.rolling) note.push(`re-run on ${ev.window_s} s`);
    if (ev.ext_ms != null) note.push(`extract ${(+ev.ext_ms).toFixed(0)} ms/spk`);
    if (ev.type === "final") note.push("final");
    T.rows.push({ wall: (performance.now() - T.t0) / 1000, audio: audioIn, src: "model", compute: +ev.step_ms, lag: lagS, note: note.join(", ") });
    T.dirty = true;
  },
  stt(ev, audioIn) {  // one Whisper call
    T.rows.push({ wall: (performance.now() - T.t0) / 1000, audio: audioIn, src: "stt", compute: +ev.compute_ms,
                  lag: Math.max(0, audioIn - ev.t), note: `window ${ev.window_s} s${ev.is_final ? ", final" : ""}` });
    T.dirty = true;
  },
};

function tq(arr, q) {  // percentile with linear interpolation (same as numpy's default)
  if (!arr.length) return null;
  const s = arr.slice().sort((a, b) => a - b), i = q * (s.length - 1), lo = Math.floor(i), hi = Math.ceil(i);
  return s[lo] + (s[hi] - s[lo]) * (i - lo);
}
function tstat(arr) { return arr.length ? { n: arr.length, mean: arr.reduce((a, b) => a + b, 0) / arr.length, p50: tq(arr, 0.5), p95: tq(arr, 0.95), max: Math.max(...arr) } : null; }

function renderTimingStats() {
  const role = $("mRole").textContent || "Model";
  const sets = [
    [`${role}: compute per step`, T.rows.filter((r) => r.src === "model").map((r) => r.compute), (v) => `${v.toFixed(0)} ms`],
    [`${role}: output behind input`, T.rows.filter((r) => r.src === "model" && r.lag != null).map((r) => r.lag), (v) => `${v.toFixed(2)} s`],
    ["STT · Whisper: compute per call", T.rows.filter((r) => r.src === "stt").map((r) => r.compute), (v) => `${v.toFixed(0)} ms`],
    ["STT · Whisper: transcript behind input", T.rows.filter((r) => r.src === "stt").map((r) => r.lag), (v) => `${v.toFixed(2)} s`],
  ];
  const head = "<thead><tr><th>Metric</th><th>count</th><th>mean</th><th>p50</th><th>p95</th><th>max</th></tr></thead>";
  const body = sets.map(([name, arr, f]) => { const s = tstat(arr);
    return `<tr><td>${name}</td>${s ? `<td>${s.n}</td><td>${f(s.mean)}</td><td>${f(s.p50)}</td><td>${f(s.p95)}</td><td>${f(s.max)}</td>` : '<td colspan="5" class="muted">no data yet</td>'}</tr>`; }).join("");
  $("timingStats").innerHTML = head + `<tbody>${body}</tbody>`;
  const w = T.warm;
  $("timingWarm").textContent = w ? `Warm-up before the run (${w.audio_s} s of audio): model ${w.model_ok ? w.model_s + " s" : "skipped"}` +
    (w.stt_ok != null ? `, Whisper ${w.stt_ok ? w.stt_s + " s" + (w.stt_loaded ? " incl. loading" : "") : "failed"}` : "") : "";
}

function renderTimingRows() {
  const rows = T.rows.slice().reverse();
  $("timingCount").textContent = `(${T.rows.length})`;
  const head = "<thead><tr><th>run time</th><th>audio time</th><th>who</th><th>compute</th><th>behind input</th><th>note</th></tr></thead>";
  const body = rows.slice(0, 2000).map((r) => `<tr><td>${r.wall.toFixed(2)} s</td><td>${r.audio.toFixed(2)} s</td>` +
    `<td><i class="sw ${r.src}"></i>${r.src === "stt" ? "STT" : esc2($("mRole").textContent || "Model")}</td><td>${r.compute.toFixed(0)} ms</td>` +
    `<td>${r.lag == null ? "–" : r.lag.toFixed(2) + " s"}</td><td class="muted">${esc2(r.note)}</td></tr>`).join("");
  $("timingRows").innerHTML = head + `<tbody>${body}</tbody>`;
}
function esc2(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// one chart = one measure (never two y-axes); x = audio time; model solid, STT dashed + end labels
function drawTimingChart(id, key, fmt) {
  const cv = $(id); if (!cv || !cv.clientWidth) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const series = [["model", css("--t-model"), []], ["stt", css("--t-stt"), [5, 4]]];
  const pts = (src) => T.rows.filter((r) => r.src === src && r[key] != null).map((r) => [r.audio, r[key]]);
  const all = T.rows.filter((r) => r[key] != null);
  const L = 48, R = 44, Tp = 8, B = 20;
  c.font = "11px system-ui"; c.fillStyle = css("--muted"); c.strokeStyle = css("--line"); c.lineWidth = 1;
  if (!all.length) { c.fillText("no data yet – start a run", L, H / 2); return; }
  const xMax = Math.max(1, ...all.map((r) => r.audio)), yMax = Math.max(...all.map((r) => r[key])) * 1.12 || 1;
  const X = (v) => L + (v / xMax) * (W - L - R), Y = (v) => H - B - (v / yMax) * (H - B - Tp);
  for (let i = 0; i <= 3; i++) { const v = (yMax / 3) * i, y = Y(v);  // recessive grid
    c.beginPath(); c.moveTo(L, y); c.lineTo(W - R, y); c.stroke(); c.fillText(fmt(v), 4, y + 4); }
  const step = xMax > 60 ? 10 : xMax > 20 ? 5 : xMax > 8 ? 2 : 1;
  for (let t = 0; t <= xMax; t += step) c.fillText(`${t}s`, X(t) - 6, H - 5);
  for (const [src, col, dash] of series) {
    const p = pts(src); if (!p.length) continue;
    c.strokeStyle = col; c.lineWidth = 2; c.setLineDash(dash); c.lineJoin = "round"; c.beginPath();
    p.forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y)))); c.stroke(); c.setLineDash([]);
    if (p.length < 60) { c.fillStyle = col; p.forEach(([x, y]) => { c.beginPath(); c.arc(X(x), Y(y), 2.5, 0, 7); c.fill(); }); }
    const [lx, ly] = p[p.length - 1];  // direct label at the line end, in text ink
    c.fillStyle = css("--text"); c.fillText(src === "stt" ? "STT" : "Model", Math.min(W - R + 4, X(lx) + 4), Y(ly) + 4);
  }
  const hx = T.hover[id];  // crosshair + readout of the nearest point of each series
  if (hx != null && hx >= L && hx <= W - R) {
    const at = ((hx - L) / (W - L - R)) * xMax;
    c.strokeStyle = css("--muted"); c.lineWidth = 1; c.beginPath(); c.moveTo(hx, Tp); c.lineTo(hx, H - B); c.stroke();
    const lines = [`audio ${at.toFixed(1)} s`];
    for (const [src] of series) { const p = pts(src); if (!p.length) continue;
      const n = p.reduce((b, q) => (Math.abs(q[0] - at) < Math.abs(b[0] - at) ? q : b));
      lines.push(`${src === "stt" ? "STT" : "Model"}: ${fmt(n[1])} @ ${n[0].toFixed(1)} s`); }
    const bw = Math.max(...lines.map((s) => c.measureText(s).width)) + 12, bx = hx + bw + 8 > W ? hx - bw - 6 : hx + 6;
    c.fillStyle = css("--panel"); c.strokeStyle = css("--line"); c.fillRect(bx, Tp, bw, lines.length * 15 + 6); c.strokeRect(bx, Tp, bw, lines.length * 15 + 6);
    c.fillStyle = css("--text"); lines.forEach((s, i) => c.fillText(s, bx + 6, Tp + 15 + i * 15));
  }
}

function timingTick() {
  if (T.dirty && !$("tab-live").hidden) {
    T.dirty = false; renderTimingStats(); renderTimingRows();
    drawTimingChart("chCompute", "compute", (v) => `${v.toFixed(0)} ms`);
    drawTimingChart("chLag", "lag", (v) => `${v.toFixed(1)} s`);
  }
  setTimeout(timingTick, 500);
}
for (const id of ["chCompute", "chLag"]) {
  const cv = $(id);
  cv.onmousemove = (e) => { T.hover[id] = e.offsetX; T.dirty = true; };
  cv.onmouseleave = () => { T.hover[id] = null; T.dirty = true; };
}
window.addEventListener("resize", () => (T.dirty = true));
$("timingCsv").onclick = () => {
  const lines = ["run_time_s,audio_time_s,who,compute_ms,behind_input_s,note",
    ...T.rows.map((r) => [r.wall.toFixed(3), r.audio.toFixed(3), r.src === "stt" ? "stt" : "model", r.compute.toFixed(1), r.lag == null ? "" : r.lag.toFixed(3), `"${r.note}"`].join(","))];
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  a.download = `timing_${(S.loaded || "model")}.csv`; a.click(); URL.revokeObjectURL(a.href);
};
T.t0 = performance.now(); timingTick();
