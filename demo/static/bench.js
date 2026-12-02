"use strict";
// Benchmark results tab: tables built from /api/bench (models/*/results/results.json + soft.json).
const B = { data: null, hardSort: { key: "wer_real", dir: 1 }, softSort: { key: "wer_real_blind", dir: 1 } };

const fmt = {
  pct: (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`),
  num: (v, d = 2) => (v == null ? "–" : (+v).toFixed(d)),
  db: (v) => (v == null ? "–" : `${(+v).toFixed(1)} dB`),
  ms: (v) => (v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${(+v).toFixed(0)} ms`),
  mb: (v) => (v == null ? "–" : `${Math.round(v).toLocaleString()} MB`),
  params: (v) => (v == null ? "–" : v >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : `${(v / 1e3).toFixed(0)}K`),
};
// green when better than the raw call, red when worse (lower-is-better columns)
function tone(v, raw) {
  if (v == null || raw == null) return "";
  const r = v / raw;
  return r <= 0.35 ? "good2" : r <= 0.7 ? "good1" : r <= 1.0 ? "meh" : "bad";
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

const HARD_COLS = [
  ["nn", "#", (r) => r.nn || "+"],
  ["name", "Model", (r) => `<b>${esc(r.name)}</b>${r.extra ? ' <span class="tag">extra</span>' : ""}${r.status !== "done" ? `<div class="muted small">${esc(r.status)}${r.status_reason ? ": " + esc(r.status_reason) : ""}</div>` : ""}`],
  ["approach", "Approach", (r) => esc(r.approach || "–")],
  ["wer_real", "Krisp WER", (r) => fmt.pct(r.wer_real), (r) => tone(r.wer_real, r.wer_real_raw)],
  ["wer_syn", "Synthetic WER", (r) => fmt.pct(r.wer_syn), (r) => tone(r.wer_syn, r.wer_syn_raw)],
  ["leak", "Leak w/min", (r) => fmt.num(r.leak, 1), (r) => tone(r.leak, r.leak_raw)],
  ["sisdri", "SI-SDRi", (r) => fmt.db(r.sisdri)],
  ["other", "Other", (r) => r.target_f1 != null ? `user F1 ${fmt.num(r.target_f1, 3)}` : r.speech_f1 != null ? `speech F1 ${fmt.num(r.speech_f1, 3)}` : r.eer != null ? `EER ${fmt.pct(r.eer)}` : ""],
  ["mode", "Mode", (r) => esc(r.mode || "–")],
  ["latency_ms", "Latency", (r) => r.latency_ms != null ? fmt.ms(r.latency_ms) : `<span class="muted small">${esc(r.latency_note || "–")}</span>`],
  ["rtf", "RTF", (r) => fmt.num(r.rtf, 3)],
  ["realtime_ok", "Real-time OK", (r) => (r.realtime_ok == null ? "–" : r.realtime_ok ? "✔" : "✘")],
  ["gpu_mb", "Peak GPU", (r) => (r.device === "cpu" ? "CPU" : fmt.mb(r.gpu_mb))],
  ["params", "Params", (r) => fmt.params(r.params)],
  ["commercial", "Commercial", (r) => `<span title="${esc(r.license)}">${esc(r.commercial || "–")}</span>`],
  ["try", "", (r) => (r.in_demo ? `<button class="try" data-slug="${esc(r.slug)}">Try</button>` : "")],
];
const SOFT_COLS = [
  ["name", "Model", (r) => `<b>${esc(r.name)}</b>`],
  ["wer_real_blind", "Krisp WER blind", (r) => fmt.pct(r.wer_real_blind), (r) => tone(r.wer_real_blind, r.wer_real_raw)],
  ["wer_real_oracle", "Krisp WER oracle", (r) => fmt.pct(r.wer_real_oracle), (r) => tone(r.wer_real_oracle, r.wer_real_raw)],
  ["wer_synthetic_blind", "Syn WER blind", (r) => fmt.pct(r.wer_synthetic_blind), (r) => tone(r.wer_synthetic_blind, r.wer_synthetic_raw)],
  ["wer_synthetic_oracle", "Syn WER oracle", (r) => fmt.pct(r.wer_synthetic_oracle), (r) => tone(r.wer_synthetic_oracle, r.wer_synthetic_raw)],
  ["all_speaker_si_sdri_db", "All-speaker SI-SDRi", (r) => fmt.db(r.all_speaker_si_sdri_db)],
  ["streams_mean_real", "Streams Krisp (true 2)", (r) => fmt.num(r.streams_mean_real, 2)],
  ["count_exact_synthetic", "Count exact syn / Krisp", (r) => `${fmt.pct(r.count_exact_synthetic)} / ${fmt.pct(r.count_exact_real)}`],
  ["rtf", "RTF", (r) => fmt.num(r.rtf, 3)],
  ["try", "", (r) => (r.in_demo ? `<button class="try soft" data-slug="${esc(r.slug)}">Try</button>` : "")],
];
const HIGHER_BETTER = new Set(["sisdri", "all_speaker_si_sdri_db", "count_exact_synthetic", "realtime_ok"]);

function sortRows(rows, st) {
  const k = st.key, d = st.dir * (HIGHER_BETTER.has(k) ? -1 : 1);
  return rows.slice().sort((a, b) => {
    const x = a[k], y = b[k];
    if (x == null && y == null) return 0;
    if (x == null) return 1;  // empty values always last
    if (y == null) return -1;
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * d;
  });
}
function renderTable(el, cols, rows, st, onSort) {
  const head = cols.map(([k, label]) => `<th data-k="${k}" class="${st.key === k ? "sorted" : ""}">${label}${st.key === k ? (st.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("");
  const body = rows.map((r) => `<tr class="${r.status && r.status !== "done" ? "dim" : ""}">${cols.map(([k, , f, t]) => `<td class="${t ? t(r) : ""}">${f(r)}</td>`).join("")}</tr>`).join("");
  el.innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  el.querySelectorAll("th").forEach((th) => th.onclick = () => {
    const k = th.dataset.k; if (k === "try" || k === "other") return;
    st.dir = st.key === k ? -st.dir : 1; st.key = k; onSort();
  });
  el.querySelectorAll("button.try").forEach((b) => b.onclick = () => tryModel(b.dataset.slug, b.classList.contains("soft")));
}

function renderHard() {
  const ap = $("bApproach").value, q = $("bSearch").value.toLowerCase();
  let rows = B.data.hard.filter((r) => (!ap || r.approach === ap) && (!q || `${r.name} ${r.slug} ${r.approach}`.toLowerCase().includes(q))
    && (!$("bWer").checked || r.wer_real != null) && (!$("bRt").checked || r.realtime_ok) && (!$("bDemo").checked || r.in_demo));
  renderTable($("hardTable"), HARD_COLS, sortRows(rows, B.hardSort), B.hardSort, renderHard);
}
function renderSoft() { renderTable($("softTable"), SOFT_COLS, sortRows(B.data.soft, B.softSort), B.softSort, renderSoft); }

async function loadBench() {
  const r = await fetch("/api/bench"); B.data = await r.json();
  const raw = B.data.hard.find((x) => x.wer_real_raw != null) || {};
  $("rawReal").textContent = fmt.pct(raw.wer_real_raw); $("rawSyn").textContent = fmt.pct(raw.wer_syn_raw);
  $("benchMeta").textContent = `${B.data.testset} · ${B.data.gpu} · Whisper large-v3-turbo as the fixed ASR. ` +
    "Green = better than the raw call, red = worse. Greyed rows were not run (blocked / docs only).";
  const aps = [...new Set(B.data.hard.map((x) => x.approach).filter(Boolean))].sort();
  $("bApproach").innerHTML = `<option value="">all approaches</option>` + aps.map((a) => `<option>${a}</option>`).join("");
  renderHard(); renderSoft();
}
["bApproach", "bSearch", "bWer", "bRt", "bDemo"].forEach((id) => ($(id).oninput = renderHard));

// open a model in the live tab (switching Hard/Soft mode if needed)
function tryModel(slug, soft) {
  showTab("live");
  const m = S.models.find((x) => x.slug === slug);
  if (!m) return toast(`${slug} is not in the live demo`, "err");
  if (S.running) return toast("stop the current run first", "err");
  const modes = Object.keys(m.modes || { hard: {} });
  const want = soft && modes.includes("soft") ? "soft" : modes.includes(S.mode) ? S.mode : modes[0];
  if (want !== S.mode) { const r = document.querySelector(`input[name=tmode][value=${want}]`); r.checked = true; r.onchange(); }
  S.sel = slug; renderModels(); showInfo(m); loadSelected();
  document.querySelector(".model.sel")?.scrollIntoView({ block: "nearest" });
}

function showTab(t) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  $("tab-live").hidden = t !== "live"; $("tab-bench").hidden = t !== "bench"; $("controlbar").hidden = t !== "live";
  if (t === "bench" && !B.data) loadBench().catch((e) => toast("benchmark: " + e.message, "err"));
  try { localStorage.setItem("tab", t); } catch (e) { /* storage blocked */ }
}
document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
try { if (localStorage.getItem("tab") === "bench") showTab("bench"); } catch (e) { /* storage blocked */ }
