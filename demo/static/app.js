"use strict";
let simAudio = null;
const $ = (id) => document.getElementById(id);
const SR = 16000, BIN = 0.02; // waveform bins of 20 ms
// one colour per speaker channel / label (distinct in light and dark themes)
const PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46c8c8", "#f032e6", "#9a6324"];
const labelIdx = new Map();
function spkColor(k) {
  if (k === "user") return "#2563eb";
  if (k === "other") return "#9ca3af";
  if (typeof k !== "number") { if (!labelIdx.has(k)) labelIdx.set(k, labelIdx.size); k = labelIdx.get(k); }
  return PALETTE[k % PALETTE.length];
}

const S = {
  models: [], sel: null, loaded: null, info: {}, enrollId: null, mixId: null, mode: "soft", tracks: null, voiceprints: {}, gatedSeen: {}, spkBins: {},
  ws: null, running: false, mic: null,
  // timeline data
  inBins: [], outBins: [], tgt: { dt: 0, v: [] }, chans: [], segs: null, proc: [],
  audioIn: 0, lastOutT: 0, startWall: 0, monitorT: 0, actx: null,
};

// ------------------------------------------------------------------ helpers
function log(msg, cls) {
  const el = $("log"), line = document.createElement("div");
  line.textContent = `${new Date().toLocaleTimeString()}  ${msg}`;
  if (cls) line.className = cls;
  el.prepend(line);
}
function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
function setBins(arr, t0, x) {
  for (let i = 0; i < x.length; i += Math.round(BIN * SR)) {
    let m = 0;
    for (let j = i; j < Math.min(x.length, i + Math.round(BIN * SR)); j++) m = Math.max(m, Math.abs(x[j]));
    arr[Math.floor((t0 + i / SR) / BIN)] = m;
  }
}
function maxBins(arr, t0, x) {  // like setBins, but keeps the louder value (several speakers in one lane)
  const tmp = []; setBins(tmp, t0, x);
  tmp.forEach((v, i) => { if (v != null) arr[i] = Math.max(arr[i] || 0, v); });
}
function b64ToF32(b64) {
  const bin = atob(b64), n = bin.length / 2, out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    if (v >= 32768) v -= 65536;
    out[i] = v / 32768;
  }
  return out;
}
function wavBlob(f32, sr) {
  const buf = new ArrayBuffer(44 + f32.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + f32.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data");
  v.setUint32(40, f32.length * 2, true);
  f32.forEach((x, i) => v.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, x)) * 32767, true));
  return new Blob([buf], { type: "audio/wav" });
}
function toast(msg, cls = "") {
  const t = document.createElement("div"); t.className = "toast " + cls; t.textContent = msg;
  document.body.appendChild(t); setTimeout(() => t.remove(), 4000);
}
function startWarmup() {
  const asr = runSettings().asr;
  S.warm = { state: "running", t0: performance.now(), stt: asr.on };
  $("mState").textContent = "warming up";
  send({ op: "warmup", upload_id: S.mixId || S.enrollId || null, asr });
  updateButtons();
}
function warming() { return S.warm && S.warm.state === "running"; }
function whyBlocked() {
  if (!S.ws || S.ws.readyState !== 1) return ["Not connected to the server – reload the page.", ""];
  if (S.running) return ["Running… press Stop to end.", "busy"];
  if (S.loading) return [`Loading ${S.loading} – please wait (first load can take up to a minute).`, "busy"];
  if (!S.sel) return ["Pick a model first (section 1).", ""];
  if (!S.loaded) return ["Model not loaded – click it again or press Apply options.", ""];
  if (needsEnroll() && !S.enrollId) return ["Hard mode needs the user's voice: upload or record an enrollment (section 3).", ""];
  if (warming()) return [`Warming up the model${S.warm.stt ? " and Whisper" : ""} so the first chunks are fast… ${((performance.now() - S.warm.t0) / 1000).toFixed(1)} s`, "busy"];
  return [`Ready: ${S.info.name || S.loaded}. Start the mic or play a file.`, "ok"];
}
function updateButtons() {
  const ready = S.loaded && S.ws && S.ws.readyState === 1;
  const needEnroll = needsEnroll();
  const ok = ready && (!needEnroll || S.enrollId) && !S.running && !warming();
  const [msg, cls] = whyBlocked(); const w = $("why"); w.textContent = msg; w.className = "why " + cls;
  $("playLive").title = $("runFast").title = $("micStart").title = ok ? "" : msg;
  $("load").disabled = !S.sel || S.running || warming();
  $("micStart").disabled = !ok;
  $("playLive").disabled = !ok || !S.mixId;
  $("runFast").disabled = !ok || !S.mixId;
  $("stop").disabled = !S.running;
  $("unload").disabled = !S.loaded || S.running || warming();
  $("cbMode").textContent = S.mode;
  $("cbModel").textContent = S.loaded ? (S.info.name || S.loaded) : S.loading ? `loading ${S.loading}…` : "no model";
  $("cbState").textContent = $("mState").textContent;
}

// ------------------------------------------------------------------ models
async function loadModels() {
  const r = await (await fetch("/api/models")).json();
  S.models = r.models;
  $("gpu").textContent = r.gpu_free_mb != null ? `GPU free ${(r.gpu_free_mb / 1024).toFixed(1)} GB` : "no GPU info";
  renderModels();
}
function renderModels() {
  const f = $("filter").value.toLowerCase(), box = $("models");
  box.innerHTML = "";
  for (const m of S.models) {
    if (!(S.mode in (m.modes || { hard: {} }))) continue;
    if (f && !(`${m.name} ${m.slug} ${m.approach} ${m.kind}`.toLowerCase().includes(f))) continue;
    const d = document.createElement("div");
    d.className = "model" + (S.sel === m.slug ? " sel" : "") + (m.installed ? "" : " off");
    d.innerHTML = `<b>${m.row ? "#" + m.row + " " : ""}${m.name}</b>
      <span class="tag">${m.kind}</span><span class="tag">${m.approach}</span>
      <span class="tag">${m.device}</span>${m.latency ? `<span class="tag">${m.latency}</span>` : ""}
      ${m.speakers ? `<span class="tag spkcap" title="how many speakers this model can tell apart">👥 ${m.speakers}</span>` : ""}
      ${m.benchmark ? `<span class="tag">${m.benchmark}</span>` : ""}`;
    d.onclick = () => { if (!m.installed) return log(`${m.slug}: not installed (run its setup.sh)`, "err");
      if (S.running) return log("stop the current run first", "err");
      const changed = S.sel !== m.slug;
      S.sel = m.slug; renderModels(); if (changed) showInfo(m); loadSelected(); };
    box.appendChild(d);
  }
}
function renderOptions(m) {
  const box = $("options"); box.innerHTML = "";
  const opts = m.options || {};
  if (!Object.keys(opts).length) return;
  box.innerHTML = "<h2>model options</h2>";
  const forced = forcedOptions(m);
  for (const [k, o] of Object.entries(opts)) {
    if (k in forced) continue;
    const d = document.createElement("div"); d.className = "opt";
    let ctl;
    if (o.type === "select") ctl = `<select data-opt="${k}">${o.choices.map((c) => `<option ${c === o.default ? "selected" : ""}>${c}</option>`).join("")}</select>`;
    else ctl = `<input data-opt="${k}" type="number" min="${o.min}" max="${o.max}" step="${o.step}" value="${o.default}">`;
    d.innerHTML = `<label>${o.label || k}</label>${ctl}${o.help ? `<div class="help">${o.help}</div>` : ""}`;
    box.appendChild(d);
  }
}
function forcedOptions(m) { return ((m && m.modes) || {})[S.mode] || {}; }
function curModel() { return S.models.find((x) => x.slug === S.sel); }
function needsEnroll() {
  if (S.mode !== "hard") return false;
  const ap = S.info.approach || (curModel() || {}).approach;
  return !["vad", "enhance", "separate"].includes(ap);
}
function getOptions() {
  const out = { ...forcedOptions(curModel()) };
  document.querySelectorAll("[data-opt]").forEach((el) => {
    const v = el.value; out[el.dataset.opt] = el.type === "number" ? Number(v) : v;
  });
  return out;
}
function showInfo(m) {
  renderOptions(m);
  $("modelinfo").innerHTML = `<b>${m.name}</b><br>${m.about || ""}<br>
    ${m.speakers ? `<b>Speakers:</b> ${m.speakers}<br>` : ""}
    <span class="muted">license: ${m.license || "?"} · runs on ${m.device}${m.gpu_mb ? ` (~${(m.gpu_mb / 1024).toFixed(1)} GB)` : ""}
    ${m.loaded ? "" : ""}</span>`;
  document.querySelector(`input[name=dev][value=${m.device === "cpu" ? "cpu" : "cuda"}]`).checked = true;
}

// ------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  S.ws = ws;
  ws.onopen = () => { $("conn").textContent = "connected"; updateButtons(); };
  ws.onclose = () => { $("conn").textContent = "disconnected – reload"; S.running = false; updateButtons(); };
  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
}
function send(obj) { S.ws.send(JSON.stringify(obj)); }

function onEvent(ev) {
  switch (ev.type) {
    case "status": log(ev.msg); $("mState").textContent = "busy"; break;
    case "unloaded":
      S.loaded = null; S.loading = null; S.warm = null; S.info = {}; $("mState").textContent = "idle";
      $("mRole").textContent = "Model"; $("mName").textContent = ""; $("mLat").textContent = "–";
      log(ev.msg); toast(ev.msg, "ok"); updateButtons(); loadModels(); break;
    case "error": if (S.warm && S.warm.state === "running") S.warm = null;
      if (/was unloaded/.test(ev.msg)) { S.loaded = null; S.info = {}; S.warm = null; loadModels(); }  // the model crashed (out of GPU memory)
      log("ERROR: " + ev.msg, "err"); toast(ev.msg, "err"); $("mState").textContent = "error"; S.running = false; S.loading = null; stopMic(); updateButtons(); break;
    case "loaded":
      S.loaded = ev.model; S.info = ev.info || {}; S.loading = null;
      log(`loaded ${S.info.name || ev.model}`); $("mState").textContent = "ready";
      toast(`Model ready: ${S.info.name || ev.model}` + (needsEnroll() && !S.enrollId ? " – now add an enrollment" : ""), "ok");
      $("mRole").textContent = modelRole(S.info); $("mName").textContent = S.info.name || ev.model;
      $("mLat").textContent = S.info.kind === "offline" ? "offline" : S.info.latency_ms ? `${S.info.latency_ms >= 1000 ? (S.info.latency_ms / 1000).toFixed(2) + " s" : S.info.latency_ms + " ms"}` : "–";
      if (S.mode === "hard" && S.enrollId) send({ op: "enroll", upload_id: S.enrollId });
      if (S.mode === "soft") send({ op: "clear_enroll" });
      startWarmup();  // queued after the enrollment on the server
      updateButtons(); loadModels(); break;
    case "enrolled": log(`enrollment set (${ev.enroll_s} s)`);
      if (S.warm && S.warm.state === "done" && !S.warm.model_ok && !ev.cleared) startWarmup();  // retry once it has an enrollment
      updateButtons(); break;
    case "warmed": {
      S.warm = { state: "done", ...ev }; Timing.warm(ev);
      const parts = [`model ${ev.model_ok ? ev.model_s + " s" : "skipped"}`];
      if (ev.stt_ok != null) parts.push(`Whisper ${ev.stt_ok ? ev.stt_s + " s" + (ev.stt_loaded ? " (incl. loading)" : "") : "failed"}`);
      log(`warm-up done on ${ev.audio_s} s of audio: ${parts.join(", ")}` + (ev.model_error ? ` – model: ${ev.model_error}` : "") + (ev.stt_error ? ` – Whisper: ${ev.stt_error}` : ""), ev.model_ok ? "" : "err");
      toast(ev.model_ok ? `Warmed up (${parts.join(", ")}). Press Start.` : `Model warm-up skipped: ${ev.model_error || "error"}. You can still start.`, ev.model_ok ? "ok" : "err");
      $("mState").textContent = "ready"; updateButtons(); break;
    }
    case "started": S.running = true; $("mState").textContent = "running"; updateButtons(); S.runWall = performance.now();
      S.tick = { model: { run: null, last: null }, stt: { run: null, last: null } };
      if (S.info.kind === "offline") {
        const p = runSettings().process_on;
        $("mLat").textContent = p === "rolling" ? `re-run every ${$("rollS").value} s` : p === "pause" ? `waits for a ${$("pauseS").value} s pause` : "waits for Stop";
      }
      $("sHold").textContent = $("asrOn").checked ? `${$("asrHold").value} s` : "STT off";
      $("sName").textContent = $("asrOn").checked ? $("asrModel").value : "";
      break;
    case "input": setBins(S.inBins, ev.t0, [ev.peak]); S.audioIn = Math.max(S.audioIn, ev.t0 + 0.04); break;
    case "result": case "final": onResult(ev); break;
    case "saved": onSaved(ev); break;
    case "processing": S.proc.push([ev.s, ev.e]); log(ev.msg); break;
    case "tick": if (S.tick) S.tick[ev.what].run = performance.now(); break;
    case "transcript":
      if (S.tick) { S.tick.stt.run = null; S.tick.stt.last = performance.now(); }
      if (ev.compute_ms != null) Timing.stt(ev, S.audioIn);
      if (ev.compute_ms != null) $("sStep").textContent = `${(+ev.compute_ms).toFixed(0)} ms (${ev.window_s} s audio)`;
      if (ev.t != null) S.asrT = ev.t;
      S.words = (S.words || []).concat(ev.final); S.partial = ev.partial;
      $("trInfo").textContent = `(${S.words.length} final words, up to ${ev.t.toFixed(1)} s)`;
      renderTranscript(); break;
  }
}

function onResult(ev) {
  if (S.tick && ev.type === "result") { S.tick.model.run = null; S.tick.model.last = performance.now(); }
  if (ev.audio_b64) {
    const a = b64ToF32(ev.audio_b64), t0 = ev.t0 || 0;
    setBins(S.outBins, t0, a);
    S.lastOutT = Math.max(S.lastOutT, t0 + a.length / SR);
    if ($("monitor").checked && ev.type === "result") playChunk(hearOnly(a, ev));
  }
  if (ev.frames) {
    const fr = ev.frames, i0 = Math.round(fr.t0 / fr.dt);
    S.tgt.dt = fr.dt;
    fr.target.forEach((p, i) => (S.tgt.v[i0 + i] = p));
    (fr.chans || []).forEach((row, i) => (S.chans[i0 + i] = row));
    S.lastOutT = Math.max(S.lastOutT, fr.t0 + fr.target.length * fr.dt);
  }
  if (ev.spk_chunks && ev.spk_chunks.length) onSpkChunks(ev);
  if (ev.step_ms != null) $("mStep").textContent = `${ev.step_ms.toFixed ? ev.step_ms.toFixed(0) : ev.step_ms} ms` + (ev.ext_ms != null ? ` · extract ${ev.ext_ms.toFixed(0)} ms/spk` : "");
  if (ev.voiceprints) {
    const vp = Object.keys(ev.voiceprints).filter((k) => !S.voiceprints[k]);
    vp.forEach((k) => { S.voiceprints[k] = ev.voiceprints[k]; log(`voiceprint ready for ${k} (${ev.voiceprints[k]} s of solo speech): its track is now extracted, not just gated`); toast(`voiceprint ready: ${k}`, "ok"); });
  }
  if (ev.active) {
    const now = ev.active.length ? ev.active.map((k) => `<span style="color:${spkColor(k)}">● ${typeof k === "number" ? "spk" + k : k}</span>`).join(" ") : "nobody";
    $("mTarget").innerHTML = now + (ev.target_channel != null ? ` <span class="muted small">(user = spk${ev.target_channel})</span>` : "");
    if (ev.thr != null) S.thr = ev.thr;
  } else if (ev.target_channel != null) $("mTarget").textContent = `spk${ev.target_channel}${ev.drift ? " (not first)" : ""}`;
  if (ev.speakers) S.spkSegs = ev.speakers;
  if (ev.target_channel != null) S.userCh = ev.target_channel;
  if (ev.type === "result" && ev.segments) S.segs = ev.rolling ? ev.segments : (S.segs || []).concat(ev.segments);
  if (ev.rolling && ev.speakers) { const e = ev.speakers.reduce((m, x) => Math.max(m, x[1]), 0); S.lastOutT = Math.max(S.lastOutT, e); }
  if (ev.type === "result" && ev.transcript && !ev.rolling) log(`transcript: ${ev.transcript}`);
  if (ev.rolling) { showDetails(ev); $("mStep").textContent = `${(+ev.step_ms).toFixed(0)} ms per re-run (${ev.window_s} s)`; }
  if (ev.tracks && ev.tracks.length) S.tracks = ev.tracks;
  if (ev.step_ms != null) Timing.model(ev, S.audioIn, S.audioIn ? Math.max(0, S.audioIn - S.lastOutT) : null);
  if (ev.type === "final") {
    S.running = false; stopMic(); updateButtons();
    { const e = S.runWall ? (performance.now() - S.runWall) / 1000 : 0; $("mState").textContent = S.runWall ? `done in ${Math.floor(e / 60)}:${(e % 60).toFixed(1).padStart(4, "0")}` : "done"; }
    if (simAudio) simAudio.pause();
    S.segs = ev.segments || S.segs;
    showDetails(ev);
    log(`done${ev.proc_s != null ? ` in ${ev.proc_s} s` : ""}`);
  }
}

function showDetails(ev) {
  const parts = [];
  if (ev.stats) parts.push(`<b>steps</b> ${ev.stats.steps}, mean ${ev.stats.step_ms_mean} ms, p95 ${ev.stats.step_ms_p95} ms`);
  if (ev.target) parts.push(`<b>target</b> ${ev.target}`);
  if (ev.sims) parts.push(`<b>cosine to enrollment</b> ${Object.entries(ev.sims).map(([k, v]) => `${k}: ${(+v).toFixed(2)}`).join(", ")}`);
  if (ev.transcript) parts.push(`<b>transcript</b> ${ev.transcript}`);
  if (ev.segments && ev.segments.length) {
    const rows = ev.segments.slice(0, 40).map(([s, e]) => `<tr><td>${s.toFixed(2)}</td><td>${e.toFixed(2)}</td><td>${(e - s).toFixed(2)}</td></tr>`).join("");
    parts.push(`<b>target segments</b> (${ev.segments.length})<table><tr><th>start</th><th>end</th><th>dur</th></tr>${rows}</table>`);
  }
  if (ev.notes) parts.push(ev.notes.join("<br>"));
  $("details").innerHTML = parts.join("<br>") || "–";
}

function onSaved(ev) {
  const tr = (S.tracks || []).map((t) => `<div class="track"><span class="spk" style="background:${spkColor(trackKey(t.label))}">${t.label}</span>
      <audio controls src="${t.url}"></audio></div>`).join("");
  setTimeout(() => { if (tr) $("players").insertAdjacentHTML("beforeend", `<div style="margin-top:8px"><b>Speaker tracks</b> (${S.tracks.length}, no reference used)</div>${tr}`); }, 0);
  $("players").innerHTML = `<div>Input (${ev.duration} s)</div><audio controls src="${ev.input_url}"></audio>` +
    (ev.output_url ? `<div>Model output</div><audio controls src="${ev.output_url}"></audio>
     <div><a href="${ev.output_url}" download>download output</a> · <a href="${ev.input_url}" download>download input</a></div>`
      : `<div class="muted">${(S.tracks || []).length ? "One output per speaker (below)." : "This model gives no audio output (see the activity lanes)."}</div>`);
}

// ------------------------------------------------------------------ audio in
async function ensureCtx() {
  if (!S.actx) { S.actx = new AudioContext(); await S.actx.audioWorklet.addModule("mic-worklet.js"); }
  if (S.actx.state === "suspended") await S.actx.resume();
  return S.actx;
}
async function startMic(onFrame) {
  const ctx = await ensureCtx();
  const proc = $("echo").checked;
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: proc, noiseSuppression: proc, autoGainControl: proc, channelCount: 1 } });
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "mic-capture");
  node.port.onmessage = (e) => onFrame(e.data);
  src.connect(node);
  S.mic = { stream, src, node };
}
function stopMic() {
  if (!S.mic) return;
  S.mic.node.port.onmessage = null;
  S.mic.src.disconnect(); S.mic.stream.getTracks().forEach((t) => t.stop());
  S.mic = null;
}
// diarize + extract combos: one extracted chunk per active speaker and hop
function onSpkChunks(ev) {
  const sel = $("hearSpk").value;
  let mix = null, t0 = 0;
  for (const c of ev.spk_chunks) {
    const a = b64ToF32(c.audio_b64);
    t0 = c.t0;
    maxBins(S.outBins, c.t0, a);
    setBins(S.spkBins[c.spk] || (S.spkBins[c.spk] = []), c.t0, a);
    S.lastOutT = Math.max(S.lastOutT, c.t0 + a.length / SR);
    if (c.how !== "extracted" && !S.gatedSeen[c.spk]) { S.gatedSeen[c.spk] = 1; log(`spk${c.spk}: no voiceprint yet, using the gated mixture until there is enough solo speech`); }
    if (sel === "all" || +sel === c.spk) {
      if (!mix) mix = new Float32Array(a.length);
      for (let i = 0; i < Math.min(a.length, mix.length); i++) mix[i] += a[i];
    }
  }
  if (mix && $("monitor").checked && ev.type === "result") playChunk(mix.map((v) => Math.max(-1, Math.min(1, v))));
}
function hearOnly(a, ev) {
  const k = $("hearSpk").value;
  if (k === "all" || !ev.frames || !ev.frames.chans) return a;
  const fs = Math.round(ev.frames.dt * SR), out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) { const row = ev.frames.chans[Math.floor(i / fs)]; out[i] = row && row[+k] > S.thr ? a[i] : 0; }
  return out;
}
function playChunk(f32) {
  const ctx = S.actx; if (!ctx) return;
  const b = ctx.createBuffer(1, f32.length, SR); b.copyToChannel(f32, 0);
  const s = ctx.createBufferSource(); s.buffer = b; s.connect(ctx.destination);
  S.monitorT = Math.max(S.monitorT, ctx.currentTime + 0.05); s.start(S.monitorT); S.monitorT += b.duration;
}

function resetTimeline() {
  labelIdx.clear();
  S.words = []; S.partial = []; $("transcript").innerHTML = ""; $("trInfo").textContent = "";
  S.tracks = null; S.voiceprints = {}; S.gatedSeen = {}; S.spkBins = {}; Timing.reset();
  Object.assign(S, { inBins: [], outBins: [], tgt: { dt: 0, v: [] }, chans: [], segs: null, proc: [], spkSegs: null, userCh: null, thr: 0.5, audioIn: 0, lastOutT: 0, startWall: performance.now() / 1000, monitorT: 0 });
  $("players").innerHTML = "<span class='muted'>running…</span>"; $("details").textContent = "–";
  $("mTarget").textContent = "–"; $("mStep").textContent = "–";
  $("sStep").textContent = "–"; $("sLag").textContent = "–"; S.asrT = null;
}

async function upload(file) {
  const fd = new FormData(); fd.append("file", file, file.name || "audio.wav");
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  const j = await r.json(); if (!r.ok) throw new Error(j.error || "upload failed");
  return j;
}
function drawMini(canvas, peaks) {
  const c = canvas.getContext("2d"), w = (canvas.width = canvas.clientWidth), h = canvas.height;
  c.clearRect(0, 0, w, h); c.fillStyle = css("--tgt");
  peaks.forEach((p, i) => { const x = (i / peaks.length) * w, y = p * h / 2; c.fillRect(x, h / 2 - y, Math.max(1, w / peaks.length), 2 * y); });
}
async function setEnroll(file) {
  try {
    const j = await upload(file);
    S.enrollId = j.id; $("enrollState").textContent = `${j.duration} s`; drawMini($("enrollWave"), j.peaks);
    $("enrollPlayer").src = `/api/audio/upload/${j.id}.wav`;
    if (S.loaded && S.mode === "hard") send({ op: "enroll", upload_id: j.id });
    log(`enrollment uploaded (${j.duration} s)`); updateButtons();
  } catch (e) { log(e.message, "err"); }
}

// ------------------------------------------------------------------ timeline
let legendKey = "";
function renderSpkLegend(keys) {
  const key = keys.join(",") + "|" + S.userCh;
  if (key === legendKey) return; legendKey = key;
  const hs = $("hearSpk"), cur = hs.value;
  hs.innerHTML = `<option value="all">everyone</option>` + keys.filter((k) => typeof k === "number").map((k) => `<option value="${k}">spk${k}</option>`).join("");
  hs.value = [...hs.options].some((o) => o.value === cur) ? cur : "all";
  $("spkLegend").innerHTML = keys.map((k) => `<span><i class="sw" style="background:${spkColor(k)}"></i>${typeof k === "number" ? "spk" + k : k}${S.userCh === k ? " ★ user" : ""}</span>`).join("");
}
function draw() {
  const cv = $("timeline"), c = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const tEnd = Math.max(S.audioIn, S.lastOutT, 1);
  const follow = $("follow").checked && S.running;
  const win = Number($("window").value);
  const t1 = follow ? Math.max(tEnd, win) : tEnd, t0 = follow ? t1 - win : 0;
  const L = 70, X = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - 8);
  const nCh = S.chans.length ? (S.chans.find(Boolean) || []).length : 0;
  const lanes = [["input", 0.24], ["output", 0.24], ["target", 0.14]];
  const chH = nCh ? (H - 30) * 0.38 / nCh : 0;
  let y = 6;
  c.font = "11px system-ui"; c.fillStyle = css("--muted");
  const wave = (bins, color, top, h) => {
    c.fillStyle = color;
    const i0 = Math.max(0, Math.floor(t0 / BIN)), i1 = Math.min(bins.length, Math.ceil(t1 / BIN));
    for (let i = i0; i < i1; i++) { const p = bins[i]; if (!p) continue; const a = Math.min(1, p * 1.5) * h / 2;
      c.fillRect(X(i * BIN), top + h / 2 - a, Math.max(1, X((i + 1) * BIN) - X(i * BIN)), 2 * a); }
  };
  const laneH = (f) => (H - 30) * f * (nCh ? 1 : 1.6);
  // input
  let h = laneH(lanes[0][1]); c.fillStyle = css("--muted"); c.fillText("input", 6, y + h / 2); wave(S.inBins, css("--in"), y, h); y += h + 4;
  h = laneH(lanes[1][1]); c.fillStyle = css("--muted"); c.fillText("output", 6, y + h / 2);
  const spkKeys = Object.keys(S.spkBins || {});
  if (spkKeys.length) {  // one colour per speaker, overlaid
    c.globalAlpha = 0.7; spkKeys.forEach((k) => wave(S.spkBins[k], spkColor(+k), y, h)); c.globalAlpha = 1;
  } else wave(S.outBins, css("--out"), y, h);
  y += h + 4;
  // target probability
  h = laneH(lanes[2][1]); c.fillStyle = css("--muted"); c.fillText(S.info.approach === "diarize" ? "any speech" : "target", 6, y + h / 2);
  if (S.tgt.dt) {
    c.fillStyle = css("--tgt");
    const dt = S.tgt.dt, i0 = Math.max(0, Math.floor(t0 / dt)), i1 = Math.min(S.tgt.v.length, Math.ceil(t1 / dt));
    for (let i = i0; i < i1; i++) { const p = S.tgt.v[i]; if (p == null) continue;
      c.globalAlpha = 0.25 + 0.75 * (p > 0.5 ? 1 : 0); const hh = p * h;
      c.fillRect(X(i * dt), y + h - hh, Math.max(1, X((i + 1) * dt) - X(i * dt)), hh); }
    c.globalAlpha = 1;
  } else if (S.segs) {
    c.fillStyle = css("--tgt");
    S.segs.forEach(([s, e]) => { if (e > t0 && s < t1) c.fillRect(X(Math.max(s, t0)), y, X(Math.min(e, t1)) - X(Math.max(s, t0)), h); });
  }
  y += h + 4;
  // "who is speaking" lane: each active speaker as a coloured band (overlaps stacked), then one lane per speaker
  const dt = S.tgt.dt || 0.08;
  if (nCh || S.spkSegs) {
    const lh = 22; c.fillStyle = css("--muted"); c.fillText("speakers", 6, y + lh * 0.7);
    if (nCh) {
      const i0 = Math.max(0, Math.floor(t0 / dt)), i1 = Math.min(S.chans.length, Math.ceil(t1 / dt));
      for (let i = i0; i < i1; i++) { const row = S.chans[i]; if (!row) continue;
        const act = row.map((p, k) => [p, k]).filter(([p]) => p > S.thr);
        act.forEach(([p, k], j) => { c.fillStyle = spkColor(k);
          c.fillRect(X(i * dt), y + (j * lh) / act.length, Math.max(1, X((i + 1) * dt) - X(i * dt)), lh / act.length); });
      }
    } else {
      const labs = [...new Set(S.spkSegs.map((x) => x[2]))];
      S.spkSegs.forEach(([s0, e0, k]) => { if (e0 < t0 || s0 > t1) return; const j = labs.indexOf(k);
        c.fillStyle = spkColor(k); c.fillRect(X(Math.max(s0, t0)), y + (j * lh) / labs.length, X(Math.min(e0, t1)) - X(Math.max(s0, t0)), lh / labs.length); });
    }
    y += lh + 6;
  }
  if (nCh) {
    // only lanes for channels that have been active so far
    const used = [...Array(nCh).keys()].filter((k) => S.chans.some((r) => r && r[k] > S.thr));
    const per = used.length ? Math.min(chH * nCh / used.length, Object.keys(S.spkBins || {}).length ? 44 : 26) : 0;
    const i0 = Math.max(0, Math.floor(t0 / dt)), i1 = Math.min(S.chans.length, Math.ceil(t1 / dt));
    for (const k of used) {
      c.fillStyle = spkColor(k); c.fillText(`spk${k}${S.userCh === k ? " ★" : ""}`, 6, y + per * 0.7);
      const own = S.spkBins && S.spkBins[k];
      for (let i = i0; i < i1; i++) { const row = S.chans[i]; if (!row || row[k] < 0.05) continue;
        c.globalAlpha = own ? 0.15 : Math.min(1, row[k]); c.fillRect(X(i * dt), y, Math.max(1, X((i + 1) * dt) - X(i * dt)), per - 2); }
      c.globalAlpha = 1;
      if (own) wave(own, spkColor(k), y, per - 2);  // this speaker's own separated / extracted waveform
      y += per;
    }
    renderSpkLegend(used);
  } else if (S.spkSegs) renderSpkLegend([...new Set(S.spkSegs.map((x) => x[2]))]);
  // processed spans (offline models, pause-triggered)
  c.fillStyle = css("--accent"); c.globalAlpha = 0.10;
  S.proc.forEach(([s, e]) => { if (e > t0 && s < t1) c.fillRect(X(Math.max(s, t0)), 0, X(Math.min(e, t1)) - X(Math.max(s, t0)), H - 16); });
  c.globalAlpha = 1;
  // time axis
  c.strokeStyle = css("--line"); c.fillStyle = css("--muted");
  const span = t1 - t0, step = span > 60 ? 10 : span > 20 ? 5 : span > 8 ? 2 : 1;
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    c.beginPath(); c.moveTo(X(t), 0); c.lineTo(X(t), H - 16); c.stroke(); c.fillText(`${t}s`, X(t) - 8, H - 3);
  }
  // live metrics
  $("mAudio").textContent = `${S.audioIn.toFixed(1)} s`;
  // live counting timers
  const now = performance.now();
  if (warming()) updateButtons();  // the "warming up… x.x s" line counts
  $("cbState").textContent = $("mState").textContent;
  if (S.running && S.runWall) { const e = (now - S.runWall) / 1000; $("mState").textContent = `running ${Math.floor(e / 60)}:${(e % 60).toFixed(1).padStart(4, "0")}`; }
  for (const [w, id] of [["model", "mTick"], ["stt", "sTick"]]) {
    const t = S.tick && S.tick[w], el = $(id);
    if (!t || (!S.running && !t.run)) { el.textContent = ""; continue; }
    if (t.run) { el.textContent = `${w === "stt" ? "transcribing" : "re-running"}… ${((now - t.run) / 1000).toFixed(1)} s`; el.className = "tick run"; }
    else if (t.last) { el.textContent = `updated ${((now - t.last) / 1000).toFixed(1)} s ago`; el.className = "tick"; }
  }
  if (S.running || S.lastOutT) $("mLag").textContent = S.audioIn ? `${Math.max(0, S.audioIn - S.lastOutT).toFixed(2)} s` : "–";
  if (S.asrT != null && (S.running || S.audioIn)) $("sLag").textContent = `${Math.max(0, S.audioIn - S.asrT).toFixed(2)} s`;
  requestAnimationFrame(draw);
}

// ------------------------------------------------------------------ wiring
$("filter").oninput = renderModels;
document.querySelectorAll("input[name=tmode]").forEach((r) => r.onchange = () => {
  S.mode = r.value;
  $("enrollSec").style.display = S.mode === "soft" ? "none" : "";
  const m = curModel();
  if (m && !(S.mode in (m.modes || { hard: {} }))) { S.sel = null; S.loaded = null; $("modelinfo").textContent = "This model does not support this mode. Pick another."; $("options").innerHTML = ""; }
  else if (m) { showInfo(m); loadSelected(); }
  renderModels(); updateButtons();
  log(S.mode === "soft" ? "Soft mode: no enrollment; speakers are found and separated automatically." : "Hard mode: the model keeps only the enrolled user.");
});
function loadSelected() {
  // the server keeps the model if it is already loaded with the same device and options
  if (!S.sel || !S.ws || S.ws.readyState !== 1) return;
  const dev = document.querySelector("input[name=dev]:checked").value;
  const m = S.models.find((x) => x.slug === S.sel);
  S.loaded = null; S.warm = null; S.loading = (m && m.name) || S.sel; updateButtons();
  send({ op: "load", model: S.sel, device: dev, options: getOptions() });
}
$("load").onclick = loadSelected;
$("enrollFile").onchange = (e) => e.target.files[0] && setEnroll(e.target.files[0]);
$("recEnroll").onclick = async () => {
  const chunks = []; $("recEnroll").disabled = true; $("enrollState").textContent = "recording… speak now";
  try {
    await startMic((f) => chunks.push(f));
    setTimeout(async () => {
      stopMic(); $("recEnroll").disabled = false;
      const n = chunks.reduce((a, b) => a + b.length, 0), all = new Float32Array(n); let o = 0;
      chunks.forEach((c) => { all.set(c, o); o += c.length; });
      await setEnroll(new File([wavBlob(all, SR)], "enroll.wav"));
    }, 6000);
  } catch (e) { $("recEnroll").disabled = false; log("mic: " + e.message, "err"); }
};
$("micStart").onclick = async () => {
  resetTimeline(); await ensureCtx(); send({ op: "start", ...runSettings() });
  let t = 0;
  try {
    await startMic((f) => {
      if (!S.ws || S.ws.readyState !== 1) return;
      setBins(S.inBins, t, f); t += f.length / SR; S.audioIn = t;
      S.ws.send(f.buffer);
    });
  } catch (e) { log("mic: " + e.message, "err"); send({ op: "stop" }); }
};
$("unload").onclick = () => { if (!S.running) send({ op: "unload" }); };
$("stop").onclick = () => { stopMic(); if (simAudio) simAudio.pause(); send({ op: "stop" }); };
$("mixFile").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { const j = await upload(f); S.mixId = j.id; log(`input file uploaded (${j.duration} s)`); updateButtons(); }
  catch (err) { log(err.message, "err"); }
};
$("playLive").onclick = async () => {
  resetTimeline(); await ensureCtx();
  const speed = Number($("speed").value);
  if (simAudio) simAudio.pause();
  if ($("hearInput").checked && speed > 0) {
    simAudio = new Audio(`/api/audio/upload/${S.mixId}.wav`); simAudio.playbackRate = speed; simAudio.play().catch(() => {});
  }
  send({ op: "play_file", upload_id: S.mixId, speed, ...runSettings() });
};
$("runFast").onclick = () => { resetTimeline(); send({ op: "play_file", upload_id: S.mixId, speed: 0, ...runSettings() }); };
function trackKey(label) { const m = /^spk(\d+)$/.exec(label) || /^ch(\d+)$/.exec(label); return m ? Number(m[1]) : label; }
// what the loaded model does, in one word (shown on the Model metrics group)
function modelRole(info) {
  const n = (info.name || "").toLowerCase();
  if (n.includes("diarize + extract")) return "Diarizer + extractor";
  const byName = /diariz|sortformer|pyannote|senko|eend|sherpa|nemotron|audar|whisperlivekit/.test(n);
  return ({ vad: "VAD", gate: byName ? "Diarizer" : "Speaker gate", diarize: "Diarizer", extract: "Target speaker extractor",
            separate: "Separator", enhance: "Speech enhancer", "ts-asr": "Target-speaker ASR", embedding: "Speaker embedding" })[info.approach] || "Model";
}
function runSettings() {
  let processOn = $("processOn").value;
  if (S.mode === "soft" && S.info.kind === "offline" && processOn === "pause") {
    processOn = "rolling"; log("Soft mode with an offline model: re-running on everything so far instead of per pause (pause cuts would mix up speaker labels).");
  }
  return { push_ms: Number($("pushMs").value), process_on: processOn, roll_s: Number($("rollS").value), roll_win_s: Number($("rollWin").value),
           pause_s: Number($("pauseS").value), silence_db: Number($("silenceDb").value),
           asr: { on: $("asrOn").checked, source: $("asrSource").value, every: Number($("asrEvery").value),
                  hold: Number($("asrHold").value), model: $("asrModel").value, language: $("asrLang").value,
                  beam: Number($("asrBeam").value) } };
}

// ------------------------------------------------------------------ live transcript (Soniox-style)
function speakerAt(t) {
  // diarizer frames (all channels): the most active channel above the threshold
  if (S.tgt.dt && S.chans.length) {
    const row = S.chans[Math.floor(t / S.tgt.dt)];
    if (row) { let best = -1, bp = S.thr; row.forEach((p, k) => { if (p > bp) { bp = p; best = k; } }); return best >= 0 ? best : null; }
    return undefined; // diarization not there yet
  }
  // target-only models: user vs other
  if (S.tgt.dt && S.tgt.v.length) {
    const p = S.tgt.v[Math.floor(t / S.tgt.dt)];
    return p == null ? undefined : (p > (S.thr || 0.5) ? "user" : "other");
  }
  if (S.spkSegs) { const hit = S.spkSegs.find(([s0, e0]) => t >= s0 && t <= e0); return hit ? hit[2] : null; }
  if (S.segs) return S.segs.some(([s0, e0]) => t >= s0 && t <= e0) ? "user" : "other";
  return null;
}
function spkName(k) { return typeof k === "number" ? `spk ${k}` : k; }
function renderTranscript() {
  const all = (S.words || []).map((w) => [w, false]).concat((S.partial || []).map((w) => [w, true]));
  if (!all.length) return;
  let html = "", cur = Symbol("none"), open = false;
  for (const [[word, s0, e0], partial] of all) {
    const k = speakerAt((s0 + e0) / 2);
    const key = k === undefined ? "?" : k;
    if (key !== cur) {
      if (open) html += "</div>";
      const col = k == null || k === undefined ? "var(--muted)" : spkColor(k);
      html += `<div class="turn"><span class="spk" style="background:${col}">${k === undefined ? "…" : k == null ? "–" : spkName(k)}</span>`;
      cur = key; open = true;
    }
    const col = k == null || k === undefined ? "" : `style="color:${spkColor(k)}"`;
    html += `<span class="w${partial ? " partial" : ""}" ${col}>${word.replace(/</g, "&lt;")}</span>`;
  }
  if (open) html += "</div>";
  const box = $("transcript"); const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
  box.innerHTML = html; box.classList.remove("muted"); if (atEnd) box.scrollTop = box.scrollHeight;
}
setInterval(() => { if (S.running && (S.words || []).length + (S.partial || []).length) renderTranscript(); }, 400);

connect(); loadModels(); requestAnimationFrame(draw);
