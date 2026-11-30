// Document assistant page: documents on the left, the conversation (typed or spoken) on the right.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  node.append(...kids.filter((k) => k != null));
  return node;
};

const SOURCE_LABEL = { text: "text layer", ocr: "read by OCR", "text+ocr": "text layer + chart data read by OCR" };
const MAX_RECORDING_SECONDS = 60;
const state = { thread: newThread(), voice: "", speaker: null, voices: [], busy: false, uploading: false };

function newThread() { return "web-" + Math.random().toString(36).slice(2); }

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(body?.detail || res.statusText);
  return body;
}

// ------------------------------------------------------------------ status bar
async function refreshStatus() {
  try {
    const st = await api("/api/status");
    const pills = [
      [`${st.llm} + ${st.embeddings}`, ""],
      [`GPU free ${(st.gpu_free_mb / 1024).toFixed(1)} GB`, st.gpu_free_mb >= st.ocr_gpu_needs_mb ? "ok" : "warn"],
      [st.queue ? `${st.queue} document(s) waiting` : "no documents waiting", ""],
      [st.voice ? `voice ready (Whisper ${st.voice.whisper})` : "voice service offline", st.voice ? "ok" : "warn"],
    ];
    $("status").replaceChildren(...pills.map(([text, cls]) => el("span", { class: `pill ${cls}` }, text)));
  } catch (e) {
    $("status").replaceChildren(el("span", { class: "pill warn" }, "server not reachable"));
  }
}

// ------------------------------------------------------------------ documents
async function upload(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (state.uploading) { $("upload-msg").textContent = "Still uploading the previous file, please wait…"; return; }
  state.uploading = true;
  for (const file of files) {
    $("upload-msg").textContent = `Uploading ${file.name}…`;
    const body = new FormData();
    body.append("file", file);
    try {
      const r = await api("/api/upload", { method: "POST", body });
      $("upload-msg").textContent = r.duplicate
        ? `${file.name} is already in the database (as ${r.filename}).`
        : `${file.name} added. OCR and indexing run in the background.`;
    } catch (e) {
      $("upload-msg").textContent = `${file.name}: upload failed (${e.message}).`;
    }
  }
  state.uploading = false;
  refreshDocs();
}

function docMeta(d) {
  if (d.status === "failed") return d.error || "failed";
  if (d.status !== "done") return d.status === "queued" ? "waiting for OCR and indexing" : "reading and indexing…";
  const parts = [`${d.pages} page${d.pages === 1 ? "" : "s"}`];
  if (d.ocr_pages) parts.push(`${d.ocr_pages} by OCR (${d.ocr_device || "cpu"})`);
  parts.push(`${d.chunks} chunks`, `${d.seconds} s`);
  return parts.join(" · ");
}

async function refreshDocs() {
  let docs;
  try { docs = await api("/api/documents"); } catch { return; }
  $("doc-count").textContent = docs.length ? `${docs.length}` : "";
  const list = $("doc-list");
  if (!docs.length) { list.replaceChildren(el("li", { class: "muted small" }, "No documents yet.")); return; }
  list.replaceChildren(...docs.map((d) => el("li", { class: "doc", title: "Show the extracted text", onclick: () => openDoc(d.id) },
    el("span", { class: "doc-name", dir: "auto" }, d.filename),
    el("span", { class: "doc-actions" },
      el("span", { class: `badge ${d.status}` }, d.status),
      el("button", { class: "remove", type: "button", title: "Remove from the databases", onclick: (ev) => removeDoc(ev, d) }, "Remove")),
    el("span", { class: "doc-meta" }, docMeta(d)))));
}

async function removeDoc(ev, d) {
  ev.stopPropagation();
  if (!confirm(`Remove ${d.filename} from the databases? The file itself is kept.`)) return;
  try { await api(`/api/documents/${d.id}`, { method: "DELETE" }); } catch (e) { alert(e.message); }
  refreshDocs();
}

async function openDoc(id, page) {
  const d = await api(`/api/documents/${id}`);
  $("drawer-title").textContent = d.filename;
  $("drawer-sub").textContent = d.error ? `${d.status}: ${d.error}` : docMeta(d);
  $("drawer-pages").replaceChildren(...(d.page_texts || []).map((p) => el("div", { class: "page", id: `page-${p.page_no}` },
    el("div", { class: "page-head" }, `Page ${p.page_no}`,
      el("span", { class: `tag ${p.source === "text" ? "" : "ocr"}` }, SOURCE_LABEL[p.source] || p.source)),
    el("pre", { dir: "auto" }, p.text))));
  $("drawer").hidden = false;
  if (page) document.getElementById(`page-${page}`)?.scrollIntoView({ block: "start" });
}

function closeDrawer() { $("drawer").hidden = true; }

// ------------------------------------------------------------------ voices
async function loadVoices() {
  try { state.voices = await api("/api/voices"); } catch { state.voices = []; }
  const ready = new Set(state.voices.map((v) => v.id));
  for (const b of $("voice-pick").querySelectorAll("button[data-voice]")) {
    const id = b.dataset.voice;
    b.disabled = id !== "" && !ready.has(id);
    const v = state.voices.find((x) => x.id === id);
    b.title = v ? `${v.description} (${v.checkpoint})` : id ? "voice service offline" : "answers are only written";
  }
  const all = state.voices.find((v) => v.id === "all30h");
  if (all?.speakers) {
    $("speaker").replaceChildren(...all.speakers.map((s) => el("option", { value: s.id },
      s.minutes ? `${s.name} · ${s.minutes} min` : s.name)));
    $("speaker").value = state.speaker ?? all.default_speaker;
  }
  $("voice-note").textContent = state.voices.length ? "" : "voice service offline: answers are written only";
  if (!ready.has(state.voice)) pickVoice("");
}

function pickVoice(id) {
  state.voice = id;
  for (const b of $("voice-pick").querySelectorAll("button[data-voice]")) b.setAttribute("aria-checked", String(b.dataset.voice === id));
  $("speaker").hidden = id !== "all30h";
  state.speaker = id === "all30h" ? Number($("speaker").value) : null;
}

// ------------------------------------------------------------------ conversation
function addMessage(node) {
  $("empty")?.remove();
  $("messages").append(node);
  node.scrollIntoView({ block: "end", behavior: "smooth" });
  return node;
}

function botMessage(r) {
  const node = el("div", { class: "msg bot", dir: "auto" }, r.answer);
  if (r.sources?.length) {
    const seen = new Set();
    const chips = r.sources.filter((s) => { const k = `${s.file}:${s.page}`; return !seen.has(k) && seen.add(k); })
      .map((s) => el("button", { type: "button", class: `source ${s.ocr ? "ocr" : ""}`, title: "Open this page",
        onclick: () => s.document_id && openDoc(s.document_id, s.page) }, s.page ? `${s.file} · p. ${s.page}` : s.file));
    node.append(el("div", { class: "sources", dir: "ltr" }, ...chips));
  }
  if (r.audio_url) node.append(el("audio", { controls: "", autoplay: "", src: r.audio_url }));
  if (r.voice_error) node.append(el("span", { class: "voice-note", dir: "ltr" }, `No spoken reply: ${r.voice_error}`));
  return node;
}

function setBusy(busy) {
  state.busy = busy;
  $("send").disabled = busy;
  $("mic").disabled = busy && !recorder.active;
}

async function ask(sendRequest, userNode) {
  if (state.busy) return;
  setBusy(true);
  if (userNode) addMessage(userNode);
  const pending = addMessage(el("div", { class: "msg bot thinking" }, state.voice ? "Thinking and preparing the voice" : "Thinking"));
  try {
    const r = await sendRequest();
    if (!userNode && r.transcript) pending.before(el("div", { class: "msg user", dir: "auto" },
      el("span", { class: "heard", dir: "ltr" }, "You said"), r.transcript));
    pending.replaceWith(botMessage(r));
  } catch (e) {
    pending.replaceWith(el("div", { class: "msg bot error" }, e.message));
  }
  setBusy(false);
}

function askTyped(ev) {
  ev.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  $("question").value = "";
  autoGrow();
  ask(() => api("/api/ask", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, thread_id: state.thread, voice: state.voice || null, speaker: state.speaker }),
  }), el("div", { class: "msg user", dir: "auto" }, question));
}

function askSpoken(blob, name = "question.webm") {
  const body = new FormData();
  body.append("audio", blob, name);
  body.append("thread_id", state.thread);
  body.append("voice", state.voice);
  if (state.speaker != null) body.append("speaker", state.speaker);
  ask(() => api("/api/ask-voice", { method: "POST", body }));
}

// ------------------------------------------------------------------ microphone
const recorder = { active: false, media: null, chunks: [], timer: null };
const micAvailable = !!(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

async function toggleMic() {
  if (!micAvailable) { $("audio-file").click(); return; }  // no microphone access here: send a recording instead
  if (recorder.active) { recorder.media.stop(); return; }
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch (e) {
    $("mic-note").textContent = `Microphone not available (${e.message}).`; return;
  }
  const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
  recorder.media = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  recorder.chunks = [];
  recorder.media.ondataavailable = (e) => e.data.size && recorder.chunks.push(e.data);
  recorder.media.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(recorder.timer);
    recorder.active = false;
    $("mic").classList.remove("recording");
    $("mic-note").textContent = "";
    const blob = new Blob(recorder.chunks, { type: recorder.media.mimeType });
    if (blob.size > 1000) askSpoken(blob, `question.${blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm"}`);
  };
  recorder.media.start();
  recorder.active = true;
  $("mic").classList.add("recording");
  const started = Date.now();
  const tick = () => {
    const s = Math.round((Date.now() - started) / 1000);
    $("mic-note").textContent = `Listening… ${s} s. Press the microphone again to send.`;
    if (s >= MAX_RECORDING_SECONDS) recorder.media.stop();
  };
  tick();
  recorder.timer = setInterval(tick, 500);
}

function autoGrow() {
  const t = $("question");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 160) + "px";
}

// ------------------------------------------------------------------ wiring
function wire() {
  const drop = $("drop");
  $("file").addEventListener("change", (e) => { const files = Array.from(e.target.files); e.target.value = ""; upload(files); });
  // a file dropped next to the box would make the browser open it and leave the page
  ["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, () => drop.classList.add("over")));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.stopPropagation(); upload(e.dataTransfer.files); });

  $("voice-pick").addEventListener("click", (e) => { const b = e.target.closest("button[data-voice]"); if (b && !b.disabled) pickVoice(b.dataset.voice); });
  $("speaker").addEventListener("change", () => { state.speaker = Number($("speaker").value); });
  $("composer").addEventListener("submit", askTyped);
  $("question").addEventListener("input", autoGrow);
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); }  // Shift+Enter: new line
  });
  $("mic").addEventListener("click", toggleMic);
  $("audio-file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) askSpoken(f, f.name); });
  $("new-chat").addEventListener("click", () => {
    state.thread = newThread();
    $("messages").replaceChildren(el("div", { class: "empty", id: "empty" }, el("p", {}, el("b", {}, "New conversation started."))));
  });
  $("drawer-close").addEventListener("click", closeDrawer);
  $("drawer").addEventListener("click", (e) => { if (e.target === $("drawer")) closeDrawer(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

  if (!micAvailable) {
    $("mic").title = "Send a voice recording";
    $("mic-note").textContent = "Live recording needs https or localhost; the microphone button sends an audio file instead.";
  }
}

wire();
refreshStatus();
refreshDocs();
loadVoices();
setInterval(refreshDocs, 4000);
setInterval(refreshStatus, 10000);
setInterval(loadVoices, 30000);
