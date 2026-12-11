"use strict";
/* Review notes in the Editor: pause, say what should change at this moment or over a range, and pin, box or circle the
   thing you mean. Marks are kept as fractions of the picture itself, not of the player, so black bars and a resized
   window never move them. Notes go to an Agent conversation as a snapshot with marked frames (app/review.py). */
const RV = { review: null, project: null, mount: null, draft: null, tool: "pin", color: "magenta", showing: null, picked: new Set(), filter: "open", at: {}, resolving: {}, send: null, busy: "", timer: null, seen: -1 };
const RV_COLORS = { magenta: "#f02ebc", amber: "#ffb020", cyan: "#25c7e8", green: "#32c766" };
const RV_MAX_SHAPES = 50, RV_MAX_POINTS = 400, RV_FRAME = 1 / 24, RV_STILL_EDGE = 1600, RV_STILL_BYTES = 900 * 1024;

// the picture inside a player of box size: black bars left and right, or above and below, are not the picture
function rvFit(boxW, boxH, mediaW, mediaH) { if (!(boxW > 0 && boxH > 0)) return { x: 0, y: 0, w: 0, h: 0 }; if (!(mediaW > 0 && mediaH > 0)) return { x: 0, y: 0, w: boxW, h: boxH };
  const scale = Math.min(boxW / mediaW, boxH / mediaH), w = mediaW * scale, h = mediaH * scale; return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h }; }
// where the pointer is on the picture, from 0 to 1 from its upper left corner; a drag that leaves the picture stops at its edge
function rvNormal(clientX, clientY, rect) { const in01 = v => Math.max(0, Math.min(1, v)); return { x: rect.width > 0 ? in01((clientX - rect.left) / rect.width) : 0, y: rect.height > 0 ? in01((clientY - rect.top) / rect.height) : 0 }; }
const rvId = prefix => prefix + "-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
const rvUs = s => Math.max(0, Math.round((Number(s) || 0) * 1e6));
const rvClock = us => { if (us == null) return ""; const s = us / 1e6, m = Math.floor(s / 60); return String(m).padStart(2, "0") + ":" + (s - m * 60).toFixed(2).padStart(5, "0"); };
const rvLength = c => { const a = Number(c.in) || 0, b = Number(c.out) > a ? Number(c.out) : Number(c.duration) || 0; return Math.max(b - a, 0); };
// source time of the placement at index i → time on the sequence
function rvSequence(tl, i, source) { let at = 0; for (let n = 0; n < i; n++) at += rvLength(tl[n]); return at + (source - (Number(tl[i].in) || 0)); }

// ---------- drawing, on plain data: a draft is { anchor, shapes, order, live } ----------
const rvBlank = () => ({ anchor: null, shapes: [], order: [], stroke: null });
function rvStart(d, tool, color, p) { if (tool === "line" || tool === "arrow") { if (d.shapes.length < RV_MAX_SHAPES) d.stroke = { id: rvId("s"), tool, color, from: p, to: p }; return; } if (tool === "pin") { d.anchor = p; d.order = d.order.filter(k => k !== "pin"); d.order.push("pin"); return; }
  if (d.shapes.length >= RV_MAX_SHAPES) return; d.stroke = tool === "rect" ? { id: rvId("s"), tool: "rect", color, start: p, end: p } : { id: rvId("s"), tool: "freehand", color, points: [p] }; }
function rvMove(d, p) { const a = d.stroke; if (!a) return; if (a.tool === "line" || a.tool === "arrow") { a.to = p; return; } if (a.tool === "rect") { a.end = p; return; } const last = a.points[a.points.length - 1]; if (Math.hypot(p.x - last.x, p.y - last.y) > 0.002) a.points.push(p); }
// a stroke too long is thinned evenly, keeping its ends
function rvThin(points) { if (points.length <= RV_MAX_POINTS) return points; const out = [], step = (points.length - 1) / (RV_MAX_POINTS - 1); for (let i = 0; i < RV_MAX_POINTS; i++) out.push(points[Math.round(i * step)]); return out; }
function rvBox(a) { return { x: Math.min(a.start.x, a.end.x), y: Math.min(a.start.y, a.end.y), width: Math.abs(a.end.x - a.start.x), height: Math.abs(a.end.y - a.start.y) }; }
function rvEnd(d, p) { const a = d.stroke; if (!a) return null; d.stroke = null; let shape = null;
  if (a.tool === "line" || a.tool === "arrow") { a.to = p; if (Math.hypot(a.to.x - a.from.x, a.to.y - a.from.y) > 0.01) shape = { id: a.id, tool: a.tool, color: a.color, from: a.from, to: a.to }; }
  else if (a.tool === "rect") { a.end = p; const box = rvBox(a); if (box.width > 0.005 && box.height > 0.005) shape = { id: a.id, tool: "rect", color: a.color, ...box }; }
  else { const last = a.points[a.points.length - 1]; if (Math.hypot(p.x - last.x, p.y - last.y) > 0.0005) a.points.push(p); if (a.points.length >= 2) shape = { id: a.id, tool: "freehand", color: a.color, points: rvThin(a.points) }; }
  if (shape) { d.shapes.push(shape); d.order.push(shape.id); } return shape; }
function rvUndo(d) { const last = d.order.pop(); if (last === "pin") d.anchor = null; else if (last) d.shapes = d.shapes.filter(s => s.id !== last); }
function rvClear(d) { d.anchor = null; d.shapes = []; d.order = []; d.stroke = null; }

// ---------- the marks, on the picture ----------
const RV_NS = "http://www.w3.org/2000/svg";
function rvSvg(tag, attrs, parent) { const n = document.createElementNS(RV_NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); parent.append(n); return n; }
function rvPaint(svg, marks) { svg.replaceChildren(); const w = svg.clientWidth || Number(svg.getAttribute("width")) || 0, h = svg.clientHeight || Number(svg.getAttribute("height")) || 0; if (!w || !h) return; svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const line = c => ({ stroke: RV_COLORS[c] || RV_COLORS.magenta, "stroke-width": 3, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" });
  const shapes = [...(marks.shapes || [])]; if (marks.stroke) shapes.push(marks.stroke.tool === "rect" ? { ...marks.stroke, ...rvBox(marks.stroke) } : marks.stroke);
  for (const s of shapes) { if (s.tool === "rect") rvSvg("rect", { x: s.x * w, y: s.y * h, width: s.width * w, height: s.height * h, ...line(s.color) }, svg);
    else if (s.tool === "freehand") rvSvg("polyline", { points: s.points.map(p => `${p.x * w},${p.y * h}`).join(" "), ...line(s.color) }, svg);
    else { rvSvg("line", { x1: s.from.x * w, y1: s.from.y * h, x2: s.to.x * w, y2: s.to.y * h, ...line(s.color) }, svg); if (s.tool === "arrow") rvHead(svg, s, w, h, line(s.color)); } }
  if (marks.anchor) rvSvg("circle", { cx: marks.anchor.x * w, cy: marks.anchor.y * h, r: 8, fill: RV_COLORS.magenta, stroke: "#fff", "stroke-width": 2 }, svg); }
function rvHead(svg, s, w, h, style) { const ax = s.to.x * w, ay = s.to.y * h, angle = Math.atan2(ay - s.from.y * h, ax - s.from.x * w); for (const side of [-0.45, 0.45]) rvSvg("line", { x1: ax, y1: ay, x2: ax - 14 * Math.cos(angle + side), y2: ay - 14 * Math.sin(angle + side), ...style }, svg); }
// the same marks on a canvas of the frame, for the still the agent sees
function rvDrawOn(ctx, w, h, marks) { const size = Math.max(3, Math.round(w / 400)); ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.lineWidth = size;
  for (const s of marks.shapes || []) { ctx.strokeStyle = RV_COLORS[s.color] || RV_COLORS.magenta; ctx.beginPath();
    if (s.tool === "rect") ctx.rect(s.x * w, s.y * h, s.width * w, s.height * h);
    else if (s.tool === "freehand") s.points.forEach((p, i) => i ? ctx.lineTo(p.x * w, p.y * h) : ctx.moveTo(p.x * w, p.y * h));
    else { ctx.moveTo(s.from.x * w, s.from.y * h); ctx.lineTo(s.to.x * w, s.to.y * h); if (s.tool === "arrow") { const ax = s.to.x * w, ay = s.to.y * h, angle = Math.atan2(ay - s.from.y * h, ax - s.from.x * w), len = size * 6; for (const side of [-0.45, 0.45]) { ctx.moveTo(ax, ay); ctx.lineTo(ax - len * Math.cos(angle + side), ay - len * Math.sin(angle + side)); } } } ctx.stroke(); }
  if (marks.anchor) { ctx.beginPath(); ctx.arc(marks.anchor.x * w, marks.anchor.y * h, size * 3, 0, Math.PI * 2); ctx.fillStyle = RV_COLORS.magenta; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = size / 1.5; ctx.stroke(); } }

// ---------- the player ----------
function rvPlace() { const m = RV.mount; if (!m || !m.svg || !m.player.isConnected) return; const v = m.player, r = rvFit(v.clientWidth, v.clientHeight, v.videoWidth, v.videoHeight);
  Object.assign(m.svg.style, { left: v.offsetLeft + v.clientLeft + r.x + "px", top: v.offsetTop + v.clientTop + r.y + "px", width: r.w + "px", height: r.h + "px" }); m.svg.setAttribute("width", r.w); m.svg.setAttribute("height", r.h); rvRefresh(); }
function rvRefresh() { const m = RV.mount; if (!m || !m.svg) return; const d = RV.draft, showing = RV.showing && (RV.review ? RV.review.comments : []).find(n => n.id === RV.showing);
  rvPaint(m.svg, d || showing || { shapes: [] }); m.svg.classList.toggle("drawing", !!(d && d.scope !== "video" && RV.tool !== "move")); m.svg.dataset.tool = d ? RV.tool : ""; }
// a placement in the player at a source time, paused there
function rvWhenLoaded(v) { return new Promise(resolve => { if (v.readyState >= 1) return resolve(); const done = () => { v.removeEventListener("loadedmetadata", done); resolve(); }; v.addEventListener("loadedmetadata", done); setTimeout(done, 4000); }); }
function rvWhenSeeked(v) { return new Promise(resolve => { if (!v.seeking && v.readyState >= 2) return resolve(); const done = () => { v.removeEventListener("seeked", done); resolve(); }; v.addEventListener("seeked", done); setTimeout(done, 4000); }); }
async function rvGoTo(index, seconds) { const m = RV.mount; if (m.at() !== index || !m.player.currentSrc) m.load(index, false); else m.player.pause(); await rvWhenLoaded(m.player); if (seconds != null) { m.player.currentTime = seconds; await rvWhenSeeked(m.player); } m.player.pause(); }
function rvSeekNote(note) { const m = RV.mount, i = m.tl.findIndex(c => c.id === note.clipId); if (i < 0) return toast("That clip is not on the timeline any more"); RV.showing = note.id;
  const start = note.sourceStartUs == null ? null : note.sourceStartUs / 1e6; rvGoTo(i, start).then(() => { rvRefresh(); rvDrawTime(); }); }
const rvNow = () => { const m = RV.mount, i = m.at(), c = m.tl[i]; return c ? { index: i, clip: c, seconds: m.player.currentTime || 0 } : null; };
function rvDrawTime() { const n = document.querySelector("[data-rv=time]"), now = RV.mount && rvNow(); if (n && now) n.textContent = "Timeline " + rvClock(rvUs(rvSequence(RV.mount.tl, now.index, now.seconds))) + " · clip " + (now.index + 1) + " at " + rvClock(rvUs(now.seconds)); const d = RV.draft, s = document.querySelector("[data-rv=span]"); if (s && d) s.textContent = d.scope === "video" ? "the whole clip" : d.scope === "range" ? rvClock(d.startUs) + " to " + (d.endUs == null ? "…" : rvClock(d.endUs)) : "at " + rvClock(d.startUs); }

// ---------- the notes, read and changed ----------
const rvUrl = () => "/api/projects/" + RV.project + "/review";
const rvBare = n => { const { live, ...rest } = n; return rest; };
async function rvRead() { RV.review = await api(rvUrl()); return RV.review; }
// a change of the note list, read again and retried if someone else (an agent resolving a note) saved in between
async function rvCommit(change) { for (let tries = 0; ; tries++) { const base = await rvRead(); try { RV.review = await api(rvUrl(), { expectedRevision: base.revision, comments: change(base.comments.map(rvBare)) }, "PUT"); return RV.review; } catch (e) { if (tries >= 2 || !/changed since/.test(e.message)) throw e; } } }
async function rvCapture(note) { const m = RV.mount, v = m.player; if (!v.videoWidth) return null; const scale = Math.min(1, RV_STILL_EDGE / Math.max(v.videoWidth, v.videoHeight)), w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
  const canvas = document.createElement("canvas"); canvas.width = w; canvas.height = h; const ctx = canvas.getContext("2d"); ctx.drawImage(v, 0, 0, w, h); rvDrawOn(ctx, w, h, note);
  for (const q of [0.88, 0.72, 0.55]) { const blob = await new Promise(r => canvas.toBlob(r, "image/jpeg", q)); if (blob && blob.size <= RV_STILL_BYTES) return blob; } return null; }
async function rvSendFrame(note) { const m = RV.mount; const i = m.tl.findIndex(c => c.id === note.clipId); if (i < 0) return; await rvGoTo(i, note.sourceStartUs / 1e6); let blob = null; try { blob = await rvCapture(note); } catch {}
  if (!blob) return toast("The note is saved, but its frame could not be captured");
  const r = await fetch(rvUrl() + "/frames/" + note.id, { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob }); if (r.ok) RV.review = await r.json(); else toast("The note is saved, but its frame could not be stored"); }

// ---------- a note being written ----------
async function rvBegin() { const now = rvNow(); if (!now) return; if (!now.clip.id) { await saveProject(); await rvRead(); if (!now.clip.id) return toast("Save the timeline first: this clip has no placement yet"); }
  RV.mount.player.pause(); RV.showing = null; RV.tool = "pin"; RV.draft = { ...rvBlank(), id: rvId("note"), clipId: now.clip.id, clipPath: now.clip.path, index: now.index, scope: "time", text: "", startUs: rvUs(now.seconds), endUs: null }; rvDrawAll(); const box = document.querySelector("[data-rv=text]"); if (box) box.focus({ preventScroll: true }); RV.mount.stage.scrollIntoView({ block: "nearest" }); }
function rvCancel() { RV.draft = null; rvDrawAll(); }
// the draft's moment, here and now
function rvSetStart() { const d = RV.draft, now = rvNow(); if (!d || !now || now.clip.id !== d.clipId) return toast("Stay on the note's clip"); d.startUs = rvUs(now.seconds); if (d.endUs != null && d.endUs <= d.startUs) d.endUs = null; rvDrawTime(); }
function rvSetEnd() { const d = RV.draft, now = rvNow(); if (!d || !now || now.clip.id !== d.clipId) return toast("Stay on the note's clip"); const end = rvUs(now.seconds); if (end <= d.startUs) return toast("Move forward from the start first"); d.endUs = end; rvDrawTime(); }
function rvStep(by) { const m = RV.mount; m.player.pause(); m.player.currentTime = Math.max(0, (m.player.currentTime || 0) + by); }
async function rvSave() { const d = RV.draft; if (!d || RV.busy) return; const text = d.text.trim(); if (!text) return toast("Write what should change"); if (d.scope === "range" && (d.endUs == null || d.endUs <= d.startUs)) return toast("Set where the range ends");
  const note = { id: d.id, text, scope: d.scope, clipId: d.clipId, clipPath: d.clipPath, anchor: d.scope === "video" ? null : d.anchor, shapes: d.scope === "video" ? [] : d.shapes, ...(d.scope === "video" ? {} : { sourceStartUs: d.startUs }), ...(d.scope === "range" ? { sourceEndUs: d.endUs } : {}) };
  RV.busy = "saving"; try { await rvCommit(list => [...list, note]); if (d.scope !== "video") await rvSendFrame(note); RV.draft = null; RV.showing = note.id; RV.picked.add(note.id); } catch (e) { toast(e.message); } RV.busy = ""; rvDrawAll(); }

// ---------- what can be done with a note ----------
async function rvRemove(note) { if (!confirm("Delete this note?")) return; try { await rvCommit(list => list.filter(n => n.id !== note.id)); RV.picked.delete(note.id); if (RV.showing === note.id) RV.showing = null; } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvResolve(note) { const change = (RV.resolving[note.id] || "").trim(); if (!change) return toast("Say what was changed"); try { await api("/api/reviews/" + RV.review.id + "/resolve", { commentId: note.id, change, by: "user" }); delete RV.resolving[note.id]; await rvRead(); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvReopen(note) { try { await api("/api/reviews/" + RV.review.id + "/reopen", { commentId: note.id }); await rvRead(); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvRelink(note) { try { RV.review = await api(rvUrl() + "/relink", { commentId: note.id }); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvSwapIn(note, attempt) { if (!confirm("Put this new version on the timeline in place of this clip? It keeps this clip's in and out points, and the earlier version stays in the Library.")) return;
  try { await api("/api/projects/" + RV.project + "/timeline/" + note.clipId + "/replace", { path: attempt.path, keep_trim: true }); project = await api("/api/projects/" + RV.project); await rvRead(); toast("The new version is on the timeline. This note stays open until you resolve it."); render(); } catch (e) { toast(e.message); } }
const rvOpenNotes = () => (RV.review ? RV.review.comments : []).filter(n => n.status === "open");
const rvPickedNotes = () => (RV.review ? RV.review.comments : []).filter(n => RV.picked.has(n.id));
const rvSlateOf = note => { const c = RV.mount && RV.mount.tl.find(x => x.id === note.clipId); return c && c.origin && c.origin.kind === "slate-take" ? c.origin : null; };
// a snapshot of the picked notes, after the timeline and notes are saved and read again
async function rvSnapshot(ids) { await saveProject(); const read = await rvRead(); return api(rvUrl() + "/snapshot", { expectedRevision: read.revision, expectedTimelineRevision: read.timelineRevision, commentIds: ids }); }

// ---------- to an Agent conversation ----------
async function rvOpenSend() { const picked = rvPickedNotes().map(n => n.id); if (!picked.length) return toast("Tick the notes to send"); RV.send = { threads: null, agents: null, target: null, text: "" }; rvDrawAll();
  try { const [threads, brains] = await Promise.all([api("/api/agent/threads"), api("/api/brains")]); RV.send.threads = (Array.isArray(threads) ? threads : threads.threads || []).slice(0, 8);
    RV.send.agents = ((brains && brains.backends) || []).filter(b => b.found && !b.error && (["claude", "codex"].includes(b.id) || b.harness)); RV.send.target = RV.send.threads[0] ? { thread: RV.send.threads[0].id, backend: RV.send.threads[0].backend } : RV.send.agents[0] ? { backend: RV.send.agents[0].id } : null; } catch (e) { toast(e.message); RV.send = null; } rvDrawAll(); }
async function rvSend() { const s = RV.send, picked = rvPickedNotes().map(n => n.id); if (!s || !s.target || RV.busy) return; RV.busy = "sending"; rvDrawAll();
  try { const shot = await rvSnapshot(picked), ask = s.text.trim(), text = (ask ? ask + "\n\n" : "Please address these review notes.\n\n") + shot.context;
    if (s.target.thread) { const r = await api("/api/agent/threads/" + encodeURIComponent(s.target.thread) + "/messages", { text, backend: s.target.backend, attach: shot.attachments }); if (typeof AG !== "undefined") { AG.cur = s.target.thread; if (r && r.thread) AG.thread = r.thread; } }
    else { const r = await api("/api/agent/tasks", { prompt: text, backend: s.target.backend, tools: ["studio"], attach: shot.attachments }); if (typeof AG !== "undefined" && r && r.thread) AG.cur = r.thread; }
    RV.send = null; RV.busy = ""; toast("Sent to the Agent room: " + picked.length + " note" + (picked.length === 1 ? "" : "s")); go("Agent"); return; } catch (e) { toast(e.message); }
  RV.busy = ""; rvDrawAll(); }

// ---------- regenerating the Slate shots the notes are about ----------
async function rvRegenerate() { const notes = rvPickedNotes().filter(n => n.status === "open"), slate = notes.filter(rvSlateOf); if (!slate.length || RV.busy) return; RV.busy = "regenerating"; rvDrawAll();
  try { const shot = await rvSnapshot(slate.map(n => n.id)); let queued = 0;
    for (const place of shot.placements) { if (!place.origin || place.origin.kind !== "slate-take" || !place.commentIds.length) continue;
      const made = await slRegenerateFromReview(place.origin, place.feedback, shot.snapshotId); if (!made) continue; queued++;
      await api("/api/reviews/" + shot.snapshotId + "/attempt", { commentIds: place.commentIds, kind: "slate-take", path: made.path, job: made.job, summary: "A new take was queued from these notes" }); }
    await rvRead(); toast(queued ? queued + " new take" + (queued === 1 ? "" : "s") + " queued. The earlier takes are kept, and the notes stay open until you say they are done." : "Nothing was queued"); } catch (e) { toast(e.message); }
  RV.busy = ""; rvDrawAll(); }

// ---------- the panel ----------
const rvTimeOf = n => { const live = n.live || {}; if (n.scope === "video") return "Whole clip"; const a = live.sequenceStartUs ?? n.sequenceStartUs, b = live.sequenceEndUs ?? n.sequenceEndUs; return n.scope === "range" ? rvClock(a) + " to " + rvClock(b) : rvClock(a); };
const rvJob = a => a.job && typeof jobs !== "undefined" ? jobs.find(j => j.id === a.job) : null;
const RV_STATE = { source_changed: "This clip changed after the note was written. Look at it again before it goes anywhere.", source_missing: "This clip's file is gone.", placement_gone: "This clip is no longer on the timeline." };
function rvRow(n) { const m = RV.mount, c = m.tl.findIndex(x => x.id === n.clipId), live = n.live || {}, stale = !!live.stale && n.status === "open", on = RV.showing === n.id;
  const box = el("input", { type: "checkbox", "aria-label": "Send this note", onclick: e => { e.stopPropagation(); e.target.checked ? RV.picked.add(n.id) : RV.picked.delete(n.id); rvDrawActions(); } }); box.checked = RV.picked.has(n.id);
  const body = el("div", { class: "rv-note" + (on ? " on" : "") + (stale ? " stale" : ""), "data-note": n.id, tabindex: 0, role: "button",
    onclick: () => { rvSeekNote(n); rvDrawList(); }, onkeydown: e => { if (e.target !== e.currentTarget || (e.key !== "Enter" && e.key !== " ")) return; e.preventDefault(); rvSeekNote(n); rvDrawList(); const again = document.querySelector('[data-note="' + n.id + '"]'); if (again && again.focus) again.focus(); } }, box,
    el("div", { class: "rv-note-main" }, el("div", { class: "rv-note-head" }, el("b", {}, rvTimeOf(n)), el("span", { class: "rv-clip" }, c >= 0 ? "clip " + (c + 1) : "removed"), el("span", { class: "pill " + (n.status === "resolved" ? "done" : "queued") }, n.status), live.outsideTrim ? el("span", { class: "rv-flag" }, "now trimmed out") : null),
      el("div", { class: "rv-text" }, n.text), stale ? el("div", { class: "rv-flag" }, RV_STATE[live.state] || "This note is out of date.") : null,
      n.status === "resolved" ? el("div", { class: "rv-done" }, (n.resolvedBy === "agent" ? "The agent: " : "You: ") + n.resolution) : null,
      (n.attempts || []).slice(-3).map(a => { const job = rvJob(a), usable = a.path && n.status === "open" && (!job || job.status === "done"); return el("div", { class: "rv-attempt" }, (a.summary || "A new version was made") + (a.path ? " · " + a.path.split("/").pop() : "") + (job && job.status !== "done" ? " · " + job.status : ""), usable ? el("button", { class: "small fit", onclick: e => { e.stopPropagation(); rvSwapIn(n, a); } }, "Put on the timeline") : null); }),
      el("div", { class: "rv-note-tools", onclick: e => e.stopPropagation() }, n.status === "resolved" ? el("button", { class: "small fit", onclick: () => rvReopen(n) }, "Reopen") : el("span", { class: "rv-resolve" }, rvResolveBox(n), el("button", { class: "small fit", onclick: () => rvResolve(n) }, "Mark done")), stale && live.state === "source_changed" ? el("button", { class: "small fit", title: "You have looked at this note again: it now belongs to the version on the timeline", onclick: () => rvRelink(n) }, "Keep on this version") : null, (() => { const c = m.tl.find(x => x.id === n.clipId); return c && (c.versions || []).some(v => v.path !== c.path) ? el("button", { class: "small fit", onclick: () => rvBeforeAfter(n) }, "Before / after") : null; })(), el("button", { class: "small fit", onclick: () => rvRemove(n) }, "Delete"))),
    n.thumbnailPath ? el("img", { class: "rv-still", src: file(n.thumbnailPath), alt: "" }) : null);
  return body; }
// the version a note was written on, beside the one on the timeline now, both at the note's time
function rvBeforeAfter(n) { const c = RV.mount.tl.find(x => x.id === n.clipId), older = c && (c.versions || []).filter(v => v.path !== c.path).pop(); if (!older) return toast("There is no earlier version of this clip"); const at = n.sourceStartUs == null ? 0 : n.sourceStartUs / 1e6;
  const one = (path, words) => { const v = el("video", { src: file(path) + "#t=" + at, controls: true, muted: true, preload: "metadata" }); v.addEventListener("loadedmetadata", () => { v.currentTime = at; }); return el("div", {}, el("div", { class: "note" }, words), v); };
  RV.compare = { older: older.path, now: c.path, note: n.id }; const box = document.querySelector("[data-rv=compare]"); if (box) box.replaceChildren(el("div", { class: "rv-compare" }, one(older.path, "Before · " + older.path.split("/").pop()), one(c.path, "After · " + c.path.split("/").pop()), el("button", { class: "small fit", onclick: () => { RV.compare = null; box.replaceChildren(); } }, "Close"))); }
function rvResolveBox(n) { const f = el("input", { placeholder: "What changed", "data-resolve": n.id, oninput: e => { RV.resolving[n.id] = e.target.value; } }); f.value = RV.resolving[n.id] || ""; return f; }
function rvDrawList() { const n = document.querySelector("[data-rv=list]"); if (!n) return; const notes = RV.review ? RV.review.comments : [], shown = notes.filter(x => RV.filter === "all" || x.status === RV.filter);
  const bar = document.querySelector("[data-rv=filters]"); if (bar) bar.replaceChildren(...[["open", "Open"], ["resolved", "Resolved"], ["all", "All"]].map(([f, w]) => el("button", { class: "small fit" + (RV.filter === f ? " on" : ""), onclick: () => { RV.filter = f; rvDrawList(); } }, w + " " + (f === "all" ? notes.length : notes.filter(x => x.status === f).length))));
  n.replaceChildren(...(shown.length ? shown.map(rvRow) : [el("div", { class: "note" }, notes.length ? "No notes here." : "No notes yet. Pause the player and press Add note.")])); rvDrawActions(); }
function rvDrawActions() { const n = document.querySelector("[data-rv=actions]"); if (!n) return; const picked = rvPickedNotes(), slate = picked.filter(x => x.status === "open" && rvSlateOf(x)), busy = !!RV.busy, count = picked.length;
  n.replaceChildren(el("button", { class: "small fit", disabled: !rvOpenNotes().length, onclick: () => { rvOpenNotes().forEach(x => RV.picked.add(x.id)); rvDrawList(); } }, "Tick every open note"), el("button", { class: "fit", disabled: !count || busy, onclick: rvOpenSend, title: "Sends the ticked notes and their marked frames to an Agent conversation, which fixes or regenerates just those clips." }, RV.busy === "sending" ? "Sending…" : "Send selected to Agent"),
    el("button", { class: "fit hot", disabled: !slate.length || busy, onclick: rvRegenerate, title: "For ticked notes on clips from Slate: the brain revises each shot's prompt from the notes and one new take of each shot is queued. Earlier takes are kept." }, RV.busy === "regenerating" ? "Revising…" : "Regenerate affected clips" + (slate.length ? " (" + [...new Set(slate.map(x => x.clipId))].length + ")" : "")), el("span", {}));
  const s = document.querySelector("[data-rv=send]"); if (s) s.replaceChildren(...rvSendBox()); }
function rvSendBox() { const s = RV.send; if (!s) return []; const threads = s.threads, agents = s.agents; if (!threads) return [el("div", { class: "note" }, "Reading the Agent room…")];
  const opt = (label, target, sub) => { const on = !!s.target && s.target.thread === target.thread && s.target.backend === target.backend; return el("button", { class: "rv-target" + (on ? " on" : ""), onclick: () => { s.target = target; rvDrawActions(); } }, el("b", {}, label), sub ? el("span", {}, sub) : null); };
  const ask = el("textarea", { rows: 2, placeholder: "Anything to add for the agent (optional)", oninput: e => { s.text = e.target.value; } }); ask.value = s.text;
  return [el("div", { class: "rv-send" }, el("div", { class: "rv-send-head" }, el("b", {}, "Send " + rvPickedNotes().length + " note" + (rvPickedNotes().length === 1 ? "" : "s") + " to"), el("button", { class: "small fit", onclick: () => { RV.send = null; rvDrawActions(); } }, "Close")),
    el("div", { class: "rv-targets" }, threads.map(t => opt(t.title || "A conversation", { thread: t.id, backend: t.backend }, t.backend)), agents.map(b => opt("New conversation", { backend: b.id }, b.label || b.id)), !threads.length && !agents.length ? el("div", { class: "note" }, "No agent is ready. Connect one in the Agent room.") : null), ask,
    el("button", { class: "primary fit", disabled: !s.target || !!RV.busy, onclick: rvSend }, RV.busy === "sending" ? "Sending…" : "Send"))]; }
// tools and form of the draft: drawn once for a draft, then only its buttons change, so the words typed stay
function rvDraftBox() { const d = RV.draft; if (!d) return null;
  const text = el("textarea", { rows: 3, "data-rv": "text", placeholder: "What should change here? (“Change the circled cup to a red ceramic mug”)", oninput: e => { d.text = e.target.value; } }); text.value = d.text;
  const tools = el("div", { class: "rv-tools", "data-rv": "tools" }), scope = el("div", { class: "rv-tools", "data-rv": "scope" }), range = el("div", { class: "rv-tools", "data-rv": "range" });
  const box = el("div", { class: "rv-draft" }, el("div", { class: "rv-draft-head" }, el("b", {}, "New note"), el("span", { "data-rv": "span" })), scope, range, tools, text, el("div", { class: "row", style: "align-items:center" }, el("button", { class: "primary fit", disabled: !!RV.busy, onclick: rvSave }, "Save note"), el("button", { class: "fit", onclick: rvCancel }, "Cancel"), el("span", {})));
  return box; }
function rvDrawDraftControls() { const d = RV.draft; if (!d) return; const tools = document.querySelector("[data-rv=tools]"), scope = document.querySelector("[data-rv=scope]"), range = document.querySelector("[data-rv=range]"); if (!tools) return;
  const redo = () => { rvDrawDraftControls(); rvRefresh(); rvDrawTime(); };
  scope.replaceChildren(...[["time", "A moment"], ["range", "A range"], ["video", "The whole clip"]].map(([v, w]) => el("button", { class: "small fit" + (d.scope === v ? " on" : ""), onclick: () => { d.scope = v; if (v !== "range") d.endUs = null; redo(); } }, w)));
  const step = [["−1 s", -1], ["−1 frame", -RV_FRAME], ["+1 frame", RV_FRAME], ["+1 s", 1]].map(([w, by]) => el("button", { class: "small fit", onclick: () => rvStep(by) }, w));
  range.replaceChildren(...(d.scope === "video" ? [] : [...step, el("button", { class: "small fit", onclick: rvSetStart, title: "The note's moment becomes the frame now in the player" }, d.scope === "range" ? "Set start here" : "Use this frame"), d.scope === "range" ? el("button", { class: "small fit", onclick: rvSetEnd }, "Set end here") : null].filter(Boolean)));
  tools.replaceChildren(...(d.scope === "video" ? [el("span", { class: "note" }, "A whole-clip note has no marks.")] : [...[["move", "Move", "Scrub the player without drawing"], ["pin", "Pin"], ["rect", "Box"], ["freehand", "Draw", "Circle it freehand"], ["line", "Line"], ["arrow", "Arrow"]].map(([t, w, title]) => el("button", { class: "small fit" + (RV.tool === t ? " on" : ""), title: title || "", onclick: () => { RV.tool = t; redo(); } }, w)),
    ...Object.keys(RV_COLORS).map(c => el("button", { class: "rv-swatch" + (RV.color === c ? " on" : ""), style: "background:" + RV_COLORS[c], title: c, "aria-label": c, onclick: () => { RV.color = c; redo(); } })), el("button", { class: "small fit", onclick: () => { rvUndo(d); rvRefresh(); } }, "Undo mark"), el("button", { class: "small fit", onclick: () => { rvClear(d); rvRefresh(); } }, "Clear")])); }
function rvDrawAll() { const n = document.querySelector("[data-rv=draft-slot]"); if (n) { const d = RV.draft; if (!d) n.replaceChildren(); else if (n.dataset.draft !== d.id) n.replaceChildren(rvDraftBox()); n.dataset.draft = d ? d.id : ""; }
  if (RV.mount) RV.mount.stage.classList.toggle("drafting", !!RV.draft);  // the picture stays in view beside the form while a note is written
  const add = document.querySelector("[data-rv=add]"); if (add) add.disabled = !!RV.draft || !RV.mount.tl.length; rvDrawDraftControls(); rvDrawList(); rvDrawTime(); rvRefresh(); }

// the Editor's part: what it hands over and what it gets back
function reviewEditor(given) { const v = given.player, stage = given.stage; RV.project = given.project.id; if (RV.seen !== given.project.id) { RV.review = null; RV.picked = new Set(); RV.showing = null; RV.draft = null; RV.send = null; RV.seen = given.project.id; }
  if (RV.mount && RV.mount.observer) RV.mount.observer.disconnect();  // the Editor was drawn again: this player replaces that one
  const svg = document.createElementNS(RV_NS, "svg"); svg.setAttribute("class", "rv-marks"); stage.append(svg); const m = RV.mount = { ...given, svg };
  svg.addEventListener("pointerdown", e => { const d = RV.draft; if (!d || e.button !== 0 || d.scope === "video" || RV.tool === "move") return; e.preventDefault(); svg.setPointerCapture(e.pointerId); rvStart(d, RV.tool, RV.color, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); });
  svg.addEventListener("pointermove", e => { if (RV.draft && RV.draft.stroke) { rvMove(RV.draft, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); } });
  svg.addEventListener("pointerup", e => { if (RV.draft && RV.draft.stroke) { rvEnd(RV.draft, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); } });
  svg.addEventListener("pointercancel", () => { if (RV.draft) RV.draft.stroke = null; rvRefresh(); });
  const keep = () => { const now = rvNow(); if (now && now.clip.id) RV.at[RV.project] = { clipId: now.clip.id, seconds: now.seconds }; rvDrawTime(); };
  v.addEventListener("loadedmetadata", rvPlace); v.addEventListener("resize", rvPlace); v.addEventListener("timeupdate", keep); v.addEventListener("seeked", keep); v.addEventListener("play", () => { if (!RV.draft) { RV.showing = null; rvRefresh(); } });
  if (typeof ResizeObserver === "function") { m.observer = new ResizeObserver(rvPlace); m.observer.observe(v); } window.addEventListener("resize", rvPlace);
  clearInterval(RV.timer); RV.timer = setInterval(rvPoll, 3000); if (RV.timer && RV.timer.unref) RV.timer.unref();
  const panel = el("div", { class: "rv-panel" }, el("div", { class: "rv-head" }, el("h3", { style: "margin:0" }, "Review notes"), el("span", { class: "rv-time", "data-rv": "time" }), el("button", { class: "fit primary", "data-rv": "add", disabled: !m.tl.length, title: "Pauses the player so you can write and draw on this frame", onclick: rvBegin }, "Add note")),
    el("div", { "data-rv": "draft-slot" }), el("div", { class: "rv-filters", "data-rv": "filters" }), el("div", { "data-rv": "list", class: "rv-list" }), el("div", { "data-rv": "compare" }), el("div", { class: "row rv-actions", "data-rv": "actions" }), el("div", { "data-rv": "send" }));
  rvRead().then(() => { if (RV.mount === m) rvDrawAll(); }).catch(() => {});
  return { panel, resume: () => { const kept = RV.at[RV.project], i = kept ? m.tl.findIndex(c => c.id === kept.clipId) : -1; if (i < 0) return m.load(0, false); if (kept.seconds > 0 || i > 0) rvGoTo(i, kept.seconds).then(() => { if (RV.mount === m) rvDrawAll(); }); else m.load(i, false); } }; }
async function rvPoll() { const m = RV.mount; if (!m || !m.player.isConnected || typeof tab === "undefined" || tab !== "Editor") { clearInterval(RV.timer); RV.timer = null; if (m && m.observer) m.observer.disconnect(); window.removeEventListener("resize", rvPlace); RV.mount = null; return; }
  if (document.hidden || RV.busy || RV.draft) return; let read; try { read = await api(rvUrl()); } catch { return; } if (!RV.review || read.revision !== RV.review.revision || JSON.stringify(read.comments) !== JSON.stringify(RV.review.comments)) { const typing = document.activeElement && document.activeElement.matches("[data-resolve]"); RV.review = read; if (!typing) rvDrawList(); } }
// a note being written, or a pointer on the picture: the page is not redrawn from under it
const reviewBusy = () => !!RV.draft && typeof tab !== "undefined" && tab === "Editor";
