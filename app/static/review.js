"use strict";
/* Review notes in the Editor, beside the player: press C (or "Note here") at any moment, say what should change, and
   click the picture to pin the spot or drag to box it. Every note is a dot on the bar under the picture, and one button
   sends all of them to the agent. Marks are kept as fractions of the picture itself, not of the player, so black bars and a resized
   window never move them. Notes go to an Agent conversation as a snapshot with marked frames (app/review.py). */
const RV = { review: null, project: null, mount: null, draft: null, tool: "pin", color: "magenta", showing: null, left: new Set(), sent: null, more: false, escaped: 0, filter: "open", at: {}, resolving: {}, send: null, busy: "", timer: null, seen: -1 };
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
function rvPin(d, p) { d.anchor = p; d.order = d.order.filter(k => k !== "pin"); d.order.push("pin"); }
function rvStart(d, tool, color, p) { if (tool === "point") { if (d.shapes.length >= RV_MAX_SHAPES) return rvPin(d, p); d.stroke = { id: rvId("s"), tool: "rect", color, start: p, end: p, point: true }; return; }
  if (tool === "line" || tool === "arrow") { if (d.shapes.length < RV_MAX_SHAPES) d.stroke = { id: rvId("s"), tool, color, from: p, to: p }; return; } if (tool === "pin") return rvPin(d, p);
  if (d.shapes.length >= RV_MAX_SHAPES) return; d.stroke = tool === "rect" ? { id: rvId("s"), tool: "rect", color, start: p, end: p } : { id: rvId("s"), tool: "freehand", color, points: [p] }; }
function rvMove(d, p) { const a = d.stroke; if (!a) return; if (a.tool === "line" || a.tool === "arrow") { a.to = p; return; } if (a.tool === "rect") { a.end = p; return; } const last = a.points[a.points.length - 1]; if (Math.hypot(p.x - last.x, p.y - last.y) > 0.002) a.points.push(p); }
// a stroke too long is thinned evenly, keeping its ends
function rvThin(points) { if (points.length <= RV_MAX_POINTS) return points; const out = [], step = (points.length - 1) / (RV_MAX_POINTS - 1); for (let i = 0; i < RV_MAX_POINTS; i++) out.push(points[Math.round(i * step)]); return out; }
function rvBox(a) { return { x: Math.min(a.start.x, a.end.x), y: Math.min(a.start.y, a.end.y), width: Math.abs(a.end.x - a.start.x), height: Math.abs(a.end.y - a.start.y) }; }
function rvEnd(d, p) { const a = d.stroke; if (!a) return null; d.stroke = null; let shape = null;
  if (a.tool === "line" || a.tool === "arrow") { a.to = p; if (Math.hypot(a.to.x - a.from.x, a.to.y - a.from.y) > 0.01) shape = { id: a.id, tool: a.tool, color: a.color, from: a.from, to: a.to }; }
  else if (a.tool === "rect") { a.end = p; const box = rvBox(a); if (box.width > 0.005 && box.height > 0.005) shape = { id: a.id, tool: "rect", color: a.color, ...box }; else if (a.point) rvPin(d, p); }
  else { const last = a.points[a.points.length - 1]; if (Math.hypot(p.x - last.x, p.y - last.y) > 0.0005) a.points.push(p); if (a.points.length >= 2) shape = { id: a.id, tool: "freehand", color: a.color, points: rvThin(a.points) }; }
  if (shape) { d.shapes.push(shape); d.order.push(shape.id); } return shape; }
function rvUndo(d) { const last = d.order.pop(); if (last === "pin") d.anchor = null; else if (last) d.shapes = d.shapes.filter(s => s.id !== last); }
function rvClear(d) { d.anchor = null; d.shapes = []; d.order = []; d.stroke = null; }

// ---------- the marks, on the picture ----------
const RV_NS = "http://www.w3.org/2000/svg";
function rvSvg(tag, attrs, parent) { const n = document.createElementNS(RV_NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); parent.append(n); return n; }
function rvPaint(svg, marks) { svg.replaceChildren(); const w = svg.clientWidth || Number(svg.getAttribute("width")) || 0, h = svg.clientHeight || Number(svg.getAttribute("height")) || 0; if (!w || !h) return; svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const line = c => ({ stroke: RV_COLORS[c] || RV_COLORS.magenta, "stroke-width": 3, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" });
  const shapes = [...(marks.shapes || [])]; if (marks.stroke && !(marks.stroke.point && Math.hypot(marks.stroke.end.x - marks.stroke.start.x, marks.stroke.end.y - marks.stroke.start.y) < 0.005)) shapes.push(marks.stroke.tool === "rect" ? { ...marks.stroke, ...rvBox(marks.stroke) } : marks.stroke);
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
  rvPaint(m.svg, d || showing || { shapes: [] }); m.svg.classList.toggle("drawing", !!(d && d.scope !== "video" && RV.tool !== "move")); m.svg.dataset.tool = d ? RV.tool : ""; m.player.controls = !d; }
// a placement in the player at a source time, paused there
function rvWhenLoaded(v) { return new Promise(resolve => { if (v.readyState >= 1) return resolve(); const done = () => { v.removeEventListener("loadedmetadata", done); resolve(); }; v.addEventListener("loadedmetadata", done); setTimeout(done, 4000); }); }
function rvWhenSeeked(v) { return new Promise(resolve => { if (!v.seeking && v.readyState >= 2) return resolve(); const done = () => { v.removeEventListener("seeked", done); resolve(); }; v.addEventListener("seeked", done); setTimeout(done, 4000); }); }
async function rvGoTo(index, seconds) { const m = RV.mount; if (m.at() !== index || !m.player.currentSrc) m.load(index, false); else m.player.pause(); await rvWhenLoaded(m.player); if (seconds != null) { m.player.currentTime = seconds; await rvWhenSeeked(m.player); } m.player.pause(); }
function rvSeekNote(note) { const m = RV.mount, i = m.tl.findIndex(c => c.id === note.clipId); if (i < 0) return toast("That clip is not on the timeline any more"); RV.showing = note.id;
  const start = note.sourceStartUs == null ? null : note.sourceStartUs / 1e6; rvGoTo(i, start).then(() => { rvRefresh(); rvDrawTime(); }); }
const rvNow = () => { const m = RV.mount, i = m.at(), c = m.tl[i]; return c ? { index: i, clip: c, seconds: m.player.currentTime || 0 } : null; };
function rvDrawTime() { const n = document.querySelector("[data-rv=time]"), now = RV.mount && rvNow(); if (n && now) n.textContent = rvClock(rvUs(rvSequence(RV.mount.tl, now.index, now.seconds))) + " / " + rvClock(rvUs(rvTotal(RV.mount.tl))) + " · clip " + (now.index + 1); rvPlayhead(); const d = RV.draft, s = document.querySelector("[data-rv=span]"); if (s && d) s.textContent = d.scope === "video" ? "the whole clip" : d.scope === "range" ? rvClock(d.startUs) + " to " + (d.endUs == null ? "…" : rvClock(d.endUs)) : "at " + rvClock(d.startUs); }

// ---------- the bar under the picture: the whole sequence, a dot for every note ----------
const rvTotal = tl => tl.reduce((s, c) => s + rvLength(c), 0);
// a time on the sequence → the placement it falls in and the source time there
function rvAtSequence(tl, seconds) { let at = 0; for (let i = 0; i < tl.length; i++) { const len = rvLength(tl[i]); if (seconds < at + len || i === tl.length - 1) return { index: i, seconds: (Number(tl[i].in) || 0) + Math.max(0, Math.min(len, seconds - at)) }; at += len; } return null; }
// where a note starts on the sequence, in seconds: the order of the list and its place on the bar
function rvWhere(note) { const tl = RV.mount ? RV.mount.tl : [], i = tl.findIndex(c => c.id === note.clipId); if (i < 0) return Infinity; if (note.scope === "video") return rvSequence(tl, i, Number(tl[i].in) || 0); const live = note.live || {}; return (live.sequenceStartUs ?? note.sequenceStartUs ?? 0) / 1e6; }
const rvSent = n => !!n.sentAt && n.sentAt >= (n.updatedAt || "");
function rvPlayhead() { const n = document.querySelector("[data-rv=playhead]"), m = RV.mount, now = m && rvNow(), total = m ? rvTotal(m.tl) : 0; if (!n || !now || !(total > 0)) return; n.style.left = Math.max(0, Math.min(100, rvSequence(m.tl, now.index, now.seconds) / total * 100)) + "%"; }
// The transport under the picture: play and pause, a frame either way, and the bar dragged to any moment, as in any
// player. It works while a note is being written too (the marks on the picture take the pointer there, so the
// player's own controls are out of reach): the note then moves to the moment the bar is let go at, inside its own clip.
function rvToggle() { const m = RV.mount, v = m && m.player; if (!v || !m.tl.length) return; if (!v.currentSrc) return m.load(0, true);
  if (!v.paused) return v.pause(); const now = rvNow(), c = now && now.clip, end = c ? (Number(c.out) > Number(c.in) ? Number(c.out) : Number(c.duration) || 0) : 0;
  if (c && end && v.currentTime >= end - 0.06) {   // at a clip's end: on to the next one; after the last, the sequence again; a note's own clip again
    if (!RV.draft) return m.load(now.index + 1 < m.tl.length ? now.index + 1 : 0, true); v.currentTime = Number(c.in) || 0; }
  v.play().catch(() => {}); }
function rvDrawPlay() { const b = document.querySelector("[data-rv=play]"), v = RV.mount && RV.mount.player; if (!b || !v) return; const playing = !v.paused && !v.ended;
  b.textContent = playing ? "❚❚" : "▶"; b.title = (playing ? "Pause" : "Play") + " (Space)"; b.setAttribute("aria-label", playing ? "Pause" : "Play"); b.classList.toggle("on", playing); }
function rvFrame(by) { rvStep(by * RV_FRAME); if (RV.draft && RV.draft.scope !== "video") setTimeout(() => { rvSetStart(); rvDrawBar(); }, 120); }
// the pointer's place on the bar → the player there. A note being written keeps the player inside the note's clip
function rvScrubTo(clientX, bar) { const m = RV.mount, total = rvTotal(m.tl); if (!(total > 0)) return null; const r = bar.getBoundingClientRect(); let at = Math.max(0, Math.min(1, (clientX - r.left) / r.width)) * total;
  const d = RV.draft, own = d ? m.tl.findIndex(c => c.id === d.clipId) : -1; if (own >= 0) { const from = rvSequence(m.tl, own, Number(m.tl[own].in) || 0); at = Math.max(from, Math.min(from + Math.max(0, rvLength(m.tl[own]) - 0.01), at)); }
  const to = rvAtSequence(m.tl, at); if (!to) return null; if (m.at() !== to.index || !m.player.currentSrc) m.load(to.index, false); m.player.currentTime = to.seconds; return to; }
function rvBarDown(e) { const m = RV.mount, bar = e.currentTarget; if (!m || !m.tl.length || e.button > 0 || (e.target.closest && e.target.closest("button"))) return; e.preventDefault();
  RV.scrub = { playing: !m.player.paused && !RV.draft }; m.player.pause(); if (!RV.draft) RV.showing = null; try { bar.setPointerCapture(e.pointerId); } catch { /* a pointer that is already gone */ }
  bar.classList.add("scrubbing"); rvScrubTo(e.clientX, bar); rvDrawTime(); rvRefresh(); }
function rvBarMove(e) { if (!RV.scrub) return; rvScrubTo(e.clientX, e.currentTarget); rvDrawTime(); }
function rvBarUp(e) { const held = RV.scrub, m = RV.mount; if (!held || !m) return; RV.scrub = null; const bar = e.currentTarget; bar.classList.remove("scrubbing"); if (e.type === "pointerup") rvScrubTo(e.clientX, bar);
  rvWhenLoaded(m.player).then(() => rvWhenSeeked(m.player)).then(() => { if (RV.mount !== m) return; if (RV.draft && RV.draft.scope !== "video") { rvSetStart(); rvDrawBar(); } rvRefresh(); rvDrawTime(); if (!RV.draft) rvDrawList(); if (held.playing) m.player.play().catch(() => {}); }); }
function rvDrawBar() { const n = document.querySelector("[data-rv=bar]"), m = RV.mount; if (!n || !m) return; const total = rvTotal(m.tl), kids = []; if (!(total > 0)) { n.replaceChildren(); return; }
  const pc = s => Math.max(0, Math.min(100, s / total * 100)) + "%"; let at = 0; m.tl.forEach((c, i) => { if (i) kids.push(el("i", { class: "rv-cut", style: "left:" + pc(at) })); at += rvLength(c); });
  for (const note of RV.review ? RV.review.comments : []) { const i = m.tl.findIndex(c => c.id === note.clipId); if (i < 0 || (RV.filter !== "all" && note.status !== RV.filter && note.id !== RV.showing)) continue; const live = note.live || {};
    const a = note.scope === "video" ? rvSequence(m.tl, i, Number(m.tl[i].in) || 0) : (live.sequenceStartUs ?? note.sequenceStartUs) / 1e6, b = note.scope === "video" ? a + rvLength(m.tl[i]) : note.scope === "range" ? (live.sequenceEndUs ?? note.sequenceEndUs) / 1e6 : null;
    const kind = note.status === "resolved" ? " done" : rvSent(note) && !(RV.sent && RV.sent.status === "failed") ? " sent" : ""; if (b != null && b > a) kids.push(el("i", { class: "rv-span" + kind, style: "left:" + pc(a) + ";width:" + (Math.max(0, Math.min(total, b) - a) / total * 100) + "%" }));
    kids.push(el("button", { class: "rv-dot" + kind + (RV.showing === note.id ? " on" : ""), style: "left:" + pc(a), title: rvTimeOf(note) + " · " + note.text.slice(0, 90), "aria-label": "Note at " + rvTimeOf(note), onclick: e => { e.stopPropagation(); rvSeekNote(note); rvDrawList(); const row = document.querySelector('[data-note="' + note.id + '"]'); if (row && row.scrollIntoView) row.scrollIntoView({ block: "nearest" }); } })); }
  const d = RV.draft; if (d && d.scope !== "video") { const i = m.tl.findIndex(c => c.id === d.clipId); if (i >= 0) kids.push(el("i", { class: "rv-dot draft", style: "left:" + pc(rvSequence(m.tl, i, d.startUs / 1e6)) })); }
  kids.push(el("i", { class: "rv-playhead", "data-rv": "playhead" })); n.replaceChildren(...kids); rvPlayhead(); }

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
  RV.mount.player.pause(); RV.showing = null; RV.tool = "point"; RV.more = false; RV.escaped = 0; RV.draft = { ...rvBlank(), id: rvId("note"), clipId: now.clip.id, clipPath: now.clip.path, index: now.index, scope: "time", text: "", startUs: rvUs(now.seconds), endUs: null }; rvDrawAll(); const box = document.querySelector("[data-rv=text]"); if (box) box.focus({ preventScroll: true }); RV.mount.stage.scrollIntoView({ block: "nearest" }); }
function rvCancel() { RV.draft = null; rvDrawAll(); }
// Escape leaves a note being written; one with words or marks asks for a second press, so a slip does not lose it
function rvEscape() { const d = RV.draft; if (!d) return; const has = d.text.trim() || d.anchor || d.shapes.length; if (has && Date.now() - RV.escaped > 4000) { RV.escaped = Date.now(); return toast("Press Escape again to throw this note away"); } rvCancel(); }
function rvKey(e) { if (!RV.mount || typeof tab === "undefined" || tab !== "Editor" || !RV.mount.player.isConnected || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Escape" && RV.draft) { e.preventDefault(); return rvEscape(); }
  const t = e.target; if (t && t.matches && t.matches("input, textarea, select, [contenteditable]")) return;
  if ((e.key === "c" || e.key === "C") && !RV.draft && RV.mount.tl.length) { e.preventDefault(); return rvBegin(); }
  if (e.shiftKey || !RV.mount.tl.length || (t && t.closest && t.closest("button, a, summary, [role=button], .tl"))) return;   // a focused button keeps its own Space; the clip strip its own arrows
  if (e.key === " ") { e.preventDefault(); rvToggle(); } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); rvFrame(e.key === "ArrowLeft" ? -1 : 1); } }
// the draft's moment, here and now
function rvSetStart() { const d = RV.draft, now = rvNow(); if (!d || !now || now.clip.id !== d.clipId) return toast("Stay on the note's clip"); d.startUs = rvUs(now.seconds); if (d.endUs != null && d.endUs <= d.startUs) d.endUs = null; rvDrawTime(); }
function rvSetEnd() { const d = RV.draft, now = rvNow(); if (!d || !now || now.clip.id !== d.clipId) return toast("Stay on the note's clip"); const end = rvUs(now.seconds); if (end <= d.startUs) return toast("Move forward from the start first"); d.endUs = end; rvDrawTime(); }
function rvStep(by) { const m = RV.mount; m.player.pause(); m.player.currentTime = Math.max(0, (m.player.currentTime || 0) + by); }
async function rvSave(send) { const d = RV.draft; if (!d || RV.busy) return; const text = d.text.trim(); if (!text) return toast("Write what should change"); if (d.scope === "range" && (d.endUs == null || d.endUs <= d.startUs)) return toast("Set where the range ends");
  const note = { id: d.id, text, scope: d.scope, clipId: d.clipId, clipPath: d.clipPath, anchor: d.scope === "video" ? null : d.anchor, shapes: d.scope === "video" ? [] : d.shapes, ...(d.scope === "video" ? {} : { sourceStartUs: d.startUs }), ...(d.scope === "range" ? { sourceEndUs: d.endUs } : {}) };
  RV.busy = "saving"; try { await rvCommit(list => [...list, note]); if (d.scope !== "video") await rvSendFrame(note); RV.draft = null; RV.showing = note.id; } catch (e) { toast(e.message); RV.busy = ""; rvDrawAll(); return; } RV.busy = ""; rvDrawAll(); if (send === true) rvSendNow(); }

// ---------- what can be done with a note ----------
async function rvRemove(note) { if (!confirm("Delete this note?")) return; try { await rvCommit(list => list.filter(n => n.id !== note.id)); RV.left.delete(note.id); if (RV.showing === note.id) RV.showing = null; } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvResolve(note) { const change = (RV.resolving[note.id] || "").trim() || "Marked done"; try { await api("/api/reviews/" + RV.review.id + "/resolve", { commentId: note.id, change, by: "user" }); delete RV.resolving[note.id]; await rvRead(); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvReopen(note) { try { await api("/api/reviews/" + RV.review.id + "/reopen", { commentId: note.id }); await rvRead(); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvRelink(note) { try { RV.review = await api(rvUrl() + "/relink", { commentId: note.id }); } catch (e) { toast(e.message); } rvDrawAll(); }
async function rvSwapIn(note, attempt) { if (!confirm("Put this new version on the timeline in place of this clip? It keeps this clip's in and out points, and the earlier version stays in the Library.")) return;
  try { await api("/api/projects/" + RV.project + "/timeline/" + note.clipId + "/replace", { path: attempt.path, keep_trim: true }); project = await api("/api/projects/" + RV.project); await rvRead(); toast("The new version is on the timeline. This note stays open until you resolve it."); render(); } catch (e) { toast(e.message); } }
const rvOpenNotes = () => (RV.review ? RV.review.comments : []).filter(n => n.status === "open");
// the open notes to act on: every one, less those unticked
const rvPickedNotes = () => rvOpenNotes().filter(n => !RV.left.has(n.id));
// those the agent has not seen as they stand now
const rvFresh = () => rvPickedNotes().filter(n => !rvSent(n) || (RV.sent && RV.sent.status === "failed"));
const rvSlateOf = note => { const c = RV.mount && RV.mount.tl.find(x => x.id === note.clipId); return c && c.origin && c.origin.kind === "slate-take" ? c.origin : null; };
// a snapshot of the picked notes, after the timeline and notes are saved and read again
async function rvSnapshot(ids) { await saveProject(); const read = await rvRead(); return api(rvUrl() + "/snapshot", { expectedRevision: read.revision, expectedTimelineRevision: read.timelineRevision, commentIds: ids }); }

// ---------- to an Agent conversation ----------
const RV_ASK = "Please fix every open review note below: re-edit or regenerate what each one asks for, put each new version on the timeline in place of the clip it replaces, and resolve each note with what you changed.";
const rvPlural = n => n + " note" + (n === 1 ? "" : "s");
// the conversation this project's notes go to: kept in this browser, so the next round reaches the agent that did the last
const rvKept = () => { try { return JSON.parse(localStorage.getItem("rv-thread:" + RV.project) || "null"); } catch { return null; } };
const rvKeep = t => { try { localStorage.setItem("rv-thread:" + RV.project, JSON.stringify(t)); } catch {} };
// the agents that can take notes, the one whose last run worked first: an agent whose last run failed (a sign-in that expired) is the last choice, and says so
async function rvPlaces() { const [threads, brains, tasks] = await Promise.all([api("/api/agent/threads"), api("/api/brains"), api("/api/agent/tasks").catch(() => [])]);
  const runs = Array.isArray(tasks) ? tasks : (tasks && tasks.tasks) || [], last = id => runs.find(t => t.backend === id), rank = b => b.failed ? 2 : last(b.id) ? 0 : 1;
  const agents = ((brains && brains.backends) || []).filter(b => b.found && !b.error && (["claude", "codex"].includes(b.id) || b.harness))
    .map(b => { const t = last(b.id); return { ...b, failed: t && t.status === "failed" ? t.error || "its last run failed" : "" }; });
  return { threads: (Array.isArray(threads) ? threads : threads.threads || []).slice(0, 8), agents: agents.map((b, i) => [rank(b), i, b]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(x => x[2]) }; }
// the notes, with their marked frames, to a conversation (target.thread) or a new one (target.backend); the page stays here
async function rvDeliver(ids, target, ask) { const shot = await rvSnapshot(ids), text = ((ask || "").trim() || RV_ASK) + "\n\n" + shot.context; let thread = target.thread;
  if (thread) { await api("/api/agent/threads/" + encodeURIComponent(thread) + "/messages", { text, backend: target.backend, attach: shot.attachments }); }
  else { const r = await api("/api/agent/tasks", { prompt: text, backend: target.backend, tools: ["studio"], attach: shot.attachments }); thread = r && (typeof r.thread === "string" ? r.thread : r.thread && r.thread.id) || null;
    if (thread) api("/api/agent/threads/" + encodeURIComponent(thread), { title: ("Notes on " + ((typeof project !== "undefined" && project && project.name) || "a timeline")).slice(0, 80) }).catch(() => {}); }  // named for what it is, not by its first words
  if (thread) rvKeep({ thread, backend: target.backend }); RV.sent = { thread, count: ids.length, status: "working" }; await rvRead(); return thread; }
// one press: every open note the agent has not seen goes to this project's conversation, or to a new one with the first agent that is ready
async function rvSendNow() { if (RV.busy) return; if (RV.draft) return toast("Save or cancel the note you are writing first"); if (RV.sent && RV.sent.status === "failed") return rvOpenSend(); const fresh = rvFresh(), stale = fresh.filter(n => n.live && n.live.stale), ids = fresh.filter(n => !(n.live && n.live.stale)).map(n => n.id);
  if (!ids.length) return toast(stale.length ? "These notes are on a clip that has changed: look at them again first" : rvPickedNotes().length ? "Already sent to the agent. Add or change a note to send again, or use Choose where." : "Write a note first: press C at the moment you mean");
  RV.busy = "sending"; rvDrawAll();
  try { const places = await rvPlaces(), kept = rvKept(), same = kept && places.threads.find(t => t.id === kept.thread), target = same ? { thread: same.id, backend: same.backend } : places.agents[0] ? { backend: places.agents[0].id } : null;
    if (!target) { RV.busy = ""; rvDrawAll(); return toast("No agent is ready. Connect one in the Agent room."); }
    await rvDeliver(ids, target, ""); toast(rvPlural(ids.length) + " sent. The agent is on " + (ids.length === 1 ? "it" : "them") + ": this list shows what it changes." + (stale.length ? " " + rvPlural(stale.length) + " on a changed clip stayed here." : "")); } catch (e) { toast(e.message); }
  RV.busy = ""; rvDrawAll(); }
async function rvOpenSend() { if (!rvPickedNotes().length) return toast("There is no open note to send"); RV.send = { threads: null, agents: null, target: null, text: "" }; rvDrawAll();
  try { const places = await rvPlaces(), kept = rvKept(), same = kept && places.threads.find(t => t.id === kept.thread); RV.send.threads = places.threads; RV.send.agents = places.agents;
    RV.send.target = same ? { thread: same.id, backend: same.backend } : places.agents[0] ? { backend: places.agents[0].id } : places.threads[0] ? { thread: places.threads[0].id, backend: places.threads[0].backend } : null; } catch (e) { toast(e.message); RV.send = null; } rvDrawAll(); }
async function rvSend() { const s = RV.send, picked = rvPickedNotes().map(n => n.id); if (!s || !s.target || RV.busy) return; RV.busy = "sending"; rvDrawAll();
  try { await rvDeliver(picked, s.target, s.text); RV.send = null; toast(rvPlural(picked.length) + " sent to the agent"); } catch (e) { toast(e.message); }
  RV.busy = ""; rvDrawAll(); }
function rvOpenTalk() { const t = RV.sent && RV.sent.thread || (rvKept() || {}).thread; if (t && typeof AG !== "undefined") AG.cur = t; go("Agent"); }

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
// how the agent judged a note is best delivered, and what the studio saw when it looked at the result
const RV_WAYS = { trim: "a trim", edit: "a change inside this take", look: "a new look for the whole clip", retake: "a new take", extend: "a longer clip", sound: "the sound", graphics: "a title or captions", other: "nothing in the studio does this yet" };
function rvOutcome(n) { const out = [], route = n.route, check = n.check, last = (n.checks || []).slice(-1)[0], read = n.reading && n.reading.at >= (n.updatedAt || "") ? n.reading : null;
  if (n.status === "open" && read) out.push(el("div", { class: "rv-check", title: "What your mark and your words were read to mean. If that is not what you meant, change the note and send it again." },
    "Read as: " + read.about + (read.wants ? " → " + read.wants : "")));
  if (n.status === "open" && route && RV_WAYS[route.kind] && (rvSent(n) || last)) out.push(el("div", { class: "rv-check", title: route.why || "" }, "The agent's way: " + RV_WAYS[route.kind] + (route.why ? " · " + route.why : "")));
  if (n.status === "open" && last && (last.state === "missing" || last.state === "unchanged")) out.push(el("div", { class: "rv-check miss" },
    last.state === "unchanged" ? "Not done yet: the clip is still the one you wrote this on." : "Not done yet: the agent said “" + (last.said || "done") + "”, and the studio looked and saw " + (last.see || "no change") + "."));
  if (n.status === "resolved" && n.resolvedBy === "agent" && check) out.push(el("div", { class: "rv-check" + (check.state === "seen" ? " seen" : "") },
    check.state === "seen" ? "Checked on the frame: " + (check.see || "it is there") + "." : check.state === "unsure" ? "The studio looked and could not tell" + (check.see ? " (" + check.see + ")" : "") + ": look at it yourself."
      : "Not checked by the studio" + (check.why ? " (" + check.why + ")" : "") + ": look at it yourself."));
  return out; }
function rvRow(n) { const m = RV.mount, c = m.tl.findIndex(x => x.id === n.clipId), live = n.live || {}, stale = !!live.stale && n.status === "open", on = RV.showing === n.id;
  const box = n.status === "open" ? el("input", { type: "checkbox", title: "Unticked, this note stays here when the notes are sent", "aria-label": "Send this note", onclick: e => { e.stopPropagation(); e.target.checked ? RV.left.delete(n.id) : RV.left.add(n.id); rvDrawActions(); } }) : el("span", {}); if (n.status === "open") box.checked = !RV.left.has(n.id);
  const body = el("div", { class: "rv-note" + (on ? " on" : "") + (stale ? " stale" : ""), "data-note": n.id, tabindex: 0, role: "button",
    onclick: () => { rvSeekNote(n); rvDrawList(); }, onkeydown: e => { if (e.target !== e.currentTarget || (e.key !== "Enter" && e.key !== " ")) return; e.preventDefault(); rvSeekNote(n); rvDrawList(); const again = document.querySelector('[data-note="' + n.id + '"]'); if (again && again.focus) again.focus(); } }, box,
    el("div", { class: "rv-note-main" }, el("div", { class: "rv-note-head" }, el("b", {}, rvTimeOf(n)), el("span", { class: "rv-clip" }, c >= 0 ? "clip " + (c + 1) : "removed"), el("span", { class: "pill " + (n.status === "resolved" ? "done" : rvSent(n) ? "running" : "queued"), title: n.status === "open" && rvSent(n) ? "The agent has this note. It stays open until it is resolved." : "" }, n.status === "resolved" ? "resolved" : rvSent(n) && !(RV.sent && RV.sent.status === "failed") ? "sent" : "open"), live.outsideTrim ? el("span", { class: "rv-flag" }, "now trimmed out") : null),
      el("div", { class: "rv-text" }, n.text), stale ? el("div", { class: "rv-flag" }, RV_STATE[live.state] || "This note is out of date.") : null,
      n.status === "resolved" ? el("div", { class: "rv-done" }, (n.resolvedBy === "agent" ? "The agent: " : "You: ") + n.resolution) : null, rvOutcome(n),
      (n.attempts || []).slice(-3).map(a => { const job = rvJob(a), usable = a.path && n.status === "open" && (!job || job.status === "done"); return el("div", { class: "rv-attempt" }, (a.summary || "A new version was made") + (a.path ? " · " + a.path.split("/").pop() : "") + (job && job.status !== "done" ? " · " + job.status : ""), usable ? el("button", { class: "small fit", onclick: e => { e.stopPropagation(); rvSwapIn(n, a); } }, "Put on the timeline") : null); }),
      el("div", { class: "rv-note-tools", onclick: e => e.stopPropagation() }, n.status === "resolved" ? el("button", { class: "small fit", onclick: () => rvReopen(n) }, "Reopen") : el("span", { class: "rv-resolve" }, rvResolveBox(n), el("button", { class: "small fit", onclick: () => rvResolve(n) }, "Mark done")), stale && live.state === "source_changed" ? el("button", { class: "small fit", title: "You have looked at this note again: it now belongs to the version on the timeline", onclick: () => rvRelink(n) }, "Keep on this version") : null, (() => { const c = m.tl.find(x => x.id === n.clipId); return c && (c.versions || []).some(v => v.path !== c.path) ? el("button", { class: "small fit", onclick: () => rvBeforeAfter(n) }, "Before / after") : null; })(), el("button", { class: "small fit", onclick: () => rvRemove(n) }, "Delete"))),
    n.thumbnailPath ? el("img", { class: "rv-still", src: file(n.thumbnailPath), alt: "" }) : null);
  return body; }
// the version a note was written on, beside the one on the timeline now, both at the note's time
function rvBeforeAfter(n) { const c = RV.mount.tl.find(x => x.id === n.clipId), older = c && (c.versions || []).filter(v => v.path !== c.path).pop(); if (!older) return toast("There is no earlier version of this clip"); const at = n.sourceStartUs == null ? 0 : n.sourceStartUs / 1e6;
  const one = (path, words) => { const v = el("video", { src: file(path) + "#t=" + at, controls: true, muted: true, preload: "metadata" }); v.addEventListener("loadedmetadata", () => { v.currentTime = at; }); return el("div", {}, el("div", { class: "note" }, words), v); };
  RV.compare = { older: older.path, now: c.path, note: n.id }; const box = document.querySelector("[data-rv=compare]"); if (box) box.replaceChildren(el("div", { class: "rv-compare" }, one(older.path, "Before · " + older.path.split("/").pop()), one(c.path, "After · " + c.path.split("/").pop()), el("button", { class: "small fit", onclick: () => { RV.compare = null; box.replaceChildren(); } }, "Close"))); }
function rvResolveBox(n) { const f = el("input", { placeholder: "What changed (optional)", "data-resolve": n.id, oninput: e => { RV.resolving[n.id] = e.target.value; } }); f.value = RV.resolving[n.id] || ""; return f; }
function rvDrawList() { const n = document.querySelector("[data-rv=list]"); if (!n) return; const notes = RV.review ? RV.review.comments : [], shown = notes.filter(x => RV.filter === "all" || x.status === RV.filter).sort((a, b) => rvWhere(a) - rvWhere(b));
  const bar = document.querySelector("[data-rv=filters]"); if (bar) bar.replaceChildren(...[["open", "Open"], ["resolved", "Resolved"], ["all", "All"]].map(([f, w]) => el("button", { class: "small fit" + (RV.filter === f ? " on" : ""), onclick: () => { RV.filter = f; rvDrawList(); } }, w + " " + (f === "all" ? notes.length : notes.filter(x => x.status === f).length))));
  n.replaceChildren(...(shown.length ? shown.map(rvRow) : [el("div", { class: "note" }, notes.length ? "No notes here." : "No notes yet. Press C at the moment you mean, say what should change, then click the picture to pin the spot or drag to box it.")])); rvDrawBar(); rvDrawActions(); }
function rvDrawActions() { const n = document.querySelector("[data-rv=actions]"); if (!n) return; const picked = rvPickedNotes(), fresh = rvFresh(), slate = picked.filter(rvSlateOf), busy = !!RV.busy, sent = RV.sent;
  const failed = sent && sent.status === "failed", words = RV.busy === "sending" ? "Sending…" : failed && fresh.length ? "Send " + rvPlural(fresh.length) + " again…" : fresh.length ? "Send " + rvPlural(fresh.length) + " to the agent" : picked.length ? "Sent to the agent" : "Send notes to the agent";
  n.replaceChildren(...[failed ? el("div", { class: "rv-flag", role: "alert" }, "The agent could not work on these notes: " + sent.error) : null, el("button", { class: "primary rv-go", "data-rv": "go", disabled: !fresh.length || busy || !!RV.draft, onclick: rvSendNow, title: fresh.length ? "Every open note and its marked frame goes to the agent, which re-edits or regenerates what the notes ask for and says here what it changed" : picked.length ? "Already sent. Add or change a note to send again." : "Write a note first" }, words),
    el("div", { class: "rv-sub" }, el("button", { class: "small fit", disabled: !picked.length || busy, onclick: rvOpenSend, title: "Pick the conversation or the agent, add a few words, or send notes again" }, "Choose where…"),
      slate.length ? el("button", { class: "small fit", disabled: busy, onclick: rvRegenerate, title: "For notes on clips from Slate: each shot's prompt is revised from its notes and one new take of each is queued. Earlier takes are kept." }, RV.busy === "regenerating" ? "Revising…" : "New takes from Slate (" + [...new Set(slate.map(x => x.clipId))].length + ")") : null,
      sent && sent.thread ? el("button", { class: "small fit", onclick: rvOpenTalk }, sent.status === "working" ? "The agent is working · open" : "Open the conversation") : null)].filter(Boolean));
  const s = document.querySelector("[data-rv=send]"); if (s) s.replaceChildren(...rvSendBox()); }
function rvSendBox() { const s = RV.send; if (!s) return []; const threads = s.threads, agents = s.agents; if (!threads) return [el("div", { class: "note" }, "Reading the Agent room…")];
  const opt = (label, target, sub, tip) => { const on = !!s.target && s.target.thread === target.thread && s.target.backend === target.backend; return el("button", { class: "rv-target" + (on ? " on" : ""), title: tip || "", onclick: () => { s.target = target; rvDrawActions(); } }, el("b", {}, label), sub ? el("span", {}, sub) : null); };
  const names = Object.fromEntries(agents.map(b => [b.id, b.label || b.id])), when = t => new Date((t.updated || t.created || 0) * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  const named = t => !t.title || t.title.startsWith(RV_ASK.slice(0, 24)) ? "Earlier notes" : t.title;  // a conversation named by the words every send begins with says nothing
  const ask = el("textarea", { rows: 2, placeholder: "Anything to add for the agent (optional)", oninput: e => { s.text = e.target.value; } }); ask.value = s.text;
  return [el("div", { class: "rv-send" }, el("div", { class: "rv-send-head" }, el("b", {}, "Send " + rvPickedNotes().length + " note" + (rvPickedNotes().length === 1 ? "" : "s") + " to"), el("button", { class: "small fit", onclick: () => { RV.send = null; rvDrawActions(); } }, "Close")),
    el("div", { class: "rv-targets" }, agents.map(b => opt("New conversation", { backend: b.id }, (b.label || b.id) + (b.failed ? " · its last run failed" : ""), b.failed)),
      threads.map(t => opt(named(t), { thread: t.id, backend: t.backend }, (names[t.backend] || t.backend) + " · " + when(t))), !threads.length && !agents.length ? el("div", { class: "note" }, "No agent is ready. Connect one in the Agent room.") : null), ask,
    el("button", { class: "primary fit", disabled: !s.target || !!RV.busy, onclick: rvSend }, RV.busy === "sending" ? "Sending…" : "Send"))]; }
// tools and form of the draft: drawn once for a draft, then only its buttons change, so the words typed stay
function rvDraftBox() { const d = RV.draft; if (!d) return null;
  const text = el("textarea", { rows: 3, "data-rv": "text", placeholder: "What should change here? (“Make the circled cup a red ceramic mug”)", oninput: e => { d.text = e.target.value; },
    onkeydown: e => { if (e.key !== "Enter" || e.shiftKey || e.isComposing) return; e.preventDefault(); rvSave(e.metaKey || e.ctrlKey); } }); text.value = d.text;
  const tools = el("div", { class: "rv-tools", "data-rv": "tools" }), more = el("div", { class: "rv-more", "data-rv": "more" });
  return el("div", { class: "rv-draft" }, el("div", { class: "rv-draft-head" }, el("b", {}, "New note"), el("span", { "data-rv": "span" }), el("span", { class: "rv-steps", "data-rv": "steps" })), text, tools, more,
    el("div", { class: "rv-save" }, el("button", { class: "primary fit", disabled: !!RV.busy, onclick: () => rvSave(), title: "Enter" }, "Save note"), el("button", { class: "fit", disabled: !!RV.busy, onclick: () => rvSave(true), title: "Ctrl or ⌘ and Enter: saves this note and sends every open note to the agent" }, "Save and send"), el("button", { class: "small fit", onclick: rvCancel, title: "Escape" }, "Cancel")),
    el("div", { class: "rv-keys" }, "Enter saves · Shift+Enter new line · Esc cancels")); }
function rvDrawDraftControls() { const d = RV.draft; if (!d) return; const tools = document.querySelector("[data-rv=tools]"), more = document.querySelector("[data-rv=more]"), steps = document.querySelector("[data-rv=steps]"); if (!tools) return;
  const redo = () => { rvDrawDraftControls(); rvRefresh(); rvDrawTime(); rvDrawBar(); }, whole = d.scope === "video";
  const tool = ([t, w, title]) => el("button", { class: "small fit" + (RV.tool === t ? " on" : ""), title: title || "", onclick: () => { RV.tool = t; redo(); } }, w);
  steps.replaceChildren(...(whole ? [] : [["‹", -RV_FRAME, "One frame back"], ["›", RV_FRAME, "One frame on"]].map(([w, by, title]) => el("button", { class: "small fit", title, onclick: () => { rvStep(by); setTimeout(() => { rvSetStart(); rvDrawBar(); }, 120); } }, w))));
  tools.replaceChildren(...(whole ? [el("span", { class: "note" }, "A note on the whole clip has no marks.")] : [...[["point", "Point", "Click the picture to pin the spot, or drag to box an area"], ["freehand", "Draw", "Circle it freehand"], ["arrow", "Arrow", "Drag an arrow to it"]].map(tool),
    ...Object.keys(RV_COLORS).map(c => el("button", { class: "rv-swatch" + (RV.color === c ? " on" : ""), style: "background:" + RV_COLORS[c], title: c, "aria-label": c, onclick: () => { RV.color = c; redo(); } })),
    d.order.length ? el("button", { class: "small fit", onclick: () => { rvUndo(d); redo(); } }, "Undo") : null].filter(Boolean)), el("button", { class: "small fit rv-more-b" + (RV.more ? " on" : ""), onclick: () => { RV.more = !RV.more; redo(); } }, RV.more ? "Less" : "More"));
  more.replaceChildren(...(!RV.more ? [] : [el("div", { class: "rv-tools" }, el("span", { class: "rv-lab" }, "About"), ...[["time", "This moment"], ["range", "A stretch of time"], ["video", "The whole clip"]].map(([v, w]) => el("button", { class: "small fit" + (d.scope === v ? " on" : ""), onclick: () => { d.scope = v; if (v !== "range") d.endUs = null; redo(); } }, w))),
    whole ? null : el("div", { class: "rv-tools" }, el("span", { class: "rv-lab" }, "Time"), ...[["−1 s", -1], ["+1 s", 1]].map(([w, by]) => el("button", { class: "small fit", onclick: () => rvStep(by) }, w)), el("button", { class: "small fit", onclick: () => { rvSetStart(); rvDrawBar(); }, title: "The note's moment becomes the frame now in the player" }, d.scope === "range" ? "Start here" : "Use this frame"), d.scope === "range" ? el("button", { class: "small fit", onclick: rvSetEnd }, "End here") : null),
    whole ? null : el("div", { class: "rv-tools" }, el("span", { class: "rv-lab" }, "Marks"), ...[["move", "Scrub", "Use the player's own controls without drawing"], ["pin", "Pin"], ["rect", "Box"], ["line", "Line"]].map(tool), el("button", { class: "small fit", onclick: () => { rvClear(d); redo(); } }, "Clear all"))].filter(Boolean))); }
function rvDrawAll() { const n = document.querySelector("[data-rv=draft-slot]"); if (n) { const d = RV.draft; if (!d) n.replaceChildren(); else if (n.dataset.draft !== d.id) n.replaceChildren(rvDraftBox()); n.dataset.draft = d ? d.id : ""; }
  if (RV.mount) RV.mount.stage.classList.toggle("drafting", !!RV.draft);  // the picture stays in view beside the form while a note is written
  const add = document.querySelector("[data-rv=add]"); if (add) add.disabled = !!RV.draft || !RV.mount.tl.length; const tip = document.querySelector("[data-rv=tip]"); if (tip) tip.textContent = RV.draft && RV.draft.scope !== "video" && RV.tool !== "move" ? "Click the picture to pin the spot, or drag to box it" : "";
  rvDrawDraftControls(); rvDrawList(); rvDrawTime(); rvRefresh(); }

// the Editor's part: what it hands over and what it gets back
function reviewEditor(given) { const v = given.player, stage = given.stage; RV.project = given.project.id; if (RV.seen !== given.project.id) { RV.review = null; RV.left = new Set(); RV.sent = null; RV.showing = null; RV.draft = null; RV.send = null; RV.seen = given.project.id; }
  if (RV.mount && RV.mount.observer) RV.mount.observer.disconnect();  // the Editor was drawn again: this player replaces that one
  const svg = document.createElementNS(RV_NS, "svg"); svg.setAttribute("class", "rv-marks"); stage.append(svg); const m = RV.mount = { ...given, svg };
  svg.addEventListener("pointerdown", e => { const d = RV.draft; if (!d || e.button !== 0 || d.scope === "video" || RV.tool === "move") return; e.preventDefault(); svg.setPointerCapture(e.pointerId); rvStart(d, RV.tool, RV.color, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); });
  svg.addEventListener("pointermove", e => { if (RV.draft && RV.draft.stroke) { rvMove(RV.draft, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); } });
  svg.addEventListener("pointerup", e => { if (RV.draft && RV.draft.stroke) { rvEnd(RV.draft, rvNormal(e.clientX, e.clientY, svg.getBoundingClientRect())); rvRefresh(); rvDrawDraftControls(); const box = document.querySelector("[data-rv=text]"); if (box) box.focus({ preventScroll: true }); } });  // back to the words: Enter saves
  svg.addEventListener("pointercancel", () => { if (RV.draft) RV.draft.stroke = null; rvRefresh(); });
  const keep = () => { const now = rvNow(); if (now && now.clip.id) RV.at[RV.project] = { clipId: now.clip.id, seconds: now.seconds }; rvDrawTime(); };
  v.addEventListener("loadedmetadata", rvPlace); v.addEventListener("resize", rvPlace); v.addEventListener("timeupdate", keep); v.addEventListener("seeked", keep); v.addEventListener("play", () => { if (!RV.draft) { RV.showing = null; rvRefresh(); } rvDrawPlay(); });
  // paused while a note on one moment is being written: the note is at the moment the picture stopped on
  v.addEventListener("pause", () => { rvDrawPlay(); const d = RV.draft, now = rvNow(); if (d && d.scope === "time" && !RV.scrub && now && now.clip.id === d.clipId) { rvSetStart(); rvDrawBar(); } });
  v.addEventListener("ended", rvDrawPlay);
  if (typeof ResizeObserver === "function") { m.observer = new ResizeObserver(rvPlace); m.observer.observe(v); } window.addEventListener("resize", rvPlace);
  clearInterval(RV.timer); RV.timer = setInterval(rvPoll, 3000); if (RV.timer && RV.timer.unref) RV.timer.unref();
  if (!RV.keys && typeof document !== "undefined" && document.addEventListener) { document.addEventListener("keydown", rvKey); RV.keys = true; }
  const panel = el("div", { class: "rv-panel" }, el("div", { class: "rv-head" }, el("h3", { style: "margin:0" }, "Notes"), el("div", { class: "rv-filters", "data-rv": "filters" })),
    el("div", { "data-rv": "draft-slot" }), el("div", { "data-rv": "list", class: "rv-list" }), el("div", { "data-rv": "compare" }), el("div", { class: "rv-actions", "data-rv": "actions" }), el("div", { "data-rv": "send" }));
  // under the picture: the sequence with a dot for every note, and the one button that starts a note where the player is
  const under = el("div", { class: "rv-under" },
    el("div", { class: "rv-transport" }, el("button", { type: "button", class: "rv-play", "data-rv": "play", disabled: !m.tl.length, title: "Play (Space)", "aria-label": "Play", onclick: rvToggle }, "▶"),
      el("button", { type: "button", class: "small fit rv-frame", disabled: !m.tl.length, title: "One frame back (←)", "aria-label": "One frame back", onclick: () => rvFrame(-1) }, "‹"),
      el("button", { type: "button", class: "small fit rv-frame", disabled: !m.tl.length, title: "One frame on (→)", "aria-label": "One frame on", onclick: () => rvFrame(1) }, "›"),
      el("div", { class: "rv-bar", "data-rv": "bar", title: "The whole sequence. Drag to any moment; a dot is a note.", onpointerdown: rvBarDown, onpointermove: rvBarMove, onpointerup: rvBarUp, onpointercancel: rvBarUp }),
      el("span", { class: "rv-time", "data-rv": "time" })),
    el("div", { class: "rv-under-row" }, el("button", { class: "fit primary", "data-rv": "add", disabled: !m.tl.length, title: "Pauses here so you can say what should change at this moment (C)", onclick: rvBegin }, "+ Note here", el("kbd", {}, "C")), el("span", { class: "rv-tip", "data-rv": "tip" })));
  const wrap = el("div", { class: "rv-wrap" }, el("div", { class: "rv-left" }, stage, under), panel);
  // notes that went out before this page was opened: their conversation is looked at once, so a send that failed is said here too
  rvRead().then(() => { if (RV.mount !== m) return; const kept = rvKept(); if (kept && kept.thread && !RV.sent && rvOpenNotes().some(rvSent)) RV.sent = { thread: kept.thread, count: 0, status: "working", asked: 1, quiet: true }; rvDrawAll(); }).catch(() => {});
  return { panel, wrap, resume: () => { const kept = RV.at[RV.project], i = kept ? m.tl.findIndex(c => c.id === kept.clipId) : -1; if (i < 0) return m.load(0, false); if (kept.seconds > 0 || i > 0) rvGoTo(i, kept.seconds).then(() => { if (RV.mount === m) rvDrawAll(); }); else m.load(i, false); } }; }
async function rvPoll() { const m = RV.mount; if (!m || !m.player.isConnected || typeof tab === "undefined" || tab !== "Editor") { clearInterval(RV.timer); RV.timer = null; if (m && m.observer) m.observer.disconnect(); window.removeEventListener("resize", rvPlace); RV.mount = null; return; }
  if (document.hidden || RV.busy || RV.draft) return; let read; try { read = await api(rvUrl()); } catch { return; } if (!RV.review || read.revision !== RV.review.revision || JSON.stringify(read.comments) !== JSON.stringify(RV.review.comments)) { const typing = document.activeElement && document.activeElement.matches("[data-resolve]"); RV.review = read; if (!typing) rvDrawList(); }
  const sent = RV.sent; if (sent && sent.thread && sent.status === "working" && (sent.asked = (sent.asked || 0) + 1) % 2 === 0) { try { const read = await api("/api/agent/threads/" + encodeURIComponent(sent.thread)), t = read.thread || read, turns = t.turns || [], last = turns[turns.length - 1];
    if (last && last.role === "agent" && t.status === "idle" && !(t.queued || []).length) { if (last.status === "failed" || last.status === "cancelled") { sent.status = "failed"; sent.error = last.status === "cancelled" ? "it was stopped before it finished" : String(last.error || last.text || "The agent stopped").slice(0, 400); rvDrawAll(); toast("The agent could not work on the notes: " + sent.error, 9000); }
      else { sent.status = "done"; rvDrawActions(); const left = rvOpenNotes().length; if (!sent.quiet) toast(left ? "The agent has finished. " + rvPlural(left) + " still open: see what it says on each." : "The agent has finished: every note is resolved."); } } } catch {} } }
// any clip, from the Library or fresh from a render, opened in the Editor to leave notes on: it joins the timeline if it is not on it
async function reviewClip(path) { try { await ensureProject(); let clip = (project.timeline || []).find(c => c.path === path); if (!clip) { await addToTimeline(path); clip = (project.timeline || []).filter(c => c.path === path).pop(); }
    if (clip && !clip.id) { project = await api("/api/projects/" + project.id); clip = (project.timeline || []).filter(c => c.path === path).pop(); }
    if (clip && clip.id) RV.at[project.id] = { clipId: clip.id, seconds: Number(clip.in) || 0 }; go("Editor"); toast("Play it, and press C at any moment that should change"); } catch (e) { toast(e.message); } }
const reviewButtons = m => m.kind === "video" ? [el("button", { class: "small", title: "Watch this clip, leave notes at the moments that should change, and send them all to the agent", onclick: () => reviewClip(m.path) }, "Notes")] : [];
// a note being written, or a pointer on the picture: the page is not redrawn from under it
const reviewBusy = () => !!RV.draft && typeof tab !== "undefined" && tab === "Editor";
