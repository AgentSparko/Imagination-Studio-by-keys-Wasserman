"use strict";
/* Layer Lab (app/layerlab.py): a Library action on a clip. Name a thing in the shot, pick what belongs to it, make it a
   layer, then delete it or drag it somewhere else. Each step is one job of the queue (kind "layerlab"). It opens in the
   Library's action panel (actions.js: actOpen, ACT.open). The panel redraws only itself, so playing a result or dragging
   a layer never redraws the page. The way of working is Josh Daws's Layer Lab (MIT). */
const LL = { state: null, path: null, shot: null, data: null, opening: false, failed: "", opened: 0, find: null, findJob: null, picks: new Set(), q: "", label: "",
  mode: "live", view: { kind: "source" }, move: null, noShadow: new Set(), lockMove: true, seen: new Set(), root: null, live: null, tick: null };
const SCALE_LL = [.3, 2.5];
// Move & delete (take a thing out of a shot, or put it elsewhere) stays off until removal holds up on ordinary
// shots: measured, it cleaned one clear person and left smudges on signs, bikes and crowds. Live edits stay on.
const LL_MOVE_DELETE = false;
function llEdit(o, op, extra) { return llQueue({ op, layer: o.id, label: o.label, ...extra }); }
async function llLoad() { try { LL.state = await api("/api/layerlab"); } catch { LL.state = { ready: false, why: "" }; } if (typeof layersLoad === "function") await layersLoad(); }
// why Layer Lab cannot open here ("" when it can). Without Move & delete only the live editor's own parts are needed
const llWhy = () => { const st = (LL_MOVE_DELETE ? LL.state : LAYERS.state) || {}; return st.ready || !st.why ? "" : st.why; };
function llButtons(m) { if (m.kind !== "video") return [];
  if (!LL.state) { LL.state = { ready: false, why: "" }; llLoad().then(() => { if (tab === "Library") render(); }); }
  return [el("button", { class: "small", title: llWhy() || "Click the things in this shot to move, resize, recolour or hide them, write on them, and add depth looks and signs",
    onclick: () => actOpen("layerlab", m.path) }, "Layer Lab")]; }
const llHere = () => tab === "Library" && ACT.open && ACT.open.kind === "layerlab";
const llFile = p => file("layerlab/" + LL.shot + "/" + p);
const llMine = () => LL.shot ? jobs.filter(j => j.kind === "layerlab" && (j.params || {}).shot === LL.shot) : [];
const llBusy = (layer, op) => llMine().some(j => j.params.layer === layer && j.params.op === op && ["queued", "running"].includes(j.status));
const llColours = () => { const s = getComputedStyle(document.documentElement); return ["--amber", "--blue", "--green", "--red", "--warn"].map(c => s.getPropertyValue(c).trim()); };
async function llOpen(path) { Object.assign(LL, { path, shot: null, data: null, opening: true, failed: "", opened: Date.now() / 1000, find: null, findJob: null, q: "", label: "", view: { kind: "source" }, move: null });
  LL.picks.clear(); LL.noShadow.clear();
  try { LL.shot = (await api("/api/layerlab/shots", { video: path })).id; LL.data = await api("/api/layerlab/shots/" + LL.shot);
    for (const j of llMine()) if (j.status === "done") LL.seen.add(j.id);
    if (typeof layersSuggest === "function") layersSuggest(path);
    if (LAYERS.for === path && LAYERS.words.length === 1 && !String(LAYERS.words[0].word).trim() && LL.data.objects.length) LAYERS.words = LL.data.objects.slice(0, 8).map(x => ({ word: x.label, most: 1, new: false })); }
  catch (e) { LL.failed = e.message; }
  LL.opening = false; llDraw(); }
async function llRefresh() { try { LL.data = await api("/api/layerlab/shots/" + LL.shot); llDraw(); } catch (e) { toast(e.message); } }
async function llQueue(params) { try { const job = await api("/api/jobs", { kind: "layerlab", params: { shot: LL.shot, ...params } }); toast("Queued: " + job.title); await poll(); llLive(); return job; }
  catch (e) { toast(e.message, 6000); return null; } }
// what finished since the panel last looked: a find fills the picture, a layer or an edit fills the list
function llSync() { let more = false;
  for (const j of llMine()) { if (j.status !== "done" || LL.seen.has(j.id)) continue; LL.seen.add(j.id);
    if (j.params.op !== "find") more = true;
    else if (j.id === LL.findJob) fetch(file(j.outputs[0])).then(r => { if (!r.ok) throw new Error("The find could not be read"); return r.json(); }).then(found => { LL.find = { fid: j.id, ...found }; LL.picks = new Set(found.cands.length ? [found.cands[0].i] : []);
      if (found.cands.length) LL.view = { kind: "find" }; llDraw(); }).catch(e => toast(e.message)); }
  if (more) llRefresh(); }
function llFind() { const q = LL.q.trim(); if (!q) return toast("Say what to find"); LL.label = q; document.activeElement.blur();  // the page redraws when the job ends only with nothing focused
  llQueue({ op: "find", text: q }).then(job => { if (job) { LL.findJob = job.id; llDraw(); } }); }
function llSetView(view) { LL.view = view; LL.move = null; llDraw(); }
function llToggle(i) { if (LL.picks.has(i)) LL.picks.delete(i); else LL.picks.add(i); llDraw(); }
function llStartMove(o) { LL.view = { kind: "move", oid: o.id }; LL.move = { dx: 0, dy: 0, scale: 1 }; llDraw(); }
function llVideo(src, attrs = {}) { const v = el("video", { src, playsinline: true, loop: true, ...attrs }); v.muted = true; v.autoplay = true; return v; }
// the picture: the clip, a layer tracked, a result, the found parts to pick from, a before/after wipe, or the cut-out to drag
function llStage() { const m = LL.data.meta, v = LL.view, stage = el("div", { class: "ll-stage", style: `aspect-ratio:${m.w}/${m.h}` }), pct = (x, of) => 100 * x / of + "%", bar = el("div", { class: "ll-bar" });
  if (v.kind === "source") { stage.append(llVideo(llFile("source.mp4"), { controls: true })); put(bar, el("span", { class: "note m-flat" }, `${m.w}×${m.h} · ${(m.n / 24).toFixed(1)} s. Type what to find.`)); }
  if (v.kind === "track") { const o = LL.data.objects.find(x => x.id === v.oid); stage.append(llVideo(llFile(`objects/${v.oid}/track.mp4`), { controls: true })); put(bar, el("span", { class: "note m-flat" }, `“${o ? o.label : ""}” tracked through the shot.`), el("button", { class: "small fit", onclick: () => llSetView({ kind: "source" }) }, "Back to the clip")); }
  if (v.kind === "result") { const e = LL.data.edits.find(x => x.id === v.eid); stage.append(llVideo(llFile(`edits/${v.eid}/final.mp4`), { controls: true }));
    put(bar, el("button", { class: "small fit", onclick: () => llSetView({ kind: "compare", eid: v.eid }) }, "Before / after"), el("a", { class: "fit", href: llFile(`edits/${v.eid}/final.mp4`), download: "" }, el("button", { class: "small" }, "Download")), el("span", { class: "note m-flat" }, e ? `${e.op} “${e.label}”` : "")); }
  if (v.kind === "compare") { const after = llVideo(llFile(`edits/${v.eid}/final.mp4`)), before = llVideo(llFile("source.mp4"), { class: "ll-top" }), wipe = el("div", { class: "ll-wipe" });
    const set = x => { before.style.clipPath = `inset(0 ${100 - 100 * x}% 0 0)`; wipe.style.left = `calc(${100 * x}% - 1px)`; }; set(.5);
    stage.addEventListener("pointermove", e => { const r = stage.getBoundingClientRect(); set(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))); });
    const follow = () => { if (!before.isConnected) return; if (Math.abs(before.currentTime - after.currentTime) > .06) before.currentTime = after.currentTime; requestAnimationFrame(follow); }; requestAnimationFrame(follow);
    stage.append(after, before, wipe, el("div", { class: "ll-tags" }, el("span", { class: "tag2" }, "Original"), el("span", { class: "tag2" }, "Edited")));
    put(bar, el("button", { class: "small fit", onclick: () => llSetView({ kind: "result", eid: v.eid }) }, "Edited only"), el("span", { class: "note m-flat" }, "Move across the picture to wipe between the original and the edit.")); }
  if (v.kind === "find" && LL.find) { const colours = llColours(); stage.append(el("img", { src: llFile("poster.jpg"), alt: "The shot's first frame" }));
    LL.find.cands.forEach((c, k) => { const on = LL.picks.has(c.i), colour = colours[k % colours.length], url = `url("${llFile(`finds/${LL.find.fid}/${c.i}.png`)}")`, mask = el("div", { class: "ll-mask" + (on ? " on" : "") });
      mask.style.background = colour; mask.style.webkitMaskImage = mask.style.maskImage = url; if (!on && LL.picks.size) mask.style.opacity = .22;
      const chip = el("button", { type: "button", class: "ll-chip" + (on ? " on" : ""), style: `background:${colour};left:${pct(c.box[0], m.w)};top:${pct(Math.max(c.box[1], 14), m.h)}`, "aria-label": "Pick part " + (k + 1), onclick: e => { e.stopPropagation(); llToggle(c.i); } }, String(k + 1));
      stage.append(mask, chip); });
    stage.addEventListener("click", e => { const r = stage.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * m.w, y = (e.clientY - r.top) / r.height * m.h;
      const hit = LL.find.cands.filter(c => x >= c.box[0] && x <= c.box[0] + c.box[2] && y >= c.box[1] && y <= c.box[1] + c.box[3]).sort((a, b) => a.area - b.area)[0]; if (hit) llToggle(hit.i); });
    put(bar, el("span", { class: "note m-flat" }, "Click the highlights or the numbers to pick what belongs to the layer."), el("button", { class: "small fit", onclick: () => { LL.find = null; llSetView({ kind: "source" }); } }, "Clear")); }
  if (v.kind === "move" && LL.move) { const o = LL.data.objects.find(x => x.id === v.oid), [bx, by, bw, bh] = o.box, cx = bx + bw / 2, cy = by + bh, mv = LL.move,
      cut = el("div", { class: "ll-cut" }, el("img", { src: llFile(`objects/${o.id}/cutout.png`), alt: o.label, draggable: "false" })), said = el("span", { class: "note m-flat" }),
      place = () => { cut.style.left = pct(cx + mv.dx - mv.scale * bw / 2, m.w); cut.style.top = pct(cy + mv.dy - mv.scale * bh, m.h); cut.style.width = pct(bw * mv.scale, m.w); cut.style.height = pct(bh * mv.scale, m.h);
        said.textContent = `moved ${mv.dx}, ${mv.dy} px · ${Math.round(mv.scale * 100)}%`; };
    let start = null;
    cut.addEventListener("pointerdown", e => { start = { x: e.clientX, y: e.clientY, dx: mv.dx, dy: mv.dy }; cut.setPointerCapture(e.pointerId); cut.classList.add("drag"); });
    cut.addEventListener("pointermove", e => { if (!start) return; const k = m.w / stage.getBoundingClientRect().width; mv.dx = Math.round(start.dx + (e.clientX - start.x) * k); mv.dy = Math.round(start.dy + (e.clientY - start.y) * k); place(); });
    cut.addEventListener("pointerup", () => { start = null; cut.classList.remove("drag"); });
    const size = el("input", { type: "range", min: SCALE_LL[0], max: SCALE_LL[1], step: .01, value: mv.scale, "aria-label": "Size of the layer", oninput: e => { mv.scale = Number(e.target.value); place(); } });
    stage.addEventListener("wheel", e => { e.preventDefault(); mv.scale = Math.min(SCALE_LL[1], Math.max(SCALE_LL[0], mv.scale * (e.deltaY < 0 ? 1.04 : 1 / 1.04))); size.value = mv.scale; place(); }, { passive: false });
    stage.append(el("img", { src: llFile("poster.jpg"), alt: "The shot's first frame" }), el("div", { class: "ll-hole", style: `left:${pct(bx, m.w)};top:${pct(by, m.h)};width:${pct(bw, m.w)};height:${pct(bh, m.h)}` }), cut); place();
    const lock = el("input", { type: "checkbox", onchange: e => { LL.lockMove = e.target.checked; } }); lock.checked = LL.lockMove;
    put(bar, el("label", { class: "ll-size" }, "Size", size), said, el("span", { style: "flex:1" }), el("label", { class: "ll-check" }, lock, "Keep untouched pixels"),
      el("button", { class: "small fit", onclick: () => llSetView({ kind: "source" }) }, "Cancel"),
      el("button", { class: "small hot fit", onclick: () => { llEdit(o, "move", { dx: mv.dx, dy: mv.dy, scale: mv.scale, lock: LL.lockMove, shadow: true }); llSetView({ kind: "source" }); } }, "Render move")); }
  return el("div", {}, stage, bar); }
// the steps of this shot that are waiting, running or failed since the panel opened: the studio's own job cards, kept fresh
function llLive() { if (!LL.live || !llHere()) { clearInterval(LL.tick); LL.tick = null; return; }
  const show = llMine().filter(j => ["queued", "running"].includes(j.status) || (["failed", "cancelled"].includes(j.status) && j.created >= LL.opened));
  LL.live.replaceChildren(...show.map(j => jobCard(j)));
  if (show.length && !LL.tick) LL.tick = setInterval(llLive, 2000); }
function llSide() { const d = LL.data, m = d.meta, input = el("input", { value: LL.q, placeholder: "potted plant, the man in white, mug…", "aria-label": "What to find", autocomplete: "off", oninput: e => { LL.q = e.target.value; } });
  const finding = LL.findJob && llMine().some(j => j.id === LL.findJob && ["queued", "running"].includes(j.status));
  const form = el("form", { class: "ll-find", onsubmit: e => { e.preventDefault(); llFind(); } }, input, el("button", { class: "small hot fit", disabled: finding }, finding ? "Finding…" : "Find"));
  const sug = (LAYERS.sug && LAYERS.sug.path === LL.path) ? LAYERS.sug : {}, offers = (sug.found || []).length ? el("div", { class: "chips ly-choices" }, sug.found.map(f => el("button", { type: "button", class: "small", disabled: finding, onclick: () => { LL.q = f.name; llFind(); llDraw(); } }, f.name))) : sug.loading ? el("div", { class: "note m-flat" }, "Looking at the shot…") : null;
  const colours = llColours(), found = LL.find ? (LL.find.cands.length ? el("div", { class: "chips" }, LL.find.cands.map((c, k) => el("button", { type: "button", class: "small" + (LL.picks.has(c.i) ? " on" : ""), onclick: () => llToggle(c.i) },
    el("i", { class: "ll-dot", style: "background:" + colours[k % colours.length] }), `${k + 1} · ${Math.round(c.score * 100)}%`))) : el("div", { class: "note m-flat" }, "Nothing found. Try other words.")) : null;
  const naming = LL.find && LL.picks.size ? el("div", { class: "ll-find" }, el("input", { value: LL.label, placeholder: "Name this layer", "aria-label": "Name of the layer", oninput: e => { LL.label = e.target.value; } }),
    el("button", { class: "small hot fit", onclick: () => { const pending = { fid: LL.find.fid, picks: [...LL.picks], label: LL.label || LL.q }; LL.find = null; LL.picks.clear(); LL.view = { kind: "source" }; document.activeElement.blur(); llDraw();
      llQueue({ op: "track", find: pending.fid, picks: pending.picks, label: pending.label }); } }, "Make layer")) : null;
  const layers = d.objects.map(o => { const shadow = el("input", { type: "checkbox", onchange: e => { if (e.target.checked) LL.noShadow.delete(o.id); else LL.noShadow.add(o.id); } }); shadow.checked = !LL.noShadow.has(o.id);
    return el("div", { class: "ll-card" + (LL.view.oid === o.id ? " on" : "") }, el("div", { class: "ll-head" }, el("b", {}, o.label), el("span", { class: "tag2" }, `${o.frames_present}/${m.n} frames`)),
      el("div", { class: "row" }, el("button", { class: "small fit", onclick: () => llSetView({ kind: "track", oid: o.id }) }, "Show"), el("button", { class: "small fit", onclick: () => llStartMove(o) }, "Move…"),
        el("button", { class: "small fit ll-del", disabled: llBusy(o.id, "delete"), onclick: () => llEdit(o, "delete", { shadow: !LL.noShadow.has(o.id), lock: true }) }, llBusy(o.id, "delete") ? "Deleting…" : "Delete from shot")),
      el("label", { class: "ll-check" }, shadow, "Include its shadow")); });
  const edits = d.edits.map(e => el("div", { class: "ll-card" + (LL.view.eid === e.id ? " on" : "") }, el("div", { class: "ll-head" }, el("b", {}, (e.op === "move" ? "Move " : "Delete ") + e.label), el("span", { class: "tag2" }, new Date(e.created * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }))),
    el("div", { class: "row" }, el("button", { class: "small fit", onclick: () => llSetView({ kind: "result", eid: e.id }) }, "Play"), el("button", { class: "small fit", onclick: () => llSetView({ kind: "compare", eid: e.id }) }, "Before / after"),
      el("button", { class: "small fit", title: "Render the same edit with a new seed", onclick: () => llQueue({ op: e.op, layer: e.object, label: e.label, dx: e.dx, dy: e.dy, scale: e.scale, shadow: e.with_shadow, lock: e.lock, seed: Math.floor(Math.random() * 1e6) }) }, "New take"))));
  LL.live = el("div", { class: "ll-jobs" });
  return el("div", { class: "ll-side" }, el("div", {}, el("label", {}, "Find"), form, offers, found, naming),
    el("div", {}, el("label", {}, "Layers"), layers.length ? layers : el("div", { class: "note m-flat" }, "Find something, pick it, and make it a layer.")),
    el("div", {}, el("label", {}, "Edits"), edits.length ? edits : el("div", { class: "note m-flat" }, "Edits you render show up here and in the Library.")), LL.live); }
// Undo: which book is open. In Live edits, the edits (or the words, before the layers are found). In Move & delete, the picks, the
// drag, and which layers and edits are listed: undoing a finished layer or edit takes it off the list and keeps its files
const llUndoKey = () => LL.mode === "live" ? (LAYERS.info ? "lllive:" + LAYERS.info.folder : "llwords:" + LL.path) : "llmove:" + LL.shot;
function llMoveState() { if (!LL.data || LL.showing) return null; return { find: LL.find, picks: [...LL.picks], label: LL.label, view: LL.view, move: LL.move, noShadow: [...LL.noShadow], lockMove: LL.lockMove,
  objects: LL.data.objects.map(x => x.id), edits: LL.data.edits.map(x => x.id) }; }
async function llMoveBack(v) { const same = (a, b) => a.join() === b.join(); LL.find = v.find; LL.picks = new Set(v.picks); LL.label = v.label; LL.move = v.move; LL.noShadow = new Set(v.noShadow); LL.lockMove = v.lockMove;
  const known = v.objects.concat(v.edits), gone = LL.view.oid && !v.objects.includes(LL.view.oid) || LL.view.eid && !v.edits.includes(LL.view.eid);
  if (same(v.objects, LL.data.objects.map(x => x.id)) && same(v.edits, LL.data.edits.map(x => x.id))) { LL.view = v.view; return llDraw(); }
  LL.showing = true; LL.view = gone ? { kind: "source" } : v.view;
  try { LL.data = await api("/api/layerlab/shots/" + LL.shot + "/shown", { ids: known }); } catch (e) { toast(e.message); } LL.showing = false; const u = v.view, ok = !(u.oid && !v.objects.includes(u.oid)) && !(u.eid && !v.edits.includes(u.eid)); LL.view = ok ? u : { kind: "source" }; llDraw(); }
function llUndoBar() { if (LL.mode === "move") return LL.shot ? undoBar(llUndoKey(), llMoveState, llMoveBack) : null;
  if (LAYERS.info) return undoBar(llUndoKey(), () => LAYERS.edits, layersUndoTo);
  return undoBar(llUndoKey(), () => LAYERS.words, v => { LAYERS.words = v; llDraw(); }); }
function llDraw() { if (!LL.root || !llHere()) return; const st = LL.state || {}, o = ACT.open;
  if (!LL_MOVE_DELETE) LL.mode = "live";
  const head = el("div", { class: "seghead" }, el("b", {}, "Layer Lab"), el("span", { class: "note", style: "margin:0" }, o ? o.path.split("/").pop() : ""), el("span", { style: "flex:1" }), o ? actChange(o) : null, el("button", { class: "small", onclick: () => { ACT.open = null; if (LAYERS.ed) LAYERS.ed.pause(); render(); } }, "Close"));
  const modes = !LL_MOVE_DELETE ? null : el("div", { class: "seg-ctl ll-modes", role: "radiogroup", "aria-label": "What to do in the shot" }, [["live", "Live edits", "Colour, hide, text, depth looks and signs, seen at once"], ["move", "Move & delete", "Take a thing out of the shot or put it somewhere else, rendered"]].map(([v, t, s]) =>
    el("button", { type: "button", role: "radio", "aria-checked": LL.mode === v ? "true" : "false", class: LL.mode === v ? "on" : "", title: s, onclick: () => { LL.mode = v; if (v !== "live" && LAYERS.ed) LAYERS.ed.pause(); llDraw(); } }, t)));
  const undo = llUndoBar(), top = el("div", { class: "ll-top" }, modes, el("span", { style: "flex:1" }), undo);
  const side = LL.root.querySelector(".ly-side"), kept = side ? side.scrollTop : 0;
  if (LL.mode === "live" && o) { LL.root.replaceChildren(head, top, layersBody(o)); const again = LL.root.querySelector(".ly-side"); if (again) again.scrollTop = kept; return; }
  if (LL.failed) return LL.root.replaceChildren(head, top, el("div", { class: "note" }, LL.failed));
  if (!LL.data) return LL.root.replaceChildren(head, top, el("div", { class: "note" }, LL.opening ? "Getting the shot ready…" : st.why || ""));
  LL.root.replaceChildren(head, top, el("div", { class: "ll-wrap" }, llStage(), llSide()),
    el("div", { class: "note" }, `Edits repaint the first and last frame, then re-render only what changes. The prompt is written by ${st.writer || "the studio"}. ${st.credit || ""}`)); llLive(); }
// a new node each time the page redraws: the page lets go of the media in every node it took down (shell.js: releaseMedia)
function layerlabPanel(o) { LL.root = el("div", { class: "seg", id: "actpanel", style: "margin-top:12px" });
  const first = LL.path !== o.path;
  // Move & delete keeps a copy of the clip of its own (llOpen); the live editor reads the clip where it is
  if (first && LL_MOVE_DELETE) llOpen(o.path); else if (first) Object.assign(LL, { path: o.path, shot: null, data: null, opening: false, failed: "" }); else if (LL.shot) llSync();
  llDraw(); if (first) setTimeout(() => { if (LL.root && LL.root.isConnected) LL.root.scrollIntoView({ block: "start" }); }, 0);  // once, when it opens: later redraws leave the page where it is
  return LL.root; }
