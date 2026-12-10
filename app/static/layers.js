"use strict";
/* Layers (app/layers.py, spark/spark_layers.py): a Library action on a clip. A few words name the things in the clip;
   SAM 3.1 finds and follows each, Depth Anything 3 measures the depth. Then everything is edited live here: each layer
   recoloured (all of it, or only its main colour), hidden (the background drawn again under it), or written on (text
   that moves with it), the depth used for fog, defocus and a warm key, and signs replaced on flat surfaces (four
   corners, followed through the clip). The preview is one video of tiles (the clip, its depth, the clean plate, one
   matte a layer) drawn by a WebGL2 shader every frame; the final is rendered on the Spark at the clip's own size by
   the same arithmetic (spark/layers_core.py), with a folder for DaVinci Resolve. Jobs: "layers", "layers-clean",
   "layers-render". */
const LAYERS = { state: null, for: null, words: [{ word: "", most: 1, new: false }], depth: "mono", info: null, edits: null, ed: null, saving: null };
const LY_TOL = 40, LY_MOST = 0.014, LY_WARM = [0.22, 0.08, -0.12];
const LY_TAPS = [[-0.613392, 0.617481], [0.170019, -0.040254], [-0.299417, 0.791925], [0.645680, 0.493210], [-0.651784, 0.717887], [0.421003, 0.027070],
  [-0.817194, -0.271096], [-0.705374, -0.668203], [0.977050, -0.108615], [0.063326, 0.142369], [0.203528, 0.214331], [-0.667531, 0.326090],
  [-0.098422, -0.295755], [-0.885922, 0.215369], [0.566637, 0.605213], [0.039766, -0.396100]];
const LY_PAINT = [["Red", "#d92020"], ["Orange", "#f07818"], ["Yellow", "#f4c518"], ["Green", "#25a244"], ["Teal", "#14a39a"], ["Blue", "#2563eb"], ["Purple", "#7c3aed"], ["Pink", "#ec4899"], ["White", "#f5f5f2"], ["Grey", "#80807d"], ["Black", "#151515"]];
const lyRGB = h => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];
// one tap of a colour; the last one opens any colour. `off`: the words of the button that takes the colour away
function lySwatches(value, set, off, label) { const now = String(value || "").toLowerCase();
  const custom = el("input", { type: "color", value: /^#[0-9a-f]{6}$/.test(now) ? now : "#808080", title: "Any colour", "aria-label": label + ": any colour", oninput: e => set(e.target.value), onchange: () => llDraw() });
  return el("div", { class: "ly-swatches", role: "group", "aria-label": label }, off ? el("button", { type: "button", class: "small ly-off" + (now ? "" : " on"), onclick: () => { set(null); llDraw(); } }, off) : null,
    LY_PAINT.map(([name, hex]) => el("button", { type: "button", class: "ly-swatch" + (now === hex ? " on" : ""), style: "background:" + hex, title: name, "aria-label": label + ": " + name, onclick: () => { set(hex); llDraw(); } })), custom); }
const LY_COLOURS = ["#f59e0b", "#3b82f6", "#22c55e", "#ec4899", "#a855f7", "#14b8a6", "#ef4444", "#eab308"];
// the main things in the clip, looked at once and offered as choices. They fill the words while none have been typed
async function layersSuggest(path, again) { if (!again && LAYERS.sug && LAYERS.sug.path === path) return; LAYERS.sug = { path, loading: true, found: [] }; if (typeof llDraw === "function") llDraw();
  try { const r = await api("/api/layers/suggest", { video: path, ...(again ? { again: true } : {}) }); if (LAYERS.sug.path !== path) return; LAYERS.sug = { path, found: r.found || [] };
    const blank = LAYERS.words.every(w => !String(w.word).trim()); if (blank && LAYERS.for === path) LAYERS.words = LAYERS.sug.found.map(f => ({ word: f.name, most: f.count, new: false })); }
  catch (e) { if (LAYERS.sug.path === path) LAYERS.sug = { path, found: [], why: e.message }; }
  llDraw(); }
const layersHas = name => LAYERS.words.findIndex(w => String(w.word).trim().toLowerCase() === name.toLowerCase());
function layersToggle(name, most) { const i = layersHas(name); if (i >= 0) { LAYERS.words.splice(i, 1); if (!LAYERS.words.length) LAYERS.words.push({ word: "", most: 1, new: false }); }
  else { const blank = LAYERS.words.findIndex(w => !String(w.word).trim()); const item = { word: name, most: most || 1, new: false }; if (blank >= 0) LAYERS.words[blank] = item; else if (LAYERS.words.length < ((LAYERS.state || {}).words_most || 8)) LAYERS.words.push(item); else return toast("At most eight layers"); }
  llDraw(); }
// what the panel offers: everything found in the shot, and anything added by hand, each one click on or off
function layersChoices() { const sug = LAYERS.sug || {}, typed = LAYERS.words.map(w => String(w.word).trim()).filter(Boolean), found = sug.found || [], names = found.map(f => f.name.toLowerCase());
  const extra = typed.filter(w => !names.includes(w.toLowerCase())).map(w => ({ name: w, count: (LAYERS.words[layersHas(w)] || {}).most || 1 })), add = el("input", { placeholder: "Add something else", "aria-label": "Add something else to find", maxlength: 60 });
  const adding = () => { const v = add.value.trim(); add.value = ""; if (v && layersHas(v) < 0) layersToggle(v, 1); };
  add.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); adding(); } });
  return el("div", {}, el("div", { class: "ll-head" }, el("label", { style: "margin:0" }, sug.loading ? "Looking at the shot…" : found.length ? "Found in this shot · click to include or leave out" : "What to separate"),
      sug.loading ? null : el("button", { type: "button", class: "small fit", title: "Look at the shot again", onclick: () => layersSuggest(LAYERS.for, true) }, "Look again")),
    sug.why ? el("div", { class: "note m-flat" }, sug.why) : null,
    el("div", { class: "chips ly-choices" }, found.concat(extra).map(f => el("button", { type: "button", class: "small" + (layersHas(f.name) >= 0 ? " on" : ""), "aria-pressed": layersHas(f.name) >= 0 ? "true" : "false", onclick: () => layersToggle(f.name, f.count) }, f.name + (f.count > 1 ? " ×" + f.count : "")))),
    el("div", { class: "ll-find", style: "margin-top:10px" }, add, el("button", { type: "button", class: "small fit", onclick: adding }, "Add"))); }
async function layersLoad() { try { LAYERS.state = await api("/api/layers"); } catch { LAYERS.state = { ready: false, why: "" }; } }
function layersDefaults(info) { return { layers: info.layers.map(() => ({ show: true, paint: null, hue: 0, sat: 1, main_only: true, text: null })),
  depth: { fog: 0, defocus: 0, focus: info.focus ?? 0.7, warm: 0, show: false, fog_color: [0.62, 0.66, 0.72] }, signs: [], plate: info.plate || "quick" }; }
async function layersOpen(path) { try { const info = await api("/api/layers/bundle?path=" + encodeURIComponent(path)); LAYERS.info = info;
  const e = info.edits && info.edits.layers && info.edits.layers.length === info.layers.length ? info.edits : layersDefaults(info);
  e.plate = info.plate; LAYERS.edits = e; if (LAYERS.ed) LAYERS.ed.dispose(); LAYERS.ed = null; llDraw(); } catch (err) { toast(err.message); } }
function layersSave() { clearTimeout(LAYERS.saving); LAYERS.saving = setTimeout(() => { if (LAYERS.info) api("/api/layers/edits", { bundle: LAYERS.info.folder, edits: LAYERS.edits }).catch(() => {}); }, 800); }

// ------------------------------------------------------------------------------------------------- the panel
// the Live edits side of Layer Lab's panel (layerlab.js draws the panel around it). It opens where the clip's last layers were left
// Undo in Live edits: what is drawn from the edits (the text and the signs on the GPU) is drawn again from what comes back
function layersUndoTo(v) { const e = LAYERS.edits, ed = LAYERS.ed; Object.assign(e, v); if (ed && ed.textChanged) { e.layers.forEach((l, i) => ed.textChanged(i, l.text && l.text.words ? layersTextPicture(l.text.words, l.text.color) : null)); ed.signsChanged(); ed.edited(); } llDraw(); }
function layersBody(o) { const st = LAYERS.state || {}, redraw = () => llDraw();
  if (LAYERS.for !== o.path) { LAYERS.for = o.path; LAYERS.info = null; LAYERS.edits = null; if (LAYERS.ed) LAYERS.ed.dispose(); LAYERS.ed = null; LAYERS.opened = null;
    const named = (LL.data ? LL.data.objects : []).slice(0, 8).map(x => ({ word: x.label, most: 1, new: false })); LAYERS.words = named.length ? named : [{ word: "", most: 1, new: false }];
    api("/api/layers/for?path=" + encodeURIComponent(o.path)).then(r => { if (r.folder && LAYERS.for === o.path) layersOpen(r.folder); else layersSuggest(o.path); }).catch(() => layersSuggest(o.path)); }
  const finished = actJob("layers"); if (finished && finished.status === "done" && finished.params.video === o.path && LAYERS.opened !== finished.id) { LAYERS.opened = finished.id; layersOpen(finished.outputs[0]); }
  const box = el("div", {});
  if (!st.ready) { put(box, el("div", { class: "note", style: "color:var(--warn)" }, st.why || "Not available on this machine.")); return box; }
  if (LAYERS.info) { put(box, layersEditor(o)); return box; }
  const rows = LAYERS.words.map((w, i) => el("div", { class: "row", style: "align-items:center" },
    el("span", { style: `width:12px;height:12px;border-radius:3px;background:${LY_COLOURS[i % 8]};flex:0 0 12px;min-width:0;display:inline-block` }),
    bind(w, "word", el("input", { maxlength: 60, placeholder: i ? "umbrella · pedestrian · the star · a red car" : "yellow raincoat · woman · Santa Claus", "aria-label": "What layer " + (i + 1) + " is" })),
    field("How many", bind(w, "most", el("input", { type: "number", min: 1, max: 16, style: "max-width:70px" }), () => { w.most = Math.max(1, Math.min(16, Math.round(Number(w.most) || 1))); })),
    el("label", { class: "ll-check", title: "Keep looking for new ones as they come into the picture (a crowd): a pass of its own, slower" },
      bind(w, "new", el("input", { type: "checkbox", style: "width:auto" })), "and newcomers"),
    LAYERS.words.length > 1 ? el("button", { class: "small", onclick: () => { LAYERS.words.splice(i, 1); redraw(); } }, "Remove") : null));
  const ready = LAYERS.words.filter(w => String(w.word).trim());
  put(box, layersChoices(),
    el("details", { class: "ly-fine", ...(LAYERS.fine ? { open: true } : {}), ontoggle: e => { LAYERS.fine = e.target.open; } }, el("summary", {}, "Fine-tune what it looks for"), ...rows,
      field("Depth", el("select", { "aria-label": "Depth", onchange: e => { LAYERS.depth = e.target.value; } }, [["mono", "Depth Anything 3"], ["off", "No depth"]].map(([v, t]) => el("option", { value: v, selected: LAYERS.depth === v }, t))))),
    el("button", { class: "hot", disabled: ACT.busy || !ready.length, onclick: () => actQueue("layers", { video: o.path, depth: LAYERS.depth,
      words: ready.map(w => ({ word: String(w.word).trim(), most: Number(w.most) || 1, new: !!w.new })) }, "layers") }, ready.length ? "Find " + ready.length + (ready.length === 1 ? " layer" : " layers") : "Find the layers"),
    actShow("layers", job => el("div", { class: "note" }, layersFound(job))),
    el("div", { class: "note" }, st.licence || ""));
  return box; }
function layersFound(job) { const line = (job.log || "").split("\n").reverse().find(l => l.includes('"action": "layers"')); if (!line) return "";
  try { const r = JSON.parse(line.slice(line.indexOf("{"))); return r.layers.map(l => `${l.word}: ${l.objects ? Math.round(l.cover * 1000) / 10 + "% of the picture" : "not found"}`).join(" · "); } catch { return ""; } }

// ------------------------------------------------------------------------------------------------- the editor
function layersEditor(o) { const info = LAYERS.info, e = LAYERS.edits;
  if (!LAYERS.ed) LAYERS.ed = layersGL(info, e);
  const ed = LAYERS.ed, st = LAYERS.state || {};
    const controls = info.layers.map((L, i) => { const l = e.layers[i], c = LY_COLOURS[i % 8];
    const slider = (label, key, min, max, step, show) => { const out = el("span", { class: "note", style: "margin:0;min-width:44px;text-align:right" }, show(l[key]));
      return el("div", { style: "display:flex;align-items:center;gap:8px;margin:2px 0" }, el("span", { class: "note", style: "margin:0;width:30px" }, label),
        el("input", { type: "range", min, max, step, value: l[key], style: "flex:1", oninput: ev => { l[key] = Number(ev.target.value); out.textContent = show(l[key]); ed.edited(); } }), out); };
    const text = l.text || {}, words = el("input", { value: text.words || "", maxlength: 40, placeholder: "Text on " + L.word, oninput: ev => { layersText(i, ev.target.value, null); } });
    return el("div", { class: "ll-card" },
      el("div", { style: "display:flex;align-items:center;gap:8px" }, el("span", { style: `width:12px;height:12px;border-radius:3px;background:${c};flex:0 0 12px;display:inline-block` }), el("b", {}, L.word),
        el("span", { class: "note", style: "margin:0" }, L.start == null ? "not found" : `${L.objects} found · on ${L.frames_seen} frames`), el("span", { style: "flex:1" }),
        el("label", { class: "ll-check" }, el("input", { type: "checkbox", checked: l.show, style: "width:auto", onchange: ev => { l.show = ev.target.checked; ed.edited(); llDraw(); } }), "show")),
      l.show ? null : el("div", { class: "row", style: "align-items:center" }, el("span", { class: "note m-flat" }, "Hidden with a quick fill, which can't see behind things that hardly move."),
        el("button", { class: "small fit", onclick: () => { LL.mode = "move"; LL.q = L.word; if (LAYERS.ed) LAYERS.ed.pause(); llDraw(); toast("Press Find, make it a layer, then Delete from shot"); } }, "Delete it cleanly…")),
      el("label", {}, "Colour"), lySwatches(l.paint, v => { l.paint = v; ed.edited(); }, "Own", "Colour of " + L.word),
      slider("hue", "hue", -180, 180, 1, v => (v > 0 ? "+" : "") + Math.round(v) + "°"), slider("sat", "sat", 0, 2, 0.01, v => v.toFixed(2)),
      el("label", { class: "ll-check", title: "Change only the points of the layer's own main colour: the coat, not the face or the buttons" },
        el("input", { type: "checkbox", checked: l.main_only, disabled: !L.hue_share, style: "width:auto", onchange: ev => { l.main_only = ev.target.checked; ed.edited(); } }),
        L.hue_share ? `only its main colour (${Math.round(L.hue)}°)` : "no main colour (a grey layer)"),
      L.place ? el("div", { class: "row", style: "align-items:center" }, words,
        el("button", { class: "small", title: "Click the picture where the text goes", onclick: () => { ed.placing = i; toast("Click the picture where the text goes"); } }, "Place")) : null,
      L.place ? layersSizer("Text size", text.scale || 1, 0.2, 4, v => { layersTextScale(i, v); }) : null,
      L.place ? lySwatches(text.color || "#c81e1e", v => layersText(i, null, v), null, "Text colour") : null); });
  const d = e.depth, dslider = (label, key, min, max, step, show) => { const out = el("span", { class: "note", style: "margin:0;min-width:44px;text-align:right" }, show(d[key]));
    return el("div", { style: "display:flex;align-items:center;gap:8px;margin:2px 0" }, el("span", { class: "note", style: "margin:0;width:62px" }, label),
      el("input", { type: "range", min, max, step, value: d[key], style: "flex:1", oninput: ev => { d[key] = Number(ev.target.value); out.textContent = show(d[key]); ed.edited(); } }), out); };
  const depthOff = info.depth === "off";
  const signs = e.signs.map((s, j) => el("div", { class: "ll-card" }, el("div", { class: "ll-head" }, el("b", {}, "Sign " + (j + 1)), el("button", { class: "small fit", onclick: () => { e.signs.splice(j, 1); ed.signsChanged(); llDraw(); } }, "Remove")),
    el("input", { value: s.words || "", maxlength: 30, placeholder: "What the sign says", "aria-label": "What the sign says", oninput: ev => layersSign(j, { words: ev.target.value }) }),
    layersSizer("Letter size", s.size || 1, 0.4, 1.8, v => layersSign(j, { size: v })),
    el("label", { style: "margin-top:8px" }, "Letters"), lySwatches(s.color || "#111111", v => layersSign(j, { color: v }), null, "Colour of the letters"),
    el("label", {}, "Background"), lySwatches(s.fill || "#f2f0e8", v => layersSign(j, { fill: v }), null, "Colour of the sign")));
  const plateNote = "Hide is a quick fill from the clip's other frames, good for trying things. For a clean removal use Delete from shot under Move & delete.";
  return el("div", {}, el("div", { class: "ll-wrap" },
      el("div", {}, ed.view, el("div", { class: "ll-bar" }, ed.play, ed.scrub, ed.counter)),
      el("div", { class: "ly-side" }, el("label", {}, "Layers · from your words"), ...controls,
        el("label", {}, "Depth" + (depthOff ? " (not measured: find the layers again with depth)" : "")),
        depthOff ? null : el("div", {}, dslider("fog", "fog", 0, 100, 1, v => Math.round(v)), dslider("defocus", "defocus", 0, 100, 1, v => Math.round(v)),
          dslider("focus", "focus", 0, 1, 0.01, v => v.toFixed(2)), dslider("key warm", "warm", 0, 100, 1, v => Math.round(v)),
          el("label", { class: "ll-check" }, el("input", { type: "checkbox", checked: d.show, style: "width:auto", onchange: ev => { d.show = ev.target.checked; ed.edited(); } }), "show depth pass")),
        el("label", {}, "Signs · four corners on a flat surface, followed through the clip"), ...signs,
        el("button", { class: "small", onclick: () => { ed.pinning = []; toast("Click the sign's four corners, clockwise from the top left, on this frame"); } }, "Add a sign"))),
    el("div", { class: "note" }, plateNote),
    el("div", { class: "row", style: "margin-top:10px" }, el("label", { class: "ll-check" }, bind(LAYERS, "resolve", el("input", { type: "checkbox", style: "width:auto" })), "and a folder for DaVinci Resolve (ProRes 4444 layers with alpha, clean plate, depth pass)"),
      el("button", { class: "hot", disabled: ACT.busy, onclick: () => actQueue("layers-render", { bundle: info.folder, edits: LAYERS.edits, resolve: !!LAYERS.resolve, instant: !!LAYERS.instant }, "layers-render") }, "Render the final")),
    // a colour swatch: the final draws the new colour again with the picture editor and Remake (layers.py, RECAST)
    (LAYERS.edits.layers || []).some(l => l && l.paint && l.show !== false) ? el("div", { class: "row note" },
      "Colour change: the final draws the new colour as real cloth with the picture editor and Remake, about 4 to 5 minutes for 5 seconds.",
      el("label", { class: "ll-check" }, bind(LAYERS, "instant", el("input", { type: "checkbox", style: "width:auto" })), "quick colour only (seconds)")) : null,
    actShow("layers-render", job => el("div", {}, el("video", { class: "main", src: file(job.outputs[0]), controls: true, style: "margin-top:8px" }),
      job.outputs.find(p => p.endsWith(".zip")) ? el("a", { href: file(job.outputs.find(p => p.endsWith(".zip"))), download: "" }, "Download the Resolve folder (.zip)") : null)),
    el("div", { class: "row" }, el("button", { class: "small", onclick: () => { LAYERS.info = null; if (LAYERS.ed) LAYERS.ed.dispose(); LAYERS.ed = null; LAYERS.for = o.path; llDraw(); } }, "Find other layers"))); }

// text drawn here once, as a picture: the final places this same picture (layers_core.Renderer)
function layersTextPicture(words, color) { const c = document.createElement("canvas"); c.width = 1024; c.height = 256; const g = c.getContext("2d");
  if (words) { let size = 200; g.font = `800 ${size}px Geist, system-ui, sans-serif`; const w = g.measureText(words).width; if (w > 960) size = Math.floor(size * 960 / w);
    g.font = `800 ${size}px Geist, system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = color; g.fillText(words, 512, 132); }
  return c; }
function layersText(i, words, color) { const e = LAYERS.edits, L = LAYERS.info.layers[i], l = e.layers[i];
  const t = l.text || { words: "", color: "#c81e1e", scale: 1, x: L.place.x, y: L.place.y, w: L.place.w, h: L.place.h, opacity: 1 };
  if (words != null) t.words = words; if (color != null) t.color = color;
  if (!t.words) { l.text = null; LAYERS.ed.textChanged(i, null); LAYERS.ed.edited(); return; }
  const c = layersTextPicture(t.words, t.color); t.png = c.toDataURL("image/png"); l.text = t; LAYERS.ed.textChanged(i, c); LAYERS.ed.edited(); }
function layersTextScale(i, k) { const t = LAYERS.edits.layers[i].text, L = LAYERS.info.layers[i]; if (!t) return; t.scale = k; t.w = L.place.w * k; t.h = L.place.h * k; LAYERS.ed.edited(); }
// bigger or smaller: − and + a step at a time, or the slider, with the size said beside it
function layersSizer(label, value, low, high, set) { const out = el("span", { class: "note m-flat ly-pct" }, Math.round(value * 100) + "%"), slide = el("input", { type: "range", min: low, max: high, step: 0.01, value, "aria-label": label }),
    to = v => { const k = Math.min(high, Math.max(low, Math.round(v * 100) / 100)); slide.value = k; out.textContent = Math.round(k * 100) + "%"; set(k); };
  slide.addEventListener("input", () => to(Number(slide.value)));
  return el("div", { class: "ly-sizer" }, el("span", { class: "note m-flat" }, label), el("button", { type: "button", class: "small", "aria-label": label + ": smaller", onclick: () => to(Number(slide.value) - 0.1) }, "−"), slide, el("button", { type: "button", class: "small", "aria-label": label + ": bigger", onclick: () => to(Number(slide.value) + 0.1) }, "+"), out); }
function layersSignPicture(s) { const c = document.createElement("canvas"); c.width = 512; c.height = 256; const g = c.getContext("2d");
  g.fillStyle = s.fill || "#f2f0e8"; g.fillRect(0, 0, 512, 256); if (s.words) { let size = Math.min(240, 150 * (s.size || 1)); g.font = `800 ${size}px Geist, system-ui, sans-serif`;
    const w = g.measureText(s.words).width; if (w > 470) size = Math.floor(size * 470 / w); g.font = `800 ${size}px Geist, system-ui, sans-serif`;
    g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = s.color || "#111111"; g.fillText(s.words, 256, 134); } return c; }
function layersSign(j, change) { const s = LAYERS.edits.signs[j]; Object.assign(s, change); s.png = layersSignPicture(s).toDataURL("image/png"); LAYERS.ed.signsChanged(); }
async function layersPin(corners, frame) { try { const r = await api("/api/layers/pin", { bundle: LAYERS.info.folder, frame, corners });
  const s = { words: "", color: "#111111", fill: "#f2f0e8", opacity: 1, frame, corners: r.corners }; s.png = layersSignPicture(s).toDataURL("image/png");
  LAYERS.edits.signs.push(s); LAYERS.ed.signsChanged(); llDraw(); toast("Sign followed through the clip: say what it says"); } catch (err) { toast(err.message); } }

// a 3x3 homography taking four points to the unit square (row-major), the same as OpenCV's getPerspectiveTransform
function layersHomography(q) { const dst = [[0, 0], [1, 0], [1, 1], [0, 1]], A = [], b = [];
  for (let k = 0; k < 4; k++) { const [x, y] = q[k], [u, v] = dst[k]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u); A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v); }
  for (let c = 0; c < 8; c++) { let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
  const h = b.map((v, i) => v / A[i][i]); return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]; }

// layers_core.py's MATERIAL_L_WEIGHT, MATERIAL_NEAR, MATERIAL_FAR, PAINT_LIGHT and PAINT_TEXTURE, as GLSL numbers
const LY_MAT = ["0.5", "7.0", "15.0", "0.55", "0.6"];
const LY_VERT = `#version 300 es
in vec2 p; out vec2 vUV; void main() { vUV = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); gl_Position = vec4(p, 0.0, 1.0); }`;
const LY_COMMON = `#version 300 es
precision highp float;
in vec2 vUV; out vec4 o;
uniform sampler2D uAtlas; uniform vec2 uGrid, uTexel;
vec3 tile(int k, vec2 uv) { vec2 cr = vec2(float(k % int(uGrid.x)), float(k / int(uGrid.x)));
  return texture(uAtlas, (cr + clamp(uv, uTexel, 1.0 - uTexel)) / uGrid).rgb; }
`;
const LY_COMPOSITE = LY_COMMON + `
uniform sampler2D uText, uSign; uniform vec2 uSize; uniform int uL, uSigns;
uniform vec4 uPaint[8], uMat[8]; uniform float uPaintTile[8],  uShow[8], uHue[8], uSat[8], uMain[8], uTextOn[8], uLight[8], uTextA[8], uSignA[4];
uniform vec4 uFollow[8], uPlace[8]; uniform mat3 uSignH[4];
vec3 rgb2hsv(vec3 c) { float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b)), d = mx - mn, h = 0.0;
  if (d > 1e-6) { if (mx == c.r) h = mod((c.g - c.b) / d, 6.0); else if (mx == c.g) h = (c.b - c.r) / d + 2.0; else h = (c.r - c.g) / d + 4.0; h *= 60.0; }
  return vec3(h, mx > 1e-6 ? d / mx : 0.0, mx); }
// Lab (D65), the same formulas as layers_core.py's torch_lab and torch_rgb: a swatch recolours the layer's material
vec3 lab(vec3 c) { vec3 l = mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, step(c, vec3(0.04045)));
  vec3 x = mat3(0.4124564, 0.2126729, 0.0193339, 0.3575761, 0.7151522, 0.1191920, 0.1804375, 0.0721750, 0.9503041) * l / vec3(0.95047, 1.0, 1.08883);
  vec3 f = mix(7.787 * x + 16.0 / 116.0, pow(max(x, vec3(1e-9)), vec3(1.0 / 3.0)), step(vec3(0.008856), x));
  return vec3(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z)); }
vec3 rgbOfLab(vec3 v) { float fy = (v.x + 16.0) / 116.0; vec3 f = vec3(fy + v.y / 500.0, fy, fy - v.z / 200.0);
  vec3 x = mix((f - 16.0 / 116.0) / 7.787, f * f * f, step(vec3(0.008856), f * f * f)) * vec3(0.95047, 1.0, 1.08883);
  vec3 l = max(mat3(3.2404542, -0.9692660, 0.0556434, -1.5371385, 1.8760108, -0.2040259, -0.4985314, 0.0415560, 1.0572252) * x, 0.0);
  return clamp(mix(1.055 * pow(max(l, vec3(1e-9)), vec3(1.0 / 2.4)) - 0.055, 12.92 * l, step(l, vec3(0.0031308))), 0.0, 1.0); }
vec3 hsv2rgb(vec3 c) { vec3 k = mod(vec3(5.0, 3.0, 1.0) + c.x / 60.0, 6.0); return c.z - c.z * c.y * max(min(min(k, 4.0 - k), 1.0), 0.0); }
void main() {
  vec3 c = tile(0, vUV), plate = tile(2, vUV); vec2 px = vUV * uSize; float keep = 0.0;
  for (int i = 0; i < 8; i++) { if (i >= uL) break; if (uShow[i] > 0.5) keep = max(keep, tile(3 + i, vUV).r); }
  for (int i = 0; i < 8; i++) { if (i >= uL) break; float a = tile(3 + i, vUV).r;
    if (uShow[i] < 0.5) { c = mix(c, plate, a * (1.0 - keep)); continue; }
    if (uPaint[i].a > 0.5 && uMat[i].a > 0.5) { vec3 v = lab(c), w = lab(uPaint[i].rgb), m = uMat[i].xyz;
      float d = length(vec3((v.x - m.x) * ${LY_MAT[0]}, v.y - m.y, v.z - m.z)), on = 1.0 - smoothstep(${LY_MAT[1]}, ${LY_MAT[2]}, d);
      float L = clamp(v.x + (w.x - m.x) * ${LY_MAT[3]}, 0.0, 100.0), keep = smoothstep(2.0, 16.0, L) * (1.0 - smoothstep(90.0, 99.0, L));
      keep *= clamp(L / max(w.x, 1.0), 0.3, 1.0);
      float pa = uPaintTile[i] >= 0.0 ? tile(int(uPaintTile[i]), vUV).r : a;  // a person: without hair, face and hands
      c = mix(c, rgbOfLab(vec3(L, w.yz * keep + (v.yz - m.yz) * ${LY_MAT[4]})), pa * on); }
    else if (uPaint[i].a > 0.5) { float r = dot(c, vec3(0.299, 0.587, 0.114)) / max(uLight[i], 0.05);
      c = mix(c, clamp(uPaint[i].rgb * clamp(r, 0.0, 1.6), 0.0, 1.0), a * (1.0 - smoothstep(2.2, 3.5, r))); }
    if (uHue[i] != 0.0 || uSat[i] != 1.0) { vec3 hsv = rgb2hsv(c); float w = a;
      if (uMain[i] >= 0.0) { float d = abs(hsv.x - uMain[i]); d = min(d, 360.0 - d); w *= (1.0 - smoothstep(${LY_TOL * 0.5}.0, ${LY_TOL}.0, d)) * smoothstep(0.06, 0.18, hsv.y); }
      vec3 n = hsv2rgb(vec3(mod(hsv.x + uHue[i], 360.0), clamp(hsv.y * uSat[i], 0.0, 1.0), hsv.z)); c = mix(c, n, w); }
    if (uTextOn[i] > 0.5) { vec4 f = uFollow[i]; vec2 q0 = px - f.zw; float k = f.x * f.x + f.y * f.y;
      vec2 q = vec2(f.x * q0.x + f.y * q0.y, -f.y * q0.x + f.x * q0.y) / k; vec2 t = (q - uPlace[i].xy) / uPlace[i].zw + 0.5;
      if (t.x >= 0.0 && t.y >= 0.0 && t.x <= 1.0 && t.y <= 1.0) { vec4 s = texture(uText, vec2(t.x, (float(i) + t.y) / 8.0));
        float sh = clamp(dot(c, vec3(0.299, 0.587, 0.114)) / max(uLight[i], 0.05), 0.35, 1.5); c = mix(c, s.rgb * sh, s.a * a * uTextA[i]); } } }
  for (int j = 0; j < 4; j++) { if (j >= uSigns) break; vec3 h = uSignH[j] * vec3(px, 1.0); vec2 t = h.xy / h.z;
    if (t.x >= 0.0 && t.y >= 0.0 && t.x <= 1.0 && t.y <= 1.0) { vec4 s = texture(uSign, vec2(t.x, (float(j) + t.y) / 4.0)); c = mix(c, s.rgb, s.a * uSignA[j]); } }
  o = vec4(c, 1.0); }`;
const LY_DEPTH = LY_COMMON + `
uniform sampler2D uComp; uniform float uFog, uDef, uFocus, uWarm, uShowDepth, uAspect; uniform vec3 uFogC;
const vec2 TAPS[16] = vec2[16](${LY_TAPS.map(([x, y]) => `vec2(${x}, ${y})`).join(", ")});
vec3 comp(vec2 uv) { return texture(uComp, vec2(clamp(uv.x, 0.0, 1.0), 1.0 - clamp(uv.y, 0.0, 1.0))).rgb; }
float near(vec2 uv) { return tile(1, uv).r; }
void main() { float n = near(vUV); if (uShowDepth > 0.5) { o = vec4(vec3(n), 1.0); return; }
  vec3 c = comp(vUV);
  if (uDef > 0.0) { float coc = clamp(abs(n - uFocus) * 2.5, 0.0, 1.0), r = uDef * ${LY_MOST} * coc; vec3 total = c; float weight = 1.0;
    for (int i = 0; i < 16; i++) { vec2 uv = vUV + vec2(TAPS[i].x * r, TAPS[i].y * r * uAspect); vec2 cu = clamp(uv, 0.0, 1.0);
      float tc = clamp(abs(near(cu) - uFocus) * 2.5, 0.0, 1.0); float w = clamp(tc * uDef * ${LY_MOST} / (length(TAPS[i]) * r + 1e-4), 0.0, 1.0);
      total += comp(cu) * w; weight += w; }
    c = total / weight; }
  if (uFog > 0.0) c = mix(c, uFogC, uFog * 0.9 * pow(clamp(1.0 - n, 0.0, 1.0), 1.5));
  if (uWarm > 0.0) { float k = uWarm * pow(clamp(n, 0.0, 1.0), 1.2); c = c * (1.0 + k * vec3(${LY_WARM.join(", ")})) + k * 0.03; }
  o = vec4(clamp(c, 0.0, 1.0), 1.0); }`;

// the live view: the atlas video drawn through the two passes every frame the video shows, and again on every edit
function layersGL(info, edits) {
  const [tw, th] = info.atlas.tile, [W, H] = info.size, fps = info.fps || 24;
  const canvas = el("canvas", { width: tw, height: th, style: "width:100%;border-radius:var(--r2);background:#000;cursor:crosshair;display:block" });
  const video = el("video", { src: file(info.atlas.path) + "?v=" + Date.now(), muted: true, loop: true, playsinline: true, crossorigin: "anonymous", preload: "auto", style: "display:none" });
  const counter = el("span", { class: "note", class: "fit", style: "margin:0;font-family:var(--mono, monospace);color:var(--dim);font-size:13px" }, ""), stats = el("div", { class: "note", style: "font-family:var(--mono, monospace)" }, "");
  const scrub = el("input", { type: "range", min: 0, max: info.frames - 1, step: 1, value: 0, style: "flex:1" });
  const play = el("button", { class: "small fit" }, "Pause"); document.body.append(video);
  const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true });
  const ed = { view: el("div", {}, canvas), play, scrub, counter, stats, placing: null, pinning: null, frame: 0, editAt: 0, dead: false };
  if (!gl) { video.remove(); ed.view = el("div", { class: "note", style: "color:var(--warn)" }, "This browser has no WebGL2: the editor needs it (Chrome, Safari 15+, Firefox)."); ed.dispose = ed.pause = ed.edited = ed.textChanged = ed.signsChanged = () => {}; return ed; }
  const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const program = src => { const p = gl.createProgram(); gl.attachShader(p, shader(gl.VERTEX_SHADER, LY_VERT)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, src)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p; };
  const P1 = program(LY_COMPOSITE), P2 = program(LY_DEPTH);
  const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const texture = (w, h) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    if (w) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); return t; };
  const atlas = texture(), comp = texture(tw, th), textTex = texture(1024, 2048), signTex = texture(512, 1024);
  const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, comp, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const blank = (w, h) => new Uint8Array(w * h * 4);
  ed.textChanged = (i, c) => { gl.bindTexture(gl.TEXTURE_2D, textTex); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    if (c) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, i * 256, gl.RGBA, gl.UNSIGNED_BYTE, c); else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, i * 256, 1024, 256, gl.RGBA, gl.UNSIGNED_BYTE, blank(1024, 256)); };
  ed.signsChanged = () => { gl.bindTexture(gl.TEXTURE_2D, signTex); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    edits.signs.slice(0, 4).forEach((s, j) => gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, j * 256, gl.RGBA, gl.UNSIGNED_BYTE, layersSignPicture(s))); ed.edited(); };
  edits.layers.forEach((l, i) => { if (l.text && l.text.words) ed.textChanged(i, layersTextPicture(l.text.words, l.text.color)); });
  edits.signs.slice(0, 4).forEach((s, j) => { gl.bindTexture(gl.TEXTURE_2D, signTex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, j * 256, gl.RGBA, gl.UNSIGNED_BYTE, layersSignPicture(s)); });
  const loc = (p, n) => gl.getUniformLocation(p, n);
  const common = p => { gl.useProgram(p); gl.bindBuffer(gl.ARRAY_BUFFER, quad); const a = gl.getAttribLocation(p, "p"); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, atlas); gl.uniform1i(loc(p, "uAtlas"), 0);
    gl.uniform2f(loc(p, "uGrid"), info.atlas.cols, info.atlas.rows); gl.uniform2f(loc(p, "uTexel"), 0.5 / tw, 0.5 / th); };
  let haveFrame = false;
  const draw = () => { if (ed.dead || !haveFrame) return; const t0 = performance.now(), f = ed.frame, L = Math.min(8, info.layers.length);
    gl.viewport(0, 0, tw, th);
    // pass 1: the layers
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); common(P1);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, textTex); gl.uniform1i(loc(P1, "uText"), 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, signTex); gl.uniform1i(loc(P1, "uSign"), 2);
    gl.uniform2f(loc(P1, "uSize"), W, H); gl.uniform1i(loc(P1, "uL"), L);
    const arr = fn => new Float32Array(8).map((_, i) => i < L ? fn(edits.layers[i], info.layers[i], i) : 0);
    gl.uniform1fv(loc(P1, "uShow"), arr(l => l.show ? 1 : 0)); gl.uniform1fv(loc(P1, "uHue"), arr(l => l.hue)); gl.uniform1fv(loc(P1, "uSat"), arr(l => l.sat));
    gl.uniform1fv(loc(P1, "uMain"), arr((l, I) => l.main_only && I.hue_share ? I.hue : -1));
    gl.uniform1fv(loc(P1, "uTextOn"), arr(l => l.text && l.text.words ? 1 : 0)); gl.uniform1fv(loc(P1, "uTextA"), arr(l => l.text ? (l.text.opacity ?? 1) : 0));
    gl.uniform1fv(loc(P1, "uLight"), arr((l, I) => I.light[f] ?? 0.5));
    const v4 = fn => { const out = new Float32Array(32); for (let i = 0; i < L; i++) out.set(fn(edits.layers[i], info.layers[i]), i * 4); return out; };
    gl.uniform4fv(loc(P1, "uFollow"), v4((l, I) => I.follow[f] || [1, 0, 0, 0]));
    gl.uniform4fv(loc(P1, "uPlace"), v4(l => l.text ? [l.text.x, l.text.y, l.text.w, l.text.h] : [0, 0, 1, 1]));
    gl.uniform4fv(loc(P1, "uPaint"), v4(l => l.paint ? [...lyRGB(l.paint), 1] : [0, 0, 0, 0]));
    gl.uniform1fv(loc(P1, "uPaintTile"), arr((l, I) => I.paint_tile ?? -1));
    gl.uniform4fv(loc(P1, "uMat"), v4((l, I) => I.material ? [I.material[0], I.material[1], I.material[2], 1] : [0, 0, 0, 0]));
    const S = Math.min(4, edits.signs.length), hs = new Float32Array(36), sa = new Float32Array(4);
    for (let j = 0; j < S; j++) { const q = edits.signs[j].corners[f], h = layersHomography(q); hs.set([h[0], h[3], h[6], h[1], h[4], h[7], h[2], h[5], h[8]], j * 9); sa[j] = edits.signs[j].opacity ?? 1; }
    gl.uniform1i(loc(P1, "uSigns"), S); gl.uniformMatrix3fv(loc(P1, "uSignH"), false, hs); gl.uniform1fv(loc(P1, "uSignA"), sa);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // pass 2: the depth
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); common(P2); const d = edits.depth;
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, comp); gl.uniform1i(loc(P2, "uComp"), 1);
    gl.uniform1f(loc(P2, "uFog"), (d.fog || 0) / 100); gl.uniform1f(loc(P2, "uDef"), (d.defocus || 0) / 100); gl.uniform1f(loc(P2, "uFocus"), d.focus ?? 0.7);
    gl.uniform1f(loc(P2, "uWarm"), (d.warm || 0) / 100); gl.uniform1f(loc(P2, "uShowDepth"), d.show ? 1 : 0); gl.uniform1f(loc(P2, "uAspect"), W / H);
    gl.uniform3fv(loc(P2, "uFogC"), d.fog_color || [0.62, 0.66, 0.72]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // after an edit the GPU is waited for, so the time shown is the whole edit until the pixels are drawn
    if (ed.editAt) gl.finish();
    const t1 = performance.now();
    if (ed.editAt) { ed.lastEdit = t1 - ed.editAt; ed.editAt = 0; }
    stats.textContent = `edit → screen ${ed.lastEdit != null ? ed.lastEdit.toFixed(1) : "–"} ms · draw ${(t1 - t0).toFixed(1)} ms`;
    counter.textContent = `F ${String(f).padStart(3, "0")} / ${info.frames} · ${fps} fps`; };
  const upload = () => { gl.bindTexture(gl.TEXTURE_2D, atlas); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; };
  const onFrame = (now, meta) => { if (ed.dead) return; ed.frame = Math.min(info.frames - 1, Math.floor((meta ? meta.mediaTime : video.currentTime) * fps + 1e-3));
    scrub.value = ed.frame; upload(); draw(); if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame); };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame); else { const loop = () => { if (ed.dead) return; if (!video.paused) onFrame(); requestAnimationFrame(loop); }; requestAnimationFrame(loop); }
  video.addEventListener("loadeddata", () => { upload(); draw(); video.play().catch(() => { play.textContent = "Play"; }); });
  video.addEventListener("seeked", () => { ed.frame = Math.min(info.frames - 1, Math.floor(video.currentTime * fps + 1e-3)); upload(); draw(); });
  play.onclick = () => { if (video.paused) { video.play(); play.textContent = "Pause"; } else { video.pause(); play.textContent = "Play"; } };
  scrub.oninput = () => { video.pause(); play.textContent = "Play"; video.currentTime = (Number(scrub.value) + 0.5) / fps; };
  // an edit is drawn at once on the frame on screen: the time it takes is what "edit → screen" shows
  ed.edited = () => { ed.editAt = performance.now(); draw(); layersSave(); };
  ed.pause = () => video.pause();
  ed.dispose = () => { ed.dead = true; video.pause(); video.removeAttribute("src"); video.load(); video.remove(); const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext(); };
  // clicks on the picture: place a layer's text (where it lands on the layer's own first frame), or a sign's corners
  canvas.addEventListener("click", ev => { const r = canvas.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * W, y = (ev.clientY - r.top) / r.height * H;
    if (ed.placing != null) { const i = ed.placing, l = edits.layers[i], [a, b, tx, ty] = info.layers[i].follow[ed.frame] || [1, 0, 0, 0], k = a * a + b * b, px = x - tx, py = y - ty;
      if (!l.text) layersText(i, info.layers[i].word.toUpperCase(), null);
      l.text.x = (a * px + b * py) / k; l.text.y = (-b * px + a * py) / k; ed.placing = null; ed.edited(); return; }
    if (ed.pinning) { ed.pinning.push([x, y]); if (ed.pinning.length === 4) { const q = ed.pinning; ed.pinning = null; video.pause(); play.textContent = "Play"; layersPin(q, ed.frame); }
      else toast(["", "Top right next", "Bottom right next", "Bottom left last"][ed.pinning.length]); } });
  return ed; }
