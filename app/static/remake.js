"use strict";
/* Remake (app/remake.py): a Library action on a clip. Viggle Remake re-shoots a part of the clip on MiniMax H3: the
   camera, the motion, the timing and the clip's own sound stay; what the painted pictures and the prompt say changes.
   swap recasts the people, edit changes things (an object gone or replaced, the setting, the weather, the light). It
   opens in the Library's action panel (actions.js: actOpen, ACT.open, actQueue, actShow) and queues one job of kind
   "remake". Weights: int8 (Viggle's merged file, the default) or bf16 (MiniMax H3's fl2va with the mode's LoRA); a hub
   LoRA on the job needs bf16, so choosing one switches to it. Credit: Viggle Remake by Viggle AI. */
const REMAKE = { state: null, lib: null, picking: null, length: null, for: null, writing: false, describing: false,
  f: { mode: "swap", start: 0, frames: 0, size: "480", weights: "int8", pictures: [], change: "", keep: "", happens: "", prompt: "", loras: [], seed: 0 } };
async function remakeLoad() { try { REMAKE.state = await api("/api/remake"); } catch { REMAKE.state = { ready: false, why: "" }; } }
function remakeButtons(m) { if (m.kind !== "video") return [];
  if (!REMAKE.state) { REMAKE.state = { ready: false, why: "" }; remakeLoad().then(() => { if (tab === "Library") render(); }); }
  return [el("button", { class: "small", title: REMAKE.state.ready ? "Re-shoot a part of this clip: recast the people, or change things in it. The camera, the motion and the sound stay"
    : REMAKE.state.why || "Remake", onclick: () => actOpen("remake", m.path) }, "Remake")]; }
// the frame counts the model takes (17n + 5, 90 to 345) that fit from `start` to the clip's end
const remakeCounts = (length, start) => { const out = []; for (let n = 90; n <= 345; n += 17) if (length == null || (n / 24) <= (length - start) + 0.05) out.push(n); return out; };
const remakeMinutes = (f, st) => { const s = ((st.estimates || {})[f.size] || {})[String(f.frames)]; if (!s) return "";
  const t = s * (remakeWeights(f) === "bf16" ? (st.bf16_factor || 1.1) : 1); return "about " + Math.max(1, Math.round(t / 60)) + " min on a DGX Spark"; };
// a hub LoRA needs bf16 (the int8 file carries Viggle's LoRA and takes no other)
const remakeWeights = f => f.loras.length ? "bf16" : f.weights;
const remakeVideoLoras = () => (typeof LORAS !== "undefined" ? LORAS : []).filter(r => r.usable && (r.target || "video") === "video" && !["action", "unsupported"].includes(r.status));
function remakeAddPicture(path, pin) { const f = REMAKE.f; if (f.pictures.length >= ((REMAKE.state || {}).pictures_most || 4)) return toast("At most four painted pictures");
  f.pictures.push({ path, pin: pin == null ? "" : pin }); REMAKE.picking = null; render(); }
async function remakeTakeFrame(o) { const f = REMAKE.f, at = Number(f.start) + Number(REMAKE.grab || 0) / 24;
  try { const r = await api("/api/frame", { path: o.path, at }); remakeAddPicture(r.path, Number(REMAKE.grab || 0)); toast("Frame " + (REMAKE.grab || 0) + " taken: paint it (Paint), then the result is used"); }
  catch (e) { toast(e.message); } }
// Paint: the picture model repaints a taken frame from the words of "What it becomes" (an Edit job, picture_edit.py)
function remakePaint(i) { const f = REMAKE.f, p = f.pictures[i], words = String(f.change).trim();
  if (!words) return toast(f.mode === "swap" ? "Say who the person becomes first" : "Say what changes first");
  // a pinned picture sets the result's composition at its frame: the framing, the camera distance and the pose must stay the frame's own
  const prompt = f.mode === "swap" ? "Replace the person completely with " + words + ", in exactly the same pose, position and size in frame, at exactly the same camera distance and framing (a close-up stays a close-up). Only one person in the picture. Everything else in the picture stays exactly as it is."
    : "Keep the picture exactly as it is, with exactly the same framing and camera distance and every person in the same pose, and change only this: " + words + ".";
  actQueue("edit", { image: p.path, prompt, seed: Number(f.seed) || 0 }, "remake-paint-" + i); }
function remakePanel(o) { const f = REMAKE.f, st = REMAKE.state || {}, redraw = () => render();
  if (REMAKE.for !== o.path) { REMAKE.for = o.path; REMAKE.length = null; f.start = 0; f.frames = 0; f.pictures = []; f.prompt = ""; }
  if (typeof LORAS !== "undefined" && !LORAS.length && typeof loadLoras === "function" && !REMAKE.lorasAsked) { REMAKE.lorasAsked = true; loadLoras().then(redraw); }
  const box = el("div", { class: "seg", id: "actpanel", style: "margin-top:12px" },
    el("div", { class: "seghead" }, el("b", {}, "Remake"), el("span", { class: "note", style: "margin:0" }, o.path.split("/").pop()), el("span", { style: "flex:1" }),
      el("button", { class: "small", onclick: () => { ACT.open = null; render(); } }, "Close")));
  if (!st.ready) { put(box, el("div", { class: "note", style: "color:var(--warn)" }, st.why || "Not available on this machine.")); return box; }
  const clip = media(o.path, { style: "width:260px;border-radius:var(--r2)" });
  if (clip.addEventListener) clip.addEventListener("loadedmetadata", () => { if (!REMAKE.length && clip.duration) { REMAKE.length = clip.duration; render(); } });
  const counts = remakeCounts(REMAKE.length, Number(f.start) || 0);
  if (!counts.includes(Number(f.frames))) f.frames = counts.length ? (counts.includes(124) ? 124 : counts[counts.length - 1]) : 0;
  const seg = (label, value, options, set) => el("div", { class: "seg-ctl", role: "radiogroup", "aria-label": label }, options.map(([v, t, s]) =>
    el("button", { type: "button", role: "radio", "aria-checked": value === v ? "true" : "false", class: value === v ? "on" : "", title: s || "", onclick: () => { set(v); redraw(); } }, t)));
  const up = el("input", { type: "file", accept: ".png,.jpg,.jpeg,.webp", "aria-label": "Upload a painted picture", onchange: async () => { if (!up.files[0]) return; const data = new FormData(); data.append("file", up.files[0]);
    try { const r = await (await fetch("/api/upload", { method: "POST", body: data })).json(); if (!r.path) throw new Error(r.error || "upload failed"); remakeAddPicture(r.path); } catch (e) { toast(e.message); } } });
  const pick = el("button", { class: "fit", onclick: () => { REMAKE.picking = REMAKE.picking ? null : "lib"; if (REMAKE.picking) api("/api/library").then(list => { REMAKE.lib = list; render(); }).catch(() => {}); render(); } }, REMAKE.picking ? "Close the Library" : "Pick from the Library");
  const stills = (REMAKE.lib || []).filter(m => m.kind === "image").slice(0, 24);
  const grab = el("input", { type: "number", min: 0, max: Math.max(0, Number(f.frames) - 1), step: 1, value: REMAKE.grab || 0, style: "max-width:90px", "aria-label": "The frame of the part to take",
    oninput: e => { REMAKE.grab = Math.max(0, Math.min(Number(f.frames) - 1, Math.round(Number(e.target.value) || 0))); } });
  const pictures = f.pictures.map((p, i) => el("div", { class: "row", style: "align-items:center" },
    media(p.path, { style: "max-width:150px;border-radius:var(--r2)" }),
    el("div", {}, field("Pinned at frame", el("input", { type: "number", min: 0, max: Math.max(0, Number(f.frames) - 1), value: p.pin, placeholder: "not pinned", style: "max-width:110px",
      "aria-label": "The frame of the part this picture was painted from", oninput: e => { p.pin = e.target.value === "" ? "" : Math.round(Number(e.target.value)); } })),
      el("div", { class: "row" }, el("button", { class: "small", disabled: ACT.busy, title: "Repaint this frame with the picture model, from What it becomes", onclick: () => remakePaint(i) }, "Paint"),
        el("button", { class: "small", onclick: () => { f.pictures.splice(i, 1); redraw(); } }, "Remove"))),
    actShow("remake-paint-" + i, job => el("button", { class: "small hot", onclick: () => { p.path = job.outputs[0]; delete ACT.jobs["remake-paint-" + i]; redraw(); } }, "Use the painted frame"))));
  const hub = remakeVideoLoras();
  const loraPick = el("select", { "aria-label": "Add a LoRA from the hub", onchange: e => { const id = e.target.value; if (!id) return; const r = hub.find(x => x.id === id);
    if (!f.loras.some(x => x.id === id)) f.loras.push({ id, strength: (r && r.strength) || 1, style: Object.keys((r && r.styles) || {})[0] || "" }); e.target.value = ""; redraw(); } },
    el("option", { value: "" }, hub.length ? "Add a LoRA from the hub…" : "No clip LoRAs installed"), hub.map(r => el("option", { value: r.id }, r.name)));
  const prompt = bind(f, "prompt", el("textarea", { rows: 8, placeholder: "MiniMax H3's six sections (subject_definitions … non_diegetic_music). Leave it empty and the studio writes a plain one from What it becomes." }));
  const write = el("button", { class: "small", disabled: REMAKE.writing, onclick: async () => { if (!String(f.change).trim()) return toast("Say what the part becomes first");
    REMAKE.writing = true; redraw();
    try { const pins = f.pictures.map(p => p.pin).filter(p => p !== ""); const r = await api("/api/remake/prompt", { mode: f.mode, video: o.path, start: Number(f.start) || 0, frames: Number(f.frames), pictures: Math.max(1, f.pictures.length),
      pins: pins.length === f.pictures.length && pins.length ? pins.map(Number) : null, change: f.change, keep: f.keep, happens: f.happens }); f.prompt = r.prompt;
      if (r.speech && r.speech.length) toast("Heard: " + r.speech.map(s => "“" + s.text + "”").join(" ")); } catch (e) { toast(e.message); }
    REMAKE.writing = false; redraw(); } }, REMAKE.writing ? "Writing…" : "Write the prompt");
  const weights = remakeWeights(f), bf16Off = !!st.bf16_why;
  put(box, el("div", { class: "row", style: "align-items:flex-start" }, el("div", { style: "flex:0 0 260px" }, clip),
    el("div", {}, el("div", { class: "note", style: "margin-top:0" }, "Re-shoots a part of this clip with Viggle Remake. The camera, the motion, the timing and the clip’s own sound stay; what your painted pictures and the prompt say changes. A painted picture is a frame of the clip repainted to show the result: take a frame, press Paint, and pin it at its frame so the result passes through it."),
      field("Mode", seg("Mode", f.mode, [["swap", "Recast people", "The people become other characters: an invented person, an animal, a mascot"],
        ["edit", "Change things", "An object removed or replaced, the setting, the weather or the light changed; the people stay"]], v => { f.mode = v; })),
      el("div", { class: "row" }, field("Part starts at (s)", el("input", { type: "number", min: 0, step: 0.1, value: f.start, style: "max-width:110px", "aria-label": "Where the part starts, in seconds",
        oninput: e => { f.start = Math.max(0, Number(e.target.value) || 0); } , onchange: redraw })),
        field("Part length", el("select", { "aria-label": "How many frames the part has", onchange: e => { f.frames = Number(e.target.value); redraw(); } },
          counts.length ? counts.map(n => el("option", { value: n, selected: n === Number(f.frames) }, n + " frames · " + (n / 24).toFixed(2) + " s")) : el("option", { value: "" }, "the clip is shorter than 3.75 s")))),
      field(f.mode === "swap" ? "Who the person becomes" : "What changes", bind(f, "change", el("input", { maxlength: 600,
        placeholder: f.mode === "swap" ? "a tall woman in her sixties with silver braids, a teal fisherman sweater and red rubber boots" : "a heavy snowfall, snow on the pier and the boats; the lifebuoy on the left post is gone" }))),
      field("What stays (optional)", bind(f, "keep", el("input", { maxlength: 400, placeholder: "the pier, the boats and the sea" }))),
      field("What happens (optional, with times)", el("div", {}, bind(f, "happens", el("textarea", { rows: 2, maxlength: 800,
        placeholder: "walks toward the camera, waves from 0.6 s to 2.6 s, swings an arm out at 3.3 s, then talks to the camera in a close-up" })),
        el("div", { class: "row" }, el("button", { class: "small", disabled: REMAKE.describing, onclick: async () => { REMAKE.describing = true; redraw();
          try { const r = await api("/api/remake/describe", { video: o.path, start: Number(f.start) || 0, frames: Number(f.frames) }); f.happens = r.happens; } catch (e) { toast(e.message, 6000); }
          REMAKE.describing = false; redraw(); } }, REMAKE.describing ? "Looking…" : "Describe it"),
          el("span", { class: "note", style: "margin:0" }, "Name every wave, turn and line: the model follows what the prompt names. Describe it asks the local vision model.")))),
      field("Painted pictures (one to four)", el("div", {}, ...pictures,
        el("div", { class: "row", style: "align-items:center" }, el("span", { class: "note", style: "margin:0" }, "Take frame"), grab, el("button", { class: "small", onclick: () => remakeTakeFrame(o) }, "Take"),
          el("div", { class: "fit" }, up), pick))),
      REMAKE.picking ? (stills.length ? el("div", { class: "grid", style: "margin-top:10px" }, stills.map(m => el("div", { class: "tile", style: "cursor:pointer", title: m.path, onclick: () => remakeAddPicture(m.path) }, media(m.path))))
        : el("div", { class: "note" }, REMAKE.lib ? "No pictures in the Library yet: take a frame or upload one." : "Reading the Library…")) : null,
      field("Prompt", el("div", {}, prompt, el("div", { class: "row" }, write, el("span", { class: "note", style: "margin:0" }, "Write it as the target video, not as an instruction. Its timestamps must fit the part's length.")))),
      field("Size", el("div", { class: "row", style: "align-items:center" }, seg("Size", f.size, [["480", "480p", "832x480"], ["736", "736p", "1280x736"], ["768", "Sharp", "1376x768, the studio's Sharp"]], v => { f.size = v; }),
        el("span", { class: "note", style: "margin:0" }, remakeMinutes(f, st)))),
      field("Weights", el("div", {}, seg("Weights", weights, [["int8", "int8", "Viggle's merged int8 model: the same picture as bf16, half the memory"], ["bf16", "bf16", bf16Off ? st.bf16_why : "MiniMax H3's own transformer with the LoRA beside it"]],
        v => { if (v === "bf16" && bf16Off) return toast(st.bf16_why); if (f.loras.length && v === "int8") return toast("A hub LoRA needs bf16: remove it to use int8"); f.weights = v; }),
        el("div", { class: "note" }, f.loras.length ? "bf16, because a hub LoRA is on: the int8 file carries Viggle's LoRA and takes no other." : "int8 makes the same picture as bf16 (measured 39 to 40 dB apart) in half the memory."))),
      field("LoRAs (optional, needs bf16)", el("div", {}, f.loras.map((l, i) => el("div", { class: "row", style: "align-items:center" },
          el("span", {}, (hub.find(r => r.id === l.id) || {}).name || l.id),
          el("input", { type: "number", step: 0.05, value: l.strength, style: "max-width:90px", "aria-label": "Strength", oninput: e => { l.strength = Number(e.target.value); } }),
          el("button", { class: "small", onclick: () => { f.loras.splice(i, 1); redraw(); } }, "Remove"))), bf16Off ? el("div", { class: "note" }, st.bf16_why) : loraPick,
        el("div", { class: "note" }, "A look LoRA changes little here: the look comes from the clip and your painted pictures, so paint the look into them (or Restyle the result)."))),
      field("Seed", bind(f, "seed", el("input", { type: "number", min: 0, style: "max-width:120px" }))),
      el("div", { class: "note" }, st.licence || ""),
      el("button", { class: "hot", disabled: ACT.busy || !counts.length, onclick: () => { if (!f.pictures.length) return toast("Add a painted picture first");
        const pins = f.pictures.map(p => p.pin), pinned = pins.filter(p => p !== "");
        if (pinned.length && pinned.length !== pins.length) return toast("Pin every picture, or none");
        if (!String(f.prompt).trim() && !String(f.change).trim()) return toast(f.mode === "swap" ? "Say who the person becomes, or write the prompt" : "Say what changes, or write the prompt");
        actQueue("remake", { mode: f.mode, video: o.path, start: Number(f.start) || 0, frames: Number(f.frames), size: Number(f.size), weights: remakeWeights(f),
          pictures: f.pictures.map(p => p.path), ...(pinned.length ? { pins: pins.map(Number) } : {}),
          ...(String(f.prompt).trim() ? { prompt: f.prompt } : { change: f.change, keep: f.keep, happens: f.happens }), ...(f.loras.length ? { loras: f.loras } : {}), seed: Number(f.seed) || 0 }); } }, "Remake"))),
    actShow("remake", job => el("div", { style: "margin-top:8px" }, el("label", {}, "Remade"), el("video", { class: "main", src: file(job.outputs[0]), controls: true }))));
  return box; }
