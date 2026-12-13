"use strict";
/* Library actions: Turnaround sheet (on a picture), Upscale and Remove a person (on a clip).
   Each is built on a LoRA from the hub that is not for making a clip but has a job of its own (app/actions.py).
   Credit: Turnaround LoRA and its contact-sheet nodes by matlod / MATLOWAI; Video Upscaler LoRA and the H3 Video
   Upsampler node by dntpi (Sandpies), on LBH-123-AI's latent upscaler; Person Remover LoRA and H3 Relay by Akatz Labs,
   with Meta's SAM 3.1 for the mask. */
const ACT = { state: null, open: null, busy: false, jobs: {},
  turn: { size: "1024", strength: "1", seed: 1, prompt: "" },
  up: { megapixels: "2", denoise: "0.1" },
  rm: { person: "", also: "", clean: "auto", clean_frame: null, window: "22", steps: 12, seed: 904234, silent: false, mask: null } };
const ACT_KEY = { turnaround: "turn", upscale: "up", remove: "rm" };
async function actLoad() { try { ACT.state = await api("/api/actions"); } catch { ACT.state = {}; } }
const actOf = kind => (ACT.state || {})[kind] || { ready: false, why: "" };
function actOpen(kind, path) { ACT.open = { kind, path }; if (kind === "remove") ACT.rm.mask = null; tab = "Library"; history.replaceState(null, "", "#Library"); render();
  setTimeout(() => { const n = document.querySelector("#actpanel"); if (n) n.scrollIntoView({ behavior: "smooth", block: "start" }); }, 60); }
// the buttons a Library tile gets for its kind of file
function actButtons(m) { const gfx = typeof gfxButtons === "function" ? gfxButtons(m) : [];  // Add a title, Caption this clip (graphics.js)
  if (!ACT.state) return gfx;
  const one = (kind, label, title) => el("button", { class: "small", title: actOf(kind).ready ? title : actOf(kind).why, onclick: () => actOpen(kind, m.path) }, label);
  return (m.kind === "video" ? [one("upscale", "Upscale", "Make this clip larger and sharper: a latent upscale, then one light re-draw guided by the clip itself"),
                               one("remove", "Remove a person", "Take one person out of this clip and rebuild the background")]
    : [one("turnaround", "Turnaround", "Five views of this picture's subject, from the front round to the side or back")])
    .concat(typeof revButtons === "function" ? revButtons(m) : [], typeof swapButtons === "function" ? swapButtons(m) : [], typeof remakeButtons === "function" ? remakeButtons(m) : [], typeof facesButtons === "function" ? facesButtons(m) : [], typeof llButtons === "function" ? llButtons(m) : [], typeof reviewButtons === "function" ? reviewButtons(m) : [], gfx); }  // Restyle, Extend, Fix (revise.js), then Add a title, Caption this clip (graphics.js)
// A tile's buttons, tidied: the two used most stay on the tile, and "Actions" opens all of them as a sheet of cards
// grouped by what they are for, each with the line that says what it does (the button's own tooltip). A card presses
// the button it stands for, so every action still has one place where it is made.
const ACT_GROUPS = [["Change it", ["Fix", "Fix far faces", "Restyle", "Remake", "Swap the character", "Layer Lab", "Remove a person", "edit", "new angle", "Turnaround"]],
  ["Go further", ["Extend", "continue", "Upscale", "use", "last frame"]], ["Finish it", ["Notes", "Add a title", "Caption this clip", "+ timeline"]]];
const ACT_NAME = { "continue": "Continue from its last frame", "+ timeline": "Add to the timeline", "use": "Make a clip from it", "last frame": "End a clip on it", "edit": "Edit the picture", "new angle": "A new camera angle", "Fix": "Fix one thing", "Notes": "Leave notes", "Describe now": "Describe it for search" };
const ACT_SAY = { "+ timeline": "Put this clip at the end of the Editor's timeline", "use": "Start a new clip on this picture", "Fix": "Change one thing in this clip and keep the rest", "Extend": "Carry this clip on from its last frame, and join the two" };
const ACT_KEEP = { video: ["Notes", "+ timeline"], image: ["use", "edit"] };
function actTidy(m, kids) { const flat = kids.flat(Infinity).filter(Boolean), all = flat.filter(b => b.tagName === "BUTTON" && !b.classList.contains("trash") && (b.textContent || "").trim().length > 1);
  if (all.length < 6 || typeof document === "undefined" || !document.createElement("dialog").showModal) return kids;
  const keep = ACT_KEEP[m.kind] || [], shown = all.filter(b => keep.includes(b.textContent)), others = flat.filter(b => !all.includes(b));
  return [el("button", { class: "small act-all", title: "Everything you can do with this " + (m.kind === "video" ? "clip" : "picture") + ", with what each one does", onclick: () => actSheet(m, all) }, "Actions"), ...shown, ...others]; }
function actSheet(m, all) { const d = el("dialog", { class: "am" }), used = new Set(), name = m.path.split("/").pop();
  d.addEventListener("click", e => { if (e.target === d) d.close(); }); d.addEventListener("close", () => d.remove());
  const card = b => { used.add(b); return el("button", { class: "am-card", disabled: b.disabled, onclick: () => { d.close(); b.click(); } }, el("b", {}, ACT_NAME[b.textContent] || b.textContent), el("span", {}, b.getAttribute("title") || ACT_SAY[b.textContent] || "")); };
  const groups = ACT_GROUPS.map(([title, labels]) => [title, labels.map(l => all.find(b => b.textContent === l)).filter(Boolean).map(card)]); groups.push(["More", all.filter(b => !used.has(b)).map(card)]);
  d.append(el("div", { class: "am-head" }, m.kind === "video" ? el("video", { src: file(m.path) + "#t=0.5", muted: true, preload: "metadata" }) : m.kind === "image" ? el("img", { src: file(m.path), alt: "" }) : null,
      el("div", { class: "am-title" }, el("b", {}, "What next for this " + (m.kind === "video" ? "clip" : "picture") + "?"), el("span", {}, name)), el("button", { class: "small fit", onclick: () => d.close() }, "Close")),
    ...groups.filter(([, cards]) => cards.length).map(([title, cards]) => el("div", {}, el("div", { class: "am-group" }, title), el("div", { class: "am-cards" }, cards))));
  document.body.append(d); d.showModal(); }
// a LoRA's card in the hub, when the LoRA belongs to an action: where it is used, in place of "Use on this clip"
function actHubNote(r) { const kind = r.action, a = actOf(kind);
  return el("div", { class: "note" }, "Used by the Library’s “" + (a.title || kind) + "” action: " + (kind === "turnaround" ? "press Turnaround under a picture." : "press " + (a.title || kind) + " under a clip.")
    + (ACT.state && !a.ready ? " " + a.why : "")); }
function actHubButton(r) { return el("button", { type: "button", class: "small", onclick: () => { HUB.browse = false; tab = "Library"; history.replaceState(null, "", "#Library"); render(); toast("Press “" + (r.action === "turnaround" ? "Turnaround” under a picture" : (actOf(r.action).title || r.action) + "” under a clip")); } }, "Open the Library"); }
async function actQueue(kind, params, slot) { if (ACT.busy) return; ACT.busy = true; render();   // the queue takes a moment to answer: a second click before it does must not make a second job
  try { const job = await api("/api/jobs", { kind, params }); ACT.jobs[slot || kind] = job.id; toast("Queued: " + job.title); poll(); }
  catch (e) { toast(e.message, 6000); }
  ACT.busy = false; render(); }
const actJob = slot => jobs.find(j => j.id === ACT.jobs[slot]);
const actShow = (slot, made) => { const job = actJob(slot); return job ? el("div", { style: "margin-top:12px" }, jobCard(job), job.status === "done" ? made(job) : null) : null; };
const actUse = (path, how) => how === "first" ? () => { C.image = path; C.goes = "video"; C.start = "own"; C.step = 1; tab = "Create"; render(); }
  : () => { C.goes = "video"; C.start = "refs"; sync(); if (!isRef()) return toast("Reference pictures need MiniMax H3 Ref2VA on this machine"); if (!C.refs.includes(path)) { C.refs.push(path); C.subjects.push(""); } C.step = 1; tab = "Create"; render(); };
function actPanel() { const o = ACT.open; if (!o) return null; if (typeof REV_KINDS !== "undefined" && REV_KINDS.includes(o.kind)) return revPanel(o);  // revise.js
  if (o.kind === "swap" && typeof swapPanel === "function") return swapPanel(o);  // swap.js
  if (o.kind === "remake" && typeof remakePanel === "function") return remakePanel(o);  // remake.js
  if (o.kind === "layerlab" && typeof layerlabPanel === "function") return layerlabPanel(o);  // layerlab.js
  if (o.kind === "faces" && typeof facesPanel === "function") return facesPanel(o);  // faces.js
  const a = actOf(o.kind), f = ACT[ACT_KEY[o.kind]], redraw = () => render();
  const box = el("div", { class: "seg", id: "actpanel", style: "margin-top:12px" },
    el("div", { class: "seghead" }, el("b", {}, a.title || o.kind), el("span", { class: "note", style: "margin:0" }, o.path.split("/").pop()), el("span", { style: "flex:1" }),
      actChange(o),
      el("button", { class: "small", onclick: () => { ACT.open = null; render(); } }, "Close")));
  if (typeof featureGuidance === "function") put(box, featureGuidance(o.kind));
  undoPanel(box, o.kind + ":" + o.path, () => undoPick(f, ["mask"]), v => { Object.assign(f, v); render(); });
  if (!a.ready) { put(box, el("div", { class: "note", style: "color:var(--warn)" }, a.why || "Not available on this machine.")); return box; }
  const by = el("div", { class: "note" }, "With " + a.lora_name + " by " + a.author + ".");
  if (o.kind === "turnaround") {
    put(box, el("div", { class: "row", style: "align-items:flex-start" }, el("div", { style: "flex:0 0 220px" }, media(o.path, { style: "width:220px;border-radius:8px" })),
      el("div", {}, el("div", { class: "note", style: "margin-top:0" }, "Five views of the subject of this picture, turning from where it faces now, made together so they agree. Each is a picture of its own in the Library: use one as a first frame, or several as reference pictures of the same character."),
        field("Size of each view", choice(f, "size", { 512: ["512", "fastest, what the LoRA was trained at"], 1024: ["1024", "the sweet spot"], 2048: ["2048", "slow; the turn comes late"] }, redraw, true)),
        field("What matters more", choice(f, "strength", { 1: ["The turn", "strength 1.0"], 0.7: ["The look", "strength 0.7, turns less"] }, redraw, true)),
        el("div", { class: "row" }, field("Seed", bind(f, "seed", el("input", { type: "number", min: 0, style: "max-width:110px" }))),
          field("Instruction (optional)", bind(f, "prompt", el("input", { placeholder: "the camera orbits horizontally around the subject of <Picture 1> at eye level, ninety degrees clockwise, the subject stays upright on the ground" })))),
        by, el("button", { class: "hot", disabled: ACT.busy, onclick: () => actQueue("turnaround", { image: o.path, size: Number(f.size), strength: Number(f.strength), seed: Number(f.seed) || 0, prompt: f.prompt }) }, "Make the turnaround sheet"))),
      actShow("turnaround", job => el("div", {}, el("img", { src: file(job.outputs[0]), style: "width:100%;border-radius:8px;margin-top:8px", alt: "the five views side by side" }),
        el("div", { class: "grid", style: "margin-top:8px" }, job.outputs.slice(1).map((p, i) => el("div", { class: "tile" }, media(p, { style: "aspect-ratio:1" }), el("div", { class: "cap", style: "justify-content:flex-end" }, el("span", { style: "flex:1" }, "view " + (i + 1)),
          el("button", { class: "small", title: "Start a clip on this picture", onclick: actUse(p, "first") }, "first frame"), el("button", { class: "small", title: "Add it to a reference clip’s pictures", onclick: actUse(p, "ref") }, "reference"))))))));
  } else if (o.kind === "upscale") {
    put(box, el("div", { class: "note", style: "margin-top:0" }, "Makes a finished clip larger: the model’s latent upscaler enlarges it, then one light re-draw in tiles puts detail back, guided by the clip itself so it restores what is there. Mouths, motion and the clip’s own sound stay."),
      field("Size", choice(f, "megapixels", { 1: ["1 megapixel", "about 1344 × 768"], 2: ["2 megapixels", "about 1920 × 1080"], 3: ["3 megapixels", "about 2304 × 1280"], 4: ["4 megapixels", "about 2688 × 1504, slowest"] }, redraw, true)),
      field("Re-draw", choice(f, "denoise", { 0: ["None", "only enlarge"], 0.1: ["Light", "0.1, the tested setting"], 0.2: ["Stronger", "0.2, adds more of its own"] }, redraw, true)),
      by, el("button", { class: "hot", disabled: ACT.busy, onclick: () => actQueue("upscale", { video: o.path, megapixels: Number(f.megapixels), denoise: Number(f.denoise) }) }, "Upscale this clip"),
      actShow("upscale", job => el("video", { class: "main", src: file(job.outputs[0]), controls: true, style: "margin-top:8px" })));
  } else {
    const up = pickButton("Choose a picture", { need: "image", frames: true, title: "Choose a clean first frame", then: path => { f.clean_frame = path; render(); } });
    const need = () => { if (!f.person.trim()) { toast("Say who to remove in a few words"); return false; } return true; };
    put(box, el("div", { class: "note", style: "margin-top:0" }, "Takes one person out of a clip and draws the background again. The person is found from a few words and followed through the clip; the removal then runs in overlapping windows of 22 frames. The whole picture is drawn again, so small details outside the person can change too. Best on a short continuous shot."),
      el("div", { class: "row" }, field("Who to remove", bind(f, "person", el("input", { placeholder: "man in a gray shirt · woman in a red coat · person on the left" }))),
        field("What they hold (optional)", bind(f, "also", el("input", { placeholder: "lantern · umbrella · bag", title: "One or two plain names. What the person holds goes with them; without this a lantern or a bag stays in the air where they stood. The same thing in someone else’s hands stays." })))),
      el("div", { class: "row" }, el("button", { class: "fit", disabled: ACT.busy, onclick: () => { if (need()) actQueue("mask", { video: o.path, person: f.person, also: f.also }, "mask"); } }, "1. Find the person"),
        el("span", { class: "note", style: "margin:0" }, "A quick look before the long render: what goes is painted green. If hands, hair or a shadow are left out, or someone else is green, describe the person more exactly. If something they hold is not green, name it under What they hold.")),
      actShow("mask", job => el("div", { class: "row", style: "align-items:flex-start;margin-top:8px" }, el("div", {}, (job.log || "").split("\n").filter(l => l.includes("] check: ")).map(l => el("div", { class: "note", style: "color:var(--warn)" }, l.split("] check: ")[1])), el("label", {}, "What goes, in green"), el("video", { src: file(job.outputs[0]), controls: true, loop: true, style: "width:100%;border-radius:8px" })),
        job.outputs[2] ? el("div", {}, el("label", {}, "A first frame without the person, built from the clip"), el("img", { src: file(job.outputs[2]), style: "width:100%;border-radius:8px" })) : null)),
      field("The clean first frame", choice(f, "clean", { auto: ["Build it for me", "the person taken out of the clip’s first frame by the picture editor"], own: ["My own picture", "the first frame with the person edited out, same size"] }, redraw, true)),
      f.clean === "own" ? el("div", { class: "row" }, up, f.clean_frame ? el("img", { src: file(f.clean_frame), style: "max-width:220px;border-radius:8px" }) : el("span", { class: "note", style: "margin:0" }, "Edit the person out of the clip’s first frame in any picture editor and load it here.")) : null,
      el("div", { class: "row" }, field("Window", select(f, "window", { 22: "22 frames (proven)", 39: "39 frames", 56: "56 frames" })), field("Passes", bind(f, "steps", el("input", { type: "number", min: 4, max: 30, style: "max-width:90px" }))),
        field("Seed", bind(f, "seed", el("input", { type: "number", min: 0, style: "max-width:120px" }))),
        el("label", { style: "display:flex;gap:6px;align-items:center;flex:none", title: "The clip’s own sound is put back under the result. It still holds the removed person’s voice: tick this to leave the sound out." }, bind(f, "silent", el("input", { type: "checkbox", style: "width:auto" })), "No sound")),
      by, el("button", { class: "hot", disabled: ACT.busy, onclick: () => { if (!need()) return; if (f.clean === "own" && !f.clean_frame) return toast("Load the clean first frame, or choose “Build it for me”");
        actQueue("remove", { video: o.path, person: f.person, also: f.also, window: Number(f.window), steps: Number(f.steps), seed: Number(f.seed), silent: !!f.silent, ...(f.clean === "own" ? { clean_frame: f.clean_frame } : {}) }); } }, "2. Remove the person"),
      actShow("remove", job => el("div", {}, (job.log || "").split("\n").filter(l => l.includes("] check: ")).map(l => el("div", { class: "note", style: l.includes("still show green") ? "color:var(--warn)" : "" }, l.split("] check: ")[1])),
        el("div", { class: "row", style: "align-items:flex-start;margin-top:8px" }, el("div", {}, el("label", {}, "Without the person"), el("video", { class: "main", src: file(job.outputs[0]), controls: true })),
        el("div", {}, el("label", {}, "The clip as it was"), el("video", { class: "main", src: file(o.path), controls: true }))))));
  }
  return box; }
