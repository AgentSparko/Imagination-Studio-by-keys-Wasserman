"use strict";
/* Fix far faces (app/faces.py): a Library action on a clip. One person's face, small in the frame and smeared, is
   cropped large, drawn again by MiniMax H3 and pasted back; the camera, the motion, everything around the face and the
   clip's own sound stay, and a close-up is left as it is. The studio finds the people itself (POST /api/faces/people)
   and says of each whether the fix has something to do. It opens in the Library's action panel (actions.js: actOpen,
   ACT.open, actQueue, actShow) and queues one job of kind "faces"; a clip too long for one redraw is fixed in parts in
   that job, and the panel says how many. Credit: ComfyUI-H3-FaceRefine by Carasibana. */
const FACES = { state: null, for: null, seen: null, looking: false, why: "", describing: false, more: false,
  f: { person: 0, words: "", strength: "normal", picture: "", seed: 0 } };
async function facesLoad() { try { FACES.state = await api("/api/faces"); } catch { FACES.state = { ready: false, why: "" }; } }
function facesButtons(m) { if (m.kind !== "video") return [];
  if (!FACES.state) { FACES.state = { ready: false, why: "" }; facesLoad().then(() => { if (tab === "Library") render(); }); }
  return [el("button", { class: "small", title: FACES.state.ready ? "A face far from the camera, soft or smeared: drawn again and pasted back. Everything else, and the sound, stays"
    : FACES.state.why || "Fix far faces", onclick: () => actOpen("faces", m.path) }, "Fix far faces")]; }
// the people of the clip: asked once for a clip, when its panel opens
async function facesLook(path) { FACES.looking = true; FACES.why = ""; FACES.seen = null; render();
  try { const r = await api("/api/faces/people", { video: path }); if (FACES.for !== path) return;
    FACES.seen = r; const first = r.people.find(p => p.fix); FACES.f.person = first ? first.number : 0; }
  catch (e) { if (FACES.for === path) FACES.why = e.message; }
  FACES.looking = false; render(); }
const facesMinutes = s => s ? "about " + (s < 90 ? Math.round(s / 10) * 10 + " s" : Math.max(1, Math.round(s / 60)) + " min") + " on a DGX Spark" : "";
function facesPanel(o) { const f = FACES.f, st = FACES.state || {}, redraw = () => render();
  if (FACES.for !== o.path) { FACES.for = o.path; FACES.seen = null; FACES.why = ""; f.person = 0; f.words = ""; f.picture = ""; delete ACT.jobs.faces;  // another clip: the last clip's job is not shown under it
    if (st.ready) setTimeout(() => facesLook(o.path), 0); }
  const box = el("div", { class: "seg", id: "actpanel", style: "margin-top:12px" },
    el("div", { class: "seghead" }, el("b", {}, "Fix far faces"), el("span", { class: "note", style: "margin:0" }, o.path.split("/").pop()), el("span", { style: "flex:1" }), actChange(o),
      el("button", { class: "small", onclick: () => { ACT.open = null; render(); } }, "Close")));
  if (!st.ready) { put(box, el("div", { class: "note", style: "color:var(--warn)" }, st.why || "Not available on this machine.")); return box; }
  const seen = FACES.seen, folk = seen ? seen.people : [], who = folk.find(p => p.number === f.person);
  const seg = (label, value, options, set) => el("div", { class: "seg-ctl", role: "radiogroup", "aria-label": label }, options.map(([v, t, s]) =>
    el("button", { type: "button", role: "radio", "aria-checked": value === v ? "true" : "false", class: value === v ? "on" : "", title: s || "", onclick: () => { set(v); redraw(); } }, t)));
  const card = p => el("button", { type: "button", class: "faces-who" + (p.number === f.person ? " on" : ""), role: "radio", "aria-checked": p.number === f.person ? "true" : "false",
    disabled: !p.fix, title: p.why, onclick: () => { f.person = p.number; f.words = ""; redraw(); } },
    p.picture ? el("img", { src: p.picture, alt: "Person " + p.number }) : el("span", { class: "faces-none" }, "?"),
    el("b", {}, "Person " + p.number), el("span", {}, p.fix ? "Face about " + Math.round(p.height.usual) + " px high" : p.why));
  const describe = el("button", { class: "small", disabled: FACES.describing || !who, onclick: async () => { FACES.describing = true; redraw();
    try { const r = await api("/api/faces/describe", { video: o.path, person: f.person }); f.words = r.words; } catch (e) { toast(e.message, 6000); }
    FACES.describing = false; redraw(); } }, FACES.describing ? "Looking…" : "Describe them");
  const picture = pickButton(f.picture ? "Change the picture" : "Choose a picture", { need: "image", title: "A picture of who they are", then: path => { f.picture = path; redraw(); } });
  const go = () => { if (!who) return toast("Choose the person first");
    actQueue("faces", { video: o.path, person: { frame: who.frame, x: who.x, y: who.y }, strength: f.strength, seed: Number(f.seed) || 0,
      ...(String(f.words).trim() ? { words: f.words } : {}), ...(f.picture ? { picture: f.picture } : {}) }); };
  put(box, el("div", { class: "row", style: "align-items:flex-start" }, el("div", { style: "flex:0 0 260px" }, media(o.path, { style: "width:260px;border-radius:var(--r2)" })),
    el("div", { style: "min-width:0;flex:1" },
      el("div", { class: "note", style: "margin-top:0" }, "A face far from the camera comes out soft or smeared. This draws one person’s face again and pastes it back. The camera, the motion, everything around the face and the sound stay, a close-up is left as it is, and the result is a new clip."),
      FACES.looking ? el("div", { class: "note" }, "Looking for the people in this clip…")
      : FACES.why ? el("div", { class: "note", style: "color:var(--warn)" }, FACES.why, " ", el("button", { class: "small", onclick: () => facesLook(o.path) }, "Look again"))
      : !seen ? null : el("div", {},
        seen.picture ? el("img", { class: "faces-frame", src: seen.picture, alt: "A frame of the clip with each person outlined and numbered" }) : null,
        seen.note ? el("div", { class: "note", style: "color:var(--warn)" }, seen.note) : null,
        seen.parts > 1 ? el("div", { class: "note" }, "A clip this long is fixed in " + seen.parts + " parts, joined into one clip.") : null,
        folk.length ? field("Whose face", el("div", { class: "faces-row", role: "radiogroup", "aria-label": "Whose face" }, folk.map(card))) : null,
        who ? el("div", { class: "note" }, who.why) : null,
        who ? field("About them (optional)", el("div", {}, bind(f, "words", el("textarea", { rows: 2, maxlength: st.words_most || 600,
            placeholder: "A close view of a man in his forties with short dark hair and a moustache, in a grey suit and striped tie. Natural, detailed face. Realistic film look." })),
          el("div", { class: "row" }, st.describe ? describe : null, el("span", { class: "note", style: "margin:0" }, "Who is in the face, in plain words: the redraw follows them. Left empty, the face is drawn from what the clip shows.")))) : null,
        el("div", { class: "row", style: "align-items:center;margin-top:10px" }, el("button", { class: "hot", disabled: ACT.busy || !who, onclick: go }, "Fix the face"),
          el("span", { class: "note", style: "margin:0" }, who ? facesMinutes(seen.seconds) : "")),
        el("div", { class: "row", style: "margin-top:10px" }, el("button", { class: "small fit", "aria-expanded": FACES.more ? "true" : "false", onclick: () => { FACES.more = !FACES.more; redraw(); } }, FACES.more ? "Less" : "More control"),
          el("span", { class: "note", style: "margin:0" }, FACES.more ? "" : "How much is drawn again, a picture of who they are, the seed")),
        ...(!FACES.more ? [] : [
          field("How much is drawn again", el("div", {}, seg("How much is drawn again", f.strength, [["light", "Light", "Keeps most of the face the clip has: for a face that is only soft"],
            ["normal", "Normal", "Rebuilds the features: for a smeared face"], ["strong", "Strong", "Draws the face nearly anew: for a melted one. The head can drift from the body"]], v => { f.strength = v; }),
            el("div", { class: "note" }, "A face that is already good comes back a little softer: fix the ones that need it."))),
          !st.picture ? null : field("A picture of who they are (optional)", el("div", { class: "row", style: "align-items:center" },
            f.picture ? media(f.picture, { style: "max-width:110px;border-radius:var(--r2)" }) : null, picture,
            f.picture ? el("button", { class: "small", onclick: () => { f.picture = ""; redraw(); } }, "Remove") : null,
            el("span", { class: "note", style: "margin:0" }, "The character picture the clip was made from, when it has one: the face is drawn toward it."))),
          field("Seed", bind(f, "seed", el("input", { type: "number", min: 0, style: "max-width:120px" })))]),
        el("div", { class: "note" }, (st.runs_on ? "Redraws with " + st.runs_on + ". " : "") + (st.licence || ""))))),
    actShow("faces", job => el("div", { class: "faces-result" },
      el("div", {}, el("label", {}, "Before"), el("video", { class: "main", src: file(o.path), controls: true, muted: true })),
      el("div", {}, el("label", {}, "Fixed"), el("video", { class: "main", src: file(job.outputs[0]), controls: true })))));
  return box; }
