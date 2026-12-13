"use strict";
// Looks: the LoRAs of the hub, each a card in Apps & Looks (apps.js). This file holds what a look's card does: install
// (the LoRA's licence is asked first, a running install is watched), the steps for a file its author gates, remove,
// put it on the clip in Create, and the form for a recipe of your own. The same /api/loras routes as the hub inside
// Create (loraHub in index.html).
const LK = { open: false, form: { name: "", url: "", file: "", trigger: "", strength: 1, styles: "", author: "", notes: "" } };
const LOOK_COVERS = { "wasserman-80s-horror": "art/looks/80s-horror.webp", "realism-people": "art/looks/realism-people.webp" };  // a look with its own banner; the rest wait for art slots
const lookFirstStyle = r => Object.keys(r.styles || {})[0] || "";
const lookBusy = r => !!(r.installing && r.installing.stage !== "failed");
const lookTerms = r => "“" + r.name + "”" + (r.author ? " by " + r.author : "") + (r.size ? " (" + sizeText(r.size) + ")" : "") + "\n" + (r.licence || "The file is the author's, under its own licence: read it on the LoRA's page first.") + (r.page ? "\n" + r.page : "");
/* ---------- a file its author gates on Hugging Face (app/hf_gate.py): the one step the person takes, the rest by itself ----------
   Install answers {gate} instead of starting: sign in to Hugging Face once (a read token, kept where Hugging Face's own
   tools keep it), accept the licence on the model's page (opened in a new tab), and the download starts as soon as the
   hub says access is granted. Hugging Face lets nobody accept a licence for someone else. */
const GATE = { r: null, g: null, node: null, timer: null, token: "", busy: false, said: "" };
async function loraInstallOne(r) { const out = await api("/api/loras/" + r.id + "/install", {}); if (out && out.gate) gateOpen(r, out.gate); return out; }
const gateInstall = r => typeof loraInstallOne === "function" ? loraInstallOne(r) : api("/api/loras/" + r.id + "/install", {});
// `then` (optional) is for a gate that is not a LoRA's: {check: async () => gate, done: () => …} (Models & weights)
function gateOpen(r, g, then) { GATE.r = r; GATE.g = g; GATE.then = then || null; GATE.said = ""; GATE.token = ""; gateDraw(); gateWatch(); }
function gateClose() { clearInterval(GATE.timer); GATE.timer = null; GATE.r = null; if (GATE.node) { GATE.node.remove(); GATE.node = null; } }
// while the person is on the licence page, the hub is asked every few seconds; access granted starts the download
function gateWatch() { clearInterval(GATE.timer); GATE.timer = null; if (!GATE.r || !["accept", "pending"].includes(GATE.g.access)) return;
  GATE.timer = setInterval(gateCheck, GATE.g.gated === "manual" ? 15000 : 4000); }
async function gateCheck() { const r = GATE.r; if (!r) return;
  if (GATE.then) { let g; try { g = await GATE.then.check(); } catch (e) { GATE.said = e.message; gateDraw(); return; }
    if (g && !["open", "granted"].includes(g.access)) { const was = GATE.g.access; GATE.g = { ...GATE.g, ...g }; if (was !== GATE.g.access) { gateWatch(); gateDraw(); } return; }
    const done = GATE.then.done; gateClose(); toast("Access granted: “" + r.name + "”"); if (done) done(); return; }
  let out; try { out = await api("/api/loras/" + r.id + "/install", {}); } catch (e) { GATE.said = e.message; gateDraw(); return; }
  if (out && out.gate) { const was = GATE.g.access; GATE.g = out.gate; if (was !== GATE.g.access) { gateWatch(); gateDraw(); } return; }
  gateClose(); toast("Access granted: “" + r.name + "” is downloading"); await loadLoras(); hubWatch(render); render(); }
async function gateSaveToken() { const value = (GATE.token || "").trim(); if (!value) return toast("Paste the token first");
  GATE.busy = true; GATE.said = ""; gateDraw();
  try { const who = await api("/api/hf/token", { token: value }); GATE.token = ""; toast("Signed in to Hugging Face as " + who.user); await gateCheck(); }
  catch (e) { GATE.said = e.message; } GATE.busy = false; if (GATE.r) gateDraw(); }
function gateOpenPage() { const g = GATE.g; try { window.open(g.page, "_blank", "noopener"); } catch {} GATE.opened = true; gateWatch(); gateDraw(); }
function gateDraw() { if (typeof document === "undefined" || !document.body) return; const r = GATE.r, g = GATE.g; if (!r) return;
  const signed = g.access !== "sign_in", granted = g.access === "granted";
  const step = (n, title, state, ...kids) => el("li", { class: "cn-step " + state, "data-step": "gate-" + n, "data-state": state },
    el("span", { class: "cn-tick", "aria-hidden": "true" }, state === "done" ? "✓" : ""), el("div", { class: "cn-body" }, el("b", {}, title), ...kids.flat()));
  const manual = g.gated === "manual";
  const field = el("input", { type: "password", value: GATE.token, placeholder: "hf_…", "aria-label": "Hugging Face read token", autocomplete: "off", spellcheck: "false",
    oninput: e => { GATE.token = e.target.value; }, onkeydown: e => { if (e.key === "Enter") gateSaveToken(); } });
  const box = el("div", { class: "gate-sheet", role: "dialog", "aria-modal": "true", "aria-label": "Get access to " + r.name },
    el("div", { class: "signin-head" }, el("b", {}, "“" + r.name + "” is gated by its author"), el("button", { type: "button", class: "small", onclick: gateClose }, "Close")),
    el("p", { class: "note m-flat" }, manual ? "Its author approves each download on Hugging Face. Ask once; the studio installs it by itself when they say yes."
      : "Accept its licence on Hugging Face once; the studio installs it by itself the moment you do."),
    el("ol", { class: "cn-steps" },
      step(1, "Sign in to Hugging Face", signed ? "done" : "wait", signed ? el("span", { class: "cn-said" }, "Signed in" + (g.user ? " as " + g.user : "") + ".")
        : [el("span", { class: "cn-said" }, g.detail || "Make a read token on Hugging Face (free account), copy it and paste it here. It is kept where Hugging Face's own tools keep it, so model installs use it too."),
          el("div", { class: "chips" }, el("button", { type: "button", class: "small", onclick: () => { try { window.open(g.token_page, "_blank", "noopener"); } catch {} } }, "Make a read token")),
          el("div", { class: "signin-paste" }, field, el("button", { type: "button", class: "primary", disabled: GATE.busy, onclick: gateSaveToken }, GATE.busy ? "Checking…" : "Sign in"))]),
      step(2, manual ? "Ask the author for access" : "Accept the licence", granted ? "done" : signed ? "wait" : "todo",
        el("span", { class: "cn-said" }, g.access === "pending" ? "Requested: waiting for the author to approve. You can close this; Install again later, or keep it open and it installs by itself."
          : manual ? "On the model's page, fill in the short form and press Submit. Read its licence there: it is the author's." : "On the model's page, read the licence and press “Agree and access repository”."),
        signed && !granted ? el("div", {}, el("button", { type: "button", class: "primary", onclick: gateOpenPage }, GATE.opened ? "Open the page again" : "Open " + (g.repo || "the page"))) : null,
        GATE.opened && g.access === "accept" ? el("span", { class: "note m-flat" }, "Checking every few seconds…") : null),
      step(3, "Download", granted ? "done" : "todo", el("span", { class: "cn-said" }, "Starts by itself."))),
    GATE.said ? el("div", { class: "note m-flat vt-bad" }, GATE.said) : null);
  const node = el("div", { class: "gate-wrap", onclick: e => { if (e.target === node) gateClose(); } }, box);
  if (GATE.node) GATE.node.replaceWith(node); else document.body.append(node); GATE.node = node;
  if (!signed && document.activeElement !== field && field.focus) setTimeout(() => field.focus(), 0); }
async function lookInstall(list) { if (!list.length) return toast("Nothing to download here");
  if (!confirm("Install on this machine?\n\n" + list.map(lookTerms).join("\n\n"))) return;
  for (const r of list) { try { await gateInstall(r); } catch (e) { toast(e.message); } }
  await loadLoras(); hubWatch(render); render(); }
async function lookRemove(r) { if (!confirm("Remove the file of “" + r.name + "” from this machine?")) return;
  try { await api("/api/loras/" + r.id, undefined, "DELETE"); C.loras = (C.loras || []).filter(x => x.id !== r.id); await loadLoras(); render(); } catch (e) { toast(e.message); } }
// a video look goes on the clip in Create; the clip's start stays as it was
function lookUseVideo(r) { if (!C.loras) C.loras = [];
  if (!C.loras.some(p => p.id === r.id)) C.loras.push({ id: r.id, strength: r.strength || 1, style: lookFirstStyle(r) });
  C.goes = "video"; sync(); go("Create"); toast("Look on: " + r.name); }
function lookForm() { const f = LK.form;
  const inp = (k, attrs = {}) => el("input", { ...attrs, value: f[k], oninput: e => { f[k] = attrs.type === "number" ? Number(e.target.value) : e.target.value; } });
  const box = (label, node, cls) => el("div", { class: "lookfield" + (cls ? " " + cls : "") }, el("label", {}, label), node);
  const up = el("input", { type: "file", accept: ".safetensors", onchange: async () => { if (!up.files[0]) return; const data = new FormData(); data.append("file", up.files[0]);
    try { const r = await (await fetch("/api/upload", { method: "POST", body: data })).json(); f.file = r.path; toast("Uploaded " + up.files[0].name); } catch (e) { toast(e.message); } } });
  const add = async () => { try { const styles = Object.fromEntries(String(f.styles).split(";").map(x => x.split("=").map(y => y.trim())).filter(x => x.length === 2 && x[0] && x[1]));
      const r = await api("/api/loras", { ...f, styles }); if (!r.installed && r.url) await api("/api/loras/" + r.id + "/install", {}); await loadLoras();
      LK.form = { name: "", url: "", file: "", trigger: "", strength: 1, styles: "", author: "", notes: "" }; LK.open = false; hubWatch(render); toast("Added: " + (r.name || f.name)); render(); } catch (e) { toast(e.message); } };
  return el("div", { class: "lookform" },
    el("p", { class: "note" }, "A recipe for a MiniMax H3 LoRA: where its file comes from and how it is used."),
    el("div", { class: "lookgrid2" }, box("Name", inp("name", { placeholder: "My 16mm western LoRA" })), box("By", inp("author", { placeholder: "its author" })),
      box("Download address of the .safetensors file", inp("url", { placeholder: "https://…/lora.safetensors" })), box("or upload the file", up),
      box("Trigger word", inp("trigger", { placeholder: "added at the start of the shot" })), box("Strength", inp("strength", { type: "number", step: 0.1, min: 0.1, max: 2 })),
      box("Looks (optional): name = phrase; name = phrase", inp("styles", { placeholder: "VHS = shot on VHS.; 16mm = shot on 16mm film." }), "wide"),
      box("Notes", inp("notes", { placeholder: "what it does, the sizes and steps it was made for" }), "wide")),
    el("div", { class: "lookacts" }, el("button", { type: "button", class: "primary", onclick: add }, "Add the look"),
      el("button", { type: "button", class: "ghost", onclick: () => { LK.open = false; render(); } }, "Cancel"))); }
