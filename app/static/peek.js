/* Rest the pointer on an app, a look, a Library action or a room: a card beside it says what it does, what you give
   it and what comes back (peek-data.js), with a before-and-after still where the studio has one (art/examples).
   Keyboard focus shows the same card. A touch screen has no pointer to rest, so nothing is shown there: the card's
   own line says it. The card never takes a click: it is shown beside what it describes and lets the pointer through. */
const PEEK = { key: "", shown: "", timer: 0, wait: 450 };
// stills of clips the studio made from invented prompts: [file in art/examples, a label for each part of the picture]
const PEEK_EX = {
  "app:remake": ["remake", "Before", "Recast"], "app:fix": ["fix", "Before", "“The cup is a red mug”"], "app:restyle": ["restyle", "Before", "As a gouache painting"],
  "app:remove": ["remove", "Before", "The man taken out"], "app:faces": ["faces", "Before", "Fixed"], "app:notes": ["notes", "Before", "After three notes"],
  "app:turnaround": ["turnaround", "Three of its views"],
  "look:style-transfer": ["style-transfer", "Without the look", "With a linocut as its style"], "look:transformation": ["transformation", "Start", "Transformed"],
};
// a Library action is the app of the same name: its card says the same
const PEEK_ACT = { "Fix": "fix", "Fix far faces": "faces", "Restyle": "restyle", "Remake": "remake", "Swap the character": "swap", "Layer Lab": "layerlab",
  "Remove a person": "remove", "Turnaround": "turnaround", "Extend": "extend", "Upscale": "upscale", "Notes": "notes", "Add a title": "lower-third", "Caption this clip": "captions" };
// whose work an app stands on, said under its card (CREDITS.md has them in full)
const PEEK_BY = { "app:layerlab": "Layer Lab is by Josh Daws (MIT)", "app:remake": "Viggle Remake is by Viggle AI (Apache-2.0)", "app:faces": "Built on ComfyUI-H3-FaceRefine by Carasibana (MIT)",
  "app:swap": "Character Swap LoRA and workflow by Akatz Labs", "app:layers": "SAM 3.1 by Meta, Depth Anything 3 by ByteDance Seed" };
const PEEK_SEL = "[data-app], .am-card, #rooms button[data-room]";
const peekData = () => typeof PEEK_DATA !== "undefined" ? PEEK_DATA : { apps: {}, actions: {}, rooms: {} };

// what a card says: { key, title, kicker, does, give, get, time, know, by, off, src, example }, or null when it has no more to say than it shows
function peekOf(card) {
  const D = peekData(), txt = sel => { const n = card.querySelector(sel); return n ? (n.textContent || "").trim() : ""; };
  if (card.matches("[data-app]")) {
    const id = card.getAttribute("data-app"), wrap = card.closest(".ap-look"), look = wrap && typeof apLora === "function" ? apLora(wrap.getAttribute("data-look")) : null;
    // an app that works through a look (Remove a person, Turnaround) is an app here, with the look's author under it
    const d = D.apps[id] || {}, isLook = !!look && !D.apps[id], pic = card.querySelector(".art img"), key = isLook ? "look:" + look.id : "app:" + id;
    const off = card.disabled ? txt(".one") : "";
    const one = card.disabled ? "" : txt(".one");
    const out = { key, title: txt(".txt b"), kicker: isLook ? "Look" : txt(".k"), does: isLook ? look.what || look.notes || one : d.does || one, give: d.give, get: d.get, time: d.time,
      know: isLook ? (look.what && look.notes ? look.notes : "") : d.know, off, src: pic && pic.currentSrc ? pic.currentSrc : pic ? pic.src : "", example: PEEK_EX[key] || null,
      by: PEEK_BY[key] ? PEEK_BY[key] : look ? [look.author ? (isLook ? "by " : "its look is by ") + look.author : look.trained ? "trained here" : "", look.licence_tag || "", isLook && look.trigger ? "trigger: " + look.trigger : ""].filter(Boolean).join(" · ") : "" };
    return out.does || out.example ? out : null;
  }
  if (card.matches(".am-card")) {
    const label = txt("b"), raw = Object.keys(typeof ACT_NAME !== "undefined" ? ACT_NAME : {}).find(k => ACT_NAME[k] === label) || label, app = PEEK_ACT[raw];
    const d = D.actions[raw] || D.actions[label] || (app && (D.actions[app] || D.apps[app])) || null; if (!d) return null;
    return { key: "act:" + raw, title: label, kicker: "Library action", does: d.does, give: d.give, get: d.get, time: d.time, know: d.know, off: card.disabled ? txt("span") : "", src: "", example: app ? PEEK_EX["app:" + app] || null : null, by: app ? PEEK_BY["app:" + app] || "" : "" };
  }
  const id = card.getAttribute("data-room"), d = D.rooms[id]; if (!d) return null;
  const slot = ["engine-" + id, "vault-" + id].find(s => typeof ART !== "undefined" && ART.ready.has(s));
  return { key: "room:" + id, title: txt(".lbl") || (card.getAttribute("aria-label") || "").split(":")[0] || id, kicker: "Room", does: d.does, know: d.know, src: slot ? "art/" + slot + ".webp" : "", example: null, by: "", off: "" };
}
function peekBox(p) {
  const ex = p.example, row = (name, say) => say ? [el("dt", {}, name), el("dd", {}, say)] : null;
  return el("div", { id: "peek", class: "peek", role: "tooltip" },
    ex ? el("div", { class: "peek-pic ex" }, el("img", { src: "art/examples/" + ex[0] + ".webp", alt: "" }), el("div", { class: "peek-tags" }, ex.slice(1).map(t => el("span", {}, t))))
      : p.src ? el("div", { class: "peek-pic" }, el("img", { src: p.src, alt: "" })) : null,
    el("div", { class: "peek-txt" }, p.kicker ? el("small", {}, p.kicker) : null, el("b", {}, p.title), p.does ? el("p", {}, p.does) : null,
      p.give || p.get || p.time || p.know ? el("dl", {}, row("You give it", p.give), row("You get", p.get), row("Takes", p.time), row("Good to know", p.know)) : null,
      p.by ? el("div", { class: "peek-by" }, p.by) : null, p.off ? el("div", { class: "peek-off" }, "Not ready here: " + p.off) : null));
}
// beside the card where there is room (right, then left), else under or over it; always whole on the screen
function peekPlace(box, r, W, H, vw, vh) {
  const gap = 10, edge = 8, clamp = (v, lo, hi) => Math.max(lo, Math.min(v, Math.max(lo, hi)));
  if (r.right + gap + W <= vw - edge) return [r.right + gap, clamp(r.top, edge, vh - H - edge)];
  if (r.left - gap - W >= edge) return [r.left - gap - W, clamp(r.top, edge, vh - H - edge)];
  const left = clamp(r.left + r.width / 2 - W / 2, edge, vw - W - edge);
  return r.bottom + gap + H <= vh - edge || r.top - gap - H < edge ? [left, clamp(r.bottom + gap, edge, vh - H - edge)] : [left, r.top - gap - H];
}
function peekHide() { clearTimeout(PEEK.timer); PEEK.timer = 0; PEEK.key = PEEK.shown = ""; const old = document.getElementById("peek"); if (old) old.remove(); }
function peekShow(card, p) {
  const old = document.getElementById("peek"); if (old) old.remove();
  if (!card.isConnected) return; const box = peekBox(p), home = card.closest("dialog") || document.body;  // inside a sheet the card goes into the sheet: it is drawn over the page
  home.append(box); PEEK.shown = p.key;
  const put = () => { if (!box.isConnected) return; const r = card.getBoundingClientRect(), [x, y] = peekPlace(box, r, box.offsetWidth, box.offsetHeight, innerWidth, innerHeight);
    box.style.left = Math.round(x) + "px"; box.style.top = Math.round(y) + "px"; box.classList.add("in"); };
  put(); const pic = box.querySelector("img"); if (pic && !pic.complete) pic.addEventListener("load", put, { once: true });
}
// the card under the pointer or with the keyboard focus; the same card after a redraw of the page is still the same card
function peekAim(card, wait) {
  const p = card ? peekOf(card) : null;
  if (!p) { if (PEEK.key) peekHide(); return; }
  if (card.hasAttribute("title")) { card.setAttribute("data-title", card.getAttribute("title")); card.removeAttribute("title"); }  // one card, not the browser's too
  if (p.key === PEEK.key) return;
  peekHide(); PEEK.key = p.key; PEEK.timer = setTimeout(() => { PEEK.timer = 0; if (PEEK.key === p.key) peekShow(card, p); }, wait);
}
function peekStart() {
  if (typeof document === "undefined" || !document.addEventListener || PEEK.started) return; PEEK.started = true;
  const fine = typeof matchMedia !== "function" || matchMedia("(hover: hover) and (pointer: fine)").matches;
  let frame = 0, last = null;
  if (fine) document.addEventListener("mousemove", e => { last = e; if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; const at = document.elementFromPoint(last.clientX, last.clientY) || last.target;  // a card that is off takes no mouse events of its own
      peekAim(at && at.closest ? at.closest(PEEK_SEL) : null, PEEK.wait); }); }, { passive: true });
  document.addEventListener("focusin", e => { const t = e.target; if (t && t.matches && t.matches(PEEK_SEL) && t.matches(":focus-visible")) peekAim(t, PEEK.wait); });
  document.addEventListener("focusout", peekHide);
  document.addEventListener("keydown", e => { if (e.key === "Escape" && (PEEK.key || PEEK.shown)) peekHide(); });
  for (const what of ["pointerdown", "wheel", "scroll"]) document.addEventListener(what, peekHide, { capture: true, passive: true });
  document.addEventListener("mouseleave", peekHide);
}
peekStart();
if (typeof module !== "undefined") module.exports = { peekOf, peekPlace, PEEK_EX, PEEK_ACT, PEEK_BY };
