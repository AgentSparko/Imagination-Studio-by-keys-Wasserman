"use strict";
/* Undo and Redo for the tools' panels. A panel names a book (undoBar or undoPanel) with how to read its state and how to put
   it back. After anything is done in the panel, or the panel is drawn again, the state is compared with the last one kept
   and a new step is made when it differs, so a tool needs no code per control. A drag of a slider or a run of typing is one
   step. Cmd/Ctrl+Z and Shift+Cmd/Ctrl+Z work outside text fields (a text field keeps its own). */
const UNDO_BOOKS = new Map(), UNDO_MOST = 80, UNDO_WAIT = 400;
function undoBook(key, read, write, quiet) { let b = UNDO_BOOKS.get(key); if (!b) { b = { past: [], future: [], now: null, busy: false }; UNDO_BOOKS.set(key, b); } b.read = read; b.write = write; b.quiet = quiet; return b; }
function undoPaint(key) { const b = UNDO_BOOKS.get(key); if (b) for (const n of document.querySelectorAll("[data-undo]")) if (n.dataset.undo === key) n.disabled = !(n.dataset.way === "back" ? b.past : b.future).length; }
// state read as text; null from read() means "not now" (something it depends on is on its way)
function undoNote(key) { const b = UNDO_BOOKS.get(key); if (!b || b.busy) return; const state = b.read(); if (state == null) return; const text = JSON.stringify(state);
  if (b.now === null) { b.now = text; undoPaint(key); return; } if (text === b.now) return;
  if (b.quiet && b.quiet(JSON.parse(b.now), state)) { b.now = text; return; }  // what happened by itself (a render's take arrived) is not a step
  b.past.push(b.now); if (b.past.length > UNDO_MOST) b.past.shift(); b.future = []; b.now = text; undoPaint(key); }
function undoGo(key, way) { const b = UNDO_BOOKS.get(key); if (!b) return; undoNote(key); const from = way === "back" ? b.past : b.future, to = way === "back" ? b.future : b.past; if (!from.length) return;
  to.push(b.now); b.now = from.pop(); b.busy = true; b.write(JSON.parse(b.now), way); // what drawing it again works out (a composed prompt) is not a step of its own
  setTimeout(() => { const state = b.read(); if (state != null) b.now = JSON.stringify(state); b.busy = false; undoPaint(key); }, 0); }
function undoBar(key, read, write, quiet) { const b = undoBook(key, read, write, quiet), one = (way, word, title) => el("button", { type: "button", class: "small fit", "data-undo": key, "data-way": way, title, disabled: !(way === "back" ? b.past : b.future).length, onclick: () => undoGo(key, way) }, word);
  setTimeout(() => undoNote(key), 0); return el("span", { class: "undo-bar" }, one("back", "Undo", "Go back one"), one("forward", "Redo", "Go forward again")); }
// anything done on the page: every book whose buttons are showing looks for a change
{ let wait = null; const look = () => { for (const key of new Set([...document.querySelectorAll("[data-undo]")].map(n => n.dataset.undo))) undoNote(key); }, soon = ms => { clearTimeout(wait); wait = setTimeout(look, ms); };
  for (const [name, ms] of [["input", UNDO_WAIT], ["wheel", UNDO_WAIT], ["change", 30], ["click", 30], ["pointerup", 30]]) document.addEventListener(name, () => soon(ms), { capture: true, passive: true }); }
// a Library action's panel: the buttons go before Close
function undoPanel(box, key, read, write) { const head = box.querySelector(".seghead"); if (head && head.lastChild) head.insertBefore(undoBar(key, read, write), head.lastChild); }
// what a form's state is, without what is not the person's doing (the jobs it started, what was read from the server)
const undoPick = (obj, leave) => { const out = {}; for (const k of Object.keys(obj)) if (!leave.includes(k)) out[k] = obj[k]; return out; };
document.addEventListener("keydown", e => { if (!(e.metaKey || e.ctrlKey) || e.altKey || e.key.toLowerCase() !== "z" || document.querySelector("dialog[open]")) return;
  const at = document.activeElement; if (at && at.matches("textarea,select,[contenteditable],input:not([type=checkbox],[type=radio],[type=range],[type=color])")) return;
  // a review note being drawn in the Editor: the keys take back its latest mark, not a step of the Timeline under it
  if (typeof reviewBusy === "function" && reviewBusy()) { e.preventDefault(); if (!e.shiftKey) { rvUndo(RV.draft); rvRefresh(); } return; }
  const bar = document.querySelector("[data-undo]"); if (bar) { e.preventDefault(); undoGo(bar.dataset.undo, e.shiftKey ? "forward" : "back"); } });
