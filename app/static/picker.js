"use strict";
/* One way to choose a file, for every tool in the studio: pickMedia opens a sheet with everything in the Library (not only
   the newest takes), a search over file names and over what is in the clips, the folders, and an upload (a button or a
   drop). `need` is "video", "image", "audio", a list of them, or "any". `frames: true` adds a tab for taking a frame out
   of a clip where a picture is wanted. `many: true` keeps the sheet open and calls `then` for each one chosen. */
const PM_WORD = { video: "Clips", image: "Pictures", audio: "Sound", frame: "A frame of a clip" };
const PM_ONE = { video: "a clip", image: "a picture", audio: "a sound" };
const PM_ACCEPT = { video: ".mp4,.mov,video/mp4,video/quicktime", image: ".png,.jpg,.jpeg,.webp", audio: "audio/*,.wav,.mp3,.m4a,.aac,.flac,.ogg" };
const PM_FOLDERS = [["all", "Everything"], ["made", "Made here"], ["scouts", "Stills"], ["uploads", "Uploads"]];
const PM_MADE = ["renders", "exports", "projects", "slate", "agent", "qa"];
const PM_PAGE = 60;
const pmKinds = need => need === "any" ? ["video", "image", "audio"] : [].concat(need);
const pmWhen = s => s ? new Date(s * 1000).toLocaleDateString([], { month: "short", day: "numeric" }) + " · " + new Date(s * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
const pickButton = (label, options, attrs = {}) => el("button", { type: "button", class: "fit", ...attrs, onclick: () => pickMedia(typeof options === "function" ? options() : options) }, label);
function pmSend(one, progress) { return new Promise((resolve, reject) => { const data = new FormData(); data.append("file", one); const x = new XMLHttpRequest(); x.open("POST", "/api/upload");
  x.upload.onprogress = e => { if (e.lengthComputable) progress(Math.round(e.loaded / e.total * 100)); };
  x.onload = () => { let r = {}; try { r = JSON.parse(x.responseText); } catch {} if (r.path) resolve(r.path); else reject(new Error(r.error || r.detail || "The upload did not finish")); };
  x.onerror = () => reject(new Error("The upload did not finish")); x.send(data); }); }
function pickMedia({ need = "video", title = "Choose", then, many = false, frames = false, chosen = [] }) {
  const kinds = pmKinds(need), tabs = kinds.concat(frames && kinds.includes("image") ? ["frame"] : []), picked = new Set(chosen);
  let tab = tabs[0], folder = "all", q = "", shown = PM_PAGE, list = null, caps = new Map(), clip = null, wait = null, asked = 0;
  const said = el("div", { class: "note pm-said", role: "status" }), grid = el("div", { class: "pm-grid" }), foot = el("div", { class: "pm-foot" }), bar = el("div", { class: "pm-tabs" });
  const sheet = el("dialog", { class: "pm", "aria-label": title });
  const lazy = new IntersectionObserver(seen => { for (const s of seen) if (s.isIntersecting && s.target.dataset.src) { s.target.src = s.target.dataset.src; delete s.target.dataset.src; lazy.unobserve(s.target); } }, { root: grid, rootMargin: "200px" });
  const done = () => { clearTimeout(wait); lazy.disconnect(); for (const m of sheet.querySelectorAll("video,audio")) { m.pause(); m.removeAttribute("src"); m.load(); } sheet.close(); sheet.remove(); };
  const take = path => { if (tab === "frame" && path !== null && /\.(mp4|mov)$/i.test(path)) { clip = path; draw(); return; }
    if (many) { picked.add(path); then(path); draw(); return; } done(); then(path); };
  const up = el("input", { type: "file", class: "hide", accept: kinds.map(k => PM_ACCEPT[k]).concat(tabs.includes("frame") ? [PM_ACCEPT.video] : []).join(","), multiple: many, "aria-label": "Upload from this computer", onchange: () => send([...up.files]) });
  async function send(files) { for (const [i, one] of files.entries()) { try { const path = await pmSend(one, p => { said.textContent = `Uploading ${one.name}: ${p}%`; });
        const kind = /\.(mp4|mov)$/i.test(path) ? "video" : /\.(png|jpe?g|webp)$/i.test(path) ? "image" : "audio";
        said.textContent = ""; if (list) list.unshift({ path, kind, folder: "uploads", modified: Date.now() / 1000, size: one.size });
        if (!many && i) break;
        // a clip sent where a picture is wanted: its frame is taken first; any other kind this sheet does not take is turned away
        if (kind === "video" && tabs.includes("frame") && !kinds.includes("video")) { tab = "frame"; shown = PM_PAGE; clip = path; draw(); return; }
        if (!kinds.includes(kind)) { said.textContent = `${one.name}: this needs ${kinds.map(k => PM_ONE[k]).join(" or ")}`; return; }
        take(path); if (!many) return; } catch (e) { said.textContent = one.name + ": " + e.message; return; } } }
  const matches = m => { if (m.kind !== (tab === "frame" ? "video" : tab)) return false; if (folder === "made" && !PM_MADE.includes(m.folder)) return false; if (folder !== "all" && folder !== "made" && m.folder !== folder) return false;
    const words = q.trim().toLowerCase(); return !words || m.path.toLowerCase().includes(words) || caps.has(m.path); };
  function tile(m) { const name = m.path.split("/").pop(), attrs = { class: "tile pm-t" + (picked.has(m.path) || clip === m.path ? " on" : ""), role: "button", tabindex: "0", title: caps.get(m.path) || m.path, "data-path": m.path, onclick: () => take(m.path), onkeydown: e => { if (e.key === "Enter") take(m.path); } };
    let view;
    if (m.kind === "image") view = el("img", { src: file(m.path), alt: "", loading: "lazy" });
    else if (m.kind === "audio") view = el("audio", { src: file(m.path), controls: true, preload: "none", onclick: e => e.stopPropagation() });
    else { view = el("video", { "data-src": file(m.path) + "#t=0.5", preload: "metadata", playsinline: true, onmouseenter: e => e.target.play().catch(() => {}), onmouseleave: e => e.target.pause() }); view.muted = true; lazy.observe(view); }
    return el("div", attrs, view, el("div", { class: "cap" }, el("span", {}, name)), caps.get(m.path) ? el("div", { class: "pm-what" }, caps.get(m.path)) : null, el("div", { class: "pm-when" }, pmWhen(m.modified))); }
  function draw() { bar.replaceChildren(tabs.length > 1 ? el("div", { class: "seg-ctl", role: "radiogroup", "aria-label": "Kind" }, tabs.map(t => el("button", { type: "button", role: "radio", "aria-checked": t === tab ? "true" : "false", class: t === tab ? "on" : "", onclick: () => { tab = t; shown = PM_PAGE; clip = null; draw(); } }, PM_WORD[t]))) : "",
      el("div", { class: "chips" }, PM_FOLDERS.filter(([id]) => id !== "scouts" || tab === "image").map(([id, word]) => el("button", { type: "button", class: "small" + (folder === id ? " on" : ""), onclick: () => { folder = id; shown = PM_PAGE; draw(); } }, word))));
    lazy.disconnect();
    if (list === null) { grid.replaceChildren(el("div", { class: "note" }, "Reading the Library…")); foot.replaceChildren(); return; }
    const found = list.filter(matches);
    grid.replaceChildren(...(found.length ? found.slice(0, shown).map(tile) : [el("div", { class: "note" }, q.trim() ? "Nothing matches that." : `Nothing here yet. Upload ${PM_ONE[tab === "frame" ? "video" : tab]}, or make one and come back.`)]));
    const more = found.length > shown ? el("button", { type: "button", class: "small fit", onclick: () => { shown += PM_PAGE; draw(); } }, "Show more") : null, at = el("input", { type: "number", min: 0, step: 0.1, placeholder: "seconds", "aria-label": "The frame at this many seconds" });
    const grab = async when => { try { said.textContent = "Taking the frame…"; const r = await api("/api/frame", { path: clip, at: when }); said.textContent = ""; clip = null; tab = "image"; take(r.path); } catch (e) { said.textContent = e.message; } };
    foot.replaceChildren(el("span", { class: "note m-flat" }, found.length ? `${Math.min(shown, found.length)} of ${found.length}` : ""), more || "", el("span", { style: "flex:1" }),
      ...(clip ? [el("button", { type: "button", class: "small fit", onclick: () => grab("first") }, "First frame"), el("button", { type: "button", class: "small fit", onclick: () => grab("last") }, "Last frame"), at,
          el("button", { type: "button", class: "small fit", onclick: () => at.value === "" ? (said.textContent = "Type the seconds first") : grab(Number(at.value)) }, "Frame at time")] : many ? [el("button", { type: "button", class: "small hot fit", onclick: done }, "Done")] : [])); }
  const search = el("input", { type: "search", placeholder: "Search by name, or what is in the clip", "aria-label": "Search", oninput: e => { q = e.target.value; shown = PM_PAGE; draw(); clearTimeout(wait); const mine = ++asked;
    wait = setTimeout(async () => { const words = q.trim(); if (!words) return; try { const r = await api("/api/library/search?q=" + encodeURIComponent(words) + "&limit=200"); if (mine !== asked) return; caps = new Map((r.items || []).map(m => [m.path, m.caption || ""])); draw(); } catch {} }, 250); } });
  put(sheet, el("div", { class: "pm-head" }, el("h2", {}, title), el("span", { style: "flex:1" }), el("button", { type: "button", class: "small", onclick: done }, "Close")),
    el("div", { class: "pm-find" }, search, el("button", { type: "button", class: "hot fit", onclick: () => up.click() }, "Upload"), up), bar, said, grid, foot);
  sheet.addEventListener("cancel", e => { e.preventDefault(); done(); });
  sheet.addEventListener("dragover", e => { e.preventDefault(); sheet.classList.add("over"); }); sheet.addEventListener("dragleave", e => { if (e.target === sheet) sheet.classList.remove("over"); });
  sheet.addEventListener("drop", e => { e.preventDefault(); sheet.classList.remove("over"); const files = [...e.dataTransfer.files]; if (files.length) send(many ? files : files.slice(0, 1)); });
  document.body.append(sheet); sheet.showModal(); draw(); search.focus();
  api("/api/library?limit=20000").then(all => { list = all; draw(); }, e => { list = []; said.textContent = e.message; draw(); }); }
// a Library action's panel: the same action on another clip or picture
const actChange = o => pickButton("Change", () => ({ need: /\.(mp4|mov)$/i.test(o.path) ? "video" : "image", title: "Choose what to work on", then: path => actOpen(o.kind, path) }), { class: "small fit" });
