"""What a look's card does (app/static/looks.js): install with the licence asked first, put it on the clip, remove,
and the form for a LoRA of your own; run in node with the page's helpers stood in for. The cards themselves are in
Apps & Looks (tests/test_apps_page.py). python3 tests/test_looks_page.py. Skipped where node is not installed."""
import json
import subprocess
import tempfile
from pathlib import Path

from test_shell_page import need_node

ROOT = Path(__file__).resolve().parent.parent
FILES = ["shell.js", "engines.js", "home.js", "looks.js"]
HARNESS = r"""
const vm = require("vm"), fs = require("fs");
globalThis.S = { platform: "spark", platform_label: "DGX SPARK", long: {}, ref2va: true };
globalThis.TABS = ["Home", "Story", "Image", "Video", "Previs", "Sound", "Edit", "Create", "Production", "Import", "Motion Previs", "Agent", "Voice", "Music", "Editor", "Library", "Looks", "Machine", "Sparks", "Brains", "Tutorial"];
globalThis.tab = "Looks"; globalThis.renders = 0; globalThis.render = () => { renders++; };
globalThis.toasts = []; globalThis.toast = t => toasts.push(String(t));
globalThis.calls = []; globalThis.answers = {};
globalThis.api = async (path, body, method) => { calls.push([path, body, method || ""]); if (path in answers) { const a = answers[path]; if (a instanceof Error) throw a; return a; } return {}; };
globalThis.jobs = []; globalThis.poll = async () => {};
globalThis.window = { scrollTo() {} }; globalThis.history = { replaceState() {} }; globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.document = { querySelector() { return null; }, querySelectorAll() { return []; }, body: { classList: { toggle() {} } }, activeElement: { matches() { return false; } } };
globalThis.$ = () => null; globalThis.location = {}; globalThis.fetch = async () => ({ ok: false, json: async () => ({}) });
globalThis.C = { step: 0, goes: "image", start: "own", loras: [] };
globalThis.SL = {}; globalThis.sync = () => {}; globalThis.changed = () => {};
globalThis.confirms = []; globalThis.confirm = m => { confirms.push(String(m)); return true; };
globalThis.LORAS = []; globalThis.LORA_NEEDS = { text: "Text or first frame", image: "A picture to edit", action: "A Library action" };
globalThis.HUB = { open: false, browse: false, tab: "all", q: "", mine: false, groups: [], timer: null };
globalThis.loads = 0; globalThis.loadLoras = async () => { loads++; }; globalThis.watched = 0; globalThis.hubWatch = () => { watched++; };
globalThis.edUsed = []; globalThis.edUse = r => edUsed.push(r.id); globalThis.sizeText = b => Math.round(b / 1e6) + " MB";
const text = node => node == null || node === false ? "" : typeof node !== "object" ? String(node) : Array.isArray(node) ? node.map(text).join(" ") : [node.attrs && node.attrs.placeholder, node.attrs && node.attrs.title, text(node.kids)].filter(Boolean).join(" ");
globalThis.text = text;
globalThis.el = (tag, attrs = {}, ...kids) => { const n = { tag, attrs, kids: kids.flat(), value: attrs.value || "", addEventListener() {}, classList: { add() {}, remove() {}, toggle() {} } };
  n.replaceChildren = (...k) => { n.kids = k.flat(); }; n.append = (...k) => n.kids.push(...k.flat()); n.replaceWith = () => {}; return n; };
globalThis.put = (node, ...kids) => node.kids.push(...kids.flat()); globalThis.field = (label, node) => el("div", {}, label, node);
const find = (node, test) => !node || typeof node !== "object" ? null : Array.isArray(node) ? node.map(n => find(n, test)).find(Boolean) || null : test(node) ? node : find(node.kids, test);
globalThis.find = find; globalThis.button = (root, words) => find(root, n => n.tag === "button" && text(n).includes(words));
globalThis.card = (root, id) => find(root, n => n.attrs && n.attrs["data-lora"] === id);
for (const f of process.argv.slice(3)) vm.runInThisContext(fs.readFileSync(f, "utf8"));
vm.runInThisContext(`(async () => { const out = {}; ${fs.readFileSync(process.argv[2], "utf8")}; console.log(JSON.stringify(out)); })().catch(e => { console.error(e); process.exit(1); });`);
"""

SETUP = """LORAS = [
  { id: "wasserman-80s-horror", name: "Wasserman 80s Horror", author: "A. Author", what: "VHS and 16mm horror", builtin: true, usable: true, installed: true, styles: { VHS: "shot on VHS.", "16mm": "on film." }, strength: 1, category: ["wasserman", "style"], licence_tag: "CC-BY" },
  { id: "camera-motion", name: "Camera Motion", author: "Someone", what: "Moves the camera", builtin: true, usable: false, installed: false, category: ["camera"], licence: "Its own licence text.", size: 300000000 },
  { id: "qwen-multiple-angles", name: "Multiple Angles", target: "image", needs: "image", builtin: true, usable: true, installed: true, category: ["camera"] },
  { id: "far-away", name: "Far Away", status: "unsupported", why: "Needs another base.", builtin: true, installed: false, category: ["fun"] }];
HUB.groups = [{ id: "wasserman", name: "Wasserman" }, { id: "camera", name: "Camera" }, { id: "fun", name: "Fun" }, { id: "empty", name: "Empty" }];
"""


def run(code: str) -> dict:
    need_node()
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "harness.js").write_text(HARNESS)
        (Path(scratch) / "test.js").write_text(SETUP + code)
        done = subprocess.run(["node", str(Path(scratch) / "harness.js"), str(Path(scratch) / "test.js"), *[str(ROOT / "app/static" / f) for f in FILES]],
                              capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_install_asks_with_the_licence_then_installs():
    out = run("""await lookInstall([LORAS[1]]); out.confirm = confirms[0]; out.calls = calls.map(c => c[0]); out.watched = watched; out.loads = loads;
      globalThis.confirm = () => false; calls.length = 0; await lookInstall([LORAS[1]]); out.declined = calls.length;
      await lookInstall([]); out.none = toasts.pop();""")
    assert "Its own licence text." in out["confirm"] and "Camera Motion" in out["confirm"] and "300 MB" in out["confirm"]
    assert "/api/loras/camera-motion/install" in out["calls"] and out["watched"] >= 1 and out["loads"] >= 1
    assert out["declined"] == 0 and "Nothing to download" in out["none"]


def test_a_look_goes_on_the_clip_once_and_remove_takes_it_off():
    out = run("""lookUseVideo(LORAS[0]); out.loras = C.loras; out.goes = C.goes; out.start = C.start; out.tab = tab; out.toast = toasts.pop();
      lookUseVideo(LORAS[0]); out.count = C.loras.length;
      await lookRemove(LORAS[0]); out.removed = calls.find(c => c[2] === "DELETE"); out.after = C.loras.length;""")
    assert out["loras"] == [{"id": "wasserman-80s-horror", "strength": 1, "style": "VHS"}]
    assert out["goes"] == "video" and out["start"] == "own" and out["tab"] == "Create" and out["toast"] == "Look on: Wasserman 80s Horror"
    assert out["count"] == 1
    assert out["removed"][0] == "/api/loras/wasserman-80s-horror" and out["after"] == 0


def test_the_form_adds_a_look_of_your_own_and_installs_it():
    out = run("""answers["/api/loras"] = { id: "mine-1", name: "Mine", url: "https://example.invalid/x.safetensors", installed: false };
      LK.open = true; const form = lookForm(); out.form = text(form);
      LK.form.name = "Mine"; LK.form.styles = "A = one.; B = two."; await button(form, "Add the look").attrs.onclick();
      const post = calls.find(c => c[0] === "/api/loras" && c[1]); out.post = post[1]; out.inst = calls.some(c => c[0] === "/api/loras/mine-1/install"); out.open = LK.open;
      LK.open = true; button(lookForm(), "Cancel").attrs.onclick(); out.cancelled = LK.open;""")
    assert "Download address" in out["form"]
    assert out["post"]["name"] == "Mine" and out["post"]["styles"] == {"A": "one.", "B": "two."} and out["inst"] and out["open"] is False
    assert out["cancelled"] is False


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
