"""The card shown while the pointer rests on an app, a Library action or a room (app/static/peek.js, peek-data.js),
run in node: python3 -m pytest tests/test_peek_page.py. Skipped where node is not installed."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from test_shell_page import need_node

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"
CARD = r"""
const { PEEK_DATA } = require(process.argv[2] + "/peek-data.js"); globalThis.PEEK_DATA = PEEK_DATA;
globalThis.ACT_NAME = { "continue": "Continue from its last frame", "+ timeline": "Add to the timeline", "use": "Make a clip from it", "last frame": "End a clip on it", "edit": "Edit the picture", "new angle": "A new camera angle", "Fix": "Fix one thing", "Notes": "Leave notes", "Describe now": "Describe it for search" };
globalThis.ART = { ready: new Set(["engine-video", "vault-library"]) };
globalThis.apLora = id => id === "style-transfer" ? { id, what: "A picture gives the clip its style.", notes: "Use one style picture.", author: "Ashmotv", licence_tag: "Apache-2.0", trigger: "style" }
  : id === "person-remover" ? { id, what: "Takes a person out.", author: "Akatz Labs", licence_tag: "MIT" } : null;
const { peekOf, peekPlace, PEEK_EX, PEEK_ACT, PEEK_BY } = require(process.argv[2] + "/peek.js");
// a card as the page draws it: what is a class, an attribute or a child's text
const card = ({ cls = "", attrs = {}, parts = {}, look = "", off = false, room = false }) => ({ disabled: off,
  matches: sel => sel.split(",").map(s => s.trim()).some(s => s === "[data-app]" ? "data-app" in attrs : s === ".am-card" ? cls === "am-card" : s.startsWith("#rooms") ? room : false),
  getAttribute: k => k in attrs ? attrs[k] : null, hasAttribute: k => k in attrs,
  closest: sel => sel === ".ap-look" && look ? { getAttribute: () => look } : null,
  querySelector: sel => sel === ".art img" ? (parts.img ? { src: parts.img, currentSrc: parts.img } : null) : sel in parts ? { textContent: parts[sel] } : null });
const out = {};
"""


def run(code: str) -> dict:
    need_node()
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "t.js"
        script.write_text(CARD + code + "\nconsole.log(JSON.stringify(out));")
        done = subprocess.run(["node", str(script), str(STATIC)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def app_ids() -> list[str]:
    """Every app of the Apps room that is not a look: a look's card reads the look's own words."""
    text = (STATIC / "apps.js").read_text()
    rows = text[text.index("const APPS = () => ["):text.index("function apAddLook")]
    return [m.group(1) for m in re.finditer(r'\{ id: "([a-z0-9-]+)"(.*?)(?=\n  \{ id: "|\n\];)', rows, re.S) if " lora: " not in m.group(2)]


def test_every_app_action_and_room_has_words_of_the_right_shape():
    ids = app_ids()
    assert len(ids) > 30 and {"remake", "faces", "layerlab", "notes", "remove", "turnaround"} <= set(ids)
    labels = re.findall(r'"([^"]+)"', (STATIC / "actions.js").read_text().split("const ACT_GROUPS = ")[1].split("const ACT_NAME")[0])
    labels = [l for l in labels if l not in ("Change it", "Go further", "Finish it")]
    rooms = re.findall(r'\{ id: "([a-z]+)", group:', (STATIC / "shell.js").read_text())
    out = run(f"""
      const ids = {json.dumps(ids)}, labels = {json.dumps(labels)}, rooms = {json.dumps(rooms)};
      out.apps = ids.filter(id => {{ const d = PEEK_DATA.apps[id]; return !(d && d.does && d.give && d.get); }});
      out.actions = labels.filter(l => {{ const p = peekOf(card({{ cls: "am-card", parts: {{ b: ACT_NAME[l] || l, span: "x" }} }})); return !(p && p.does && p.give && p.get); }});
      out.rooms = rooms.filter(id => !(PEEK_DATA.rooms[id] && PEEK_DATA.rooms[id].does));
      const every = [...Object.values(PEEK_DATA.apps), ...Object.values(PEEK_DATA.actions), ...Object.values(PEEK_DATA.rooms)];
      out.long = every.filter(d => d.does.length > 230 || (d.know || "").length > 200).length;
      out.fields = [...new Set(every.flatMap(Object.keys))].sort(); out.count = every.length;
      out.words = JSON.stringify(PEEK_DATA);""")
    assert out["apps"] == [] and out["actions"] == [] and out["rooms"] == [] and out["long"] == 0
    assert out["fields"] == ["does", "get", "give", "know", "time"] and out["count"] > 60
    # the brand's rules (docs/BRAND.md) and the house style: none of these in a card
    assert not re.search(r"TensorFold|uncensored|abliterated|—|!", out["words"])


def test_an_app_a_look_an_app_through_a_look_an_action_and_a_room():
    out = run("""
      const app = peekOf(card({ attrs: { "data-app": "faces" }, parts: { ".txt b": "Fix far faces", ".one": "A face far from the camera", ".k": "EFFECTS", img: "art/app-faces.webp" } }));
      out.app = [app.key, app.title, app.kicker, app.does === PEEK_DATA.apps.faces.does, !!app.give, !!app.get, app.src, app.example, app.by, app.off];
      const look = peekOf(card({ attrs: { "data-app": "style-transfer" }, look: "style-transfer", parts: { ".txt b": "Style transfer", ".one": "one", ".k": "STYLES" } }));
      out.look = [look.key, look.kicker, look.does, look.know, look.by, look.example[0]];
      const through = peekOf(card({ attrs: { "data-app": "remove" }, look: "person-remover", parts: { ".txt b": "Remove a person", ".one": "one", ".k": "EFFECTS" } }));
      out.through = [through.key, through.kicker, through.does === PEEK_DATA.apps.remove.does, through.by, through.example[0]];
      const off = peekOf(card({ attrs: { "data-app": "remake" }, off: true, parts: { ".txt b": "Remake", ".one": "Remake needs its models: bash oneshot-setup-spark.sh --remake", ".k": "PEOPLE" } }));
      out.off = [off.off, off.does === PEEK_DATA.apps.remake.does, off.by];
      const act = peekOf(card({ cls: "am-card", parts: { b: "Fix one thing", span: "Change one thing in this clip and keep the rest" } }));
      out.act = [act.key, act.kicker, act.does === PEEK_DATA.actions.fix.does, act.example[0]];
      const title = peekOf(card({ cls: "am-card", parts: { b: "Add a title", span: "x" } })); out.title = [title.key, title.does === PEEK_DATA.actions["lower-third"].does];
      const room = peekOf(card({ room: true, attrs: { "data-room": "video" }, parts: { ".lbl": "Video" } })); out.room = [room.key, room.title, room.kicker, room.src, room.does === PEEK_DATA.rooms.video.does];
      out.none = [peekOf(card({ room: true, attrs: { "data-room": "more" }, parts: {} })), peekOf(card({ cls: "am-card", parts: { b: "Something new", span: "x" } }))];
      out.unknown = peekOf(card({ attrs: { "data-app": "a-new-app" }, parts: { ".txt b": "New", ".one": "What it does", ".k": "STUDIO" } })).does;""")
    assert out["app"] == ["app:faces", "Fix far faces", "EFFECTS", True, True, True, "art/app-faces.webp", ["faces", "Before", "Fixed"], "Built on ComfyUI-H3-FaceRefine by Carasibana (MIT)", ""]
    assert out["look"] == ["look:style-transfer", "Look", "A picture gives the clip its style.", "Use one style picture.", "by Ashmotv · Apache-2.0 · trigger: style", "style-transfer"]
    assert out["through"] == ["app:remove", "EFFECTS", True, "its look is by Akatz Labs · MIT", "remove"]
    assert out["off"] == ["Remake needs its models: bash oneshot-setup-spark.sh --remake", True, "Viggle Remake is by Viggle AI (Apache-2.0)"]
    assert out["act"] == ["act:Fix", "Library action", True, "fix"] and out["title"] == ["act:Add a title", True]
    assert out["room"] == ["room:video", "Video", "Room", "art/engine-video.webp", True]
    assert out["none"] == [None, None] and out["unknown"] == "What it does"  # a card with no words of its own says its own line


def test_the_card_sits_beside_what_it_describes_and_whole_on_the_screen():
    out = run("""
      const r = (left, top, w = 300, h = 220) => ({ left, top, right: left + w, bottom: top + h, width: w, height: h });
      out.right = peekPlace(null, r(100, 100), 340, 400, 1400, 900); out.left = peekPlace(null, r(1050, 100), 340, 400, 1400, 900);
      out.low = peekPlace(null, r(100, 700), 340, 400, 1400, 900); out.under = peekPlace(null, r(20, 60, 335, 180), 340, 300, 375, 800);
      out.over = peekPlace(null, r(20, 560, 335, 180), 340, 300, 375, 800);""")
    assert out["right"] == [410, 100] and out["left"] == [700, 100]
    assert out["low"] == [410, 492]          # pulled up so its foot is on the screen
    assert out["under"] == [17.5, 250] and out["over"] == [17.5, 250]  # a phone-wide window: under the card, or over it when there is no room under


def test_every_example_still_is_a_file_listed_with_its_source_and_loaded_by_the_page():
    out = run("out.files = [...new Set(Object.values(PEEK_EX).map(e => e[0]))]; out.keys = Object.keys(PEEK_EX); out.by = Object.keys(PEEK_BY);")
    sources = (STATIC / "art" / "ART-SOURCES.md").read_text()
    for name in out["files"]:
        still = STATIC / "art" / "examples" / (name + ".webp")
        assert still.is_file() and still.stat().st_size <= 250 * 1024, name
        assert "examples/" + name + ".webp" in sources, name
    assert {p.stem for p in (STATIC / "art" / "examples").glob("*.webp")} == set(out["files"])
    assert all(k.split(":")[0] in ("app", "look") for k in out["keys"] + out["by"])
    page = (STATIC / "index.html").read_text()
    assert page.index('<script src="peek-data.js">') < page.index('<script src="peek.js">')
    credits = (ROOT / "CREDITS.md").read_text()
    for name in ("Josh Daws", "Viggle", "Carasibana", "Akatz Labs"):
        assert name in credits
