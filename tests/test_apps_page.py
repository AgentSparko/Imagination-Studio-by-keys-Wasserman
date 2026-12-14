"""Apps & Looks (app/static/apps.js): every tool and every look as a one-click app, run in node with the page's helpers stood in for (as
tests/test_shell_page.py): python3 -m pytest tests/test_apps_page.py. Skipped where node is not installed."""
from test_shell_page import FILES, run as shell_run
import test_shell_page

APPS_FILES = FILES + ["edit.js", "actions.js", "swap.js", "apps.js"]

SETUP = """
globalThis.ART = { ready: new Set(["start-clip", "look-camera-motion"]) };
globalThis.ICON = globalThis.ICON || {}; globalThis.mark = id => el("span", {}, id);
globalThis.LORAS = [{ id: "camera-motion", name: "Camera Motion", author: "Someone", page: "https://example.invalid/camera", licence_tag: "Apache-2.0", builtin: true, installed: true, status: "ready", strength: 0.9, styles: { "Push-in": "slow push-in" } },
  { id: "combat-base-v2", name: "Combat Base V2", author: "A. Author", licence: "Its own licence text.", licence_tag: "None stated", size: 300000000, builtin: true, installed: false, status: "ready" },
  { id: "orbit-360", name: "360° Orbit", builtin: true, installed: false, status: "unsupported", why: "DGX Spark only" },
  { id: "video-upscaler", name: "Video Upscaler LoRA", author: "An Upscaler", builtin: true, installed: false, status: "action", action: "upscale" },
  { id: "person-remover", name: "Person Remover", author: "A Remover", builtin: true, installed: true, status: "action", action: "remove" },
  { id: "wk-noir", name: "My noir", trigger: "wk_noir", trained: true, installed: true, status: "ready", strength: 1 },
  { id: "new-kind", name: "New Kind", what: "A look no app names yet", category: ["camera"], builtin: true, installed: true, status: "ready" }];
globalThis.HUB = { q: "", tab: "all", mine: false, groups: [] }; globalThis.loads = 0; globalThis.loadLoras = async () => { loads++; };
globalThis.watched = 0; globalThis.hubWatch = () => { watched++; }; globalThis.sizeText = b => Math.round(b / 1e6) + " MB";
globalThis.confirms = []; globalThis.confirm = m => { confirms.push(String(m)); return true; }; TABS.push("Apps");
const look = (root, id) => find(root, n => n.attrs && n.attrs["data-look"] === id);
ACT.state = { upscale: { ready: false, why: "Install the Video Upscaler LoRA first" }, remove: { ready: true }, turnaround: { ready: true } };
SWAP.state = { ready: true };
globalThis.document.querySelector = () => null;
const cards = root => { const out = []; const walk = n => { if (!n || typeof n !== "object") return; if (Array.isArray(n)) return n.forEach(walk);
  if (n.attrs && n.attrs["data-app"]) out.push(n); walk(n.kids); }; walk(root); return out; };
const card = (root, id) => cards(root).find(n => n.attrs["data-app"] === id);
"""


def run(code: str) -> dict:
    saved = test_shell_page.FILES
    test_shell_page.FILES = APPS_FILES
    try:
        return shell_run(SETUP + code)
    finally:
        test_shell_page.FILES = saved


def test_apps_is_a_room_of_its_own_above_the_engines():
    out = run("""tab = "Apps"; out.room = roomOf("Apps").id; out.first = GROUPS[0].id; out.name = TAB_NAMES.Apps;
      out.icon = !!ICON.apps;""")
    assert out == {"room": "apps", "first": "apps", "name": "Apps & Looks", "icon": True}


def test_every_category_has_apps_and_ids_are_unique():
    out = run("""const all = APPS(); out.ids = all.map(a => a.id); out.cats = [...new Set(all.map(a => a.cat))];
      out.known = AP_CATS.map(c => c.id);""")
    assert len(out["ids"]) == len(set(out["ids"]))
    assert set(out["cats"]) == set(out["known"])
    assert {"swap", "angles", "speech", "upscale", "captions", "director", "suite-blockout"} <= set(out["ids"])


def test_a_look_is_a_card_that_is_used_installed_there_or_says_why():
    out = run("""const v = viewApps();
      card(v, "camera").attrs.onclick(); out.used = [tab, C.goes, C.loras.map(l => l.id)];
      tab = "Apps"; out.need = text(card(viewApps(), "fight")); await card(viewApps(), "fight").attrs.onclick();
      out.install = [tab, confirms[0], calls.map(c => c[0]).filter(p => p.includes("/install")), loads, watched > 0];
      LORAS[1].installing = { stage: "downloading", done: 3, of: 4 }; out.busy = text(card(viewApps(), "fight")); card(viewApps(), "fight").attrs.onclick(); out.said = toasts.slice(-1)[0];
      LORAS[1].installing = { stage: "failed", error: "The address did not answer." }; out.failed = [text(card(viewApps(), "fight")), text(look(viewApps(), "combat-base-v2"))];
      out.vr = [card(viewApps(), "orbit").attrs.disabled, text(card(viewApps(), "orbit")), !!button(look(viewApps(), "orbit-360"), "Remove")];""")
    assert out["used"] == ["Create", "video", ["camera-motion"]]
    assert "Install" in out["need"]
    # the card installs its look where it is: the licence first, then the download, watched; no other room is opened
    assert out["install"][0] == "Apps" and "Its own licence text." in out["install"][1] and "300 MB" in out["install"][1]
    assert out["install"][2] == ["/api/loras/combat-base-v2/install"] and out["install"][3] >= 1 and out["install"][4]
    assert "downloading 75%" in out["busy"] and "downloading" in out["said"]
    assert "Try again" in out["failed"][0] and "The address did not answer." in out["failed"][1]
    assert out["vr"][0] is True and "DGX Spark only" in out["vr"][1] and out["vr"][2] is False


def test_under_a_look_are_its_author_its_licence_and_remove():
    out = run("""const v = viewApps(), cam = look(v, "camera-motion"), by = find(cam, n => n.tag === "a");
      out.by = [text(by.kids), by.attrs.href, by.attrs.rel]; out.tag = text(cam).includes("Apache-2.0");
      out.fight = [text(look(v, "combat-base-v2")).includes("by A. Author"), text(look(v, "combat-base-v2")).includes("300 MB"), !!button(look(v, "combat-base-v2"), "Remove")];
      globalThis.api = async (path, body, method) => { calls.push([path, body, method || ""]); return {}; };
      C.loras = [{ id: "camera-motion", strength: 1 }]; await button(cam, "Remove").attrs.onclick(); out.removed = [calls.find(c => c[2] === "DELETE")[0], C.loras.length, confirms.slice(-1)[0]];
      out.plain = !!look(v, "text-video") || !!find(card(v, "text-video"), n => n.attrs && n.attrs.class === "ap-by");
      out.credit = text(v).includes("its author's work under its own licence");""")
    assert out["by"] == ["by Someone", "https://example.invalid/camera", "noopener"] and out["tag"]
    assert out["fight"] == [True, True, False]                           # not installed: its size, and nothing to remove
    assert out["removed"][0] == "/api/loras/camera-motion" and out["removed"][1] == 0 and "Camera Motion" in out["removed"][2]
    assert out["plain"] is False and out["credit"]


def test_a_library_action_installs_the_look_it_needs_on_its_own_card():
    out = run("""let v = viewApps(); out.need = text(card(v, "upscale")); out.off = card(v, "upscale").attrs.disabled; out.by = text(look(v, "video-upscaler"));
      await card(v, "upscale").attrs.onclick(); out.calls = calls.map(c => c[0]).filter(p => p.includes("/install"));
      out.remove = [!!look(v, "person-remover"), !!button(look(v, "person-remover"), "Remove"), card(v, "remove").attrs.disabled];
      LORAS[3].installed = true; v = viewApps(); out.then = [card(v, "upscale").attrs.disabled, text(card(v, "upscale"))];""")
    assert "Install" in out["need"] and out["off"] is False and "by An Upscaler" in out["by"]
    assert out["calls"] == ["/api/loras/video-upscaler/install"]
    assert out["remove"] == [True, True, False]
    assert out["then"][0] is True and "Install the Video Upscaler LoRA first" in out["then"][1]   # the action's own word on what else is missing


def test_looks_no_app_names_are_cards_too_and_my_looks_holds_train_add_and_your_own():
    out = run("""const all = APPS(), by = id => all.find(a => a.id === id);
      out.own = [by("look-wk-noir").cat, by("look-wk-noir").title, by("look-new-kind").cat, by("train").cat, by("add-look").cat, !!by("all-looks")];
      out.once = all.filter(a => a.lora === "camera-motion").length; out.noAction = !!by("look-video-upscaler");
      AP.cat = "mine"; let v = viewApps(); out.mine = cards(v).map(n => n.attrs["data-app"]); out.trained = text(look(v, "wk-noir"));
      card(v, "train").attrs.onclick(); out.train = tab; tab = "Apps";
      card(viewApps(), "add-look").attrs.onclick(); v = viewApps(); out.form = text(v).includes("Download address"); out.open = LK.open;
      answers["/api/loras"] = { id: "mine-1", name: "Mine", url: "https://example.invalid/x.safetensors", installed: false };
      LK.form.name = "Mine"; LK.form.styles = "A = one.; B = two."; await button(v, "Add the look").attrs.onclick();
      const post = calls.find(c => c[0] === "/api/loras" && c[1]); out.post = [post[1].name, post[1].styles, calls.some(c => c[0] === "/api/loras/mine-1/install"), LK.open];""")
    assert out["own"] == ["mine", "My noir", "camera", "mine", "mine", False]
    assert out["once"] == 1 and out["noAction"] is False                 # a look an app names, or a Library action needs, has no second card
    assert out["mine"] == ["train", "add-look", "look-wk-noir"] and "trained here" in out["trained"]
    assert out["train"] == "Train" and out["form"] and out["open"] is True
    assert out["post"] == ["Mine", {"A": "one.", "B": "two."}, True, False]


def test_looks_only_and_installed_only_narrow_the_room_to_its_loras():
    out = run("""const ids = () => cards(viewApps()).map(n => n.attrs["data-app"]);
      AP.looks = true; out.looks = ids(); AP.mine = true; out.mine = ids(); AP.mine = false;
      const all = find(viewApps(), n => n.attrs && n.attrs["data-install-all"]); out.all = all ? text(all) : "";
      AP.looks = false; AP.q = "a. author"; out.author = ids(); AP.q = "wk_noir"; out.trigger = ids(); AP.q = "";
      out.switches = ["Looks only", "Installed only"].map(l => !!find(viewApps(), n => n.attrs && n.attrs["aria-label"] === l));""")
    assert "fight" in out["looks"] and "camera" in out["looks"] and "look-wk-noir" in out["looks"] and "text-video" not in out["looks"] and "upscale" not in out["looks"]
    assert "camera" in out["mine"] and "fight" not in out["mine"]
    assert out["all"] == ""                                               # one look to install: its own card does it
    assert out["author"] == ["fight"] and out["trigger"] == ["look-wk-noir"]
    assert out["switches"] == [True, False]                               # Installed only comes with Looks only


def test_a_library_action_asks_for_the_take_first_then_opens_its_panel():
    out = run("""globalThis.pickMedia = o => { out.asks = [o.need, o.title]; o.then("renders/a.mp4"); };
      card(viewApps(), "restyle").attrs.onclick();
      out.opened = [ACT.open && ACT.open.kind, ACT.open && ACT.open.path, tab];
      LORAS.find(r => r.id === "video-upscaler").installed = true;  // its look is here: what else is missing is the action's own word
      out.upscale = [card(viewApps(), "upscale").attrs.disabled, text(card(viewApps(), "upscale"))];""")
    assert out["asks"][0] == "video" and "choose the clip" in out["asks"][1]
    assert out["opened"] == ["restyle", "renders/a.mp4", "Library"]
    assert out["upscale"][0] is True and "Video Upscaler" in out["upscale"][1]


def test_search_and_categories_narrow_the_gallery():
    out = run("""AP.q = "orbit"; out.q = cards(viewApps()).map(n => n.attrs["data-app"]); AP.q = "";
      AP.cat = "sound"; out.cat = cards(viewApps()).map(n => n.attrs["data-app"]); AP.cat = "all";
      AP.q = "genjutsu"; out.gen = cards(viewApps()).map(n => n.attrs["data-app"]); AP.q = "zzzz"; out.none = text(viewApps()).includes("No app matches");""")
    assert "orbit" in out["q"] and "voice" not in out["q"]
    assert out["cat"] == ["voice", "song", "foley"]
    assert out["gen"] == ["swap"]
    assert out["none"] is True


def test_every_app_is_in_the_palette():
    out = run("""const a = (ico, label, hint, run, words) => ({ label, hint }); out.n = appsPalette(a).length; out.all = APPS().length;
      out.room = palActions().some(x => x.label === "Apps & Looks");""")
    assert out["n"] == out["all"] and out["room"] is True


def test_no_two_apps_show_the_same_drawing():
    """With every picture of the art list made, each app card has a drawing of its own (a look's card shows its look's)."""
    import json
    from pathlib import Path
    art = Path(__file__).resolve().parent.parent / "app" / "static" / "art"
    slots = [s["name"] for s in json.loads((art / "ART-MANIFEST.json").read_text())["slots"] if s["ready"]]
    out = run(f"""ART.ready = new Set({json.dumps(slots)});
      const seen = {{}}; for (const a of APPS()) if (a.art && !a.lora && !a.look) (seen[a.art] = seen[a.art] || []).push(a.id);
      out.shared = Object.entries(seen).filter(([, ids]) => ids.length > 1);
      out.own = ["cinema-studio", "train", "add-look"].map(id => APPS().find(a => a.id === id).art);""")
    assert out["own"] == ["app-cinema-studio", "app-train", "app-add-look"]
    for name in out["own"]:
        assert (art / (name + ".webp")).stat().st_size <= 250 * 1024
    # the same drawing saved under two names: one picture, two cards
    same = {"act-story-slate": "vault-suite", "act-image-looks": "vault-looks", "act-edit-library": "vault-library"}
    used = run(f"""ART.ready = new Set({json.dumps(slots)}); out.art = APPS().filter(a => !a.lora && !a.look).map(a => a.art).filter(Boolean);""")["art"]
    assert out["shared"] == [] and not [a for a, b in same.items() if a in used and b in used]
