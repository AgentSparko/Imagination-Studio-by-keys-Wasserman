"""The Tutorial tab's lessons for the Music tab's two song engines and for Character Swap (app/static/index.html,
lessons()), run in node: python3 -m pytest tests/test_tutorial_lessons.py. "Show me in the app" must point at a
control the tab really draws (app/static/music.js, app/static/swap.js). Skipped without node."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from test_shell_page import need_node

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spark"))
import swap  # noqa: E402  (the panel's estimates: app/swap.py)

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
SWAP_JS = (ROOT / "app/static/swap.js").read_text(encoding="utf-8")
MUSIC_JS = (ROOT / "app/static/music.js").read_text(encoding="utf-8")


def lessons_source() -> str:
    start = HTML.index("function lessons()")
    depth, end = 0, None
    for i in range(HTML.index("{", start), len(HTML)):
        depth += 1 if HTML[i] == "{" else -1 if HTML[i] == "}" else 0
        if depth == 0:
            end = i + 1
            break
    assert end, "lessons() did not close"
    return HTML[HTML.index("const BAKER = "):start] + HTML[start:end]


def run(body: str):
    need_node()
    script = r"""
const vm = require("vm"), fs = require("fs");
globalThis.location = { port: "7870" };
globalThis.S = { platform: "spark", platform_label: "DGX SPARK · NVIDIA GB10 · H3-CUDA", turbo: false, x2: false, sharp: null,
  custom: { sides: [256, 1344], steps: [1, 40] }, home: "/studio", ref2va: false, voice: {} };
globalThis.cardFace = () => false;
vm.runInThisContext(fs.readFileSync(process.argv[2], "utf8"));
const out = {};
const lesson = id => lessons().find(l => l.id === id);
""" + body + "\nconsole.log(JSON.stringify(out));\n"
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "lessons.js").write_text(lessons_source())
        (Path(scratch) / "harness.js").write_text(script)
        done = subprocess.run(["node", str(Path(scratch) / "harness.js"), str(Path(scratch) / "lessons.js")],
                              capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_music_lesson_names_both_engines_and_points_at_the_picker_where_it_is_drawn():
    out = run("""
      const pick = () => { const L = lesson("music"); const st = L.steps.find(s => s.t === "Choose the song engine");
        return { title: L.title, first: L.steps[0].d.join(" "), body: st.d.join(" "), tip: st.tip, go: st.go, all: JSON.stringify(L) }; };
      out.none = pick();
      S.music = { engine: "yue2", engines: { yue2: { installed: true, available: true }, music3: { available: true } } }; out.yue = pick();
      S.music = { engine: "music3", engines: { yue2: { installed: false, available: false }, music3: { available: true } } }; out.mac = pick();
    """)
    yue, mac, none = out["yue"], out["mac"], out["none"]
    assert yue["title"] == "A song with YuE2 or MiniMax-Music3"
    assert "YuE2" in yue["first"] and "MiniMax-Music3" in yue["first"] and "On a Mac it is MiniMax-Music3 alone" in yue["first"]
    assert yue["go"] == {"tab": "Music", "spot": "YuE2"} and "Song engine" in yue["body"]
    assert "CC BY-NC 4.0" in yue["tip"] and "company needs the authors' licence" in yue["tip"]
    assert "about 48 s with YuE2" in yue["all"] and "Download score" in yue["all"]
    for other in (mac, none):  # no picker: Show me goes to the tab's heading
        assert other["go"] == {"tab": "Music", "spot": "Music"} and "oneshot-setup-spark.sh --yue2" in other["body"]
    # the spot is the picker's own button, named as music.js names it
    assert 'yue2: "YuE2"' in MUSIC_JS and '"aria-label": "Song engine"' in MUSIC_JS


def test_the_character_swap_lesson_points_at_the_panel_s_real_controls():
    out = run("""
      const L = lesson("swap"); out.track = L.track; out.title = L.title; out.steps = L.steps.map(s => [s.t, s.go]);
      out.text = JSON.stringify(L); out.library = lessons().filter(l => l.track === "Library").map(l => l.id);
    """)
    assert out["track"] == "Library" and out["title"] == "Character Swap" and out["library"] == ["library", "actions", "swap"]
    spots = [go["spot"] for _, go in out["steps"]]
    assert all(go["tab"] == "Library" for _, go in out["steps"])
    assert spots == ["Swap the character", "The character", "Part starts at", "Quality",
                     "Put the character in the first frame first", "Swap the character"]
    # each spot starts the text of a label or button swap.js draws
    for spot in spots:
        assert ('"' + spot) in SWAP_JS, spot
    text = out["text"]
    fast, high = (round(swap.estimate(5, q) / 60) for q in (480, 768))  # the panel's own figure: swapMinutes
    for said in ("5 to 15 second", "Fast · 480p", "High · 768p", "hard cut", "opens on nobody", "On a Mac",
                 "not licensed for use in the EU, the UK, South Korea or the US", f"about {fast} minutes at Fast, about {high} at High",
                 "a little over twice as long", "one more for about every 4.4 seconds"):
        assert said in text, said


def test_the_swap_times_in_the_guides_and_the_tutorial_are_the_panels():
    import swap_plan as plan

    names = {1: "one", 2: "two", 3: "three", 4: "four"}
    rows = []
    for n in (5, 8, 10, 15):
        windows = len(plan.windows(plan.part_frames(n)))
        rows.append(f"| {n} s, {names[windows]} window{'s' if windows > 1 else ''} | about {round(swap.estimate(n, 480) / 60)} min | "
                    f"about {round(swap.estimate(n, 768) / 60)} min |")
    table = "\n".join(rows)
    guide, history, tutorial = ((ROOT / name).read_text(encoding="utf-8")
                                for name in ("docs/user-guide.md", "docs/changelog.md", "TUTORIAL.md"))
    assert table in guide and table in tutorial, table
    fast, high = (round(swap.estimate(5, q) / 60) for q in (480, 768))
    assert f"a 5 s part in\n  about **{fast} minutes** at Fast and about **{high} minutes** at High" in history
    assert "a little over twice as long" in tutorial and "a little over twice as long" in guide


# ---------- Learn: every feature taught, every lesson reachable, every picture and room real ----------
ART = ROOT / "app/static/art"
TABS = json.loads(HTML[HTML.index("const TABS = ") + len("const TABS = "):].split(";", 1)[0])
# every lesson the page can show, with every optional part of the studio there (Ref2VA, Sharp, a DGX Spark)
EVERYTHING = """
  globalThis.refWord = () => "Reference pictures"; S.ref2va = true; S.sharp = { name: "Wasserman Sharp Spec" };
  out.lessons = lessons().map(l => ({ id: l.id, track: l.track, title: l.title, sub: l.sub, art: l.art || null,
    steps: l.steps.map(s => ({ t: s.t, n: s.d.length, go: s.go || null })) }));
  out.goals = GOALS; out.tracks = Object.keys(TRACKS);
"""
NEW_FEATURES = {"tour": "Start here", "apps": "Apps", "looks": "Apps", "train": "Apps", "remake": "Change a clip", "restyle": "Change a clip",
                "fix": "Change a clip", "faces": "Change a clip", "remove": "Change a clip", "layerlab": "Change a clip", "extend": "Change a clip",
                "upscale": "Change a clip", "captions": "Editor", "titles": "Editor", "notes": "Editor", "finish": "Editor", "agent": "Agent",
                "night": "Production", "director": "Production", "cast": "Production", "foley": "Sound effects", "machine": "Studio",
                "models": "Studio", "updates": "Studio", "nodes": "Studio"}


def everything():
    return run(EVERYTHING)


def test_lesson_ids_are_unique_and_every_track_is_a_button():
    out = everything()
    ids = [l["id"] for l in out["lessons"]]
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
    assert {l["track"] for l in out["lessons"]} <= set(out["tracks"])
    assert out["tracks"][0] == "Start here" and ids[0] == "tour"
    assert all(l["title"] and l["sub"] and l["steps"] for l in out["lessons"])
    assert all(s["t"] and s["n"] for l in out["lessons"] for s in l["steps"])


def test_each_feature_of_the_studio_has_its_lesson():
    by_id = {l["id"]: l for l in everything()["lessons"]}
    for lid, track in NEW_FEATURES.items():
        assert lid in by_id, lid
        assert by_id[lid]["track"] == track, (lid, by_id[lid]["track"])
        assert 3 <= len(by_id[lid]["steps"]) <= 7, (lid, len(by_id[lid]["steps"]))


def test_every_lesson_is_reachable_from_a_goal_and_every_goal_opens_a_lesson():
    out = everything()
    lessons = {l["id"]: l for l in out["lessons"]}
    goaled = {g[1] for g in out["goals"]}
    assert set(lessons) <= goaled, sorted(set(lessons) - goaled)
    for words, lid, *step in out["goals"]:
        assert words and lid in lessons, (words, lid)
        if step:
            assert 0 <= step[0] < len(lessons[lid]["steps"]), (words, lid, step)
    words = [g[0] for g in out["goals"]]
    assert len(words) == len(set(words))
    # the lessons that are there only with part of the studio are still reachable without it: their goals are left out
    plain = run("out.ids = lessons().map(l => l.id); out.goals = GOALS.map(g => g[1]);")
    assert set(plain["ids"]) <= set(plain["goals"])


def test_every_show_me_opens_a_real_tab():
    for l in everything()["lessons"]:
        for s in l["steps"]:
            if s["go"]:
                assert s["go"]["tab"] in TABS, (l["id"], s["t"], s["go"])
                assert s["go"].get("spot"), (l["id"], s["t"])


def test_every_lesson_picture_is_a_file_of_its_own_feature():
    pictures = {l["id"]: l["art"] for l in everything()["lessons"] if l["art"]}
    assert len(pictures) >= 30
    for lid, art in pictures.items():
        assert (ART / (art + ".webp")).is_file(), (lid, art)
    for lid, art in {"remake": "app-remake", "faces": "app-faces", "layerlab": "app-layerlab", "notes": "app-notes",
                     "captions": "app-captions", "titles": "app-titles", "night": "engine-night", "director": "engine-director",
                     "cast": "engine-cast", "foley": "start-sfx", "agent": "start-agent"}.items():
        assert pictures[lid] == art, lid
    # drawn without a layout shift: a box of its own shape, the picture lazy and silent to a screen reader
    view = HTML[HTML.index("function viewTutorial()"):HTML.index("/* ---------- Queue ---------- */")]
    assert 'loading: "lazy"' in view and 'alt: ""' in view and 'class: "tut-art"' in view
    css = (ROOT / "app/static/studio.css").read_text(encoding="utf-8")
    learn = css[css.index("/* ---------- Learn: goals, search, pictures ---------- */"):]
    assert "aspect-ratio:16/9" in learn


def test_the_search_finds_lessons_by_title_and_by_what_a_step_says():
    out = run("""
      const all = lessons(), ids = q => lessonHits(all, q).map(h => h.l.id);
      out.remove = ids("remove a person"); out.caption = ids("Captions"); out.none = ids("zzqx"); out.empty = ids("  ");
      out.loud = lessonHits(all, "loudness").map(h => [h.l.id, h.step]); out.overnight = ids("overnight");
    """)
    assert out["remove"][0] == "remove"
    assert "captions" in out["caption"] and out["caption"][0] == "captions"
    assert out["none"] == [] and out["empty"] == []
    assert ["editor", 4] in out["loud"]
    assert "night" in out["overnight"]


def test_the_notes_step_names_the_editor_s_real_controls():
    review = (ROOT / "app/static/review.js").read_text(encoding="utf-8")
    text = json.dumps(run('out.n = lesson("notes"); out.e = lesson("editor");'), ensure_ascii=False)
    for said in ("+ Note here", "Send notes to the agent", "Choose where…", "Mark done", "Reopen", "Before / after", "Keep on this version"):
        assert said in text and said in review, said
    for gone in ("Add note", "Review notes", "Send selected to Agent", "Regenerate affected clips"):
        assert gone not in text, gone


def test_the_learn_page_has_its_search_and_goals_and_keeps_its_keyboard_ways():
    view = HTML[HTML.index("function viewTutorial()"):HTML.index("/* ---------- Queue ---------- */")]
    for said in ('id: "tut-search"', '"aria-label": "Search the lessons"', "What do you want to do?", 'id: "tut-lesson", tabindex: "-1"',
                 'role: "radiogroup"', '"aria-live": "polite"', 'e.key === "Escape"', "lessonHits(all, T.q)"):
        assert said in view, said


def test_the_lessons_found_by_a_search_are_drawn_one_by_one():
    """A browser writes a list handed to replaceChildren as its text ("[object HTMLButtonElement]"): the matches are spread."""
    page = (ROOT / "app" / "static" / "index.html").read_text()
    assert "...hits.slice(0, 12).map(" in page and "\n      hits.slice(0, 12).map(" not in page
