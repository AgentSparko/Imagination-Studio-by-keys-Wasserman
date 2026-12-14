"""The Editor's review notes (app/static/review.js) in node, with the shell's stand-ins (tests/test_shell_page.py's harness):
coordinates on the picture, the drawing tools, and which clip and time a note goes to. python3 -m pytest tests/test_review_page.py"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from test_shell_page import HARNESS, ROOT, need_node, run as shell_run

STAND_INS = """globalThis.saveProject = async () => ({}); globalThis.go = t => { globalThis.wentTo = t; };
const review = {"id": "rev-p1", "revision": 3, "timelineRevision": "t1", "comments": []};
"""


def run(code: str) -> dict:
    need_node()
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "harness.js").write_text(HARNESS)
        (Path(scratch) / "test.js").write_text(STAND_INS + code)
        done = subprocess.run(["node", str(Path(scratch) / "harness.js"), str(Path(scratch) / "test.js"), str(ROOT / "app/static/review.js")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_black_bars_are_not_the_picture():
    out = run("""
      out.wide = rvFit(900, 400, 1280, 720);    // bars left and right
      out.tall = rvFit(400, 900, 1280, 720);    // bars above and below
      out.exact = rvFit(640, 360, 1280, 720);""")
    assert round(out["wide"]["x"], 3) == round((900 - 400 * 16 / 9) / 2, 3) and out["wide"]["y"] == 0 and round(out["wide"]["h"], 3) == 400
    assert out["tall"]["x"] == 0 and round(out["tall"]["w"], 3) == 400 and out["tall"]["y"] > 0
    assert out["exact"] == {"x": 0, "y": 0, "w": 640, "h": 360}


def test_pin_coordinates_are_fractions_of_the_picture():
    out = run("""const rect = { left: 100, top: 50, width: 800, height: 400 }, d = rvBlank();
      rvStart(d, "pin", "cyan", rvNormal(100 + 800 * 0.61, 50 + 400 * 0.48, rect)); out.pin = d.anchor; out.corner = rvNormal(50, 20, rect); out.outside = rvNormal(2000, 2000, rect);""")
    assert round(out["pin"]["x"], 5) == 0.61 and round(out["pin"]["y"], 5) == 0.48
    assert out["corner"] == {"x": 0, "y": 0} and out["outside"] == {"x": 1, "y": 1}


def test_a_box_works_dragged_in_every_direction():
    out = run("""out.boxes = [[0.2,0.3,0.6,0.7],[0.6,0.7,0.2,0.3],[0.6,0.3,0.2,0.7],[0.2,0.7,0.6,0.3]].map(([a,b,c,d]) => { const dr = rvBlank(); rvStart(dr, "rect", "magenta", {x:a,y:b}); rvMove(dr, {x:(a+c)/2,y:(b+d)/2}); rvEnd(dr, {x:c,y:d}); return dr.shapes[0]; });
      const tiny = rvBlank(); rvStart(tiny, "rect", "cyan", {x:0.5,y:0.5}); rvEnd(tiny, {x:0.5001,y:0.5001}); out.tiny = tiny.shapes.length;""")
    for box in out["boxes"]:
        assert (round(box["x"], 5), round(box["y"], 5), round(box["width"], 5), round(box["height"], 5)) == (0.2, 0.3, 0.4, 0.4)
    assert out["tiny"] == 0  # a click with the box tool draws nothing


def test_the_pointer_pins_on_a_click_and_boxes_on_a_drag():
    out = run("""const d = rvBlank(); rvStart(d, "point", "magenta", {x:0.4,y:0.4}); rvEnd(d, {x:0.4004,y:0.4003}); out.pin = d.anchor; out.none = d.shapes.length;
      rvStart(d, "point", "cyan", {x:0.2,y:0.3}); rvMove(d, {x:0.4,y:0.5}); rvEnd(d, {x:0.6,y:0.7}); out.box = d.shapes[0]; out.kept = d.anchor; out.order = d.order.length;
      rvStart(d, "point", "cyan", {x:0.8,y:0.8}); rvEnd(d, {x:0.8,y:0.8}); out.moved = d.anchor; out.pins = d.order.filter(k => k === "pin").length;""")
    assert out["none"] == 0 and round(out["pin"]["x"], 3) == 0.4                       # a click leaves a pin and no box
    assert out["box"]["tool"] == "rect" and round(out["box"]["width"], 5) == 0.4 and "point" not in out["box"]
    assert round(out["kept"]["x"], 3) == 0.4 and out["order"] == 2                    # the box did not take the pin away
    assert out["moved"] == {"x": 0.8, "y": 0.8} and out["pins"] == 1                  # a note has one pin: a second click moves it


def test_a_place_on_the_bar_is_a_clip_and_a_time_in_it_and_a_sent_note_is_known():
    out = run("""const tl = [{ id: "a", in: 1, out: 3, duration: 5 }, { id: "b", in: 0, out: 0, duration: 4 }];
      out.first = rvAtSequence(tl, 0.5); out.second = rvAtSequence(tl, 3); out.end = rvAtSequence(tl, 99); out.back = rvSequence(tl, 1, 1);
      out.sent = [{ sentAt: "2026-01-01T10:00:00Z", updatedAt: "2026-01-01T09:00:00Z" }, { sentAt: "2026-01-01T10:00:00Z", updatedAt: "2026-01-01T11:00:00Z" }, { sentAt: null, updatedAt: "2026-01-01T09:00:00Z" }, {}].map(rvSent);""")
    assert out["first"] == {"index": 0, "seconds": 1.5} and out["second"] == {"index": 1, "seconds": 1} and out["end"] == {"index": 1, "seconds": 4}
    assert out["back"] == 3                                                           # and back again: the same place
    assert out["sent"] == [True, False, False, False]                                 # changed after it went out: not sent as it stands


def test_freehand_keeps_at_least_two_points_and_at_most_the_limit():
    out = run("""const d = rvBlank(); rvStart(d, "freehand", "amber", {x:0.1,y:0.1}); for (let i = 0; i < 2000; i++) rvMove(d, {x: 0.1 + i / 2200, y: 0.1 + (i % 7) / 300}); rvEnd(d, {x:0.95,y:0.5}); out.n = d.shapes[0].points.length; out.first = d.shapes[0].points[0]; out.last = d.shapes[0].points[d.shapes[0].points.length-1];
      const s = rvBlank(); rvStart(s, "freehand", "cyan", {x:0.5,y:0.5}); rvEnd(s, {x:0.6,y:0.6}); out.short = s.shapes[0].points.length;""")
    assert 2 <= out["n"] <= 400 and out["first"] == {"x": 0.1, "y": 0.1} and out["last"] == {"x": 0.95, "y": 0.5} and out["short"] == 2


def test_undo_takes_back_the_latest_mark_and_clear_takes_all():
    out = run("""const d = rvBlank(); rvStart(d, "pin", "cyan", {x:0.5,y:0.5}); rvStart(d, "rect", "cyan", {x:0.1,y:0.1}); rvEnd(d, {x:0.3,y:0.3}); rvStart(d, "freehand", "cyan", {x:0.5,y:0.5}); rvMove(d, {x:0.6,y:0.6}); rvEnd(d, {x:0.7,y:0.7});
      rvUndo(d); out.afterOne = [d.shapes.length, !!d.anchor]; rvUndo(d); out.afterTwo = [d.shapes.length, !!d.anchor]; rvUndo(d); out.afterThree = [d.shapes.length, !!d.anchor];
      rvStart(d, "rect", "cyan", {x:0.1,y:0.1}); rvEnd(d, {x:0.3,y:0.3}); rvClear(d); out.cleared = [d.shapes.length, !!d.anchor, d.order.length];""")
    assert out["afterOne"] == [1, True] and out["afterTwo"] == [0, True] and out["afterThree"] == [0, False] and out["cleared"] == [0, False, 0]


def test_the_sequence_time_follows_trims():
    out = run("""const tl = [{in:0,out:0,duration:8},{in:1,out:5,duration:8},{in:2,out:4,duration:8}]; out.t = rvSequence(tl, 1, 3.2); out.third = rvSequence(tl, 2, 3); out.len = rvLength(tl[1]); out.clock = rvClock(10200000);""")
    assert abs(out["t"] - 10.2) < 1e-6 and abs(out["third"] - 13) < 1e-6 and out["len"] == 4 and out["clock"] == "00:10.20"


def test_clicking_a_note_loads_its_placement_and_its_time():
    out = run("""const player = { currentTime: 0, readyState: 4, seeking: false, pause() { globalThis.paused = true; }, addEventListener() {}, removeEventListener() {}, currentSrc: "a" };
      RV.review = { comments: [{ id: "n1", clipId: "clip-b", sourceStartUs: 3200000, sourceEndUs: 4800000, scope: "range", shapes: [], anchor: null, live: {} }] };
      let at = 0; const loads = []; RV.mount = { player, tl: [{ id: "clip-a", in: 0 }, { id: "clip-b", in: 1 }], at: () => at, load: (i, play) => { loads.push(i); at = i; }, svg: null };
      document.querySelector = () => null;
      rvSeekNote(RV.review.comments[0]); await new Promise(r => setTimeout(r, 20)); out.loads = loads; out.t = player.currentTime; out.showing = RV.showing; out.paused = globalThis.paused;
      out.range = rvTimeOf({ scope: "range", sequenceStartUs: 14200000, sequenceEndUs: 15800000, live: {} });
      rvSeekNote({ id: "x", clipId: "clip-gone" }); out.toast = toasts[toasts.length - 1];""")
    assert out["loads"] == [1] and out["t"] == 3.2 and out["showing"] == "n1" and out["paused"]
    assert out["range"] == "00:14.20 to 00:15.80" and "not on the timeline" in out["toast"]


def test_the_bar_is_dragged_to_any_moment_and_the_button_plays_and_pauses():
    out = run("""const player = { currentTime: 0, readyState: 4, seeking: false, paused: true, currentSrc: "a", controls: true,
        pause() { this.paused = true; }, play() { this.paused = false; return Promise.resolve(); }, addEventListener() {}, removeEventListener() {} };
      let at = 0; const loads = [], tl = [{ id: "clip-a", in: 0, out: 4, duration: 5 }, { id: "clip-b", in: 1, out: 0, duration: 7 }];   // 4 s, then 6 s: 10 s in all
      RV.mount = { player, tl, at: () => at, load: (i, play) => { loads.push([i, !!play]); at = i; if (play) player.paused = false; }, svg: null };
      document.querySelector = () => null;
      const bar = { getBoundingClientRect: () => ({ left: 100, width: 1000 }), setPointerCapture() {}, classList: { add() {}, remove() {} } }, ev = (type, x) => ({ type, clientX: x, button: 0, currentTarget: bar, target: bar, preventDefault() {}, pointerId: 1 });
      rvBarDown(ev("pointerdown", 300)); out.down = [at, player.currentTime];                 // 2 s into the sequence: clip a at 2 s
      rvBarMove(ev("pointermove", 800)); out.moved = [at, player.currentTime, loads.length];   // 7 s: clip b, 3 s after its in point of 1 s
      rvBarUp(ev("pointerup", 5000)); out.end = [at, player.currentTime];                      // past the bar's end: the last moment
      // a note being written on clip a keeps the bar inside that clip, and moves to where the bar is let go
      at = 0; player.currentTime = 1; RV.draft = { ...rvBlank(), id: "n", clipId: "clip-a", scope: "time", text: "", startUs: 1000000, endUs: null };
      rvBarDown(ev("pointerdown", 900)); rvBarUp(ev("pointerup", 900)); await new Promise(r => setTimeout(r, 20)); out.note = [at, Math.round(player.currentTime * 100) / 100, RV.draft.startUs];
      RV.draft = null; at = 0; player.currentTime = 2; player.paused = true;
      rvToggle(); out.playing = !player.paused; rvToggle(); out.paused = player.paused;
      player.currentTime = 3.99; rvToggle(); out.next = loads[loads.length - 1];              // at a clip's end: the next clip plays
      at = 1; player.paused = true; player.currentTime = 7; rvToggle(); out.again = loads[loads.length - 1];   // after the last: the sequence again
      player.paused = true; player.currentTime = 2; rvFrame(1); out.frame = Math.round((player.currentTime - 2) * 24 * 100) / 100;""")
    assert out["down"] == [0, 2] and out["moved"] == [1, 4, 1] and out["end"][0] == 1 and round(out["end"][1], 2) == 7
    assert out["note"] == [0, 3.99, 3990000]
    assert out["playing"] and out["paused"] and out["next"] == [1, True] and out["again"] == [0, True] and out["frame"] == 1


def test_saving_a_note_is_sent_with_its_place_and_retried_after_a_conflict():
    out = run("""RV.project = "p1"; RV.review = review;
      let puts = 0; api = async (path, body, method) => { calls.push([path, body, method]); if (method === "PUT") { puts++; if (puts === 1) throw new Error("the notes changed since this page read them: reload them and try again"); return { ...review, comments: body.comments }; } return review; };
      const saved = await rvCommit(list => [...list, { id: "n1", text: "x" }]); out.comments = saved.comments; out.puts = puts; out.expected = calls.filter(c => c[2] === "PUT").map(c => c[1].expectedRevision);""")
    assert out["puts"] == 2 and out["comments"][0]["id"] == "n1" and out["expected"] == [3, 3]


def test_a_note_row_opens_from_the_keyboard_but_not_from_its_own_controls():
    out = run("""const player = { currentTime: 0, readyState: 4, seeking: false, pause() {}, addEventListener() {}, removeEventListener() {}, currentSrc: "a" };
      const note = { id: "n1", clipId: "clip-a", sourceStartUs: 0, scope: "time", status: "open", text: "x", shapes: [], anchor: null, live: {} };
      RV.review = { comments: [note] }; RV.mount = { player, tl: [{ id: "clip-a", in: 0 }], at: () => 0, load() {}, svg: null }; document.querySelector = () => null;
      const row = rvRow(note), key = (k, target) => { let stopped = false; row.attrs.onkeydown({ key: k, target: target || row, currentTarget: row, preventDefault() { stopped = true; } }); return stopped; };
      out.attrs = [row.attrs.tabindex, row.attrs.role];
      out.inner = key("Enter", { tag: "button" }); out.innerShowing = RV.showing;
      out.letter = key("a"); out.letterShowing = RV.showing;
      out.enter = key("Enter"); out.enterShowing = RV.showing; RV.showing = null;
      out.space = key(" "); out.spaceShowing = RV.showing;""")
    assert out["attrs"] == [0, "button"]
    assert not out["inner"] and out["innerShowing"] is None and not out["letter"] and out["letterShowing"] is None
    assert out["enter"] and out["enterShowing"] == "n1" and out["space"] and out["spaceShowing"] == "n1"


def test_cmd_z_takes_back_a_mark_of_the_note_being_drawn_not_a_timeline_step():
    stub = "globalThis.keys = []; document.addEventListener = (name, f) => { if (name === 'keydown') keys.push(f); };\n"
    with tempfile.TemporaryDirectory() as scratch:
        first = Path(scratch) / "stub.js"
        first.write_text(stub)
        need_node()
        (Path(scratch) / "harness.js").write_text(HARNESS)
        (Path(scratch) / "test.js").write_text(STAND_INS + """
          const gone = []; UNDO_BOOKS.set("timeline", { past: ["{}"], future: [], now: "{}", read: () => ({}), write: () => gone.push("timeline") });
          const bar = { dataset: { undo: "timeline" } }; document.querySelector = sel => sel === "[data-undo]" ? bar : null;
          const press = shiftKey => { let stopped = false; for (const f of keys) f({ key: "z", metaKey: true, shiftKey, preventDefault() { stopped = true; } }); return stopped; };
          tab = "Editor"; RV.draft = rvBlank(); rvStart(RV.draft, "pin", "cyan", { x: 0.5, y: 0.5 }); rvStart(RV.draft, "rect", "cyan", { x: 0.1, y: 0.1 }); rvEnd(RV.draft, { x: 0.3, y: 0.3 });
          out.stopped = press(false); out.shapes = RV.draft.shapes.length; out.pin = !!RV.draft.anchor; out.redo = press(true); out.timeline = gone.length;
          RV.draft = null; press(false); out.after = gone.length;""")
        done = subprocess.run(["node", str(Path(scratch) / "harness.js"), str(Path(scratch) / "test.js"), str(first), str(ROOT / "app/static/undo.js"), str(ROOT / "app/static/review.js")],
                              capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["stopped"] and out["shapes"] == 0 and out["pin"] and out["redo"] and out["timeline"] == 0
    assert out["after"] == 1  # with no note being drawn the keys go to the Timeline's Undo as before


def test_notes_go_first_to_an_agent_whose_last_run_worked():
    out = run("""api = async path => path === "/api/agent/threads" ? { threads: [] } : path === "/api/brains" ? { backends: [
        { id: "claude", label: "Claude Code", found: true, harness: true }, { id: "codex", label: "Codex", found: true, harness: true }, { id: "local", label: "Bolt", found: true, harness: true },
        { id: "gemini", found: false, harness: false }] }
      : { tasks: [{ backend: "local", status: "done" }, { backend: "claude", status: "failed", error: "its sign-in has expired" }, { backend: "claude", status: "done" }] };
      const places = await rvPlaces(); out.order = places.agents.map(b => [b.id, b.failed]);
      api = async path => { if (path === "/api/agent/tasks") throw new Error("gone"); return path === "/api/brains" ? { backends: [{ id: "claude", found: true, harness: true }, { id: "local", found: true, harness: true }] } : []; };
      out.plain = (await rvPlaces()).agents.map(b => b.id);""")
    # the one that worked, then the one never tried, then the one whose newest run failed, with its reason; without the list of runs, the order as it was
    assert out["order"] == [["local", ""], ["codex", ""], ["claude", "its sign-in has expired"]] and out["plain"] == ["claude", "local"]


def test_a_note_says_how_the_agent_went_about_it_and_what_the_studio_saw():
    out = run("""const said = n => rvOutcome(n).map(e => [e.attrs.class, text(e)]);
      const text = e => typeof e === "string" ? e : (e.kids || []).map(text).join("");
      const base = { id: "n1", clipId: "clip-a", status: "open", text: "x", sentAt: "t", updatedAt: "s" };
      out.fresh = said({ ...base, sentAt: null, route: { kind: "edit", why: "only the glass" } });
      out.sent = said({ ...base, route: { kind: "retake", why: "a different performance" } });
      out.missed = said({ ...base, route: { kind: "edit", why: "only the glass" }, checks: [{ state: "missing", said: "Apple juice now", see: "orange juice" }] });
      out.same = said({ ...base, sentAt: null, route: { kind: "edit" }, checks: [{ state: "unchanged" }] });
      out.seen = said({ ...base, status: "resolved", resolvedBy: "agent", check: { state: "seen", see: "a glass of apple juice" } });
      out.unsure = said({ ...base, status: "resolved", resolvedBy: "agent", check: { state: "unsure", see: "too dark" } });
      out.unchecked = said({ ...base, status: "resolved", resolvedBy: "agent", check: { state: "not run", why: "a render holds the memory" } });
      out.read = said({ ...base, sentAt: null, reading: { about: "the glass in her hand", wants: "it holds apple juice", at: "t" } });
      out.stale = said({ ...base, sentAt: null, updatedAt: "u", reading: { about: "the glass in her hand", at: "t" } });
      out.byHand = said({ ...base, status: "resolved", resolvedBy: "user", check: null });""")
    assert out["read"] == [["rv-check", "Read as: the glass in her hand → it holds apple juice"]] and out["stale"] == []
    assert out["fresh"] == [] and out["sent"] == [["rv-check", "The agent's way: a new take · a different performance"]]
    assert out["missed"][0][1] == "The agent's way: a change inside this take · only the glass"
    assert out["missed"][1] == ["rv-check miss", "Not done yet: the agent said “Apple juice now”, and the studio looked and saw orange juice."]
    assert out["same"][-1] == ["rv-check miss", "Not done yet: the clip is still the one you wrote this on."]
    assert out["seen"] == [["rv-check seen", "Checked on the frame: a glass of apple juice."]]
    assert out["unsure"] == [["rv-check", "The studio looked and could not tell (too dark): look at it yourself."]]
    assert out["unchecked"] == [["rv-check", "Not checked by the studio (a render holds the memory): look at it yourself."]] and out["byHand"] == []
