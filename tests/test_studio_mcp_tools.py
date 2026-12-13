"""The Studio MCP server's tools for the features beyond stills, clips, voice and songs (mcp/studio-mcp.py): edits,
long takes, Ref2VA references, sound effects and foley, a song under a clip, the QA gate, Motion Previs and cancelling
a job. python3 -m pytest tests/test_studio_mcp_tools.py. Each call the server would make to the Studio is recorded and
answered here: nothing is queued or run."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("studio_mcp_tools", ROOT / "mcp/studio-mcp.py")
mcp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcp)


@pytest.fixture
def studio(monkeypatch):
    sent = []

    def call(method, path, body=None, raw=None, kind="application/json"):
        sent.append((method, path, body))
        if path == "/api/state":
            return {"turbo": True}
        if path.startswith("/api/probe"):
            return {"duration": None if "missing" in path else 8.5}
        if path == "/api/projects":
            return [{"id": "p1"}]
        if path == "/api/projects/p1":
            return {"id": "p1", "name": "Cut", "timeline": []}
        if path.startswith("/api/jobs/missing"):
            raise mcp.StudioError("the Studio said: no such job (404)")
        if path.startswith("/api/motion/jobs/"):
            return {"id": path.split("/")[4], "status": "done", "pack": path.split("/")[4], "stages": {}, "title": "walk.mp4"}
        if method == "POST" and path == "/api/motion/jobs":
            return {"id": "m1", "status": "queued", "pack": None, "stages": {}, "title": "walk.mp4", "params": body}
        if method == "POST" and path.endswith("/cancel"):
            return {"id": path.split("/")[3], "kind": "video", "status": "cancelled", "outputs": []}
        kind = (body or {}).get("kind") or {"/api/music/soundtrack": "soundtrack", "/api/qa": "qa"}.get(path, "job")
        job = {"id": f"j{len(sent)}", "kind": kind, "status": "queued", "outputs": [], "params": (body or {}).get("params") or body}
        if path == "/api/qa":
            job["qa"] = {"passed": True}
        return job
    monkeypatch.setattr(mcp, "call", call)
    return sent


def tool(name, **args):
    reply = mcp.answer({"method": "tools/call", "params": {"name": name, "arguments": args}})
    assert not reply.get("isError"), reply
    return json.loads(reply["content"][0]["text"])


def refused(name, **args) -> str:
    reply = mcp.answer({"method": "tools/call", "params": {"name": name, "arguments": args}})
    assert reply.get("isError"), reply
    return reply["content"][0]["text"]


def test_every_tool_is_listed_with_its_required_arguments(studio):
    listed = {t["name"]: t for t in mcp.answer({"method": "tools/list"})["tools"]}
    for name, required in (("queue_edit", ["image", "prompt"]), ("queue_long", ["prompt", "total_seconds"]), ("queue_sound", ["kind"]),
                           ("queue_soundtrack", ["song", "video"]), ("check_clip", ["path"]), ("motion_previs", ["clip"]), ("cancel_job", ["id"])):
        assert listed[name]["inputSchema"]["required"] == required
    assert "references" in listed["queue_clip"]["inputSchema"]["properties"]


def test_windows_tools_advertise_only_qualified_routes_and_limits(monkeypatch):
    monkeypatch.setattr(mcp, "call", lambda *args: {"platform": "windows", "capabilities": {
        "scout": {"available": True}, "sfx": {"available": True}, "graphics": {"available": True,
            "templates": ["title", "lower-third", "kinetic", "slideshow", "music-video", "explainer"]},
        "beats": {"available": True},
        "export": {"available": False}}})
    tools = {t["name"]: t for t in mcp.answer({"method": "tools/list"})["tools"]}
    assert {"studio_state", "slate_add_shot", "queue_still", "queue_sound", "make_graphics", "music_beats"} <= tools.keys()
    assert not {"queue_clip", "queue_voice", "queue_song", "queue_edit", "check_clip", "train_lora", "export_timeline"} & tools.keys()
    assert tools["queue_sound"]["inputSchema"]["properties"]["seconds"]["const"] == 5
    assert tools["queue_sound"]["inputSchema"]["properties"]["kind"]["enum"] == ["sfx"]
    assert tools["make_graphics"]["inputSchema"]["properties"]["template"]["enum"] == ["title", "lower-third", "kinetic", "slideshow", "music-video", "explainer"]
    assert next(t for t in mcp.TOOLS if t["name"] == "queue_sound")["inputSchema"]["properties"]["kind"]["enum"] == ["sfx", "foley"]


def test_edits_long_takes_and_references_go_to_the_queue(studio):
    tool("queue_edit", image="uploads/street.png", prompt="night, rain on the street", image_model="")
    assert studio[-1] == ("POST", "/api/jobs", {"kind": "edit", "title": "agent: edit", "params": {"image": "uploads/street.png", "prompt": "night, rain on the street"}})
    tool("queue_long", prompt="a train in the desert", total_seconds=30, preset="small", first_frame="scouts/a/s1.png", beats=["dawn", "noon"])
    assert studio[-1][2] == {"kind": "long", "title": "agent: long take", "params": {"prompt": "a train in the desert", "total_seconds": 30,
                                                                                     "beats": ["dawn", "noon"], "preset": "small", "image": "scouts/a/s1.png"}}
    tool("queue_clip", prompt="<Picture 1> and <Picture 2> walk", references=["uploads/hero.png", "uploads/robot.png"], seconds=5)
    params = studio[-1][2]["params"]
    assert studio[-1][2]["kind"] == "video" and params["references"] == ["uploads/hero.png", "uploads/robot.png"] and "quality" not in params
    assert "first_frame" in refused("queue_clip", prompt="x", references=["uploads/hero.png"], first_frame="uploads/street.png")


def test_sounds_a_song_under_a_clip_and_the_qa_gate(studio):
    tool("queue_sound", kind="sfx", prompt="a door creaks", seconds=4, video="renders/a.mp4")
    assert studio[-1][2] == {"kind": "sfx", "params": {"prompt": "a door creaks", "seconds": 4}}  # an effect takes no clip
    tool("queue_sound", kind="foley", video="renders/walk.mp4", prompt="gravel steps", seconds=3)
    assert studio[-1][2] == {"kind": "foley", "params": {"prompt": "gravel steps", "video": "renders/walk.mp4"}}
    assert "kind is sfx" in refused("queue_sound", kind="music", prompt="x")
    tool("queue_soundtrack", song="0101-song", video="renders/walk.mp4", music_db=-12)
    assert studio[-1] == ("POST", "/api/music/soundtrack", {"take": "0101-song", "video": "renders/walk.mp4", "music_db": -12})
    checked = tool("check_clip", path="renders/walk.mp4")
    assert studio[-1] == ("POST", "/api/qa", {"path": "renders/walk.mp4"}) and checked["kind"] == "qa" and checked["qa"] == {"passed": True}


def test_motion_previs_takes_the_clip_to_its_end_and_is_followed_like_a_job(studio):
    queued = tool("motion_previs", clip="renders/walk.mp4", mode="camera-only")
    assert studio[-1] == ("POST", "/api/motion/jobs", {"source": "renders/walk.mp4", "start": 0.0, "end": 8.5, "mode": "camera-only"})
    assert queued["kind"] == "motion" and queued["id"] == "m1"
    # an id the render queue does not know is a Motion Previs job: job_status and wait_for_jobs find it there
    assert tool("job_status", id="missing")["status"] == "done"
    assert tool("wait_for_jobs", ids=["missing"])[0]["pack"] == "missing"
    assert tool("cancel_job", id="j9")["status"] == "cancelled" and studio[-1][1] == "/api/jobs/j9/cancel"


def test_a_clip_that_is_not_in_the_library_is_not_put_on_a_timeline(studio):
    said = refused("add_to_timeline", path="/Users/me/ImaginationStudio/agent/th-1/renders/missing.mp4")
    assert "no finished clip at" in said and not any(method == "PUT" for method, _, _ in studio)


def test_a_still_is_one_picture_unless_more_are_asked_for(studio):
    tool("queue_still", prompt="a neon street in the rain")
    assert studio[-1][2]["params"] == {"prompt": "a neon street in the rain", "count": 1}
    tool("queue_still", prompt="poster options", count=4)
    assert studio[-1][2]["params"]["count"] == 4


def test_a_cut_is_finished_and_exported_for_premiere_or_after_effects(studio):
    tool("finish_cut", clips=["renders/a.mp4", "renders/b.mp4"], song="none", title="Night Drive", mix="music", fps=30)
    assert studio[-1] == ("POST", "/api/jobs", {"kind": "finish", "title": "Finish: 2 clips", "params": {
        "mix": "music", "fps": 30, "clips": [{"path": "renders/a.mp4"}, {"path": "renders/b.mp4"}], "song": None,
        "title": {"text": "Night Drive", "subtitle": ""}}})
    assert "is empty" in refused("finish_cut", project="p1")
    tool("export_cut", id="0101-abc", to="aftereffects")
    assert studio[-1] == ("POST", "/api/finish/0101-abc/convert", {"to": "aftereffects"})
    assert "premiere or aftereffects" in refused("export_cut", id="0101-abc", to="resolve")


def test_upload_file_publishes_only_a_file_of_the_studio_folder(tmp_path, monkeypatch, studio):
    """The upload is listed in the Library and downloadable from every device of the studio: the agent -- whose
    judgement is steerable by whatever a web page or a tool server tells it -- must not be able to post the
    person's private files through it. Only a real file of the studio folder, never a hidden one, goes up."""

    home = tmp_path / "ImaginationStudio"
    (home / "agent" / "thread1").mkdir(parents=True)
    (home / "agent" / "thread1" / "blend.png").write_bytes(b"png made by blender")
    (home / ".secrets").mkdir()
    (home / ".secrets" / "id_ed25519").write_bytes(b"a key in the studio folder")
    private = tmp_path / "id_ed25519"
    private.write_bytes(b"a key outside it")
    sneaky = home / "sneaky.png"
    try:
        sneaky.symlink_to(private)  # a path inside the folder that resolves out of it
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("File symlinks require a Windows privilege not enabled on this machine")
        raise
    monkeypatch.setenv("STUDIO_HOME", str(home))
    assert tool("upload_file", path=str(home / "agent" / "thread1" / "blend.png"))["kind"] == "job"  # the ordinary case
    assert "not a file of the studio folder" in refused("upload_file", path=str(private))
    assert "hidden" in refused("upload_file", path=str(home / ".secrets" / "id_ed25519"))
    assert "not a file of the studio folder" in refused("upload_file", path=str(sneaky))


# ---------- review notes ----------


@pytest.fixture
def reviewing(monkeypatch):
    sent = []
    film = {"id": "film-1", "name": "F", "updatedAt": "t", "scenes": [{"id": "sc", "name": "Sc", "shots": [{"id": "sh", "name": "Sh", "prompt": "# Subject\\nA cup", "history": [], "tf": {}, "takes": [{"id": "tk", "seed": 7, "mediaPath": "slate/film-1/takes/a.mp4"}]}]}]}
    open_review = {"open": [{"id": "n1", "sourceHash": "aa", "sourceNow": "aa"}, {"id": "n2", "sourceHash": "aa", "sourceNow": "bb"}], "settled": []}

    def call(method, path, body=None, raw=None, kind="application/json"):
        sent.append((method, path, body))
        if path == "/api/slate/projects":
            return [{"id": "film-1", "name": "F"}]
        if path == "/api/slate/projects/film-1":
            return json.loads(json.dumps(film)) if method == "GET" else film.update(body) or {"updatedAt": "u"}
        if path == "/api/slate/revise":
            return {"ok": True, "prompt": "# Subject\\nA red cup"} if body["shotId"] == "sh" else {"ok": False, "error": "no"}
        if path == "/api/slate/compile":
            return {"prompt": "A red cup", "plan": {"seed": 8}, "warnings": [], "mode": "text"}
        if path == "/api/jobs":
            return {"id": "j9", "kind": "video", "status": "queued", "outputs": [], "params": body["params"]}
        if path == "/api/reviews/snap-1":
            return open_review
        if path.endswith("/attempt"):
            return {"recorded": len(body["commentIds"])}
        if path.endswith("/resolve"):
            if body["commentId"] == "unseen":
                raise mcp.StudioError("the Studio said: The studio looked at 4.62s of the version now on the timeline and does not see what the note asks for: it sees orange juice. The note stays open. Deliver it another way. (409)")
            return {"changed": True, "comment": {"id": body["commentId"], "status": "resolved", "resolution": body["change"],
                                                 **({"check": {"state": "seen", "see": "a glass of apple juice"}} if body["commentId"] == "seen" else {})}}
        if path.endswith("/route"):
            return {"comment": {"id": body["commentId"], "route": {"kind": body["route"], "why": body["why"], "by": "agent"},
                                **({"reading": {"about": body["about"], "wants": body.get("wants", ""), "by": "agent"}} if body.get("about") else {})}}
        if path.endswith("/replace"):
            return {"project": "p1", "clip": {"id": "clip-a", "path": body["path"]}, "clips": 3,
                    "reopened": [{"comment_id": "n7", "note": "Make the sign blue", "see": "a red sign"}] if body["path"].endswith("again.mp4") else []}
        if path.endswith("/trim"):
            return {"project": "p1", "clip": {"id": "clip-a", "in": body.get("in", 0), "out": body.get("out", 0)}, "clips": 3, "plays": 4.7}
        raise AssertionError(path)
    monkeypatch.setattr(mcp, "call", call)
    return sent, film


def test_the_review_tools_are_listed():
    names = {t["name"] for t in mcp.TOOLS}
    assert {"review_open", "review_route", "review_resolve", "replace_timeline_clip", "slate_regenerate_shot"} <= names


def test_resolving_names_one_note_and_says_what_changed(reviewing):
    sent, _ = reviewing
    out = tool("review_resolve", review_id="snap-1", comment_id="n1", change="Made the cup red")
    assert out["status"] == "resolved" and sent[-1] == ("POST", "/api/reviews/snap-1/resolve", {"commentId": "n1", "change": "Made the cup red", "by": "agent"})


def test_replacing_a_clip_names_the_placement(reviewing):
    sent, _ = reviewing
    out = tool("replace_timeline_clip", project="p1", clip_id="clip-a", path="renders/new.mp4", keep_trim=False, expected_source_hash="aa")
    assert out["clip_id"] == "clip-a" and sent[-1][1] == "/api/projects/p1/timeline/clip-a/replace" and sent[-1][2] == {"path": "renders/new.mp4", "keep_trim": False, "by": "agent", "expectedSourceHash": "aa"}
    assert "reopened" not in out


def test_the_agent_says_its_way_and_hears_what_the_studio_saw(reviewing):
    sent, _ = reviewing
    listed = {t["name"]: t for t in mcp.TOOLS}
    assert listed["review_route"]["inputSchema"]["required"] == ["review_id", "comment_id", "route", "why"]
    assert listed["review_route"]["inputSchema"]["properties"]["route"]["enum"] == ["trim", "edit", "look", "retake", "extend", "sound", "graphics", "other"]
    out = tool("review_route", review_id="snap-1", comment_id="n1", route="retake", why="she should laugh, a new performance")
    assert out == {"comment_id": "n1", "route": "retake", "why": "she should laugh, a new performance"}
    assert sent[-1] == ("POST", "/api/reviews/snap-1/route", {"commentId": "n1", "route": "retake", "why": "she should laugh, a new performance"})
    mine = tool("review_route", review_id="snap-1", comment_id="n1", route="edit", why="only the drink", about="the glass in her hand", wants="it holds apple juice")
    assert mine["about"] == "the glass in her hand" and sent[-1][2] == {"commentId": "n1", "route": "edit", "why": "only the drink", "about": "the glass in her hand", "wants": "it holds apple juice"}
    assert tool("review_resolve", review_id="snap-1", comment_id="seen", change="Apple juice now")["studio_saw"] == "a glass of apple juice"
    assert "studio_saw" not in tool("review_resolve", review_id="snap-1", comment_id="n1", change="Trimmed")
    held = tool("review_resolve", review_id="snap-1", comment_id="unseen", change="Apple juice now")  # an answer about the picture, not a failed call
    assert held["status"] == "open" and held["resolved"] is False and held["studio_saw"].startswith("The studio looked at 4.62s") and held["studio_saw"].endswith("another way.")
    again = tool("replace_timeline_clip", project="p1", clip_id="clip-a", path="renders/again.mp4")
    assert again["reopened"] == [{"comment_id": "n7", "note": "Make the sign blue", "see": "a red sign"}]
    assert mcp.TIMEOUT == 60  # the patience of those calls is given back


LOOKS = [{"id": "combat-base-v2", "name": "Combat", "what": "Faster, harder-hitting fight movement.", "usable": True, "status": "ready", "needs": "text", "strength": 0.9, "styles": {"punch": "x"}},
         {"id": "camera-motion", "name": "Camera", "notes": "Makes a camera move you name larger.", "usable": True, "status": "ready", "needs": "text"},
         {"id": "not-here", "name": "Away", "usable": False, "status": "ready", "needs": "text"},
         {"id": "character-swap", "name": "Swap", "usable": True, "status": "ready", "needs": "source-video"},
         {"id": "qwen-angles", "name": "Angles", "usable": True, "status": "ready", "needs": "image", "target": "image"},
         {"id": "turnaround", "name": "Turn", "usable": True, "status": "action", "needs": "action"}]


@pytest.fixture
def with_looks(studio, monkeypatch):
    plain = mcp.call
    monkeypatch.setattr(mcp, "call", lambda method, path, body=None, raw=None, kind="application/json": LOOKS if path == "/api/loras" else
                        {"path": "uploads/a_first_1.png"} if path == "/api/frame" else plain(method, path, body))
    return studio


def test_the_agent_is_shown_the_looks_a_clip_can_take_and_what_each_is_for(with_looks):
    looks = tool("studio_state")["looks"]
    assert looks == [{"id": "combat-base-v2", "name": "Combat", "for": "Faster, harder-hitting fight movement."}, {"id": "camera-motion", "name": "Camera", "for": "Makes a camera move you name larger."}]


def test_a_new_take_carries_the_looks_the_agent_chose_at_their_own_strength(with_looks):
    tool("queue_clip", prompt="Two fighters trade blows in the rain", first_frame="renders/a.mp4", seconds=5, looks=["combat-base-v2", "camera-motion", "combat-base-v2"])
    params = with_looks[-1][2]["params"]
    assert params["loras"] == [{"id": "combat-base-v2", "strength": 0.9, "style": "punch"}, {"id": "camera-motion", "strength": 1, "style": ""}] and params["image"] == "uploads/a_first_1.png"  # a new take of a clip opens on its first frame
    assert "no installed look named character-swap" in refused("queue_clip", prompt="x", looks=["character-swap"]) and "combat-base-v2, camera-motion" in refused("queue_clip", prompt="x", looks=["nope"])
    tool("queue_clip", prompt="A quiet street")
    assert "loras" not in with_looks[-1][2]["params"]


def test_trimming_a_clip_sends_only_the_points_given(reviewing):
    sent, _ = reviewing
    out = tool("trim_timeline_clip", project="p1", clip_id="clip-a", out=4.7)
    assert sent[-1] == ("POST", "/api/projects/p1/timeline/clip-a/trim", {"out": 4.7}) and out == {"project": "p1", "name": None, "clip_id": "clip-a", "in": 0, "out": 4.7, "plays": 4.7}
    assert "trim_timeline_clip" in {t["name"] for t in mcp.TOOLS}


def test_regenerating_keeps_the_old_take_and_prompt_and_leaves_the_notes_open(reviewing):
    sent, film = reviewing
    out = tool("slate_regenerate_shot", film="film-1", shot="sh", take="tk", feedback="At 3.2s: make it red", review="snap-1", comment_ids=["n1"])
    shot = film["scenes"][0]["shots"][0]
    assert out["take"].startswith("slate/film-1/takes/sh-") and out["notes_stay_open"]
    assert [t["id"] for t in shot["takes"]][1:] == ["tk"] and shot["takes"][0]["origin"].startswith("Regenerated after review snap-1:")
    assert shot["prompt"] == "# Subject\\nA red cup" and shot["history"][0]["prompt"] == "# Subject\\nA cup" and shot["tf"]["seed"] == 8
    assert not any(t.get("rating") == "circled" for t in shot["takes"])
    assert any(p.endswith("/attempt") and b["commentIds"] == ["n1"] and b["path"] == out["take"] for _, p, b in sent)
    assert not any(p.endswith("/resolve") for _, p, _b in sent)


def test_a_stale_note_stops_a_regeneration(reviewing):
    sent, _ = reviewing
    reply = mcp.answer({"method": "tools/call", "params": {"name": "slate_regenerate_shot", "arguments": {"film": "film-1", "shot": "sh", "feedback": "x", "review": "snap-1", "comment_ids": ["n2"]}}})
    assert reply.get("isError") and "another version" in reply["content"][0]["text"]
    assert not any(p == "/api/slate/revise" for _, p, _b in sent)
