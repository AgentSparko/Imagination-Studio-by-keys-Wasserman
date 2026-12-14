"""Layer Lab (app/layerlab.py, spark/spark_layerlab.py, spark/layerlab, app/static/layerlab.js): the shots it makes, the
steps it queues and refuses, the prompt when Claude Code is not signed in, and how it is wired into the studio. Nothing
is rendered: the models and the queue are stood in for.
Run: python3 -m pytest tests/test_layerlab.py."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "spark"))
import layerlab  # noqa: E402
import remake  # noqa: E402

SHOT = "1109-070124-71a9"


@pytest.fixture()
def lab(tmp_path, monkeypatch):
    import memory_guard

    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: {"MemTotal": 124_500, "MemAvailable": 118_000, "MemFree": 118_000})
    monkeypatch.setattr(memory_guard, "device", lambda fresh=False: None)
    monkeypatch.setattr(memory_guard, "server_pid", lambda: None)
    monkeypatch.delenv("STUDIO_ROOM_MB", raising=False)
    home, models, prefix = tmp_path / "home", tmp_path / "models", tmp_path / "prefix"
    (home / "renders").mkdir(parents=True)
    (prefix / "venv/bin").mkdir(parents=True)
    (prefix / "venv/bin/python").write_text("")
    for name in ("ComfyUI/main.py", "ComfyUI/comfy_extras/nodes_sam3.py", remake.NODES):
        (prefix / name).parent.mkdir(parents=True, exist_ok=True)
        (prefix / name).write_text("")
    for name in (layerlab.SAM, remake.INT8["edit"]):
        (models / name).parent.mkdir(parents=True, exist_ok=True)
        (models / name).write_text("")
    (models / layerlab.QWEN).mkdir()
    monkeypatch.setenv("PREFIX", str(prefix))
    monkeypatch.setenv("SPARK_MODELS", str(models))
    monkeypatch.setattr(layerlab.importlib.util, "find_spec", lambda name: object())

    def inside(path):
        target = (home / path).resolve()
        if home.resolve() not in target.parents:
            raise HTTPException(400, "outside")
        return target

    attached = layerlab.attach(home, ROOT, True, inside, lambda p: Path(p).resolve().relative_to(home.resolve()).as_posix(), None)
    app = FastAPI()
    app.include_router(attached[0])
    shot = home / "layerlab" / SHOT
    (shot / "finds/f1").mkdir(parents=True)
    (shot / "finds/f1/find.json").write_text("{}")
    for pick in (0, 1):
        (shot / f"finds/f1/{pick}.npy").write_bytes(b"")
    (shot / "objects/o1").mkdir(parents=True)
    (shot / "objects/o1/object.json").write_text(json.dumps({"id": "o1", "label": "mug", "created": 1}))
    (shot / "edits/e1").mkdir(parents=True)
    (shot / "edits/e1/edit.json").write_text(json.dumps({"id": "e1", "status": "done", "created": 2}))
    (shot / "edits/e2").mkdir()
    (shot / "edits/e2/edit.json").write_text(json.dumps({"id": "e2", "status": "running", "created": 3}))
    (shot / "meta.json").write_text(json.dumps({"id": SHOT, "source": "renders/a.mp4", "n": 124, "created": 1}))
    return {"client": TestClient(app), "build": attached[1], "title": attached[2], "source": attached[3], "guess": attached[4], "measured": attached[5], "tidy": attached[6], "home": home, "shot": shot}


@pytest.mark.parametrize("count,frames", [(30, 90), (90, 90), (91, 107), (124, 124), (125, 141), (343, 345), (900, 345)])
def test_a_shot_renders_at_a_length_the_model_takes(count, frames):
    assert layerlab.valid_frames(count) == frames and (frames - 5) % 17 == 0


def test_a_long_shot_renders_smaller():
    assert layerlab.render_size(124) == 736 and layerlab.render_size(345) == 480


def test_a_mac_is_told_why(tmp_path):
    router = layerlab.attach(tmp_path, ROOT, False, None, None, None)[0]
    app = FastAPI()
    app.include_router(router)
    said = TestClient(app).get("/api/layerlab").json()
    assert said["ready"] is False and "not on a Mac" in said["why"]


def test_ready_where_everything_is_installed(lab):
    said = lab["client"].get("/api/layerlab").json()
    assert said["ready"] is True and said["why"] == "" and "Josh Daws" in said["credit"]


def test_each_missing_piece_says_how_to_get_it(lab, tmp_path):
    (tmp_path / "models" / layerlab.SAM).unlink()
    assert "--swap" in lab["client"].get("/api/layerlab").json()["why"]


def test_a_shot_lists_only_finished_edits(lab):
    said = lab["client"].get(f"/api/layerlab/shots/{SHOT}").json()
    assert [e["id"] for e in said["edits"]] == ["e1"] and [o["id"] for o in said["objects"]] == ["o1"]


@pytest.mark.parametrize("shot", ["..", "../../etc", "1109-070124-71a9/..", "nope"])
def test_a_shot_id_is_never_a_path(lab, shot):
    with pytest.raises(HTTPException):
        lab["build"]("layerlab", {"op": "find", "shot": shot, "text": "mug"}, "j1")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_clip_becomes_one_shot_and_is_not_made_twice(lab):
    clip = lab["home"] / "renders/clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=864x480:r=24:d=1", "-pix_fmt", "yuv420p", str(clip)], check=True)
    one = lab["client"].post("/api/layerlab/shots", json={"video": "renders/clip.mp4"}).json()
    two = lab["client"].post("/api/layerlab/shots", json={"video": "renders/clip.mp4"}).json()
    assert one["id"] == two["id"] and one["w"] == 864 and one["n"] == 24 and one["source"] == "renders/clip.mp4"
    assert (lab["home"] / "layerlab" / one["id"] / "poster.jpg").is_file()


def test_find_writes_its_answer_in_the_shot(lab):
    command, env, outputs = lab["build"]("layerlab", {"op": "find", "shot": SHOT, "text": "  a  mug "}, "j1")
    assert command[1].endswith("spark/spark_layerlab.py") and command[2] == "find" and "--text=a mug" in command
    assert outputs == [str(lab["shot"] / "finds/j1/find.json")] and env["LAYERLAB_HOME"] == str(lab["home"] / "layerlab")


@pytest.mark.parametrize("params", [{"op": "find", "text": " "}, {"op": "track", "find": "f1", "picks": [], "label": "x"}, {"op": "track", "find": "f1", "picks": [99], "label": "x"}, {"op": "track", "find": "f1", "picks": [0, 5], "label": "x"},
                                    {"op": "track", "find": "nope", "picks": [0], "label": "x"}, {"op": "track", "find": "../f1", "picks": [0], "label": "x"},
                                    {"op": "delete", "layer": "nope"}, {"op": "move", "layer": "o1", "scale": 9}, {"op": "move", "layer": "o1", "dx": "far"}, {"op": "resize", "layer": "o1"}])
def test_a_step_that_cannot_run_is_refused(lab, params):
    with pytest.raises(HTTPException) as said:
        lab["build"]("layerlab", {"shot": SHOT, **params}, "j1")
    assert said.value.status_code == 400


def test_a_track_takes_candidates_the_find_has(lab):
    command, env, outputs = lab["build"]("layerlab", {"op": "track", "shot": SHOT, "find": "f1", "picks": [0, 1], "label": "mug"}, "j1")
    assert command[command.index("--find") + 1] == "f1" and command.count("--pick") == 2
    assert outputs == [str(lab["shot"] / "objects/j1/object.json")]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_held_picture_keeps_its_frames_past_the_sound(tmp_path):
    pytest.importorskip("cv2")  # the engine's frame helpers import OpenCV, which a run without the engines has not got
    sys.path.insert(0, str(ROOT / "spark/layerlab"))
    import numpy as np
    import frames

    sound = tmp_path / "sound.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-f", "lavfi", "-i", "sine", "-t", "1", "-shortest", str(sound)], check=True)
    out = tmp_path / "padded.mp4"
    frames.write(str(out), np.zeros((48, 64, 64, 3), np.uint8), 24, audio_from=str(sound))
    said = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,nb_read_frames:format=duration", "-of", "json", str(out)], capture_output=True, text=True).stdout
    info = json.loads(said)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video["nb_read_frames"]) == 48 and float(info["format"]["duration"]) >= 1.95
    assert any(s["codec_type"] == "audio" for s in info["streams"])


def test_an_edit_ends_in_the_library(lab):
    command, _, outputs = lab["build"]("layerlab", {"op": "move", "shot": SHOT, "layer": "o1", "dx": 190, "dy": -8, "scale": 1.5, "shadow": False, "lock": False, "seed": 3}, "j2")
    assert outputs == [str(lab["home"] / "renders/j2.mp4")]
    for part in ("--dx=190", "--dy=-8", "--scale=1.5", "--no-shadow", "--no-lock"):
        assert part in command


def test_only_an_edit_is_checked_for_a_render_s_memory(lab):
    assert lab["measured"]({"op": "find", "shot": SHOT}) is None and lab["measured"]({"op": "track", "shot": SHOT}) is None
    assert lab["measured"]({"op": "delete", "shot": SHOT}) == (736, 124)


def test_a_title_and_a_source(lab):
    assert lab["title"]({"op": "find", "text": "mug"}) == "Layer Lab: find mug" and lab["title"]({"op": "delete", "label": "mug"}) == "Layer Lab: delete mug"
    assert lab["source"]({"shot": SHOT}) == "renders/a.mp4" and lab["source"]({"shot": ".."}) is None


def test_a_failed_step_leaves_only_its_own_work_gone(lab):
    lab["tidy"]({"id": "e2", "params": {"shot": SHOT}})
    assert not (lab["shot"] / "edits/e2").exists() and (lab["shot"] / "edits/e1").exists()
    lab["tidy"]({"id": "..", "params": {"shot": SHOT}})
    assert lab["shot"].is_dir()


def test_the_studio_writes_the_prompt_without_claude_code(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "spark/layerlab"))
    import config
    import prompter

    monkeypatch.setattr(config, "claude_signed_in", lambda: False)
    out = tmp_path / "prompt.txt"
    said = prompter.write("Delete the mug", "the mug is gone", [], ["a.png", "b.png"], [0, 123], 5.2, 124, out=str(out), log=lambda *a: None)
    assert said.startswith("subject_definitions:") and "the mug is gone" in said and "non_diegetic_music" in said and out.read_text() == said


def test_it_is_wired_into_the_studio():
    server = (ROOT / "app/server.py").read_text()
    for needed in ("layerlab.attach(", "layerlab_build(kind, params, job_id)", 'job["kind"] in layerlab.KINDS and job["status"] != "done"'):
        assert needed in server
    assert '<script src="layerlab.js"></script>' in (ROOT / "app/static/index.html").read_text()
    assert "layerlabPanel(o)" in (ROOT / "app/static/actions.js").read_text() and "actOpen(\"layerlab\"" in (ROOT / "app/static/apps.js").read_text()
    assert (ROOT / "spark/layerlab/LICENSE").read_text().startswith("MIT License")


def test_undo_takes_a_result_off_the_list_and_redo_brings_it_back(lab):
    said = lab["client"].post(f"/api/layerlab/shots/{SHOT}/shown", json={"ids": ["o1"]}).json()
    assert [o["id"] for o in said["objects"]] == ["o1"] and said["edits"] == []
    assert (lab["shot"] / "edits/e1/edit.json").is_file()  # the files stay
    said = lab["client"].post(f"/api/layerlab/shots/{SHOT}/shown", json={"ids": ["o1", "e1"]}).json()
    assert [e["id"] for e in said["edits"]] == ["e1"]


def test_every_tool_has_undo():
    static = ROOT / "app/static"
    assert '<script src="undo.js"></script>' in (static / "index.html").read_text()
    for name in ("remake.js", "swap.js", "revise.js", "actions.js"):
        assert "undoPanel(" in (static / name).read_text(), name
    assert "undoBar(" in (static / "edit.js").read_text() and "llUndoBar" in (static / "layerlab.js").read_text()
    for name in ("sound.js", "music.js", "graphics.js", "nodes.js", "index.html", "slate.js"):
        assert "undoBar(" in (static / name).read_text(), name

