"""Fix far faces (app/faces.py, spark/faces_core.py, spark/spark_faces.py, spark/studio_faces, spark/setup-faces.sh, app/static/faces.js): how the
faces of a clip are followed and who the fix can help, the settings it takes and refuses, the weights it runs on, the command and the graph it sends
to ComfyUI, the memory check, the installer, the agent's tool and the page. Nothing is rendered: the face detector, ComfyUI and the studio around the
action are stood in for.
Run: python3 -m pytest tests/test_faces.py."""

import importlib.util
import json
import types
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "spark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import faces  # noqa: E402
import faces_core  # noqa: E402

spec = importlib.util.spec_from_file_location("spark_faces", ROOT / "spark/spark_faces.py")
spark_faces = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spark_faces)

IDLE_SPARK = {"MemTotal": 124_500, "MemAvailable": 118_000, "MemFree": 118_000}  # MB: an idle DGX Spark
SIZE = (864, 480)


@pytest.fixture(autouse=True)
def keep_environment(monkeypatch):
    import memory_guard

    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: dict(IDLE_SPARK))
    monkeypatch.setattr(memory_guard, "device", lambda fresh=False: None)
    monkeypatch.setattr(memory_guard, "server_pid", lambda: None)
    monkeypatch.delenv("STUDIO_ROOM_MB", raising=False)
    detect = faces_core.detect
    saved = {k: os.environ.get(k) for k in ("SPARK_MODELS", "PREFIX")}
    yield
    faces_core.detect = detect
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# ---------------------------------------------------------------- hand-made faces

def found_of(people, frames=124, size=SIZE, fps=24.0):
    """What faces_core.detect returns for a clip, made by hand: ``people`` is a list of (first frame, last frame, box at a frame (f -> box))."""

    boxes = [[] for _ in range(frames)]
    for first, last, at in people:
        for f in range(first, min(last, frames - 1) + 1):
            boxes[f].append(at(f))
    return {"size": size, "frames": frames, "fps": fps, "boxes": boxes, "confs": [[0.9] * len(b) for b in boxes]}


def still(x, y, w, h):
    """A face that stays where it is: ``h`` pixels high, its top left corner at (x, y)."""

    return lambda f: (x + 0.05 * f, float(y), x + 0.05 * f + w, float(y + h))


FAR = still(100, 100, 30, 40)       # 40 px high on a frame 480 high: 90 on one 1080 high, far from the camera
LARGE = still(400, 50, 200, 250)    # 562 on a frame 1080 high: a close-up
TINY = still(700, 400, 5, 10)       # 22 on a frame 1080 high: too little of a face to draw again
CROWD = [(0, 123, FAR), (0, 123, LARGE), (0, 123, TINY), (0, 39, still(300, 350, 30, 40))]  # the fourth is found in 40 of 124 frames


def stand_in(tmp_path, spark=True, installed=True, ref2va=True, fast=True, detector=True, people=None, frames=124, room=None, look=None):
    """A studio home with a clip in it, and a fake $PREFIX and $SPARK_MODELS whose empty files stand in for what is installed. The faces the
    detector finds in every clip are ``people`` (the four of CROWD by default)."""

    home = tmp_path / "home"
    for name in ("renders", "uploads"):
        (home / name).mkdir(parents=True, exist_ok=True)
    (home / "uploads/clip.mp4").write_bytes(b"clip")
    (home / "uploads/clip.txt").write_bytes(b"not a clip")
    (home / "uploads/face.png").write_bytes(b"png")
    models, prefix = tmp_path / "models", tmp_path / "prefix"
    (prefix / "venv/bin").mkdir(parents=True)
    (prefix / "venv/bin/python").write_text("")
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    files = []
    if installed:
        (prefix / faces.NODES).parent.mkdir(parents=True)
        (prefix / faces.NODES).write_text("")
        files += [faces.DETECTOR] if detector else []
        for name, unet, lora, *_ in faces.ROUTES:
            if (name.startswith("MiniMax H3 Ref2VA") and ref2va) or (name == "FastH3" and fast):
                files += [unet] + ([lora] if lora else [])
    for one in files:
        (models / one).parent.mkdir(parents=True, exist_ok=True)
        (models / one).write_bytes(b"x")
    os.environ["SPARK_MODELS"], os.environ["PREFIX"] = str(models), str(prefix)
    found = found_of(CROWD if people is None else people, frames=frames)
    faces_core.detect = lambda path, model, enlarge=2.0, score=0.6, most=400: found

    def inside(path):
        place = (home / str(path)).resolve()
        if not str(place).startswith(str(home.resolve())):
            raise HTTPException(400, "outside the studio folder")
        return place

    router, build, title, source, guess = faces.attach(home, ROOT, spark, inside, lambda p: str(Path(p).relative_to(home.resolve())),
                                                       lambda path: (5.0, True), (lambda: room) if room is not None else None, look)
    return SimpleNamespace(home=home, router=router, build=build, title=title, source=source, guess=guess, models=models, prefix=prefix, found=found)


GOOD = {"video": "uploads/clip.mp4"}


def arg(command, flag):
    return command[command.index(flag) + 1]


def who_is(s, needle):
    """The 1-based number the panel gives the person whose reason mentions ``needle``."""

    folk = faces_core.people(s.found, faces_core.follow(s.found))
    return next(n for n, p in enumerate(folk, 1) if needle in p["why"])


# ---------------------------------------------------------------- faces_core: following and choosing

def test_a_face_found_in_every_frame_is_one_person_and_two_apart_are_two():
    one = faces_core.follow(found_of([(0, 29, FAR)], frames=30))
    assert len(one) == 1 and sorted(one[0]["at"]) == list(range(30))
    two = faces_core.follow(found_of([(0, 29, FAR), (0, 29, LARGE)], frames=30))
    assert len(two) == 2 and [len(t["at"]) for t in two] == [30, 30]


def test_a_short_gap_is_bridged_and_a_long_one_is_not():
    short = faces_core.follow(found_of([(0, 9, FAR), (15, 29, FAR)], frames=30))  # lost for 5 frames
    assert len(short) == 1 and len(short[0]["at"]) == 25
    long = faces_core.follow(found_of([(0, 9, FAR), (40, 59, FAR)], frames=60))   # lost for 30: more than GAP
    assert len(long) == 2 and [len(t["at"]) for t in long] == [20, 10]            # the person seen in most frames first


def test_a_face_that_jumps_far_between_frames_is_not_the_same_person():
    jump = lambda f: (100.0, 100.0, 130.0, 140.0) if f < 10 else (600.0, 300.0, 630.0, 340.0)
    assert len(faces_core.follow(found_of([(0, 19, jump)], frames=20))) == 2


def test_the_person_the_fix_helps_most_comes_first_and_each_is_marked_with_why():
    found = found_of(CROWD)
    folk = faces_core.people(found, faces_core.follow(found))
    assert [p["fix"] for p in folk] == [True, False, False, False] and len(folk) == 4
    assert folk[0]["why"] == "Far from the camera all through." and folk[0]["height"] == {"small": 40.0, "usual": 40.0, "large": 40.0}
    assert folk[0]["seen"] == 1.0 and folk[0]["frames"] == 124
    why = {p["why"].split(":")[0]: p for p in folk[1:]}
    assert "Their face is large in the frame all through" in why and "Found in 32% of the frames only" in why
    assert "Their face is too small for the fix" in " ".join(p["why"] for p in folk)
    assert all(not p["fix"] for p in folk[1:])


def test_a_face_that_comes_close_is_fixable_and_the_reason_says_it_fades_out():
    found = found_of([(0, 123, lambda f: (400.0, 240.0 - (40 + f), 440.0, 240.0))])
    only = faces_core.people(found)[0]
    assert only["fix"] and "fades out as they come close" in only["why"] and only["height"]["large"] == 163.0
    assert only["frame"] == 123  # shown on the frame where their face is largest


def test_a_face_in_a_frame_or_two_is_the_detectors_doubt_not_a_person():
    assert faces_core.people(found_of([(0, 123, FAR), (50, 51, LARGE)])) [0]["fix"] and len(faces_core.people(found_of([(50, 51, LARGE)]))) == 0


def test_the_size_rules_scale_with_the_height_of_the_clip():
    assert faces_core.at_1080(40, 480) == 90 and faces_core.at_1080(40, 1080) == 40
    face = still(100, 100, 45, 90)  # 90 px on a frame 1080 high: far from the camera
    small = faces_core.people(found_of([(0, 123, face)], size=(960, 1080)))
    assert small[0]["fix"] and "all through" in small[0]["why"]
    big = faces_core.people(found_of([(0, 123, face)], size=(960, 270)))  # 360 on a frame 1080 high
    little = faces_core.people(found_of([(0, 123, face)], size=(3840, 2160)))  # 45 on a frame 1080 high
    assert not little[0]["fix"] and "too small for the fix" in little[0]["why"]
    assert not big[0]["fix"] and "large in the frame" in big[0]["why"]


def test_the_person_under_a_point_is_the_one_nearest_to_it():
    found = found_of([(0, 29, FAR), (0, 29, LARGE)], frames=30)
    tracks = faces_core.follow(found)
    far = next(n for n, t in enumerate(tracks) if found["boxes"][0][t["at"][0]][0] < 200)
    assert faces_core.nearest(found, tracks, 5, 115, 120) == far
    assert faces_core.nearest(found, tracks, 5, 500, 150) == 1 - far
    assert faces_core.nearest(found_of([(0, 1, FAR)], frames=2), faces_core.follow(found_of([(0, 1, FAR)], frames=2)), 0, 100, 100) is None  # two frames are not a person


def test_a_pick_has_only_that_persons_box_in_each_frame_they_are_seen():
    found = found_of([(10, 29, FAR), (0, 39, LARGE)], frames=40)
    tracks = faces_core.follow(found)
    mine = next(t for t in tracks if len(t["at"]) == 20)
    pick = faces_core.pick(found, mine)
    assert pick["frames"] == 40 and len(pick["boxes"]) == 40 and len(pick["confs"]) == 40 and pick["src_size"] == [864, 480]
    assert all(pick["boxes"][f] == [] and pick["confs"][f] == [] for f in list(range(10)) + list(range(30, 40)))  # absent where they are not seen
    assert all(len(pick["boxes"][f]) == 1 and abs(pick["boxes"][f][0][2] - pick["boxes"][f][0][0] - 30) < 1e-6 for f in range(10, 30))  # theirs, not the large face
    assert pick["picks"] == [{"segment": [0, 40], "frame": 10, "box": 0, "index": 0, "absent": False}] and pick["segments"] == [[0, 40]]
    assert pick["select"] == "manual" and pick["version"] == 1 and json.loads(json.dumps(pick)) == pick


def test_the_fade_is_whole_far_away_nothing_close_and_smooth_between():
    full, none = faces_core.FULL, faces_core.NONE
    assert faces_core.fade(full - 30, 1080) == 1.0 and faces_core.fade(full, 1080) == 1.0
    assert faces_core.fade(none, 1080) == 0.0 and faces_core.fade(none + 100, 1080) == 0.0
    assert faces_core.fade((full + none) / 2, 1080) == pytest.approx(0.5)
    steps = [faces_core.fade(h, 1080) for h in range(int(full), int(none) + 1, 5)]
    assert steps == sorted(steps, reverse=True) and 0.0 < steps[len(steps) // 2] < 1.0


def test_the_fade_scales_with_the_height_of_the_frame():
    assert faces_core.fade(55, 540) == 1.0 and faces_core.fade(90, 540) == 0.0 and faces_core.fade(72.5, 540) == pytest.approx(0.5)
    for height in (30, 60, 100, 144, 170, 400):
        assert faces_core.fade(height, 480) == pytest.approx(faces_core.fade(faces_core.at_1080(height, 480), 1080))


# ---------------------------------------------------------------- app/faces.py: where it runs, and the state the panel reads

def test_where_it_cannot_run_it_says_why_and_how_to_install(tmp_path):
    assert "not on a Mac" in stand_in(tmp_path / "mac", spark=False).build.missing()
    gone = stand_in(tmp_path / "noengine")
    (gone.prefix / "ComfyUI/main.py").unlink()
    assert "engine is not installed" in gone.build.missing() and "bash oneshot-setup-spark.sh`" in gone.build.missing() and "--faces" not in gone.build.missing()
    bare = stand_in(tmp_path / "bare", installed=False)
    assert "Fix far faces is not installed" in bare.build.missing() and "bash oneshot-setup-spark.sh --faces" in bare.build.missing()
    nopack = stand_in(tmp_path / "nopack")
    (nopack.prefix / faces.NODES).unlink()
    assert "bash oneshot-setup-spark.sh --faces" in nopack.build.missing()
    nodetector = stand_in(tmp_path / "nodetector", detector=False)
    assert "bash oneshot-setup-spark.sh --faces" in nodetector.build.missing()
    noweights = stand_in(tmp_path / "noweights", ref2va=False, fast=False)
    assert "video model" in noweights.build.missing() and "bash oneshot-setup-spark.sh`" in noweights.build.missing()
    assert stand_in(tmp_path / "fine").build.missing() == ""
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "refused", installed=False).build("faces", dict(GOOD), "job")
    assert "oneshot-setup-spark.sh --faces" in refused.value.detail
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "other").build("swap", dict(GOOD), "job")
    assert "unknown job kind" in refused.value.detail


def test_the_state_the_panel_reads(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def state(s):
        app = FastAPI()
        app.include_router(s.router)
        return TestClient(app).get("/api/faces").json()

    ready = state(stand_in(tmp_path / "both"))
    assert ready["ready"] and ready["why"] == "" and ready["title"] == "Fix far faces" and ready["runs_on"] == "MiniMax H3 Ref2VA with its Turbo adapter"
    assert ready["strengths"] == ["light", "normal", "strong"] and ready["strength"] == "normal" and ready["frames_most"] == 345
    assert ready["words"] == faces.WORDS and ready["words_most"] == 600 and ready["seed"] == 0 and ready["picture"] is True and ready["describe"] is False
    assert "ComfyUI-H3-FaceRefine" in ready["licence"] and "MiniMax H3 Community License" in ready["licence"] and "AI-generated" in ready["licence"]
    fast = state(stand_in(tmp_path / "fast", ref2va=False))
    assert fast["ready"] and fast["runs_on"] == "FastH3" and fast["picture"] is False
    assert state(stand_in(tmp_path / "vision", look=lambda picture, ask: "x"))["describe"] is True
    bare = state(stand_in(tmp_path / "bare", installed=False))
    assert not bare["ready"] and bare["runs_on"] is None and "not installed" in bare["why"]


# ---------------------------------------------------------------- the weights it runs on

def test_it_runs_on_ref2va_with_its_adapter_when_both_files_are_there(tmp_path):
    s = stand_in(tmp_path)
    name, unet, lora, passes, sampler, memory, reads_picture = s.build.route()
    assert name.startswith("MiniMax H3 Ref2VA") and unet.endswith("ref2va_pruned_bf16.safetensors") and lora.endswith("turbo_4step_v0.1_comfyui_bf16.safetensors")
    assert (passes, sampler, memory, reads_picture) == (4, "er_sde", "bf16", True) and s.build.weights() == "bf16"
    (s.models / lora).unlink()  # the transformer without its adapter is not a route
    assert s.build.route()[0] == "FastH3"


def test_it_falls_back_to_fasth3_int8_and_a_picture_needs_ref2va(tmp_path):
    s = stand_in(tmp_path, ref2va=False)
    name, unet, lora, passes, _, memory, reads_picture = s.build.route()
    assert name == "FastH3" and "int8" in unet and lora is None and passes == 8 and memory == "int8" and not reads_picture
    assert s.build.route(picture=True) is None and s.build.weights(True) == "int8"  # the guard names the weights it would run on anyway
    both = stand_in(tmp_path / "both")
    assert both.build.route(picture=True)[0].startswith("MiniMax H3 Ref2VA")
    assert stand_in(tmp_path / "none", ref2va=False, fast=False).build.route() is None


# ---------------------------------------------------------------- the settings it takes and refuses

def test_the_defaults_are_the_first_person_it_can_fix_and_the_normal_strength(tmp_path):
    s = stand_in(tmp_path)
    got = s.build.settings(dict(GOOD))
    assert got["clip"] == s.home / "uploads/clip.mp4" and got["frames"] == 124 and got["person"]["fix"] and got["person"]["height"]["usual"] == 40.0
    assert got["strength"] == 0.4 and got["words"] == faces.WORDS and got["picture"] is None and got["seed"] == 0
    frame, x, y = got["at"]
    box = got["person"]["box"]
    assert frame == got["person"]["frame"] and x == pytest.approx((box[0] + box[2]) / 2) and y == pytest.approx((box[1] + box[3]) / 2)
    assert [s.build.settings({**GOOD, "strength": k})["strength"] for k in ("light", "normal", "strong")] == [0.3, 0.4, 0.5]
    assert s.build.settings({**GOOD, "words": "  A close view   of a\n man.  ", "seed": 7})["words"] == "A close view of a man." and s.build.settings({**GOOD, "seed": 7})["seed"] == 7


def test_the_person_is_a_number_of_the_list_or_a_point_on_their_face(tmp_path):
    s = stand_in(tmp_path, people=[(0, 123, FAR), (0, 123, still(500, 300, 20, 35))])  # two far faces: 40 px and 35 px high
    first, second = s.build.settings({**GOOD, "person": 1})["person"], s.build.settings({**GOOD, "person": 2})["person"]
    assert first["height"]["usual"] == 35.0 and second["height"]["usual"] == 40.0  # both seen all through: the smaller face, which the fix helps most, first
    assert s.build.settings({**GOOD, "person": {"frame": 3, "x": 510, "y": 315}})["person"] == first
    assert s.build.settings({**GOOD, "person": {"frame": 3.0, "x": 115, "y": 120.5}})["person"] == second
    assert s.build.settings({**GOOD, "person": ""})["person"] == first


@pytest.mark.parametrize("change, said", [
    ({"video": None}, "choose a clip"),
    ({"video": ""}, "choose a clip"),
    ({"video": "uploads/missing.mp4"}, "is not a clip in the studio folder"),
    ({"video": "uploads/clip.txt"}, "is not a clip in the studio folder"),
    ({"video": "../outside.mp4"}, "outside the studio folder"),
    ({"person": 0}, "no such person in this clip: it has 4"),
    ({"person": 5}, "no such person in this clip: it has 4"),
    ({"person": True}, "a number of the list, or a point"),
    ({"person": "first"}, "a number of the list, or a point"),
    ({"person": {"frame": 3, "x": 115}}, "a number of the list, or a point"),
    ({"person": {"frame": "a", "x": 1, "y": 2}}, "a number of the list, or a point"),
    ({"person": {"frame": 3, "x": 710, "y": 405}}, "too small for the fix"),
    ({"person": {"frame": 3, "x": 500, "y": 150}}, "large in the frame all through"),
    ({"person": 4}, "Found in 32% of the frames only"),
    ({"strength": "max"}, "light, normal or strong"),
    ({"strength": 0.4}, "light, normal or strong"),
    ({"words": "x" * 601}, "at most 600 characters"),
    ({"words": "   "}, "at most 600 characters"),
    ({"words": 12}, "at most 600 characters"),
    ({"picture": "uploads/clip.mp4"}, "is not a picture in the studio folder"),
    ({"picture": "uploads/none.png"}, "is not a picture in the studio folder"),
    ({"seed": -1}, "whole number from 0"),
    ({"seed": True}, "whole number from 0"),
    ({"seed": "3"}, "whole number from 0"),
    ({"seed": 2 ** 32}, "whole number from 0"),
])
def test_what_a_fix_refuses(tmp_path, change, said):
    s = stand_in(tmp_path)
    with pytest.raises(HTTPException) as refused:
        s.build("faces", {**GOOD, **change}, "job")
    assert refused.value.status_code == 400 and said in refused.value.detail


def test_a_clip_of_more_than_60_s_is_refused_and_one_of_60_s_is_fixed_in_parts(tmp_path):
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "long", frames=1441, people=[(0, 1440, FAR)]).build("faces", dict(GOOD), "job")
    assert refused.value.detail == "The fix takes a clip of up to 60 s: fix a shorter cut of this one."
    assert stand_in(tmp_path / "most", frames=1440, people=[(0, 1439, FAR)]).build("faces", dict(GOOD), "job")[0]
    assert stand_in(tmp_path / "over", frames=346, people=[(0, 345, FAR)]).build("faces", dict(GOOD), "job")[0]  # one frame past one part
    assert stand_in(tmp_path / "part", frames=345, people=[(0, 344, FAR)]).build("faces", dict(GOOD), "job")[0]


def test_nobody_to_fix_is_said_with_the_reason(tmp_path):
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "empty", people=[]).build("faces", dict(GOOD), "job")
    assert "No face was found" in refused.value.detail
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "closeup", people=[(0, 123, LARGE)]).build("faces", dict(GOOD), "job")
    assert "The fix has no one to help in this clip" in refused.value.detail and "large in the frame all through" in refused.value.detail


def test_a_picture_needs_ref2va(tmp_path):
    s = stand_in(tmp_path, ref2va=False)
    with pytest.raises(HTTPException) as refused:
        s.build("faces", {**GOOD, "picture": "uploads/face.png"}, "job")
    assert "Ref2VA" in refused.value.detail and "oneshot-setup-spark.sh --ref2va" in refused.value.detail
    assert s.build("faces", dict(GOOD), "job")[0]  # without the picture, FastH3 fixes the face


# ---------------------------------------------------------------- the command it builds

def test_a_fix_runs_the_script_with_the_person_the_strength_and_the_weights(tmp_path):
    s = stand_in(tmp_path)
    command, env, outputs = s.build("faces", {**GOOD, "person": {"frame": 3, "x": 115, "y": 120}, "strength": "strong", "seed": 5}, "job1")
    assert command[0] == str(s.prefix / "venv/bin/python") and command[1] == str(ROOT / "spark/spark_faces.py")
    assert arg(command, "--video") == str(s.home / "uploads/clip.mp4") and re.fullmatch(r"\d+:11\d\.\d:120\.0", arg(command, "--at")), arg(command, "--at")
    assert arg(command, "--strength") == "0.5" and arg(command, "--seed") == "5" and arg(command, "--steps") == "4" and arg(command, "--sampler") == "er_sde"
    assert arg(command, "--detector") == str(s.models / faces.DETECTOR) and arg(command, "--unet") == str(s.models / faces.ROUTES[0][1])
    assert arg(command, "--crop") == "3" and arg(command, "--full") == "110" and arg(command, "--none") == "180"
    assert arg(command, "--lora") == str(s.models / faces.ROUTES[0][2]) and "--picture" not in command
    assert command[-1] == "--words=" + faces.WORDS and arg(command, "--work") == str(s.home / "renders/.faces-job1")
    out = Path(outputs[0])  # a new file in its own folder under renders, named for the fix of the clip
    assert len(outputs) == 1 and arg(command, "-o") == outputs[0] and out.parent.parent.parent == s.home / "renders" and "faces" in out.name and out.name.endswith("job1.mp4")
    assert not out.exists() and out != s.home / "uploads/clip.mp4"
    assert env == {"PREFIX": str(s.prefix), "SPARK_MODELS": str(s.models)}


def test_fasth3_takes_eight_passes_and_no_adapter(tmp_path):
    command, _, _ = stand_in(tmp_path, ref2va=False).build("faces", dict(GOOD), "job2")
    assert arg(command, "--steps") == "8" and "int8" in arg(command, "--unet") and "--lora" not in command and arg(command, "--strength") == "0.4"


def test_a_picture_goes_in_and_the_words_say_whose_face_it_is(tmp_path):
    s = stand_in(tmp_path)
    command, _, _ = s.build("faces", {**GOOD, "picture": "uploads/face.png", "words": "A close view of a man in a grey suit."}, "job3")
    assert arg(command, "--picture") == str(s.home / "uploads/face.png")
    assert command[-1] == "--words=The person of <Picture 1>. A close view of a man in a grey suit."
    fast = stand_in(tmp_path / "fast", ref2va=False)
    assert not any(c.startswith("--words=The person of") for c in fast.build("faces", dict(GOOD), "job4")[0])


def test_words_that_start_with_a_dash_are_one_argument(tmp_path):
    command, _, _ = stand_in(tmp_path).build("faces", {**GOOD, "words": "--a close view"}, "job5")
    assert "--words=--a close view" in command and "--a close view" not in command


def test_title_source_and_estimate(tmp_path):
    s = stand_in(tmp_path)
    assert s.title(GOOD) == "Fix far faces: clip.mp4" and s.title({}) == "Fix far faces"
    assert s.source(GOOD) == "uploads/clip.mp4" and s.source({}) is None and s.source({"video": "../x.mp4"}) is None
    four = s.guess(GOOD)  # the weights are looked for when it is asked, so ask before another stand-in changes the folders
    assert four == round(faces.LOAD + (faces.SECONDS[4] - faces.LOAD))
    longer = stand_in(tmp_path / "longer", frames=300)
    assert longer.guess(GOOD) > four and longer.guess({"video": "uploads/clip.txt"}) is None and longer.guess({}) is None
    assert stand_in(tmp_path / "fast", ref2va=False).guess(GOOD) > four  # eight passes take longer than four


def test_the_memory_guard_refuses_a_room_that_is_too_small_and_says_so(tmp_path):
    s = stand_in(tmp_path, room=30_000)
    with pytest.raises(HTTPException) as refused:
        s.build("faces", dict(GOOD), "job")
    assert refused.value.status_code == 400 and "Fix far faces over 124 frames needs about" in refused.value.detail and "is refused" in refused.value.detail
    assert stand_in(tmp_path / "roomy", room=118_000).build("faces", dict(GOOD), "job")[0]


def test_the_people_of_a_clip_are_listed_with_a_picture_and_what_the_fix_would_do(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    s = stand_in(tmp_path)
    writer = cv2.VideoWriter(str(s.home / "uploads/clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, SIZE)
    for n in range(124):
        writer.write(np.full((SIZE[1], SIZE[0], 3), 40 + n, np.uint8))
    writer.release()
    app = FastAPI()
    app.include_router(s.router)
    listed = TestClient(app).post("/api/faces/people", json=dict(GOOD))
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert body["frames"] == 124 and body["size"] == [864, 480] and not body["too_long"] and body["seconds"] == s.guess(GOOD) and body["note"] == ""
    assert [p["number"] for p in body["people"]] == [1, 2, 3, 4] and [p["fix"] for p in body["people"]] == [True, False, False, False]
    assert body["people"][0]["picture"].startswith("data:image/jpeg;base64,") and body["picture"].startswith("data:image/jpeg;base64,")
    assert TestClient(app).post("/api/faces/people", json={"video": "uploads/missing.mp4"}).status_code == 400
    assert TestClient(app).post("/api/faces/describe", json={**GOOD, "person": 1}).status_code == 400  # no vision model here


# ---------------------------------------------------------------- memory_guard.faces_check

def test_the_memory_guard_fits_an_idle_spark_and_refuses_a_small_room_with_a_reason():
    import memory_guard

    idle = memory_guard.faces_check(124, "bf16", available_mb=118_000)
    assert idle["fits"] and idle["reason"] == "" and idle["route"] == "faces-bf16" and idle["need_mb"] == memory_guard.FACES_ESTIMATE["bf16"]
    small = memory_guard.faces_check(124, "bf16", available_mb=40_000)
    assert not small["fits"] and "Fix far faces over 124 frames needs about" in small["reason"] and "is refused" in small["reason"]


def test_a_longer_clip_needs_more_and_each_kind_of_weights_has_its_measured_peak():
    import memory_guard

    short, long = memory_guard.faces_check(124, "bf16", available_mb=118_000), memory_guard.faces_check(345, "bf16", available_mb=118_000)
    assert long["need_mb"] == short["need_mb"] + (345 - 124) * memory_guard.FACES_FRAMES_MB and memory_guard.faces_check(60, "bf16", available_mb=118_000)["need_mb"] == short["need_mb"]
    # ComfyUI stages the int8 file at the bf16 size: it saves nothing here, and FastH3 measured a little over Ref2VA
    assert memory_guard.FACES_ESTIMATE["bf16"] < memory_guard.FACES_ESTIMATE["int8"] < memory_guard.FACES_ESTIMATE["bf16"] + 10_000
    room = memory_guard.FACES_ESTIMATE["bf16"] + short["error_mb"] + short["floor_mb"] + 500  # enough for bf16, not for int8
    assert memory_guard.faces_check(124, "bf16", available_mb=room)["fits"] and not memory_guard.faces_check(124, "int8", available_mb=room)["fits"]


# ---------------------------------------------------------------- spark/spark_faces.py: the graph

class FakeComfy:
    H3_TEXT, H3_VAE, H3_AUDIO_VAE = "text.safetensors", "video_vae_int8.safetensors", "audio_vae.safetensors"
    PREFIX = Path("/nowhere")

    def __init__(self):
        self.UPLOADED = []


PICK = {"version": 1, "boxes": [[[1, 2, 31, 42]], []], "confs": [[0.9], []], "frames": 2, "src_size": [864, 480], "segments": [[0, 2]], "picks": []}


def graph(monkeypatch, lora=None, picture=None, sound=True, strength=0.4, steps=4):
    monkeypatch.setattr(spark_faces, "sg", FakeComfy(), raising=False)
    args = SimpleNamespace(detector_name="face_yolov8m.pt", crop=3.0, words="A close view of a man.", full=110.0, none=180.0, sampler="er_sde",
                           seed=7, steps=steps, strength=strength)
    return spark_faces.graph(args, "in_clip.mp4", PICK, "unet.safetensors", lora, picture, "vae16.safetensors", sound, 24.0)


def test_the_graph_hands_the_persons_boxes_to_the_tracker_and_denoises_at_the_strength(monkeypatch):
    w = graph(monkeypatch, strength=0.3, steps=8)
    assert w["12"]["class_type"] == "StudioFacePick" and json.loads(w["12"]["inputs"]["pick"]) == PICK
    assert w["13"]["class_type"] == "H3FaceTrackCrop" and w["13"]["inputs"]["face_pick"] == ["12", 0] and w["13"]["inputs"]["images"] == ["11", 0]
    assert w["13"]["inputs"]["crop_factor"] == 3.0 and w["13"]["inputs"]["detector"] == "face_yolov8m.pt"
    assert w["24"]["class_type"] == "BasicScheduler" and w["24"]["inputs"]["denoise"] == 0.3 and w["24"]["inputs"]["steps"] == 8
    assert w["6"]["inputs"]["sampler_name"] == "er_sde" and w["7"]["inputs"]["noise_seed"] == 7 and w["14"]["inputs"]["prompt"] == "A close view of a man."
    assert w["1"]["inputs"]["unet_name"] == "unet.safetensors" and w["4"]["inputs"]["vae_name"] == "vae16.safetensors" and w["10"]["inputs"]["file"] == "in_clip.mp4"
    assert w["19"]["class_type"] == "StudioFaceFade" and w["19"]["inputs"]["transform"] == ["13", 1] and w["19"]["inputs"]["full_below"] == 110.0
    assert w["20"]["class_type"] == "H3FaceStitch" and w["20"]["inputs"]["transform"] == ["19", 0] and w["20"]["inputs"]["refined_crops"] == ["18", 0]
    assert w["20"]["inputs"]["paste_region"] == "face_only" and w["8"]["inputs"]["sigmas"] == ["24", 0]


def test_an_adapter_is_loaded_only_when_the_route_has_one(monkeypatch):
    plain = graph(monkeypatch)
    assert "2" not in plain and plain["17"]["inputs"]["model"] == ["1", 0] and plain["9"]["inputs"]["model"] == ["17", 2]
    adapted = graph(monkeypatch, lora="turbo.safetensors")
    assert adapted["2"] == {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "turbo.safetensors", "strength_model": 1.0}}
    assert adapted["17"]["inputs"]["model"] == ["2", 0]


def test_the_picture_of_the_person_is_a_reference_only_when_one_is_given(monkeypatch):
    assert "30" not in graph(monkeypatch) and "ref_images.ref_image_0" not in graph(monkeypatch)["14"]["inputs"]
    w = graph(monkeypatch, picture="up_face.png")
    assert w["30"] == {"class_type": "LoadImage", "inputs": {"image": "up_face.png"}} and w["14"]["inputs"]["ref_images.ref_image_0"] == ["30", 0]


def test_the_clips_sound_is_what_the_mouth_is_drawn_to_only_when_the_clip_has_sound(monkeypatch):
    assert graph(monkeypatch, sound=True)["16"]["inputs"]["audio"] == ["11", 1]
    silent = graph(monkeypatch, sound=False)
    assert "audio" not in silent["16"]["inputs"] and silent["16"]["class_type"] == "StudioFaceSound"


def test_the_fixed_frames_are_saved_as_prores_and_every_link_leads_to_a_node(monkeypatch):
    w = graph(monkeypatch, lora="turbo.safetensors", picture="up_face.png")
    saved = w[spark_faces.SAVED]
    assert saved["class_type"] == "SaveVideo" and saved["inputs"]["format"] == "mov" and saved["inputs"]["codec"] == "prores" and saved["inputs"]["video"] == ["22", 0]
    assert w["22"]["inputs"] == {"images": ["20", 0], "fps": 24.0} and w[spark_faces.SAMPLER]["class_type"] == "SamplerCustomAdvanced"
    for number, node in w.items():
        for key, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                assert value[0] in w, f"node {number} ({node['class_type']}) takes {key} from node {value[0]}, which is not in the graph"
    needed = {n["class_type"] for n in w.values()} & set(spark_faces.NODES)
    assert {"StudioFacePick", "StudioFaceFade", "StudioFaceSound", "H3FaceStitch", "H3FaceTrackCrop"} <= needed  # each is checked as installed before the job runs


def test_each_transformer_is_its_own_server_kind_so_a_change_unloads_the_one_before():
    assert 'sg.ensure_server(f"faces-{Path(args.unet).stem}")' in (ROOT / "spark/spark_faces.py").read_text()


def test_the_script_takes_a_strength_of_0_2_to_0_6_and_a_point_and_files_that_are_there(tmp_path, monkeypatch):
    for one in ("clip.mp4", "unet.safetensors", "yunet.onnx"):
        (tmp_path / one).write_bytes(b"x")
    base = ["spark_faces.py", "--video", str(tmp_path / "clip.mp4"), "--words", "w", "--detector", str(tmp_path / "yunet.onnx"),
            "--unet", str(tmp_path / "unet.safetensors"), "-o", str(tmp_path / "out.mp4")]

    def run(*more):
        monkeypatch.setattr(sys, "argv", [*base, *more])
        before = signal.getsignal(signal.SIGTERM)  # main() installs its own handler for a cancelled job
        try:
            with pytest.raises(SystemExit) as stopped:
                spark_faces.main()
        finally:
            signal.signal(signal.SIGTERM, before)
        return str(stopped.value)

    assert "0.2 to 0.6" in run("--at", "3:10:10", "--strength", "0.9") and "0.2 to 0.6" in run("--at", "3:10:10", "--strength", "0.1")
    assert "--at is FRAME:X:Y" in run("--at", "here")
    assert "no picture at" in run("--at", "3:10:10", "--picture", str(tmp_path / "nobody.png"))
    assert "no adapter at" in run("--at", "3:10:10", "--lora", str(tmp_path / "none.safetensors"))


def test_the_fixed_frames_are_encoded_once_with_the_clips_sound_copied_in(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(spark_faces, "tool", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: sent.append(command) or SimpleNamespace(returncode=0, stderr=""))
    silent = tmp_path / "fixed.mov"
    silent.write_bytes(b"prores")
    spark_faces.with_sound(silent, tmp_path / "clip.mp4", tmp_path / "out.mp4", True)
    (command,) = sent
    assert command[0] == "/usr/bin/ffmpeg" and command.count("-i") == 2 and command[command.index("-c:v") + 1] == "libx264" and command[command.index("-crf") + 1] == "12"
    assert command[command.index("-c:a") + 1] == "copy" and "1:a:0" in command and command[-1] == str(tmp_path / "out.mp4") and "-an" not in command
    assert not silent.exists()  # the ProRes file is not kept
    sent.clear()
    spark_faces.with_sound(tmp_path / "again.mov", tmp_path / "clip.mp4", tmp_path / "out.mp4", False)
    (command,) = sent
    assert command.count("-i") == 1 and "-an" in command and "-c:a" not in command and command[command.index("-crf") + 1] == "12"


def test_a_sound_mp4_cannot_carry_is_encoded_once_and_a_failure_is_said(tmp_path, monkeypatch):
    sent, codes = [], [1, 0]
    monkeypatch.setattr(spark_faces, "tool", lambda name: name)
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: sent.append(command) or SimpleNamespace(returncode=codes.pop(0), stderr="bad sound"))
    spark_faces.with_sound(tmp_path / "fixed.mov", tmp_path / "clip.mp4", tmp_path / "out.mp4", True)
    assert len(sent) == 2 and sent[0][sent[0].index("-c:a") + 1] == "copy" and sent[1][sent[1].index("-c:a") + 1] == "aac"
    codes[:] = [1, 1]
    with pytest.raises(SystemExit) as stopped:
        spark_faces.with_sound(tmp_path / "fixed.mov", tmp_path / "clip.mp4", tmp_path / "out.mp4", True)
    assert "ffmpeg could not save the fixed clip: bad sound" in str(stopped.value)


# ---------------------------------------------------------------- spark/studio_faces: the studio's own nodes

@pytest.fixture
def nodes():
    pytest.importorskip("torch")
    import studio_faces
    return studio_faces


def test_the_fade_node_multiplies_the_weights_by_the_fade(nodes):
    boxes = [[0, 0, 300, 300], [0, 0, 435, 435], [0, 0, 600, 600]]  # crops of faces 100, 145 and 200 px high (the crop is 3 faces)
    transform = {"boxes": boxes, "src_size": (864, 1080), "weights": [0.5, 1.0, 1.0]}
    out, report = nodes.StudioFaceFade().run(transform, 110.0, 180.0, 3.0)
    assert out["weights"] == pytest.approx([0.5, 0.5, 0.0]) and transform["weights"] == [0.5, 1.0, 1.0]  # the input is left as it was
    assert "pasted whole in 1, left alone in 1, fading in 1" in report
    plain, _ = nodes.StudioFaceFade().run({"boxes": boxes, "src_size": (864, 1080)}, 110.0, 180.0, 3.0)
    assert plain["weights"] == pytest.approx([1.0, 0.5, 0.0])


def test_the_fade_node_agrees_with_the_rule_the_server_uses(nodes):
    for tall in (480, 720, 1080):
        heights = [20, 40, 60, 80, 100, 130, 160, 200, 300]
        boxes = [[0, 0, 3 * h, 3 * h] for h in heights]
        out, _ = nodes.StudioFaceFade().run({"boxes": boxes, "src_size": (1920, tall)}, faces_core.FULL, faces_core.NONE, faces_core.CROP)
        assert out["weights"] == pytest.approx([faces_core.fade(h, tall) for h in heights], abs=1e-9)


def test_the_pick_node_takes_what_faces_core_makes(nodes):
    found = found_of([(0, 29, FAR)], frames=30)
    pick = faces_core.pick(found, faces_core.follow(found)[0])
    (got,) = nodes.StudioFacePick().run(json.dumps(pick))
    assert got["boxes"] == pick["boxes"] and got["segments"] == [(0, 30)] and got["src_size"] == (864, 480) and got["frames"] == 30
    with pytest.raises(ValueError, match="not JSON"):
        nodes.StudioFacePick().run("{")
    with pytest.raises(ValueError, match="no confs"):
        nodes.StudioFacePick().run(json.dumps({k: v for k, v in pick.items() if k != "confs"}))
    with pytest.raises(ValueError, match="do not cover its frames"):
        nodes.StudioFacePick().run(json.dumps({**pick, "frames": 31}))


# ---------------------------------------------------------------- the installer

def pinned(name):
    return re.search(rf"^{name}=(\S+)", (ROOT / "spark/setup-faces.sh").read_text(), re.M).group(1)


def stand_in_setup(tmp_path, commit="", detector=False, engine=True):
    """The script copied beside no comfy.sh, a stand-in $PREFIX and $SPARK_MODELS, and git, curl and sha256sum on the PATH that write down what they were asked."""

    prefix, models, bin_ = tmp_path / "prefix", tmp_path / "models", tmp_path / "bin"
    (tmp_path / "spark").mkdir(parents=True)
    shutil.copy(ROOT / "spark/setup-faces.sh", tmp_path / "spark/setup-faces.sh")
    if engine:
        (prefix / "ComfyUI").mkdir(parents=True)
        (prefix / "ComfyUI/main.py").write_text("")
    if commit:
        (prefix / faces.NODES).parent.mkdir(parents=True)
    if detector:
        (models / faces.DETECTOR).parent.mkdir(parents=True)
        (models / faces.DETECTOR).write_bytes(b"onnx")
    bin_.mkdir()
    log = tmp_path / "log"
    (bin_ / "git").write_text(f'#!/bin/bash\necho "git $*" >> "{log}"\n'
                              f'case " $* " in *" rev-parse "*) cat "{tmp_path}/head" 2>/dev/null;;\n'
                              f'*" clone "*) mkdir -p "${{@: -1}}/.git";;\n'
                              f'*" checkout "*) printf %s "${{@: -1}}" > "{tmp_path}/head";; esac\n')
    (bin_ / "curl").write_text(f'#!/bin/bash\necho "curl $*" >> "{log}"\nout=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; echo onnx > "$out"\n')
    (bin_ / "sha256sum").write_text("#!/bin/bash\ncat >/dev/null; exit 0\n")
    for tool in ("git", "curl", "sha256sum"):
        (bin_ / tool).chmod(0o755)
    (tmp_path / "head").write_text(commit)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PREFIX": str(prefix), "SPARK_MODELS": str(models)}
    return SimpleNamespace(script=str(tmp_path / "spark/setup-faces.sh"), env=env, prefix=prefix, models=models, log=log)


needs_bash = pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="the installer is bash")


@needs_bash
def test_setup_verify_fails_on_an_empty_stand_in_and_names_what_is_missing(tmp_path):
    s = stand_in_setup(tmp_path, engine=False)
    done = subprocess.run(["bash", s.script, "--verify"], env=s.env, capture_output=True, text=True)
    assert done.returncode != 0 and "ComfyUI is not installed" in done.stdout and f"missing: {s.models / faces.DETECTOR}" in done.stdout
    engine = stand_in_setup(tmp_path / "engine")
    done = subprocess.run(["bash", engine.script, "--verify"], env=engine.env, capture_output=True, text=True)
    assert done.returncode != 0 and f"ComfyUI-H3-FaceRefine is missing or not at {pinned('COMMIT')[:8]}" in done.stdout and "missing:" in done.stdout
    assert not (engine.models / faces.DETECTOR).exists() and "curl" not in (engine.log.read_text() if engine.log.exists() else "")  # --verify downloads nothing


@needs_bash
def test_setup_verify_passes_with_the_pack_at_the_pinned_commit_and_the_detector(tmp_path):
    s = stand_in_setup(tmp_path, commit=pinned("COMMIT"), detector=True)
    done = subprocess.run(["bash", s.script, "--verify"], env=s.env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"ComfyUI-H3-FaceRefine @ {pinned('COMMIT')[:8]}" in done.stdout and faces_core.DETECTOR in done.stdout
    other = stand_in_setup(tmp_path / "other", commit="0" * 40, detector=True)  # a checkout of some other commit is not the pinned one
    done = subprocess.run(["bash", other.script, "--verify"], env=other.env, capture_output=True, text=True)
    assert done.returncode != 0 and "missing or not at" in done.stdout


@needs_bash
def test_setup_clones_the_pack_at_the_pinned_commit_and_fetches_the_detector_once(tmp_path):
    s = stand_in_setup(tmp_path)
    done = subprocess.run(["bash", s.script], env=s.env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    logged = s.log.read_text()
    assert f"git clone -q {pinned('REPO')} {s.prefix / 'ComfyUI/custom_nodes/ComfyUI-H3-FaceRefine'}" in logged and f"checkout -q {pinned('COMMIT')}" in logged
    assert (s.models / faces.DETECTOR).read_text().strip() == "onnx" and (s.prefix / "workflows.restart").exists() and not (s.models / (faces.DETECTOR + ".part")).exists()
    assert f"opencv_zoo/raw/{pinned('ZOO')}/models/face_detection_yunet/{faces_core.DETECTOR}" in logged
    again = subprocess.run(["bash", s.script], env=s.env, capture_output=True, text=True)
    assert again.returncode == 0 and logged.count("curl ") == s.log.read_text().count("curl ") == 1 and s.log.read_text().count("git clone") == 1  # nothing fetched twice


def test_the_installer_and_the_server_agree_on_the_files():
    text = (ROOT / "spark/setup-faces.sh").read_text()
    assert pinned("DETECTOR") == faces_core.DETECTOR and pinned("DETECTOR_SUM") == faces_core.DETECTOR_SHA256 and f"$MODELS/Faces-Comfy" in text
    assert faces.DETECTOR == "Faces-Comfy/" + faces_core.DETECTOR and faces.NODES == f"ComfyUI/custom_nodes/{pinned('PACK')}/nodes.py"
    assert faces.INSTALL == "bash oneshot-setup-spark.sh --faces" and pinned("REPO").endswith("/" + pinned("PACK"))


def test_the_faces_flag_is_taken_by_the_installers_and_listed_in_the_checklist():
    cuda = (ROOT / "oneshot-setup-cuda.sh").read_text()
    assert "--faces) FACES=1;;" in cuda and 'bash "$HERE/spark/setup-faces.sh"' in cuda and "$([ \"$FACES\" = 0 ] || echo --faces)" in cuda
    assert "--faces" in (ROOT / "oneshot-setup.sh").read_text()
    lib = ROOT / "scripts/install-checklist.sh"
    row = next(line.split("|") for line in lib.read_text().splitlines() if line.strip().startswith('"faces|'))
    assert row[1] == "opt" and row[5] == "--faces" and row[4] == "41" and "Fix far faces" in row[8]
    if shutil.which("bash") and sys.platform != "win32":
        rows = subprocess.run(["bash", "-c", f'. "{lib}"; checklist_rows_cuda aarch64'], capture_output=True, text=True, timeout=20).stdout
        assert "faces|opt|0|0|41|--faces|" in rows and rows.index("layers|") < rows.index("faces|")


# ---------------------------------------------------------------- the agent's tool

def load_mcp():
    spec = importlib.util.spec_from_file_location("studio_mcp_faces", ROOT / "mcp/studio-mcp.py")
    mcp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcp)
    return mcp


def test_an_agent_fixes_a_face_in_one_call_and_names_the_person_by_a_point_or_a_number(monkeypatch):
    mcp = load_mcp()
    sent = []
    monkeypatch.setattr(mcp, "call", lambda method, path, body=None, **_: sent.append((method, path, body)) or {"id": "j1", "kind": "faces", "status": "queued", "outputs": []})
    tool = {t["name"]: t for t in mcp.answer({"method": "tools/list"})["tools"]}["fix_faces"]
    assert tool["inputSchema"]["required"] == ["video"] and {"video", "person", "at", "words", "picture"} <= set(tool["inputSchema"]["properties"])
    assert tool["inputSchema"]["properties"]["at"]["required"] == ["frame", "x", "y"]

    def fix(**arguments):
        sent.clear()
        reply = mcp.answer({"method": "tools/call", "params": {"name": "fix_faces", "arguments": arguments}})
        assert not reply.get("isError"), reply
        (posted,) = [one for one in sent if one[:2] != ("GET", "/api/state")]
        return posted

    at = {"frame": 12, "x": 118.5, "y": 120}
    assert fix(video="renders/a.mp4", at=at, person=3, words="A close view of a man.", strength="light", seed=4) == (
        "POST", "/api/jobs", {"kind": "faces", "params": {"video": "renders/a.mp4", "words": "A close view of a man.", "strength": "light", "seed": 4, "person": at}})  # the point wins
    assert fix(video="renders/a.mp4", person=2)[2] == {"kind": "faces", "params": {"video": "renders/a.mp4", "person": 2}}
    assert fix(video="renders/a.mp4")[2] == {"kind": "faces", "params": {"video": "renders/a.mp4"}}  # none given: the studio picks the first it can fix
    assert fix(video="renders/a.mp4", title="Fix the far man", picture="uploads/face.png")[2] == {"kind": "faces", "title": "Fix the far man", "params": {"video": "renders/a.mp4", "picture": "uploads/face.png"}}
    import agents
    assert "fix_faces" in agents.STUDIO_TOOLS and "fix_faces" in (ROOT / "app/review.py").read_text()


# ---------------------------------------------------------------- the page

SETUP_FACES = """
globalThis.bind = (obj, key, node) => { node.attrs.value = obj[key] ?? ""; return node; };
globalThis.ACT.jobs = {}; globalThis.render = () => {};
const PEOPLE = [{ number: 1, fix: true, why: "Far from the camera all through.", seen: 1, height: { small: 40, usual: 40, large: 40 }, frame: 3, x: 115, y: 120, picture: "data:image/jpeg;base64,AA" },
                { number: 2, fix: false, why: "Their face is large in the frame all through: the fix leaves large faces as they are.", seen: 1, height: { small: 250, usual: 250, large: 250 }, frame: 3, x: 500, y: 175, picture: "" }];
"""


def page(code):
    import test_apps_page

    return test_apps_page.run(SETUP_FACES.replace("globalThis.ACT.jobs = {}; ", "") + code)


def test_faces_js_parses():
    import test_shell_page

    test_shell_page.need_node()
    done = subprocess.run(["node", "--check", str(ROOT / "app/static/faces.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_page_loads_faces_after_remake_and_the_action_opens_its_panel():
    html = (ROOT / "app/static/index.html").read_text()
    assert html.index('<script src="remake.js"></script>') < html.index('<script src="faces.js"></script>')
    actions = (ROOT / "app/static/actions.js").read_text()
    assert 'o.kind === "faces" && typeof facesPanel === "function") return facesPanel(o)' in actions and "facesButtons" in actions and '"Fix far faces"' in actions


def test_fix_far_faces_is_an_app_of_the_vfx_category_that_opens_the_clip_picker():
    import test_apps_page

    # faces.js is not in the base list: the app asks for it (typeof) and says so when this build has not got it
    out = test_apps_page.run("""const app = APPS().find(a => a.id === "faces"); out.app = [app.cat, app.title, app.sign];
      out.known = AP_CATS.map(c => c.id).includes(app.cat); out.words = app.words.includes("distant"); out.off = typeof FACES === "undefined" ? app.off() : "loaded";""")
    assert out["app"] == ["vfx", "Fix far faces", "cast"] and out["known"] and out["words"]
    assert out["off"] == "loaded" or "not in this build" in out["off"]


def test_with_faces_js_the_app_says_why_it_is_not_ready_and_the_clip_button_opens_the_panel(monkeypatch):
    import test_apps_page

    monkeypatch.setattr(test_apps_page, "APPS_FILES", test_apps_page.APPS_FILES + ["faces.js"])
    out = page("""const app = APPS().find(a => a.id === "faces");
      FACES.state = { ready: false, why: "Fix far faces runs on an NVIDIA GPU, not on a Mac." }; out.off = app.off();
      FACES.state = { ready: true, why: "" }; out.ready = app.off();
      out.buttons = [facesButtons({ kind: "video", path: "renders/a.mp4" }).map(b => text(b.kids)), facesButtons({ kind: "image", path: "a.png" }).length];
      facesButtons({ kind: "video", path: "renders/a.mp4" })[0].attrs.onclick(); out.open = ACT.open;
      FACES.state = { ready: false, why: "Not installed here" }; FACES.for = "renders/a.mp4"; out.panel = text(actPanel());""")
    assert out["off"] == "Fix far faces runs on an NVIDIA GPU, not on a Mac." and out["ready"] == ""
    assert out["buttons"] == [["Fix far faces"], 0] and out["open"] == {"kind": "faces", "path": "renders/a.mp4"} and "Not installed here" in out["panel"]


def test_the_panel_queues_a_job_of_kind_faces_for_the_person_it_is_pointing_at(monkeypatch):
    import test_apps_page

    monkeypatch.setattr(test_apps_page, "APPS_FILES", test_apps_page.APPS_FILES + ["faces.js"])
    out = page("""FACES.state = { ready: true, words_most: 600, runs_on: "FastH3", picture: false, describe: false, licence: "" };
      ACT.open = { kind: "faces", path: "renders/a.mp4" }; FACES.for = "renders/a.mp4";
      FACES.seen = { people: PEOPLE, picture: "", note: "", seconds: 100 }; FACES.f.person = 1;
      const panel = actPanel(); out.cards = text(panel); await button(panel, "Fix the face").attrs.onclick();
      out.queued = calls.filter(c => c[0] === "/api/jobs").map(c => c[1]);
      out.cardsOff = PEOPLE.map(p => !!find(actPanel(), n => n.attrs && n.attrs.class && n.attrs.class.startsWith("faces-who") && n.attrs.title === p.why && n.attrs.disabled));""")
    assert "Person 1" in out["cards"] and "Face about 40 px high" in out["cards"] and "large in the frame all through" in out["cards"]
    assert out["cardsOff"] == [False, True]  # a person the fix would leave alone cannot be chosen
    assert out["queued"] == [{"kind": "faces", "params": {"video": "renders/a.mp4", "person": {"frame": 3, "x": 115, "y": 120}, "strength": "normal", "seed": 0}}]


# ---------- a head turned away ----------

def turned_of(found, turn):
    """The same faces with the distance between each one's eyes: ``turn(frame)`` for the first person of a frame."""

    found["turns"] = [[turn(f)] + [0.4] * (len(here) - 1) if here else [] for f, here in enumerate(found["boxes"])]
    return found


def test_a_clip_read_without_the_eye_points_takes_the_fix_whole():
    found = found_of([(0, 29, FAR)], frames=30)
    assert faces_core.facing(found, faces_core.follow(found)[0]) == [1.0] * 30


def test_a_face_toward_the_camera_takes_the_fix_and_a_head_turned_away_none():
    found = turned_of(found_of([(0, 59, FAR)], frames=60), lambda f: 0.42 if f < 30 else 0.02)
    toward = faces_core.facing(found, faces_core.follow(found)[0])
    assert toward[:20] == [1.0] * 20 and toward[40:] == [0.0] * 20
    assert all(a >= b for a, b in zip(toward, toward[1:])) and 0.0 < toward[29] < 1.0  # it goes over a few frames, not in one
    assert faces_core.facing(turned_of(found, lambda f: faces_core.TURN_FULL), faces_core.follow(found)[0])[5] == 1.0
    assert faces_core.facing(turned_of(found, lambda f: faces_core.TURN_NONE), faces_core.follow(found)[0])[5] == 0.0


def test_a_frame_the_person_is_not_found_in_takes_the_nearest_ones_turn():
    found = turned_of(found_of([(0, 9, FAR), (16, 29, FAR)], frames=30), lambda f: 0.02 if f < 10 else 0.42)
    tracks = faces_core.follow(found)
    assert len(tracks) == 1
    toward = faces_core.facing(found, tracks[0], smooth=1)
    assert toward[10:13] == [0.0] * 3 and toward[13:16] == [1.0] * 3


def test_someone_turned_away_for_most_of_the_clip_is_not_fixed_and_a_part_of_it_is_said():
    away = turned_of(found_of([(0, 123, FAR)]), lambda f: 0.03 if f < 100 else 0.4)
    (one,) = faces_core.people(away)
    assert not one["fix"] and one["why"].startswith("Turned away from the camera for most of the clip") and one["facing"] < faces_core.FACING
    partly = turned_of(found_of([(0, 123, FAR)]), lambda f: 0.03 if f < 50 else 0.4)
    (two,) = faces_core.people(partly)
    assert two["fix"] and "Left as they are while turned away (40% of their frames)" in two["why"]
    (three,) = faces_core.people(turned_of(found_of([(0, 123, FAR)]), lambda f: 0.4))
    assert three["fix"] and "turned away" not in three["why"] and three["facing"] == 1.0


def test_the_graph_scales_the_paste_by_how_far_the_head_is_turned(monkeypatch):
    assert graph(monkeypatch)["19"]["inputs"]["scale"] == ""
    args = SimpleNamespace(detector_name="face_yolov8m.pt", crop=3.0, words="A close view of a man.", full=110.0, none=180.0, sampler="er_sde",
                           seed=7, steps=4, strength=0.4)
    w = spark_faces.graph(args, "in_clip.mp4", PICK, "unet.safetensors", None, None, "vae16.safetensors", True, 24.0, [1, 0.5, 0.12345])
    assert json.loads(w["19"]["inputs"]["scale"]) == [1.0, 0.5, 0.123]


def test_the_fade_node_leaves_a_turned_head_alone(nodes):
    boxes = [[0, 0, 300, 300]] * 3  # a face 100 px high: pasted whole by its size
    out, _ = nodes.StudioFaceFade().run({"boxes": boxes, "src_size": (864, 1080)}, 110.0, 180.0, 3.0, json.dumps([1.0, 0.25, 0.0]))
    assert out["weights"] == pytest.approx([1.0, 0.25, 0.0])
    short, _ = nodes.StudioFaceFade().run({"boxes": boxes, "src_size": (864, 1080)}, 110.0, 180.0, 3.0, "[0.5]")
    assert short["weights"] == pytest.approx([0.5, 1.0, 1.0])  # a list shorter than the clip leaves the rest whole


def test_the_default_words_name_no_eyes_or_face_toward_the_camera():
    assert "eyes" not in faces.WORDS and "face" not in faces.WORDS


def test_a_person_is_shown_on_a_frame_where_their_face_is_toward_the_camera():
    grows = lambda f: (100.0, 100.0, 130.0 + f / 10, 140.0 + f / 10)  # noqa: E731  (largest in the last frame)
    found = turned_of(found_of([(0, 59, grows)], frames=60), lambda f: 0.4 if f < 30 else 0.02)
    (one,) = faces_core.people(found)
    assert one["frame"] == 29  # the largest of the frames their face shows in, not the last, where they look away
    (plain,) = faces_core.people(found_of([(0, 59, grows)], frames=60))
    assert plain["frame"] == 59


# ---------- a clip longer than one redraw: fixed in parts and joined ----------

def test_a_clip_of_345_frames_or_fewer_is_one_part_whole():
    assert faces_core.parts(345) == [(0, 345)] and faces_core.parts(124) == [(0, 124)] and faces_core.parts(30) == [(0, 30)]


@pytest.mark.parametrize("frames", [346, 400, 500, 689, 690, 700, 1000, 1001, 1234, 1439, 1440, 1800])
def test_a_longer_clip_is_parts_the_model_takes_that_overlap_cover_it_and_are_about_equal(frames):
    plan = faces_core.parts(frames)
    lengths = [end - first for first, end in plan]
    shared = [plan[i][1] - plan[i + 1][0] for i in range(len(plan) - 1)]
    assert len(plan) >= 2 and plan[0][0] == 0 and plan[-1][1] == frames  # every frame, from the first to the last
    assert all(n <= 345 and (n - 5) % 17 == 0 for n in lengths)  # each a count MiniMax H3 takes (17n + 5), at most its longest
    assert max(lengths) - min(lengths) <= 17  # about one length, not a long part and a short one
    assert all(faces_core.OVERLAP <= n <= faces_core.OVERLAP + 16 for n in shared)  # neighbours share a few frames
    assert all(plan[i][0] < plan[i + 1][0] and plan[i][1] < plan[i + 1][1] for i in range(len(plan) - 1))
    assert len(plan) == -(-(frames - faces_core.OVERLAP) // (345 - faces_core.OVERLAP))  # no more parts than the length needs


def test_the_parts_of_a_few_clips():
    assert faces_core.parts(346) == [(0, 192), (171, 346)]
    assert faces_core.parts(700) == [(0, 243), (228, 471), (457, 700)]
    assert [end - first for first, end in faces_core.parts(1440)] == [311, 311, 294, 294, 294]  # 60 s at 24 fps: five parts


def test_the_face_is_crossfaded_over_the_frames_two_parts_share():
    assert faces_core.blend(3) == [0.25, 0.5, 0.75] and faces_core.blend(1) == [0.5] and faces_core.blend(0) == []
    steps = faces_core.blend(faces_core.OVERLAP)
    assert len(steps) == faces_core.OVERLAP and steps == sorted(steps) and 0 < steps[0] < steps[-1] < 1
    assert all(b - a == pytest.approx(1 / (faces_core.OVERLAP + 1)) for a, b in zip(steps, steps[1:]))  # linear
    plan = [(0, 10), (7, 20)]
    weave = faces_core.weave(plan)
    assert len(weave) == 20 and weave[:7] == [[(0, 1.0)]] * 7 and weave[10:] == [[(1, 1.0)]] * 10
    assert [w[1][1] for w in weave[7:10]] == [0.25, 0.5, 0.75] and all(sum(s for _, s in w) == pytest.approx(1.0) for w in weave)
    long = faces_core.parts(1000)
    taken = [i for frame in faces_core.weave(long) for i, _ in frame]
    assert [taken.count(i) for i in range(len(long))] == [end - first for first, end in long]  # each part's frames each once


def test_a_part_has_the_persons_boxes_of_its_own_frames_only():
    found = turned_of(found_of([(0, 99, FAR)], frames=100), lambda f: 0.4)
    track = faces_core.follow(found)[0]
    part, mine = faces_core.within(found, track, 40, 70)
    assert part["frames"] == 30 and part["boxes"] == found["boxes"][40:70] and part["turns"] == found["turns"][40:70] and part["size"] == SIZE
    assert sorted(mine["at"]) == list(range(30))
    pick = faces_core.pick(part, mine)
    assert pick["frames"] == 30 and pick["boxes"][0] == [list(found["boxes"][40][0])]


def test_a_part_with_no_face_to_fix_is_left_as_it_is_and_says_why():
    found = found_of([(0, 49, FAR)], frames=200)
    track = faces_core.follow(found)[0]
    turned = faces_core.facing(found, track)
    assert faces_core.needed(found, track, turned, 0, 100) == ""
    assert faces_core.needed(found, track, turned, 100, 200) == "they are not in the picture there"
    away = turned_of(found_of([(0, 199, FAR)], frames=200), lambda f: 0.4 if f < 100 else 0.0)
    track = faces_core.follow(away)[0]
    turned = faces_core.facing(away, track)
    assert faces_core.needed(away, track, turned, 0, 100) == "" and faces_core.needed(away, track, turned, 110, 200) == "they are turned away there"
    close = found_of([(0, 199, FAR), (0, 199, LARGE)], frames=200)
    track = next(t for t in faces_core.follow(close) if close["boxes"][0][t["at"][0]][0] > 300)
    assert faces_core.needed(close, track, faces_core.facing(close, track), 0, 200) == "their face is large in the frame there"


def test_a_long_clip_is_the_same_command_the_script_cuts_it_in_parts_itself(tmp_path):
    short = stand_in(tmp_path / "short").build("faces", dict(GOOD), "job")[0]
    long = stand_in(tmp_path / "long", frames=700, people=[(0, 699, FAR)]).build("faces", dict(GOOD), "job")[0]
    assert [c for c in long if c.startswith("-")] == [c for c in short if c.startswith("-")] and "--parts" not in long


def test_the_command_for_a_clip_of_one_part_is_as_it_was(tmp_path):
    s = stand_in(tmp_path, frames=345, people=[(0, 344, FAR)])
    command, _, outputs = s.build("faces", dict(GOOD), "job7")
    frame, x, y = s.build.settings(dict(GOOD))["at"]
    models = s.models
    assert command == [str(s.prefix / "venv/bin/python"), str(ROOT / "spark/spark_faces.py"), "--video", str(s.home / "uploads/clip.mp4"),
                       "--at", f"{frame:d}:{x:.1f}:{y:.1f}", "--strength", "0.4", "--detector", str(models / faces.DETECTOR),
                       "--unet", str(models / faces.ROUTES[0][1]), "--steps", "4", "--sampler", "er_sde", "--crop", "3", "--full", "110",
                       "--none", "180", "--seed", "0", "--work", str(s.home / "renders/.faces-job7"), "-o", outputs[0],
                       "--lora", str(models / faces.ROUTES[0][2]), "--words=" + faces.WORDS]


def test_the_memory_guard_is_asked_for_the_longest_part_not_the_whole_clip(tmp_path, monkeypatch):
    import memory_guard

    asked, check = [], memory_guard.faces_check
    monkeypatch.setattr(memory_guard, "faces_check", lambda frames, *a, **k: asked.append(frames) or check(frames, *a, **k))
    stand_in(tmp_path / "long", frames=700, people=[(0, 699, FAR)]).build("faces", dict(GOOD), "job")
    stand_in(tmp_path / "short").build("faces", dict(GOOD), "job")
    assert asked == [243, 124]


def test_the_estimate_covers_every_part_and_the_weights_are_loaded_once(tmp_path):
    s = stand_in(tmp_path, frames=700, people=[(0, 699, FAR)])
    each = faces.SECONDS[4] - faces.LOAD
    assert s.guess(GOOD) == round(faces.LOAD + each * (243 + 243 + 243) / 124)
    one = stand_in(tmp_path / "one", frames=345, people=[(0, 344, FAR)]).guess(GOOD)
    assert one == round(faces.LOAD + each * 345 / 124) and s.guess(GOOD) > 2 * one - faces.LOAD  # three parts, one load
    assert s.guess(GOOD) < 3 * one


def test_the_panel_says_a_long_clip_is_fixed_in_parts_and_refuses_one_past_60_s(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def listed(frames):
        s = stand_in(tmp_path / str(frames), frames=frames, people=[(0, frames - 1, FAR)])
        writer = cv2.VideoWriter(str(s.home / "uploads/clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, SIZE)
        for n in range(10):
            writer.write(np.full((SIZE[1], SIZE[0], 3), 40 + n, np.uint8))
        writer.release()
        app = FastAPI()
        app.include_router(s.router)
        return TestClient(app).post("/api/faces/people", json=dict(GOOD)).json(), s

    body, s = listed(700)
    assert not body["too_long"] and body["parts"] == 3 and body["note"] == "" and body["seconds"] == s.guess(GOOD)
    body, _ = listed(1441)
    assert body["too_long"] and body["parts"] == 0 and body["seconds"] is None and body["note"] == "The fix takes a clip of up to 60 s: fix a shorter cut of this one."
    body, _ = listed(124)
    assert body["parts"] == 1 and not body["too_long"]


def test_the_panel_says_in_how_many_parts_a_long_clip_is_fixed(monkeypatch):
    import test_apps_page

    monkeypatch.setattr(test_apps_page, "APPS_FILES", test_apps_page.APPS_FILES + ["faces.js"])
    out = page("""FACES.state = { ready: true, words_most: 600, runs_on: "FastH3", picture: false, describe: false, licence: "" };
      ACT.open = { kind: "faces", path: "renders/a.mp4" }; FACES.for = "renders/a.mp4"; FACES.f.person = 1;
      FACES.seen = { people: PEOPLE, picture: "", note: "", seconds: 400, parts: 3 }; out.long = text(actPanel());
      FACES.seen = { people: PEOPLE, picture: "", note: "", seconds: 100, parts: 1 }; out.short = text(actPanel());""")
    assert "A clip this long is fixed in 3 parts, joined into one clip." in out["long"] and "parts" not in out["short"]


def test_the_script_cuts_a_part_losslessly_with_its_sound(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(spark_faces, "tool", lambda name: name)
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: sent.append(command) or SimpleNamespace(returncode=0, stderr=""))
    spark_faces.cut(tmp_path / "clip.mp4", 228, 471, 24.0, tmp_path / "part2.mov", True)
    (command,) = sent
    assert command[command.index("-vf") + 1] == "trim=start_frame=228:end_frame=471,setpts=PTS-STARTPTS"
    assert command[command.index("-c:v") + 1] == "libx264" and command[command.index("-qp") + 1] == "0"  # lossless
    assert command[command.index("-af") + 1] == "atrim=start=9.500000:end=19.625000,asetpts=PTS-STARTPTS" and command[command.index("-c:a") + 1] == "pcm_s16le"
    sent.clear()
    spark_faces.cut(tmp_path / "clip.mp4", 0, 243, 24.0, tmp_path / "part1.mov", False)
    assert "-an" in sent[0] and "-af" not in sent[0]


def test_two_frames_are_mixed_at_their_shares_and_one_alone_is_kept_as_it_is():
    np = pytest.importorskip("numpy")
    a, b = np.full(8, 300, "<u2").tobytes(), np.full(8, 900, "<u2").tobytes()
    assert spark_faces.mixed([(a, 1.0)]) is a
    assert np.frombuffer(spark_faces.mixed([(a, 0.75), (b, 0.25)]), "<u2").tolist() == [450] * 8
    assert spark_faces.frame_bytes(864, 480) == 864 * 480 * 4 and spark_faces.frame_bytes(3, 2) == 2 * (6 + 2 * 2 * 2)


class FakeProcess:
    """A stand-in for ffmpeg: a reader gives the frames of its file, the encoder keeps what it is given."""

    frames: dict = {}
    made: list = []

    def __init__(self, command, stdin=None, stdout=None, stderr=None):
        import io

        self.command, self.returncode = command, 0
        FakeProcess.made.append(self)
        if "-" == command[command.index("-i") + 1]:
            self.kept = bytearray()
            self.stdin = SimpleNamespace(write=self.kept.extend, close=lambda: None)
        else:
            self.stdout = io.BytesIO(FakeProcess.frames[command[command.index("-i") + 1]])

    def wait(self):
        return 0

    def kill(self):
        pass


def test_the_parts_are_joined_frame_by_frame_crossfaded_where_they_overlap_and_encoded_once(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(spark_faces, "faces_core", faces_core, raising=False)
    monkeypatch.setattr(spark_faces, "tool", lambda name: name)
    monkeypatch.setattr(spark_faces.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(spark_faces, "colours", lambda path: ["-colorspace", "bt709", "-color_range", "tv"])
    FakeProcess.made = []
    size = spark_faces.frame_bytes(2, 2)
    frame = lambda value: np.full(size // 2, value, "<u2").tobytes()  # noqa: E731
    pieces = [tmp_path / "fixed1.mov", tmp_path / "fixed2.mov"]
    FakeProcess.frames = {str(pieces[0]): frame(300) * 5, str(pieces[1]): frame(900) * 5}
    info = {"width": 2, "height": 2, "rate": "24000/1001"}
    written = spark_faces.join(pieces, [(0, 5), (3, 8)], info, tmp_path / "out.mp4", tmp_path / "join.log")
    encoder = FakeProcess.made[0]
    got = np.frombuffer(bytes(encoder.kept), "<u2").reshape(8, -1)[:, 0].tolist()
    assert written == 8 and got == [300, 300, 300, 500, 700, 900, 900, 900]  # 2 frames shared: a third, then two thirds of the next
    assert encoder.command[encoder.command.index("-pix_fmt") + 1] == spark_faces.JOIN and encoder.command[encoder.command.index("-r") + 1] == "24000/1001"
    assert encoder.command[encoder.command.index("-c:v") + 1] == "libx264" and encoder.command[encoder.command.index("-crf") + 1] == "12"
    assert sum(1 for p in FakeProcess.made if "libx264" in p.command) == 1  # one encode, not one a part
    # the pipe carries no word about colours: the parts' own are said for the frames read and for the clip written
    assert encoder.command.count("-colorspace") == 2 and encoder.command.index("-colorspace") < encoder.command.index("-i") < len(encoder.command) - 1 - encoder.command[::-1].index("-colorspace")
    FakeProcess.made = []
    FakeProcess.frames = {str(pieces[0]): frame(300) * 5, str(pieces[1]): frame(900) * 4}  # the last part came back a frame short
    assert spark_faces.join(pieces, [(0, 5), (3, 8)], info, tmp_path / "out.mp4", tmp_path / "join.log") == 7


def test_a_saved_parts_colours_are_read_as_ffmpeg_options_and_what_it_does_not_say_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(spark_faces, "tool", lambda name: name)
    said = {"streams": [{"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "iec61966-2-1", "color_range": "tv"}]}
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: types.SimpleNamespace(stdout=json.dumps(said), returncode=0))
    assert spark_faces.colours(tmp_path / "fixed1.mov") == ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
                                                           "-color_range", "tv"]
    said["streams"][0] = {"color_space": "unknown", "color_range": "tv", "color_transfer": "x; rm -rf"}
    assert spark_faces.colours(tmp_path / "fixed1.mov") == ["-color_range", "tv"]
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: types.SimpleNamespace(stdout="", returncode=1))
    assert spark_faces.colours(tmp_path / "fixed1.mov") == []


def test_after_the_join_the_sound_is_copied_in_and_the_picture_is_not_encoded_again(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(spark_faces, "tool", lambda name: name)
    monkeypatch.setattr(spark_faces.subprocess, "run", lambda command, **_: sent.append(command) or SimpleNamespace(returncode=0, stderr=""))
    spark_faces.with_sound(tmp_path / "joined.mp4", tmp_path / "clip.mp4", tmp_path / "out.mp4", True, encode=False)
    (command,) = sent
    assert command[command.index("-c:v") + 1] == "copy" and "-crf" not in command and command[command.index("-c:a") + 1] == "copy" and "1:a:0" in command


def test_a_long_clip_is_redrawn_part_by_part_in_one_job_and_a_part_without_the_person_is_copied(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(spark_faces, "faces_core", faces_core, raising=False)
    monkeypatch.setattr(spark_faces, "sg", FakeComfy(), raising=False)
    monkeypatch.setattr(spark_faces, "input_root", lambda: tmp_path / "input")
    ran, cuts, joined, sounds, prepared = [], [], [], [], []
    monkeypatch.setattr(spark_faces, "prepare", lambda *a: prepared.append(1) or ("unet.safetensors", None, None, "vae.safetensors"))
    monkeypatch.setattr(spark_faces, "cut", lambda source, first, end, fps, target, sound: cuts.append((first, end, sound)) or target.write_bytes(b"x"))
    monkeypatch.setattr(spark_faces, "put", lambda path: "in_" + Path(path).name)
    monkeypatch.setattr(spark_faces, "run_graph", lambda workflow: ran.append(workflow) or f"p{len(ran)}")
    monkeypatch.setattr(spark_faces, "saved", lambda prompt_id: ({"filename": prompt_id + ".mov"}, "tracked"))
    monkeypatch.setattr(spark_faces, "fetched", lambda item, target: target.write_bytes(b"prores"))
    monkeypatch.setattr(spark_faces, "join", lambda pieces, plan, info, target, log: joined.append((pieces, plan, target)) or plan[-1][1])
    monkeypatch.setattr(spark_faces, "with_sound", lambda *a, **k: sounds.append((a, k)))
    found = found_of([(0, 400, FAR)], frames=700)  # in the first 401 frames only: not in the third part
    track = faces_core.follow(found)[0]
    plan = faces_core.parts(700)
    args = SimpleNamespace(detector_name="face_yolov8m.pt", crop=3.0, words="A close view of a man.", full=110.0, none=180.0, sampler="er_sde",
                           seed=7, steps=4, strength=0.4, video=str(tmp_path / "clip.mp4"), unet="/m/unet.safetensors")
    info = {"width": 864, "height": 480, "fps": 24.0, "rate": "24/1", "sound": True}
    took = {}
    spark_faces.many(args, info, found, track, faces_core.facing(found, track), plan, 401, 401, tmp_path, tmp_path / "out.mp4", 0.0, took)
    lines = [line for line in capsys.readouterr().out.splitlines() if " stage " in line]
    assert lines == ["[tensorfold] stage 2/5 redrawing the face, part 1 of 3", "[tensorfold] stage 3/5 redrawing the face, part 2 of 3",
                     "[tensorfold] stage 4/5 copying part 3 of 3 as it is: they are not in the picture there", "[tensorfold] stage 5/5 saving the clip"]
    assert prepared == [1] and cuts == [(0, 243, True), (228, 471, True), (457, 700, True)]  # ComfyUI made ready once for all the parts
    first, second, third = ran
    assert json.loads(first["12"]["inputs"]["pick"])["frames"] == 243 and json.loads(second["12"]["inputs"]["pick"])["frames"] == 243
    assert first["7"]["inputs"]["noise_seed"] == second["7"]["inputs"]["noise_seed"] == 7 and second["14"]["inputs"]["prompt"] == "A close view of a man."
    assert second["24"]["inputs"]["denoise"] == 0.4 and second["16"]["inputs"]["audio"] == ["11", 1] and second["10"]["inputs"]["file"] == "in_part2.mov"
    assert "1" not in third and third[spark_faces.SAVED]["inputs"]["codec"] == "prores" and third["10"]["inputs"]["file"] == "in_part3.mov"  # copied, not redrawn
    (pieces, joined_plan, target), = joined
    assert joined_plan == plan and [p.name for p in pieces] == ["fixed1.mov", "fixed2.mov", "fixed3.mov"] and target == tmp_path / "joined.mp4"
    ((picture, source, out, sound), keys), = sounds
    assert picture == tmp_path / "joined.mp4" and out == tmp_path / "out.mp4" and sound and keys == {"encode": False}
    assert not any(tmp_path.glob("part*.mov")) and not any(tmp_path.glob("fixed*.mov"))  # the parts are not kept
