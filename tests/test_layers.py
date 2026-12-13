"""Layers (app/layers.py, spark/spark_layers.py, spark/layers_core.py, spark/studio_layers, spark/setup-layers.sh,
app/static/layers.js): the jobs a layers edit takes and refuses, the arithmetic the final shares with the browser's
shader, planar tracking and following a layer, and the installer. Nothing is found or rendered by a model: ComfyUI and
the studio around the action are stood in for. Tests that need OpenCV or PyTorch run where they are installed (a Spark).
Run: python3 -m pytest tests/test_layers.py."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "spark"))
import layers  # noqa: E402
import layers_core as core  # noqa: E402


@pytest.fixture(autouse=True)
def keep_environment():
    saved = {k: os.environ.get(k) for k in ("SPARK_MODELS", "PREFIX")}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def stand_in(tmp_path, spark=True, installed=True, relay=True, lora=True):
    home = tmp_path / "home"
    for name in ("renders", "uploads"):
        (home / name).mkdir(parents=True, exist_ok=True)
    (home / "uploads/clip.mp4").write_bytes(b"clip")
    models, prefix = tmp_path / "models", tmp_path / "prefix"
    (prefix / "venv/bin").mkdir(parents=True)
    (prefix / "venv/bin/python").write_text("")
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    if installed:
        for one in [layers.SAM, *layers.DA3.values()]:
            (models / one).parent.mkdir(parents=True, exist_ok=True)
            (models / one).write_bytes(b"x")
    if relay:
        (prefix / "ComfyUI/custom_nodes/h3-relay").mkdir(parents=True)
    os.environ["SPARK_MODELS"], os.environ["PREFIX"] = str(models), str(prefix)
    remover = tmp_path / "person-remover.safetensors"
    remover.write_bytes(b"x")

    def inside(path):
        found = (home / str(path)).resolve()
        if not str(found).startswith(str(home.resolve())):
            raise HTTPException(400, "outside the studio folder")
        return found

    def relative(path):
        return str(Path(path).resolve().relative_to(home.resolve()))

    router, build, title, source, guess = layers.attach(home, ROOT, spark, inside, relative, lambda path: (5.0, True),
                                                        (lambda lora_id, comfy=False: remover) if lora else (lambda lora_id, comfy=False: None))
    routes = {r.path: r.endpoint for r in router.routes}
    return SimpleNamespace(home=home, router=router, build=build, title=title, source=source, guess=guess, routes=routes,
                           models=models, prefix=prefix, remover=remover)


def bundle(home: Path, layers_count=2, frames=10, size=(64, 36)) -> Path:
    folder = home / "renders" / "job1-layers"
    folder.mkdir(parents=True)
    info = {"version": 1, "size": list(size), "frames": frames, "fps": 24, "plate": "quick", "plates": {"quick": "plate_quick.mkv"},
            "atlas": {"file": "atlas.mp4", "tile": list(size), "cols": 3, "rows": 2}, "focus": 0.7, "depth": "mono",
            "video": str(home / "uploads/clip.mp4"),
            "layers": [{"word": f"thing {i}", "hue": 50.0, "hue_share": 0.8, "follow": [[1, 0, 0, 0]] * frames, "light": [0.5] * frames,
                        "place": {"x": 30, "y": 18, "w": 30, "h": 7.5}, "start": 0, "objects": 1, "frames_seen": frames} for i in range(layers_count)]}
    (folder / "layers.json").write_text(json.dumps(info))
    return folder


def arg(command, flag):
    return command[command.index(flag) + 1]


# ------------------------------------------------------------------------------------------------------- the jobs
def test_finding_layers_runs_the_find_step_with_the_words_and_writes_a_folder(tmp_path):
    s = stand_in(tmp_path)
    command, env, outputs = s.build("layers", {"video": "uploads/clip.mp4", "words": ["yellow raincoat", {"word": " umbrella ", "most": 4, "new": True}]}, "job7")
    assert command[1].endswith("spark/spark_layers.py") and command[2] == "find"
    assert json.loads(arg(command, "--words")) == [{"word": "yellow raincoat", "most": 1, "new": False}, {"word": "umbrella", "most": 4, "new": True}]
    assert arg(command, "--depth") == "mono" and arg(command, "-o") == str(s.home / "layerlab/live/job7")
    assert outputs == [str(s.home / "layerlab/live/job7/layers.json"), str(s.home / "layerlab/live/job7/atlas.mp4")]
    assert env["SPARK_MODELS"] == str(s.models) and env["PREFIX"] == str(s.prefix)


def test_a_thing_picked_on_the_picture_goes_with_the_words_and_is_looked_at_first(tmp_path):
    s = stand_in(tmp_path)
    click = {"t": 1.25, "points": [[0.4, 0.5], [0.42, 0.61]], "minus": [[0.7, 0.2]]}
    line = {"t": 0, "lasso": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]}
    command, _, _ = s.build("layers", {"video": "uploads/clip.mp4", "words": [
        "umbrella", {"word": "picked 1", "most": 4, "new": True, "pick": click}, {"word": "the poster", "pick": line}]}, "job8")
    words = json.loads(arg(command, "--words"))
    assert words[0] == {"word": "umbrella", "most": 1, "new": False}
    assert words[1] == {"word": "picked 1", "most": 1, "new": False, "pick": click}       # one thing, its word only a name
    assert words[2] == {"word": "the poster", "most": 1, "new": False, "pick": line}
    # what one pick catches, on its frame, before the clip is gone through
    command, env, outputs = s.build("layers-pick", {"video": "uploads/clip.mp4", "pick": click}, "job9")
    assert command[1].endswith("spark/spark_layers.py") and command[2] == "pick" and json.loads(arg(command, "--pick")) == click
    assert outputs == [str(s.home / "layerlab/picks/job9/pick.png")] and env["PREFIX"] == str(s.prefix)
    assert s.title("layers-pick", {"pick": click}) == "Layer Lab: what the click catches"
    assert s.title("layers-pick", {"pick": line}) == "Layer Lab: what the drawn line catches"
    assert s.source("layers-pick", {"video": "uploads/clip.mp4"}) == "uploads/clip.mp4" and s.guess("layers-pick", {}) == layers.PICK_S
    for bad, why in (({"t": 0, "points": []}, "one to eight clicks"), ({"t": 0, "points": [[1.2, 0.5]]}, "one to eight clicks"),
                     ({"t": -1, "points": [[0.5, 0.5]]}, "second of the clip"), ({"t": 0, "lasso": [[0, 0], [1, 1]]}, "3 to 400"),
                     ("here", "a click on the picture"), ({"t": 0, "points": [[0.5, 0.5]], "minus": [[0.5]]}, "take a part away")):
        with pytest.raises(HTTPException) as error:
            s.build("layers-pick", {"video": "uploads/clip.mp4", "pick": bad}, "j")
        assert why in error.value.detail
        with pytest.raises(HTTPException):
            s.build("layers", {"video": "uploads/clip.mp4", "words": [{"word": "picked 1", "pick": bad}]}, "j")


def test_the_engine_takes_a_pick_on_the_frame_it_was_made_on():
    sys.path.insert(0, str(ROOT / "spark"))
    engine = pytest.importorskip("spark_layers")

    assert engine.picked_frame({"t": 1.25}, 120) == 30 and engine.picked_frame({"t": 0}, 120) == 0
    assert engine.picked_frame({"t": 99}, 120) == 119 and engine.picked_frame({"t": "x"}, 120) == 0     # past the end: the last frame
    text = (ROOT / "spark/spark_layers.py").read_text() + (ROOT / "spark/studio_layers/__init__.py").read_text()
    for part in ('"StudioLayersPick": StudioLayersPick', '"pick": pick', "point_inputs=", "box_inputs=", "def outline("):
        assert part in text, part
    page = (ROOT / "app/static/layers.js").read_text()
    for part in ('kind: "layers-pick"', "Click on it", "Draw round it", "pick: w.pick"):
        assert part in page, part


@pytest.mark.parametrize("words, why", [([], "at least one"), ([""], "a few words"), ([{"word": "a", "most": 0}], "1 to 16"),
                                        ([{"word": "a", "most": True}], "1 to 16"), (["x"] * 9, "at most 8"), ("raincoat", "at least one")])
def test_finding_refuses_words_it_cannot_use(tmp_path, words, why):
    s = stand_in(tmp_path)
    with pytest.raises(HTTPException) as error:
        s.build("layers", {"video": "uploads/clip.mp4", "words": words}, "j")
    assert why in error.value.detail


def test_finding_refuses_a_clip_outside_the_studio_or_a_bad_depth(tmp_path):
    s = stand_in(tmp_path)
    with pytest.raises(HTTPException):
        s.build("layers", {"video": "../outside.mp4", "words": ["a"]}, "j")
    with pytest.raises(HTTPException) as error:
        s.build("layers", {"video": "uploads/clip.mp4", "words": ["a"], "depth": "lidar"}, "j")
    assert "mono or off" in error.value.detail


def test_without_its_models_or_on_a_mac_it_says_what_to_install(tmp_path):
    s = stand_in(tmp_path, installed=False)
    state = s.routes["/api/layers"]()
    assert not state["ready"] and "--layers" in state["why"]
    mac = stand_in(tmp_path / "mac", spark=False)
    assert "not on a Mac" in mac.routes["/api/layers"]()["why"]
    with pytest.raises(HTTPException):
        mac.build("layers", {"video": "uploads/clip.mp4", "words": ["a"]}, "j")


def test_drawing_the_background_again_needs_the_remover_and_takes_the_hidden_layers(tmp_path):
    s = stand_in(tmp_path)
    folder = bundle(s.home)
    command, _, outputs = s.build("layers-clean", {"bundle": "renders/job1-layers/atlas.mp4", "layers": [1, 0, 1]}, "c1")
    assert command[2] == "clean" and arg(command, "--layers") == "0,1" and arg(command, "--lora") == str(s.remover)
    assert arg(command, "--bundle") == str(folder) and outputs[1].endswith("layers.json")
    for bad in ([], [2], [True], "0"):
        with pytest.raises(HTTPException):
            s.build("layers-clean", {"bundle": "renders/job1-layers", "layers": bad}, "c")
    no = stand_in(tmp_path / "no", lora=False)
    bundle(no.home)
    with pytest.raises(HTTPException) as error:
        no.build("layers-clean", {"bundle": "renders/job1-layers", "layers": [0]}, "c")
    assert "Person Remover" in error.value.detail
    assert "Person Remover" in no.routes["/api/layers"]()["clean_why"]


def test_the_final_keeps_its_edits_beside_the_layers_and_the_resolve_folder_is_asked_for(tmp_path):
    s = stand_in(tmp_path)
    folder = bundle(s.home)
    edits = {"layers": [{"show": False}, {"hue": 30}], "depth": {"fog": 40}}
    command, _, outputs = s.build("layers-render", {"bundle": "renders/job1-layers", "edits": edits, "resolve": True}, "r9")
    assert command[2] == "render" and json.loads(Path(arg(command, "--edits")).read_text()) == edits
    assert Path(arg(command, "--edits")).parent == folder
    out = Path(outputs[0])  # its own readable folder under renders, with the Resolve folder beside it (#257)
    assert out.parent.parent.parent == s.home / "renders" and "_edit" in out.name and out.name.endswith("_r9.mp4")
    assert outputs[1] == str(out.with_name(out.stem + "-resolve.zip")) and arg(command, "--resolve") == outputs[1]
    command, _, outputs = s.build("layers-render", {"bundle": "renders/job1-layers", "edits": edits}, "r10")
    assert "--resolve" not in command and len(outputs) == 1
    with pytest.raises(HTTPException):
        s.build("layers-render", {"bundle": "renders/job1-layers", "edits": "fog"}, "r")
    with pytest.raises(HTTPException) as error:
        s.build("layers-render", {"bundle": "uploads", "edits": {}}, "r")
    assert "not a layers folder" in error.value.detail


def test_the_bundle_opens_with_its_atlas_and_saved_edits(tmp_path):
    s = stand_in(tmp_path)
    folder = bundle(s.home)
    info = s.routes["/api/layers/bundle"]("renders/job1-layers/layers.json")
    assert info["folder"] == "renders/job1-layers" and info["atlas"]["path"] == "renders/job1-layers/atlas.mp4" and info["edits"] is None
    s.routes["/api/layers/edits"]({"bundle": "renders/job1-layers", "edits": {"layers": [{"hue": 12}]}})
    assert json.loads((folder / "edits.json").read_text()) == {"layers": [{"hue": 12}]}
    assert s.routes["/api/layers/bundle"]("renders/job1-layers")["edits"] == {"layers": [{"hue": 12}]}


def test_titles_sources_and_estimates(tmp_path):
    s = stand_in(tmp_path)
    bundle(s.home)
    assert s.title("layers", {"video": "uploads/clip.mp4", "words": ["raincoat", {"word": "umbrella"}]}) == "Layer Lab: raincoat, umbrella in clip.mp4"
    assert s.title("layers-render", {}) == "Layer Lab: final"
    assert s.source("layers", {"video": "uploads/clip.mp4"}) == "uploads/clip.mp4"
    assert s.source("layers-render", {"bundle": "renders/job1-layers"}) == "uploads/clip.mp4"
    assert s.guess("layers-render", {"bundle": "renders/job1-layers"}) == layers.RENDER_S[480]
    assert s.guess("layers-clean", {"bundle": "renders/nothing"}) is None


def test_pin_refuses_a_bad_frame_or_corners(tmp_path):
    s = stand_in(tmp_path)
    bundle(s.home)
    pin = s.routes["/api/layers/pin"]
    for body in ({"frame": 99, "corners": [[0, 0]] * 4}, {"frame": 1, "corners": [[0, 0]] * 3}, {"frame": True, "corners": [[0, 0]] * 4},
                 {"frame": 1, "corners": [[0, "a"]] * 4}):
        with pytest.raises(HTTPException):
            pin({"bundle": "renders/job1-layers", **body})


# ------------------------------------------------------------------------------------------------ the arithmetic
def test_the_hue_formula_is_the_shaders():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [128, 128, 128], [255, 128, 0]]], np.uint8)
    h, s, v = core.hue_of(rgb)
    assert np.allclose(h[0], [0, 120, 240, 60, 0, 30.1176], atol=0.01) and s[0][4] == 0 and np.isclose(v[0][0], 1)


def test_a_layer_main_colour_is_its_most_common_saturated_hue():
    frames = np.zeros((8, 20, 20, 3), np.uint8)
    frames[:, :, :12] = (230, 200, 20)        # yellow, most of the layer
    frames[:, :, 12:] = (40, 60, 200)         # blue, the rest
    matte = np.full((8, 20, 20), 255, np.uint8)
    hue, share = core.main_hue(frames, matte, step=1)
    assert 50 <= hue <= 56 and 0.55 < share < 0.65
    assert core.main_hue(np.full((4, 10, 10, 3), 120, np.uint8), np.full((4, 10, 10), 255, np.uint8)) == (0.0, 0.0)


def test_the_atlas_keeps_four_tiles_a_row_inside_3840():
    lay = core.atlas_layout(3 + 6, 1376, 768)
    assert lay["tile"] == [960, 536] and lay["cols"] == 4 and lay["rows"] == 3 and lay["size"] == [3840, 1608]
    assert core.atlas_layout(4, 832, 480) == {"tile": [832, 480], "cols": 4, "rows": 1, "size": [3328, 480]}


def test_text_and_signs_and_the_shader_constants_match_the_browser():
    js = (ROOT / "app/static/layers.js").read_text()
    for x, y in core.TAPS:
        assert f"[{x:.6f}, {y:.6f}]".replace("0.", "0.") in js or f"[{x}, {y}]" in js
    assert f"LY_TOL = {core.HUE_TOLERANCE:g}" in js and f"LY_MOST = {core.DEFOCUS_MOST:g}" in js
    assert "LY_WARM = [" + ", ".join(f"{w:g}" for w in core.WARM) + "]" in js


def test_the_browsers_homography_is_opencvs():
    cv2 = pytest.importorskip("cv2")
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    quad = [[102.5, 40.0], [300.0, 61.0], [290.0, 210.0], [95.0, 190.5]]
    js = (ROOT / "app/static/layers.js").read_text()
    start = js.index("function layersHomography")
    body = js[start:js.index("\n\n", start)] if "\n\n" in js[start:] else js[start:]
    body = body.split("\nconst LY_VERT")[0]
    out = subprocess.run([node, "-e", body + f"\nconsole.log(JSON.stringify(layersHomography({json.dumps(quad)})))"],
                         capture_output=True, text=True, check=True).stdout
    mine = np.array(json.loads(out)).reshape(3, 3)
    theirs = core.homography_to_unit(quad)
    assert np.allclose(mine / mine[2, 2], theirs / theirs[2, 2], atol=1e-6)


def test_a_layer_is_followed_as_it_moves():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    texture = (rng.random((40, 40, 3)) * 255).astype(np.uint8)
    frames = np.full((6, 120, 160, 3), 30, np.uint8)
    mattes = np.zeros((6, 120, 160), np.uint8)
    for t in range(6):
        x, y = 30 + 4 * t, 40 + 2 * t
        frames[t, y:y + 40, x:x + 40] = texture
        mattes[t, y:y + 40, x:x + 40] = 255
    moves = core.follow(frames, mattes, 0)
    a, b, tx, ty = moves[5]
    assert abs(a - 1) < 0.03 and abs(b) < 0.03 and abs(tx - 20) < 1.5 and abs(ty - 10) < 1.5
    assert core.first_seen(mattes) == 0 and core.placement(mattes, 0)["x"] == pytest.approx(49.5, abs=0.6)


def test_four_corners_on_a_flat_surface_are_followed():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    texture = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
    frames = np.full((5, 160, 200, 3), 40, np.uint8)
    for t in range(5):
        frames[t, 50:110, 30 + 5 * t:110 + 5 * t] = texture
    quad = [[35, 55], [105, 55], [105, 105], [35, 105]]
    tracked = core.track_plane(frames, 0, quad)
    assert np.allclose(np.array(tracked[4]), np.array(quad) + [20, 0], atol=1.5)


def test_the_quick_plate_takes_a_hidden_point_from_another_frame_when_the_camera_holds_still():
    pytest.importorskip("cv2")
    frames = np.full((6, 40, 60, 3), 90, np.uint8)
    frames[:, 10:20, 10:20] = (200, 30, 30)       # the background has a red square ...
    union = np.zeros((6, 40, 60), np.uint8)
    for t in range(6):
        frames[t, 8:24, 8 + 5 * t:24 + 5 * t] = (20, 200, 20)   # ... a green thing walks over it
        union[t, 8:24, 8 + 5 * t:24 + 5 * t] = 255
    plate = core.quick_plate(frames, union)
    assert (plate[0, 12:18, 12:18] == (200, 30, 30)).all()       # seen again once the thing walked on


def test_the_quick_plate_fills_a_small_thing_from_what_is_round_it_not_from_beyond_the_big_layer_under_it():
    pytest.importorskip("cv2")
    frames = np.full((3, 60, 80, 3), 235, np.uint8)             # a white wall ...
    frames[:, 30:, :] = (120, 80, 40)                           # ... a brown table under it ...
    frames[:, 42:52, 34:46] = (20, 40, 200)                     # ... and a mug that never moves
    table, mug = np.zeros((3, 60, 80), np.uint8), np.zeros((3, 60, 80), np.uint8)
    table[:, 30:, :] = 255
    table[:, 42:52, 34:46] = 0
    mug[:, 42:52, 34:46] = 255
    union = np.maximum(table, mug)
    plate = core.quick_plate(frames, union, mattes=[table, mug])
    assert np.abs(plate[1, 44:50, 36:44].astype(int) - (120, 80, 40)).max() <= 12      # the table, where the mug stood
    together = core.quick_plate(frames, union)                                           # one fill for both: the wall's white runs in
    assert together[1, 44:50, 36:44].astype(int).mean() > plate[1, 44:50, 36:44].astype(int).mean() + 40


def test_the_quick_plate_never_takes_what_passes_in_front_of_a_thing_that_stands_still():
    pytest.importorskip("cv2")
    frames = np.full((12, 40, 80, 3), 120, np.uint8)            # a grey wall ...
    mug = np.zeros((12, 40, 80), np.uint8)
    for t in range(12):
        frames[t, 10:30, 40:60] = (20, 40, 200)                 # ... a blue mug that never moves ...
        mug[t, 10:30, 40:60] = 255
    frames[5:7, 12:28, 30:52] = (220, 20, 20)                   # ... and a red ball that passes in front of it for two frames
    mug[5:7, 12:28, 40:52] = 0                                  # (the mug's matte is what is seen of it)
    plate = core.quick_plate(frames, mug, mattes=[mug])
    assert plate[2, 14:26, 44:50, 0].max() < 170                # where the mug stood: the wall from its edges, no red of the ball


def room(frames=6, shift=0):
    """A wall with a pattern, a table, and a mug that never moves; with `shift` the camera pans that many points a frame."""
    rng = np.random.default_rng(3)
    wide = np.full((96, 220, 3), 200, np.uint8)
    wide[:48] = (rng.integers(0, 2, (12, 55, 1)).repeat(4, 0).repeat(4, 1) * 60 + 150).astype(np.uint8)   # the wall's pattern
    wide[48:] = (120, 80, 40)
    wide[48:, ::8] = (96, 62, 30)                                                                         # the table's boards
    clean = np.stack([wide[:, 40 + t * shift:40 + t * shift + 128] for t in range(frames)])
    clip, mug = clean.copy(), np.zeros((frames, 96, 128), np.uint8)
    for t in range(frames):
        x = 56 - t * shift                                # the mug stands on the table: it pans with the room
        clip[t, 36:64, x:x + 16] = (20, 40, 200)
        mug[t, 36:64, x:x + 16] = 255
    return clean, clip, mug


def test_a_clean_picture_of_one_frame_fills_the_place_on_every_frame():
    pytest.importorskip("cv2")
    clean, clip, mug = room()
    quick = core.quick_plate(clip, mug, mattes=[mug])
    plate = core.drawn_plate(clip, quick, [mug], [0], clean[2], 2)
    where = (slice(None), slice(36, 64), slice(56, 72))
    assert np.abs(plate[where].astype(int) - clean[where]).mean() < 2          # the wall's pattern and the table's edge, behind the mug
    assert np.abs(quick[where].astype(int) - clean[where]).mean() > 8          # the fill from the edges had neither
    away = np.ones((96, 128), bool)
    away[28:72, 48:80] = False
    assert (plate[:, away] == quick[:, away]).all()                             # and nothing else of the plate is touched


def test_the_clean_picture_follows_a_camera_that_pans():
    pytest.importorskip("cv2")
    clean, clip, mug = room(shift=3)
    quick = core.quick_plate(clip, mug, mattes=[mug])
    plate = core.drawn_plate(clip, quick, [mug], [0], clean[0], 0)
    for t in (0, 3, 5):
        x = 56 - t * 3
        assert np.abs(plate[t, 38:62, x + 2:x + 14].astype(int) - clean[t, 38:62, x + 2:x + 14]).mean() < 14, t


def test_a_clean_picture_takes_each_frame_s_light_and_never_leaves_a_passer_by_standing():
    pytest.importorskip("cv2")
    clean, clip, mug = room()
    clip[4] = (clip[4] * 0.7).astype(np.uint8)                                  # the light drops on one frame
    fly = np.zeros_like(mug)
    for t in range(len(clip)):                                                  # another layer crosses in front of the mug
        clip[t, 44:50, 40 + 8 * t:46 + 8 * t] = (40, 200, 40)
        fly[t, 44:50, 40 + 8 * t:46 + 8 * t] = 255
        mug[t, 44:50, 40 + 8 * t:46 + 8 * t] = 0
    picture = clip[2].copy()                                                    # the editor took the mug out, and left the fly
    gone = np.zeros((96, 128), bool)
    gone[36:64, 56:72] = True
    gone[44:50, 56:62] = False
    picture[gone] = clean[2][gone]
    quick = core.quick_plate(clip, np.maximum(mug, fly), mattes=[mug, fly])
    plate = core.drawn_plate(clip, quick, [mug, fly], [0], picture, 2)
    assert np.abs(plate[4, 56:62, 58:70].astype(int) - clean[4, 56:62, 58:70] * 0.7).mean() < 6   # below where the fly was
    assert not ((plate[..., 1].astype(int) - plate[..., 0] > 60) & (plate[..., 1] > 120)).any()   # no green of the fly in the plate
    table = np.zeros_like(mug)                                                  # a layer that stands still under the mug is the picture's own
    table[:, 48:] = 255
    table[:, 48:64, 56:72] = 0
    plate = core.drawn_plate(clip[:, :, :], core.quick_plate(clip, np.maximum(mug, table), mattes=[mug, table]), [mug, table], [0], clean[0], 0)
    assert np.abs(plate[0, 52:62, 58:70].astype(int) - clean[0, 52:62, 58:70]).mean() < 3


def test_a_thing_s_shadow_is_found_from_the_clean_picture_and_goes_with_it(tmp_path):
    pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    clean, clip, mug = room()
    for t in range(len(clip)):                                                  # the mug's shadow on the table, beside it
        clip[t, 58:66, 72:86] = (clip[t, 58:66, 72:86] * 0.35).astype(np.uint8)
    shadow = np.zeros((96, 128), bool)
    shadow[58:66, 72:86] = True
    assert (core.thrown(clip[2], clean[2], mug[2]) == shadow).mean() > 0.995     # found, joined to the mug
    assert not core.thrown(clip[2], clip[2], mug[2]).any()                      # a frame against itself throws nothing
    far = clip.copy()
    far[:, 80:90, 110:120] = 0                                                  # a dark thing far off is no shadow of the mug
    assert not core.thrown(far[2], clean[2], mug[2])[80:90, 110:120].any()
    quick = core.quick_plate(clip, mug, mattes=[mug])
    casts = {}
    plate = core.drawn_plate(clip, quick, [mug], [0], clean[2], 2, casts)
    assert list(casts) == [0] and casts[0].shape == mug.shape
    for t in range(len(clip)):
        assert casts[0][t][shadow].mean() > 250 and casts[0][t][:40].max() == 0, t   # on every frame, and only there
        assert np.abs(plate[t, 59:65, 73:85].astype(int) - clean[t, 59:65, 73:85]).mean() < 6, t   # the table without it
    # the final render: hidden, the mug and its shadow are gone; shown, both stay
    info = {"size": [128, 96], "frames": len(clip), "layers": [{"word": "mug", "follow": [[1, 0, 0, 0]] * len(clip), "light": [0.5] * len(clip)}]}
    to = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 255          # noqa: E731
    frame = lambda edits, c: core.Renderer(info, edits, "cpu").frame(                                          # noqa: E731
        2, to(clip[2]), to(plate[2]), torch.from_numpy(mug[2]).float()[None] / 255, torch.zeros(96, 128), casts=c)
    hidden = frame({"layers": [{"show": False}]}, {0: torch.from_numpy(casts[0][2]).float() / 255})
    assert (hidden.permute(1, 2, 0)[59:65, 73:85] * 255 - torch.from_numpy(clean[2, 59:65, 73:85].astype(np.float32))).abs().mean() < 6
    left = frame({"layers": [{"show": False}]}, None)                           # a bundle filled before shadows were found
    assert (left.permute(1, 2, 0)[59:65, 73:85] * 255 - torch.from_numpy(clip[2, 59:65, 73:85].astype(np.float32))).abs().mean() < 1
    shown = frame({"layers": [{"show": True}]}, {0: torch.from_numpy(casts[0][2]).float() / 255})
    assert (shown.permute(1, 2, 0) * 255 - torch.from_numpy(clip[2].astype(np.float32))).abs().max() < 1
    # and the preview's atlas carries it as one more tile
    layout = core.write_atlas(tmp_path / "atlas.mp4", clip, np.zeros(mug.shape, np.float32), plate, [mug], None, [casts[0]])
    assert layout["cast_tiles"] == {"0": 4} and layout["order"][-1] == "cast_0" and layout["paint_tiles"] == {}


def test_a_shadow_is_left_alone_once_the_thing_has_walked_off_its_place():
    pytest.importorskip("cv2")
    clean, clip, mug = room()
    clip, mug = clean.copy(), np.zeros_like(mug)
    for t in range(len(clip)):                                                  # the thing walks: 14 points a frame, its shadow with it
        x = 20 + 14 * t
        clip[t, 36:64, x:x + 16] = (20, 40, 200)
        mug[t, 36:64, x:x + 16] = 255
        clip[t, 58:66, x + 16:x + 30] = (clean[t, 58:66, x + 16:x + 30] * 0.35).astype(np.uint8)
    casts = {}
    core.drawn_plate(clip, core.quick_plate(clip, mug, mattes=[mug]), [mug], [0], clean[2], 2, casts)
    assert casts[0][2].max() == 255                                             # where the clean frame had it
    assert casts[0][0].max() == 0 and casts[0][5].max() == 0                    # not where the thing no longer stands


def test_a_picture_the_editor_changed_all_over_is_refused():
    pytest.importorskip("cv2")
    clean, clip, mug = room()
    quick = core.quick_plate(clip, mug, mattes=[mug])
    with pytest.raises(ValueError, match="changed the rest"):
        core.drawn_plate(clip, quick, [mug], [0], 255 - clean[2], 2)


def test_two_words_that_found_one_thing_are_one_layer():
    apple, table = np.zeros((4, 20, 30), np.uint8), np.zeros((4, 20, 30), np.uint8)
    apple[:, 4:10, 4:10] = 255
    table[:, 10:, :] = 255
    ball = apple.copy()
    ball[:, 4:5, 4:10] = 0                                                       # nearly the apple's every point
    assert core.same_things([apple, table, ball, np.zeros_like(apple)]) == {2: 0}
    assert core.same_things([apple, table]) == {}


def test_the_clean_picture_is_made_from_the_frame_where_the_thing_hides_the_least():
    ball = np.zeros((5, 20, 30), np.uint8)
    for t, wide in enumerate((0, 2, 6, 6, 6)):                                  # a ball that rolls into the picture
        ball[t, 8:14, :wide] = 255
    other = np.full((5, 20, 30), 255, np.uint8)
    assert core.fill_frame([other, ball], [1]) == (0, 0.0)
    at, share = core.fill_frame([other, ball], [0, 1])
    assert share == 1.0 and 0 <= at < 5


def test_filling_in_behind_a_thing_takes_one_frame_and_no_remover(tmp_path):
    s = stand_in(tmp_path, lora=False, relay=False)
    folder = bundle(s.home)
    ask = {"bundle": "renders/job1-layers", "layers": [1, 0], "method": "picture"}
    command, _, outputs = s.build("layers-clean", {**ask, "step": "frame"}, "c1")
    assert command[2] == "fill-frame" and arg(command, "--layers") == "0,1" and outputs == [str(folder / "fill-frame.png")]
    (s.home / "uploads/clean.png").write_bytes(b"png")
    command, _, outputs = s.build("layers-clean", {**ask, "picture": "uploads/clean.png"}, "c1")
    assert command[2] == "fill" and arg(command, "--picture") == str((s.home / "uploads/clean.png").resolve()) and outputs[1].endswith("layers.json")
    assert "--picture" not in s.build("layers-clean", ask, "c1")[0]             # a frame that shows the place empty needs no editor
    with pytest.raises(HTTPException):
        s.build("layers-clean", {**ask, "picture": "../outside.png"}, "c1")
    assert s.title("layers-clean", ask) == "Layer Lab: filled in behind what was moved"
    assert s.guess("layers-clean", ask) < s.guess("layers-clean", {"bundle": "renders/job1-layers", "layers": [0]})
    assert layers.fill_words(["blue mug"]).startswith("Remove the blue mug from the picture. Where it was,")
    assert "the blue mug, the ball and the apple" in layers.fill_words(["blue mug", "ball", " apple "])


def test_the_final_does_the_shaders_arithmetic():
    torch = pytest.importorskip("torch")
    info = {"size": [8, 4], "frames": 1, "hues": [0.0], "focus": 0.5,
            "layers": [{"follow": [[1, 0, 0, 0]], "light": [0.5]}]}
    red = torch.zeros(3, 4, 8); red[0] = 0.8; red[1] = 0.1; red[2] = 0.1
    matte = torch.zeros(1, 4, 8); matte[0, :, :4] = 1
    near = torch.full((4, 8), 0.5)
    r = core.Renderer(info, {"layers": [{"show": True, "hue": 120, "sat": 1, "main_only": True}]}, "cpu")
    out = r.frame(0, red, red, matte, near)
    assert torch.allclose(out[:, 0, 0], torch.tensor([0.1, 0.8, 0.1]), atol=1e-4)      # red turned green inside the layer
    assert torch.allclose(out[:, 0, 7], torch.tensor([0.8, 0.1, 0.1]), atol=1e-4)      # outside it stays
    plate = torch.ones(3, 4, 8)
    hidden = core.Renderer(info, {"layers": [{"show": False}]}, "cpu").frame(0, red, plate, matte, near)
    assert torch.allclose(hidden[:, 0, 0], torch.ones(3)) and torch.allclose(hidden[:, 0, 7], red[:, 0, 7])
    two = {**info, "hues": [0.0, 0.0], "layers": info["layers"] * 2}
    front = torch.zeros(2, 4, 8); front[0, :, :4] = 1; front[1, :, 2:6] = 1      # a hidden crowd, a shown person in it
    kept = core.Renderer(two, {"layers": [{"show": False}, {"show": True}]}, "cpu").frame(0, red, plate, front, near)
    assert torch.allclose(kept[:, 0, 0], torch.ones(3)) and torch.allclose(kept[:, 0, 3], red[:, 0, 3])
    fog = core.Renderer(info, {"depth": {"fog": 100}}, "cpu").frame(0, red, red, matte, torch.zeros(4, 8))
    assert torch.allclose(fog[:, 0, 0], red[:, 0, 0] * 0.1 + torch.tensor([0.62, 0.66, 0.72]) * 0.9, atol=1e-4)
    shown = core.Renderer(info, {"depth": {"show": True}}, "cpu").frame(0, red, red, matte, near)
    assert torch.allclose(shown, torch.full((3, 4, 8), 0.5))


# ------------------------------------------------------------------------------------------------- the rest
def test_the_remover_takes_a_matte_in_place_of_words():
    text = (ROOT / "spark/spark_workflows.py").read_text()
    assert 'm.add_argument("--matte"' in text and '"ImageToMask"' in text and "give --person (a few words) or --matte" in text
    assert "def prepared_matte" in text


def test_the_setup_pins_its_models_and_comfy_starts_the_nodes():
    setup = (ROOT / "spark/setup-layers.sh").read_text()
    assert "Comfy-Org/Depth-Anything-3 $DA3" in setup and "8265be070134dc7459217308cdc03109bde199b0" in setup
    assert "9b44eda5bedba5b4e125686fdb79d1db309c1b9785277576eb930f885b008f96" in setup
    assert "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03" in setup
    assert "studio_layers/__init__.py" in (ROOT / "spark/comfy.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "spark/setup-layers.sh")]).returncode == 0


def test_the_setup_verify_reports_what_is_missing(tmp_path):
    prefix, models = tmp_path / "prefix", tmp_path / "models"
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    (prefix / "venv/bin").mkdir(parents=True)
    os.symlink(sys.executable, prefix / "venv/bin/python")
    done = subprocess.run(["bash", str(ROOT / "spark/setup-layers.sh"), "--verify"], capture_output=True, text=True,
                          env={**os.environ, "PREFIX": str(prefix), "SPARK_MODELS": str(models)})
    assert done.returncode == 1 and "depth_anything_3_mono_large.safetensors" in done.stdout and "geometry_estimation" in done.stdout


def test_the_panel_is_wired_into_the_library_and_apps():
    # one way in: the Live edits side of Layer Lab's panel, no button or card of its own
    assert "layersButtons" not in (ROOT / "app/static/actions.js").read_text() and 'id: "layers"' not in (ROOT / "app/static/apps.js").read_text()
    assert "layersBody(o)" in (ROOT / "app/static/layerlab.js").read_text()
    html = (ROOT / "app/static/index.html").read_text()
    assert html.index('<script src="layers.js"></script>') < html.index('<script src="layerlab.js"></script>')
    server = (ROOT / "app/server.py").read_text()
    assert "layers.KINDS" in server and "layers_build(kind, params, job_id)" in server


def _painted(value, paint, light=0.5):
    torch = pytest.importorskip("torch")
    info = {"size": [2, 2], "frames": 1, "fps": 24, "layers": [{"word": "cup", "hue": 0.0, "hue_share": 0.0, "follow": [[1, 0, 0, 0]], "light": [light], "place": None}]}
    r = core.Renderer(info, {"layers": [{"show": True, "paint": paint, "hue": 0, "sat": 1, "main_only": True}], "depth": {}, "signs": []}, "cpu")
    grey = torch.full((3, 2, 2), value)
    return r.frame(0, grey, grey.clone(), torch.ones((1, 2, 2)), torch.zeros((2, 2)))[:, 0, 0].tolist()


@pytest.mark.parametrize("value", [0.9, 0.5, 0.1])
def test_paint_colours_a_white_grey_or_black_thing_that_hue_cannot(value):
    r, g, b = _painted(value, "#2563eb", light=value)   # at the layer's own light: the colour itself
    assert abs(r - 0x25 / 255) < 0.02 and abs(g - 0x63 / 255) < 0.02 and abs(b - 0xeb / 255) < 0.02


def test_paint_keeps_the_layer_s_shade():
    dark, bright = _painted(0.25, "#d92020"), _painted(0.5, "#d92020")
    assert dark[0] < bright[0] * 0.6


def test_a_swatch_follows_a_thing_s_own_colour_into_its_reflections_and_never_on_a_person():
    torch = pytest.importorskip("torch")
    mug = torch.tensor([0.05, 0.08, 0.16]).reshape(3, 1, 1).repeat(1, 4, 4)       # a dark blue mug ...
    mug[:, 0, 0] = torch.tensor([0.15, 0.35, 0.85])                               # ... with one bright blue reflection
    material = [float(v) for v in core.torch_lab(torch, mug[:, 2:3, 2:3])[:, 0, 0]]
    red = torch.tensor([0.85, 0.1, 0.1])
    hue = float(core.rgb_to_hsv(torch, mug)[0][2, 2])
    changed, weight = core.paint_material(torch, mug, red, material, hue)
    assert float(weight[0, 0]) > 0.95 and float(changed[0, 0, 0]) > float(changed[2, 0, 0]) + 0.2   # the reflection is red too
    assert float(core.paint_material(torch, mug, red, material)[1][0, 0]) < 0.05                    # as before without the hue
    assert core.paint_hue({"hue": 210.0, "hue_share": 0.6}) == 210.0
    assert core.paint_hue({"hue": 210.0, "hue_share": 0.6, "paint_tile": 5}) is None                # a person's other clothes stay
    assert core.paint_hue({"hue": 210.0, "hue_share": 0.1}) is None
    js = (ROOT / "app/static/layers.js").read_text()
    assert f'const LY_PAINT_HUE = ["{core.PAINT_HUE[0]}", "{core.PAINT_HUE[1]}", {core.PAINT_HUE[2]}];' in js


def test_a_paint_that_is_not_a_colour_changes_nothing():
    assert _painted(0.5, "red") == pytest.approx([0.5, 0.5, 0.5], abs=1e-3)


def test_paint_leaves_what_is_far_brighter_than_the_layer():
    assert _painted(0.8, "#d92020", light=0.15) == pytest.approx([0.8, 0.8, 0.8], abs=1e-3)   # sky through a dark helicopter's rotors


def test_what_a_model_names_in_a_shot_becomes_clean_choices():
    said = 'Here you go:\n[{"name": " red   mug ", "count": 2}, {"name": "RED MUG"}, {"name": "sun", "count": 99}, "river", {"name": ""}, 7]'
    assert layers.parse_suggestions(said) == [{"name": "red mug", "count": 2}, {"name": "sun", "count": 16}, {"name": "river", "count": 1}]
    assert layers.parse_suggestions("I see a kitchen") == [] and layers.parse_suggestions(None) == []
    assert len(layers.parse_suggestions("[" + ",".join(f'{{"name": "thing {i}"}}' for i in range(20)) + "]")) == layers.WORDS_MOST



def test_a_swatch_has_a_plain_colour_name_an_image_model_reads():
    import layers
    named = {h: layers.colour_name(layers.hex_rgb(h)) for h in ("#d42a2a", "#2a5bd4", "#111111", "#1b2a4a", "#ff8fb0", "#7a4a1e")}
    assert named == {"#d42a2a": "red", "#2a5bd4": "blue", "#111111": "black", "#1b2a4a": "navy blue", "#ff8fb0": "pink",
                     "#7a4a1e": "brown"}
    assert layers.colour_name(layers.lab_rgb([24.2, -0.4, -0.7])) == "charcoal grey"  # a dark grey suit, measured in Lab
    assert layers.hex_rgb("red") is None


def test_a_painted_person_is_drawn_again_by_remake_keeping_skin_and_other_clothes():
    import layers
    info = {"frames": 124, "fps": 24, "layers": [{"word": "man in grey suit", "material": [24.2, -0.4, -0.7]},
                                                 {"word": "red car", "material": None}, {"word": "lamp"}]}
    edits = {"layers": [{"show": True, "paint": "#d42a2a"}, {"show": True, "paint": "#2a5bd4"}, {"show": False, "paint": "#111111"}],
             "fog": 10}
    items = layers.painted(info, edits)
    assert [i["index"] for i in items] == [0, 1]  # a hidden layer's swatch is never drawn
    prompt, change, keep = layers.recast_words(items)
    assert "the charcoal grey clothing worn by the man in grey suit to red" in prompt and "fabric, folds" in prompt
    assert "the red car to blue" in prompt and "every face, skin and hair" in prompt
    assert change == "the charcoal grey clothing worn by the man in grey suit is red; the red car is blue" and "skin" in keep
    plain = layers.without_paint(edits, items)
    assert plain["fog"] == 10 and "paint" not in plain["layers"][0] and plain["layers"][2]["paint"] == "#111111"
    assert layers.recast_frames(info) == 124
    assert layers.recast_frames({**info, "frames": 60}) is None  # shorter than Remake takes: the quick colour


# ------------------------------------------------------------------------------- worked on the picture itself
def _block(torch):
    """A green block on blue (16 by 8), its matte, and the blue plate behind it."""
    blue, green = torch.tensor([0.1, 0.2, 0.8]), torch.tensor([0.1, 0.8, 0.2])
    source = blue[:, None, None].repeat(1, 8, 16)
    source[:, 2:6, 4:8] = green[:, None, None]
    matte = torch.zeros(1, 8, 16)
    matte[0, 2:6, 4:8] = 1
    info = {"size": [16, 8], "frames": 1, "hues": [0.0], "focus": 0.5,
            "layers": [{"word": "block", "follow": [[1, 0, 0, 0]], "light": [0.5], "place": {"x": 6.0, "y": 4.0, "w": 4, "h": 1}}]}
    return info, source, blue[:, None, None].repeat(1, 8, 16), matte, torch.full((8, 16), 0.5), blue, green


def test_a_moved_layer_leaves_where_it_was_and_is_drawn_where_it_is_put():
    torch = pytest.importorskip("torch")
    info, source, plate, matte, near, blue, green = _block(torch)
    moved = core.Renderer(info, {"layers": [{"show": True, "move": {"x": 6, "y": 0, "s": 1}}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(moved[:, 3, 5], blue, atol=1e-4)                                   # the background where it was
    assert torch.allclose(moved[:, 3, 11], green, atol=1e-4) and torch.allclose(moved[:, 3, 13], green, atol=1e-4)
    assert torch.allclose(moved[:, 3, 15], blue, atol=1e-4) and torch.allclose(moved[:, 0, 11], blue, atol=1e-4)
    # bigger about its own middle (kept with the move): twice the size covers columns 2 to 9 and every row
    big = core.Renderer(info, {"layers": [{"show": True, "move": {"x": 0, "y": 0, "s": 2, "px": 6.0, "py": 4.0}}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(big[:, 1, 3], green, atol=1e-4) and torch.allclose(big[:, 6, 8], green, atol=1e-4)
    assert torch.allclose(big[:, 3, 0], blue, atol=1e-4) and torch.allclose(big[:, 3, 12], blue, atol=1e-4)
    # a move too small to see, or of a hidden layer, is no move
    same = core.Renderer(info, {"layers": [{"show": True, "move": {"x": 0.2, "y": 0, "s": 1}}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(same, source)
    hidden = core.Renderer(info, {"layers": [{"show": False, "move": {"x": 6, "y": 0, "s": 1}}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(hidden[:, 3, 11], blue, atol=1e-4) and torch.allclose(hidden[:, 3, 5], blue, atol=1e-4)
    assert "layer 0 moved" in core.edits_summary({"layers": [{"show": True, "move": {"x": 6, "y": 0, "s": 1}}]})


def test_a_moved_layer_keeps_its_new_colour():
    torch = pytest.importorskip("torch")
    info, source, plate, matte, near, blue, green = _block(torch)
    edits = {"layers": [{"show": True, "hue": 120, "sat": 1, "main_only": False, "move": {"x": 6, "y": 0, "s": 1}}]}
    out = core.Renderer(info, edits, "cpu").frame(0, source, plate, matte, near)
    still = core.Renderer(info, {"layers": [{**edits["layers"][0], "move": None}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(out[:, 3, 11], still[:, 3, 5], atol=1e-4) and not torch.allclose(still[:, 3, 5], green, atol=0.05)


def test_what_is_taken_out_is_a_little_wider_than_its_matte():
    torch = pytest.importorskip("torch")
    info, source, plate, matte, near, blue, green = _block(torch)
    source[:, 2:6, 8] = green[:, None]                                                          # a rim of the thing its matte missed
    hidden = core.Renderer(info, {"layers": [{"show": False}]}, "cpu").frame(0, source, plate, matte, near)
    assert torch.allclose(hidden[:, 3, 8], blue, atol=1e-4) and torch.allclose(hidden[:, 3, 5], blue, atol=1e-4)
    js = (ROOT / "app/static/layers.js").read_text()
    assert f"LY_GROW = {core.GROW:g}" in js and "float grown(int k, vec2 uv)" in js


def test_the_amount_is_how_much_of_the_new_colour_shows():
    torch = pytest.importorskip("torch")
    info = {"size": [8, 4], "frames": 1, "hues": [0.0], "focus": 0.5, "layers": [{"follow": [[1, 0, 0, 0]], "light": [0.5]}]}
    red = torch.zeros(3, 4, 8); red[0] = 0.8; red[1] = 0.1; red[2] = 0.1
    matte, near = torch.ones(1, 4, 8), torch.full((4, 8), 0.5)
    one = lambda amount: core.Renderer(info, {"layers": [{"show": True, "hue": 120, "sat": 1, "main_only": True, "amount": amount}]}, "cpu").frame(0, red, red, matte, near)[:, 0, 0]  # noqa: E731
    full, half, none = one(1), one(0.5), one(0)
    assert torch.allclose(full, torch.tensor([0.1, 0.8, 0.1]), atol=1e-4) and torch.allclose(none, red[:, 0, 0], atol=1e-4)
    assert torch.allclose(half, (full + none) / 2, atol=1e-4)
    assert torch.allclose(_painted_at(torch, 0.5), (_painted_at(torch, 1) + _painted_at(torch, 0)) / 2, atol=1e-4)


def _painted_at(torch, amount):
    info = {"size": [2, 2], "frames": 1, "fps": 24, "layers": [{"word": "cup", "hue": 0.0, "hue_share": 0.0, "follow": [[1, 0, 0, 0]], "light": [0.5], "place": None}]}
    r = core.Renderer(info, {"layers": [{"show": True, "paint": "#d92020", "amount": amount, "hue": 0, "sat": 1, "main_only": True}], "depth": {}, "signs": []}, "cpu")
    grey = torch.full((3, 2, 2), 0.5)
    return r.frame(0, grey, grey.clone(), torch.ones((1, 2, 2)), torch.zeros((2, 2)))[:, 0, 0]


def test_only_a_swatch_at_its_full_amount_is_drawn_again_by_remake():
    info = {"frames": 124, "fps": 24, "layers": [{"word": "red car", "material": None}, {"word": "blue mug", "material": None}, {"word": "lamp"}]}
    edits = {"layers": [{"show": True, "paint": "#2a5bd4", "amount": 0.6}, {"show": True, "paint": "#d42a2a", "amount": 1}, {"show": True, "paint": "#d42a2a"}]}
    assert [i["index"] for i in layers.painted(info, edits)] == [1, 2]
    assert layers.amount_of({"amount": True}) == 1 and layers.amount_of({"amount": 7}) == 1 and layers.amount_of({"amount": -1}) == 0


def test_the_picture_is_worked_on_directly():
    js = (ROOT / "app/static/layers.js").read_text()
    for name in ("uAmount[8]", "uMove[8]", "uCentre[8]", "uSel", "uHover"):       # the shader takes each layer's amount and move, and the chosen thing
        assert name in js
    for event in ('canvas.addEventListener("pointerdown"', 'canvas.addEventListener("pointermove"', 'canvas.addEventListener("keydown"', 'g.addEventListener("pointerdown"'):
        assert event in js                                                          # a press chooses, a drag moves, a grip resizes, the keys nudge
    assert "amount: 1" in js and "move: null" in js and '"aria-label": "How much of the new colour"' in js
    assert "if (!canvas.isConnected)" in js                                         # the preview stops when its picture leaves the page
    lab = (ROOT / "app/static/layerlab.js").read_text()
    assert "const llWhy = () =>" in lab and "if (first && LL_MOVE_DELETE) llOpen(o.path)" in lab and "if (first) setTimeout(" in lab
    assert "Move & delete" not in js                                                # no word of the side that is switched off
