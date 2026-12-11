"""The last frame of a clip: the prompt's opening line, the job's settings and the frame taken from a Library clip.
Run: python3 -m pytest tests/test_lastframe.py (or python3 tests/test_lastframe.py). Needs ffmpeg for the frame test."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HOME = Path(tempfile.mkdtemp()) / "TensorFoldStudio"
os.environ["STUDIO_HOME"] = str(HOME)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import server  # noqa: E402

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

HOME = server.HOME.resolve()  # the server's own folder (another test file may have imported it first), as it gives paths (/private/var on a Mac)

for name in ("renders", "uploads"):
    (HOME / name).mkdir(parents=True, exist_ok=True)
client = TestClient(server.app)


def picture(name):
    (HOME / "uploads" / name).write_bytes(b"png")
    return f"uploads/{name}"


def test_lead():
    assert server.lead(True, False) == server.LEAD
    assert server.lead(False, False) == ""
    both = server.lead(True, True, 5)
    assert both.startswith(server.LEAD[:-1]) and "at 5.17 seconds" in both and "<Picture 2>" in both
    assert "<Picture 2>" not in server.lead(False, True, 8) and "at 8.00 seconds" in server.lead(False, True, 8)
    assert server.compose({"scene": "a table"}, True, True, 10).splitlines()[0].count("fully referenced") == 2
    assert server.compose({"scene": "a table"}, False).startswith("integrated_multimodal_description")


@pytest.mark.usefixtures("spark_memory")
def test_build_carries_the_last_frame():
    first, last = picture("a.png"), picture("b.png")
    base = {"prompt": "x", "preset": next(iter(server.PRESETS)), "quality": next(iter(server.QUALITIES)), "seconds": 5}
    _, env, _ = server.build("video", {**base, "image": first, "last_image": last}, "t1")
    assert env["LAST_FRAME"] == str(HOME / last) and env["IMAGE_FILE"] == str(HOME / first)
    _, env, _ = server.build("video", {**base, "last_image": last}, "t2")  # a last frame alone
    assert env["LAST_FRAME"] == str(HOME / last) and "IMAGE_FILE" not in env
    _, env, _ = server.build("video", {**base, "image": first, "last_same": True}, "t3")  # the clip returns to its start
    assert env["LAST_FRAME"] == str(HOME / first)
    _, env, _ = server.build("video", {**base, "image": first}, "t4")
    assert "LAST_FRAME" not in env
    for bad in ({"last_image": "uploads/missing.png"}, {"last_image": "../outside.png"}):
        try:
            server.build("video", {**base, **bad}, "t5")
        except HTTPException as error:
            assert error.status_code in (400, 403)
        else:
            raise AssertionError(f"{bad} was accepted")


def test_long_videos_refuse_a_last_frame():
    reply = client.post("/api/jobs", json={"kind": "long", "params": {"prompt": "x", "total_seconds": 30, "last_image": picture("c.png")}})
    assert reply.status_code == 400 and "single clips" in reply.text


def test_frame_from_a_clip():
    if not shutil.which("ffmpeg"):
        return
    clip = HOME / "renders" / "bars.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24:duration=2", "-pix_fmt",
                    "yuv420p", str(clip)], check=True)
    for at in ("last", "first", 1.0):
        reply = client.post("/api/frame", json={"path": "renders/bars.mp4", "at": at})
        assert reply.status_code == 200, reply.text
        made = HOME / reply.json()["path"]
        assert made.is_file() and made.parent == HOME / "uploads" and made.stat().st_size > 500
    assert client.post("/api/frame", json={"path": "renders/bars.mp4", "at": 99}).status_code == 400
    assert client.post("/api/frame", json={"path": "uploads/a.png", "at": "last"}).status_code == 400
    assert client.post("/api/frame", json={"path": "../../etc/passwd", "at": "last"}).status_code in (400, 403)



def test_a_picture_is_cut_about_its_centre_to_the_clips_shape():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return
    square = HOME / "uploads" / "square.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=600x600", "-frames:v", "1", str(square)], check=True)
    reply = client.post("/api/fit", json={"path": "uploads/square.png", "width": 1280, "height": 720})
    assert reply.status_code == 200, reply.text
    made = HOME / reply.json()["path"]
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(made)],
                          capture_output=True, text=True, check=True).stdout.strip()
    assert size in ("600,337", "600,338") and made.parent == HOME / "uploads"  # the full width, 16:9, nothing scaled
    assert client.post("/api/fit", json={"path": "uploads/square.png", "width": "1280", "height": 720}).status_code == 400
    assert client.post("/api/fit", json={"path": "renders/bars.mp4", "width": 1280, "height": 720}).status_code == 400
    assert client.post("/api/fit", json={"path": "../../etc/passwd", "width": 1280, "height": 720}).status_code in (400, 403)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)


def test_the_steps_of_a_long_clip_s_action_are_given_their_times():
    action = "She presses her thumbs into the clay, the vase rises taller, then she lifts her hands away and smiles."
    assert server.timed(action, 10) == ("From 0 to 5 seconds she presses her thumbs into the clay, the vase rises taller. "
                                        "From 5 to 10 seconds she lifts her hands away and smiles.")
    assert server.timed(action, 5) == action                                    # a short clip holds to its prompt as written
    three = server.timed("Maria opens the door. She looks left; then she runs!", 10.04)
    assert three == "From 0 to 3.3 seconds Maria opens the door. From 3.3 to 6.7 seconds she looks left. From 6.7 to 10 seconds she runs!"
    for own in ("At 4 seconds she turns. Then she leaves.", "She turns for 3 s, then she leaves.", "She walks slowly to the window."):
        assert server.timed(own, 10) == own                                     # times of its own, or one step: left alone
    many = " ".join(f"Step {i}." for i in range(6))
    assert server.timed(many, 15) == many
    # offered on the page for the person to finish; a prompt is composed from the action as it is written
    assert "From 0 to" not in server.compose({"scene": "A workshop.", "camera": "Slow orbit.", "action": action}, False, frames=241)
    assert server.compose_steps({"action": action, "seconds": 10})["action"].startswith("From 0 to 5 seconds she presses")
    assert server.compose_steps({"action": action, "seconds": 5})["action"] == action
