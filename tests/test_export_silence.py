"""The timeline export with a clip that has no sound (a title or graphics card) and no length given, as the Editor and a
rough cut send it: silence the card's own length is laid under it, so the film is as long as its clips.
Run: python3 -m pytest tests/test_export_silence.py."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
os.environ["STUDIO_GPU_LOCK"] = str(Path(tempfile.mkdtemp()) / "studio-gpu.lock.d")

import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app)


def wait(job_id: str, timeout: float = 120) -> dict:
    started = time.time()
    while time.time() - started < timeout:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError("the export did not finish")


@pytest.mark.skipif(sys.platform == "win32", reason="the Windows export probes each clip itself (test_windows_media)")
def test_a_silent_card_without_a_length_keeps_its_own_length():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("install FFmpeg/ffprobe for the export check")
    folder = server.HOME / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    card, clip = folder / "silent-card.mp4", folder / "sound-clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=128x72:r=24:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(card)], check=True, timeout=60)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=128x72:r=24:d=1", "-f", "lavfi",
                    "-i", "sine=f=440:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(clip)], check=True, timeout=60)
    job = client.post("/api/jobs", json={"kind": "export", "params": {
        "clips": [{"path": "renders/silent-card.mp4"}, {"path": "renders/sound-clip.mp4"}], "width": 128, "height": 72}})
    assert job.status_code == 200, job.text
    done = wait(job.json()["id"])
    assert done["status"] == "done", done
    info = server.probe(str(server.HOME / done["outputs"][0]))
    assert info["sound"] and 1.9 <= info["duration"] <= 2.2, info
