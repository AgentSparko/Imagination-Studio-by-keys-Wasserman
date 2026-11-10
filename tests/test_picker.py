"""The picker (app/static/picker.js) and what it asks of the server: the whole Library on request, an upload that keeps its
name, and one way to choose a file in every tool. python3 -m pytest tests/test_picker.py"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app)
STATIC = ROOT / "app/static"


def test_the_library_is_400_files_unless_more_are_asked_for():
    folder = server.HOME / "renders/picker"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(405):
        (folder / f"{i}.mp4").write_bytes(b"x")
    assert len(client.get("/api/library").json()) == 400
    assert len(client.get("/api/library", params={"limit": 20000}).json()) >= 405


def test_an_upload_keeps_a_readable_name():
    path = client.post("/api/upload", files={"file": ("Monsoon 1 - Hueys at dawn.mp4", b"x")}).json()["path"]
    assert path.startswith("uploads/") and path.endswith("-Monsoon 1 - Hueys at dawn.mp4") and (server.HOME / path).is_file()


def test_a_name_cannot_leave_the_uploads_folder():
    path = client.post("/api/upload", files={"file": ("../../evil$.png", b"x")}).json()["path"]
    assert path.startswith("uploads/") and path.count("/") == 1 and (server.HOME / path).is_file()


def test_the_tools_choose_through_the_picker():
    page = (STATIC / "index.html").read_text()
    assert page.index('<script src="picker.js"></script>') < page.index('<script src="remake.js"></script>')
    assert "pickMedia(" in (STATIC / "apps.js").read_text()
    for name in ("remake.js", "swap.js", "edit.js", "actions.js"):
        assert "pickButton(" in (STATIC / name).read_text(), name
    for name in ("remake.js", "swap.js", "revise.js", "actions.js", "layerlab.js"):
        assert "actChange(o)" in (STATIC / name).read_text(), name
