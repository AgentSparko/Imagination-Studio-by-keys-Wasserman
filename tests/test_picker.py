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


def _pick(need: str, upload: str) -> dict:
    """pickMedia in node with the shell's stand-ins: one file uploaded, what the sheet does with it."""
    import json
    import subprocess

    from test_shell_page import HARNESS, need_node
    need_node()
    code = """
      globalThis.IntersectionObserver = class { observe() {} unobserve() {} disconnect() {} };
      globalThis.FormData = class { append() {} };
      globalThis.XMLHttpRequest = class { open() {} send() { this.responseText = JSON.stringify({ path: UPLOAD }); this.onload(); } constructor() { this.upload = {}; } };
      const base = el; el = (...a) => Object.assign(base(...a), { showModal() {}, close() {}, remove() {}, focus() {}, click() {}, querySelectorAll: () => [] });
      let sheet = null; document.body.append = n => { sheet = n; }; answers["/api/library?limit=20000"] = [];
      const chosen = []; const NEED = %s;
      pickMedia({ need: NEED, frames: NEED === "image", then: p => chosen.push(p) });
      const up = find(sheet, n => n.tag === "input" && n.attrs.type === "file"); up.files = [{ name: "one", size: 1 }];
      await up.attrs.onchange(); await new Promise(r => setTimeout(r, 20));
      const said = find(sheet, n => n.attrs && n.attrs.role === "status"), tab = find(sheet, n => n.attrs && n.attrs.role === "radio" && n.attrs["aria-checked"] === "true");
      out.chosen = chosen; out.said = said.textContent || ""; out.tab = tab ? text(tab.kids) : null;
      out.frameButton = !!button(sheet, "First frame");
    """.replace("UPLOAD", json.dumps(upload)) % json.dumps(need)
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "harness.js").write_text(HARNESS)
        (Path(scratch) / "test.js").write_text(code)
        done = subprocess.run(["node", str(Path(scratch) / "harness.js"), str(Path(scratch) / "test.js"), str(STATIC / "picker.js")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_an_uploaded_clip_where_a_picture_is_wanted_goes_to_taking_a_frame():
    out = _pick("image", "uploads/a.mp4")
    assert out["chosen"] == [] and out["tab"] == "A frame of a clip" and out["frameButton"]


def test_an_upload_of_the_wrong_kind_is_turned_away():
    out = _pick("image", "uploads/a.wav")
    assert out["chosen"] == [] and "a picture" in out["said"]
    assert _pick("image", "uploads/a.png")["chosen"] == ["uploads/a.png"]
    assert _pick("video", "uploads/a.mp4")["chosen"] == ["uploads/a.mp4"]
