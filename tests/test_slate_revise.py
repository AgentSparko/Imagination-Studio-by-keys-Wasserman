"""A shot's prompt revised from feedback on the server (app/slate.py), the one route the Slate page's Regenerate and the review
notes' agent use. python3 -m pytest tests/test_slate_revise.py"""
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "ImaginationStudio"))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402
import slate  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app)
FILM = {"id": "f1", "name": "Diner", "logline": "A long night", "characters": [{"name": "Mara", "age": "40s", "hair": "red"}], "locations": [], "artDept": [], "lookbook": [],
        "defaults": {"brain": "claude"}, "scenes": [{"id": "sc", "name": "Open", "synopsis": "Dawn", "shots": [
            {"id": "sh", "name": "Cup", "prompt": "# Subject\nA white cup\n\n# Camera\nSlow push", "lockedLines": [2], "spec": {"durationSec": 8, "fps": 24}, "tf": {}, "takes": []},
            {"id": "other", "name": "Blank", "prompt": "", "spec": {}, "tf": {}, "takes": []}]}]}


def test_the_system_words_are_the_pages():
    page = (ROOT / "app/static/slate.js").read_text(encoding="utf-8")
    fmt = re.search(r"const SL_FORMAT = `(.*?)`;", page, re.S).group(1)
    system = re.search(r"const SL_SYSTEM = `(.*?)\n\n\$\{SL_FORMAT\}`;", page, re.S).group(1)
    assert slate.BRAIN_FORMAT == fmt and slate.BRAIN_SYSTEM == system + "\n\n" + fmt


def test_the_brief_names_the_prompt_the_locks_and_the_feedback():
    brief = slate.revision_brief(FILM, FILM["scenes"][0], FILM["scenes"][0]["shots"][0], "At 3.2s: make the cup red")
    for words in ('PROJECT: Diner', '- Mara: 40s; red', 'CURRENT SCENE: Open — Dawn', 'SHOT "Cup" [8s, 24fps] WAS RENDERED FROM THIS PROMPT', "# Subject\nA white cup",
                  "PICTURE-LOCKED LINES", "2: A white cup", "THE DIRECTOR WATCHED THE TAKE AND GAVE THIS FEEDBACK:\nAt 3.2s: make the cup red", "Never lose locked lines"):
        assert words in brief, words


def test_a_revision_returns_the_new_prompt_and_saves_nothing(monkeypatch):
    asked = []
    monkeypatch.setattr(slate, "ask", lambda backend, system, prompt, tier, endpoint="", model="": asked.append((backend, system, tier)) or "```prompt\n# Subject\nA red cup\n```")
    out = client.post("/api/slate/revise", json={"project": FILM, "shotId": "sh", "feedback": "make it red"}).json()
    assert out["ok"] and out["prompt"] == "# Subject\nA red cup" and asked[0][0] == "claude" and asked[0][2] == "top" and asked[0][1] == slate.BRAIN_SYSTEM


def test_a_brain_with_no_prompt_is_a_clean_no(monkeypatch):
    monkeypatch.setattr(slate, "ask", lambda *a, **k: "I would not change anything")
    out = client.post("/api/slate/revise", json={"project": FILM, "shotId": "sh", "feedback": "x"}).json()
    assert not out["ok"] and "nothing was queued" in out["error"]


def test_a_shot_without_a_prompt_or_feedback_is_refused(monkeypatch):
    monkeypatch.setattr(slate, "ask", lambda *a, **k: "```\nA\n```")
    assert not client.post("/api/slate/revise", json={"project": FILM, "shotId": "other", "feedback": "x"}).json()["ok"]
    assert client.post("/api/slate/revise", json={"project": FILM, "shotId": "sh", "feedback": "  "}).status_code == 400
    assert client.post("/api/slate/revise", json={"project": FILM, "shotId": "nope", "feedback": "x"}).status_code == 404
