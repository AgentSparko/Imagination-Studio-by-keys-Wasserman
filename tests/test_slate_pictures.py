"""Slate's picture brain (app/slate_pictures.py): MiniMax-H3-Image prompts by MiniMax's own guide.
python3 -m pytest tests/test_slate_pictures.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import slate_pictures as sp  # noqa: E402


ANSWER = """```text
A character reference portrait of Mara Quinn, a woman in her forties with close-cropped grey hair, centered head and shoulders against a plain warm-grey backdrop. The image contains no text, letters or numbers.
```

Aspect ratio: 3:4"""


def test_the_guide_is_minimax_s_with_its_notice_and_the_brain_gets_it_without_the_notice():
    text = sp.GUIDE.read_text(encoding="utf-8")
    assert "MiniMax-H3-Image Community License Agreement, Copyright © 2026 MiniMax" in text and "Modified for Imagination Studio" in text
    assert "Quote every word that appears" in text and "# Edit guide" in text and "# Text-to-image guide" in text
    assert "MINIMAX_API_KEY" not in text and "generate.py" not in text  # the Studio renders on its own MiniMax-H3-Image
    system = sp.system(False)
    assert "Copyright" not in system and "Quote every word that appears" in system and "Aspect ratio: W:H" in system
    assert "cannot see the pictures" in sp.system(True) and "cannot see the pictures" not in system
    assert "app/prompt_guides/h3-image.md" in (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_the_answer_gives_the_prompt_and_a_size_on_minimax_h3_image_s_step():
    prompt, shape = sp.parse(ANSWER)
    assert prompt.startswith("A character reference portrait") and "Aspect ratio" not in prompt and shape == (3, 4)
    width, height = sp.size_for(shape)
    assert (width, height) == (1216, 1632) and width % 32 == 0 and height % 32 == 0
    assert sp.size_for(None) == (1888, 1056)                  # 16:9 when the brain gives none
    assert max(sp.size_for((10, 1))) == 2048 and min(sp.size_for((10, 1))) >= 256  # held at 3:1, inside 2048
    assert sp.parse("A plain answer with no fence.\nAspect ratio: 1:1") == ("A plain answer with no fence.", (1, 1))


def test_write_asks_slate_s_brain_with_the_guide():
    seen = {}

    def ask(backend, system, prompt, tier, endpoint, model):
        seen.update(backend=backend, system=system, prompt=prompt, tier=tier)
        return ANSWER

    made = sp.write("Mara, 45, grey crop, a detective", context="a reference still", ask=ask)
    assert made == {"prompt": sp.parse(ANSWER)[0], "aspect": "3:4", "width": 1216, "height": 1632, "model": "h3-image"}
    assert seen["backend"] == "auto" and seen["tier"] == "top" and "Quote every word" in seen["system"]
    assert "TASK: text-to-image" in seen["prompt"] and "WHAT THE PICTURE IS FOR: a reference still" in seen["prompt"]
    sp.write("the cup turns blue", edit=True, pictures=2, ask=ask)
    assert "editing with 2 reference pictures" in seen["prompt"] and "cannot see the pictures" in seen["system"]


def test_the_route_answers_from_the_studio_page(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import slate

    monkeypatch.setattr(slate, "ask", lambda *a, **k: ANSWER)
    app = FastAPI()
    app.include_router(sp.router)
    client = TestClient(app)
    answer = client.post("/api/slate/picture-prompt", json={"idea": "a detective's portrait"})
    assert answer.status_code == 200 and answer.json()["width"] == 1216 and answer.json()["prompt"].startswith("A character")
    assert client.post("/api/slate/picture-prompt", json={"idea": " "}).status_code == 400
    monkeypatch.setattr(slate, "ask", lambda *a, **k: "")
    assert client.post("/api/slate/picture-prompt", json={"idea": "x"}).status_code == 502


def test_slate_the_create_box_edits_and_the_agent_use_it():
    slate_page = (ROOT / "app/static/slate.js").read_text(encoding="utf-8")
    assert slate_page.count("slWritten(") == 3 and '"/api/slate/picture-prompt"' in slate_page and 'image_model: "h3-image"' in slate_page
    assert '"/api/slate/picture-prompt"' in (ROOT / "app/static/home.js").read_text(encoding="utf-8")
    assert '"/api/slate/picture-prompt", { idea: ED.prompt, edit: true' in (ROOT / "app/static/edit.js").read_text(encoding="utf-8")
    mcp = (ROOT / "mcp/studio-mcp.py").read_text(encoding="utf-8")
    assert '"name": "write_picture_prompt"' in mcp and '"/api/slate/picture-prompt"' in mcp
    assert "write_picture_prompt" in (ROOT / "app/agents.py").read_text(encoding="utf-8")
