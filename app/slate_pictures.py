"""Slate's picture brain: prompts for MiniMax-H3-Image written the way its makers say it reads best.

Slate's brain (slate.ask: the film's brain, else the Studio's own) is given MiniMax's prompt guide
(prompt_guides/h3-image.md, adapted from MiniMax's h3-image-prompt-writing skill) and turns a short idea, a cast or
location sheet's description, or an edit's words into the complete description of the finished picture, every word on
it quoted, with an aspect ratio. Slate's reference stills and plates use it when MiniMax-H3-Image is installed; the
Create box and picture edits ask it from "Write it for H3 Image"; the agent asks it with write_picture_prompt.

The Studio renders the prompt as written (no prompt expansion), so the brain's prompt is the whole description. The
brain reads words only: for an edit it is told it cannot see the pictures, and it describes them from what it is told.
"""

from __future__ import annotations

import math
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

GUIDE = Path(__file__).parent / "prompt_guides" / "h3-image.md"
MODEL = "h3-image"
AREA = 2_000_000          # pixels: about 1920 x 1088 at 16:9, inside MiniMax-H3-Image's 2048 a side (18 s for 2048 x 2048)
SIDE = (256, 2048)        # the Studio's picture sides (server.py: multiples of 16, 256 to 2048)
MULTIPLE = 32             # MiniMax-H3-Image's own step (spark/spark_generate.py, H3IMAGE_MULTIPLE)
IDEA_MOST = 8000
CONTEXT_MOST = 2000
OUTPUT = ("Answer with the prompt alone in one fenced ```text block, then one line `Aspect ratio: W:H` (width:height, "
          "between 1:3 and 3:1). No other commentary.")
BLIND = ("You cannot see the pictures: the Studio gives you only the filmmaker's words. Refer to them as <Picture 1>, "
         "<Picture 2>, ... in the order given, describe them only from what you are told, and never invent what they show; "
         "keep the aspect ratio of <Picture 1> unless the request changes the framing, and say so with 'Aspect ratio: keep'.")

router = APIRouter()


@lru_cache(maxsize=1)
def guide() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    return re.sub(r"<!--.*?-->\s*", "", text, count=1, flags=re.S)  # the licence and modification notice stay in the file


def system(edit: bool) -> str:
    return guide() + "\n\n# This request\n\n" + (("This is an edit with reference pictures. " + BLIND + "\n\n") if edit else "") + OUTPUT


def brief(idea: str, edit: bool = False, pictures: int = 0, context: str = "") -> str:
    lines = [f"TASK: {'editing with ' + str(pictures) + ' reference picture' + ('s' if pictures != 1 else '') if edit else 'text-to-image'}"]
    if context:
        lines.append(f"WHAT THE PICTURE IS FOR: {context}")
    lines.append(f"REQUEST:\n{idea}")
    return "\n\n".join(lines)


def parse(text: str) -> tuple[str, tuple[int, int] | None]:
    """(the prompt, (width, height) of its aspect ratio or None) from the brain's answer."""
    fenced = re.search(r"```(?:text|prompt)?\s*\n(.*?)```", text, re.S)
    prompt = fenced.group(1) if fenced else re.sub(r"(?im)^\s*aspect ratio\s*:.*$", "", text)
    ratio = re.search(r"(?i)aspect ratio\s*:\s*(\d+(?:\.\d+)?)\s*[:x×/]\s*(\d+(?:\.\d+)?)", text)
    shape = None
    if ratio and float(ratio.group(1)) > 0 and float(ratio.group(2)) > 0:
        shape = (float(ratio.group(1)), float(ratio.group(2)))
    return prompt.strip(), shape


def size_for(shape: tuple[float, float] | None, area: int = AREA) -> tuple[int, int]:
    """The picture's width and height for an aspect ratio: about ``area`` pixels, sides on MiniMax-H3-Image's step of 32,
    256 to 2048, the ratio held between 1:3 and 3:1. 16:9 without one."""
    w, h = shape or (16, 9)
    ratio = min(3.0, max(1 / 3, w / h))
    width, height = math.sqrt(area * ratio), math.sqrt(area / ratio)
    scale = min(1.0, SIDE[1] / max(width, height))
    snap = lambda v: int(min(SIDE[1], max(SIDE[0], round(v * scale / MULTIPLE) * MULTIPLE)))  # noqa: E731
    return snap(width), snap(height)


def write(idea: str, edit: bool = False, pictures: int = 0, context: str = "", backend: str = "", endpoint: str = "",
          model: str = "", ask=None) -> dict:
    """The prompt Slate's brain writes for MiniMax-H3-Image: {prompt, aspect, width, height}; ValueError when the brain
    gives no prompt. ``ask`` is slate.ask (backend, system, prompt, tier, endpoint, model)."""
    if ask is None:
        import slate
        ask = slate.ask
    answer = ask(backend or "auto", system(edit), brief(idea, edit, pictures, context), "top", endpoint, model)
    prompt, shape = parse(answer or "")
    if not prompt:
        raise ValueError("the brain wrote no prompt")
    width, height = size_for(shape)
    return {"prompt": prompt, "aspect": f"{shape[0]:g}:{shape[1]:g}" if shape else None, "width": width, "height": height,
            "model": MODEL}


@router.post("/api/slate/picture-prompt")
def picture_prompt(body: dict, request: Request) -> dict:
    """Slate's picture brain: {idea, edit, pictures, context, backend, localEndpoint, localModel} -> the MiniMax-H3-Image
    prompt and its size. The same check as Slate's brain: it runs the filmmaker's own brain."""
    import agents
    import slate

    agents.local(request, True)
    idea = str(body.get("idea") or "").strip()
    if not idea:
        raise HTTPException(400, "say what the picture is")
    edit = bool(body.get("edit"))
    try:
        pictures = max(0, min(16, int(body.get("pictures") or (1 if edit else 0))))
    except (TypeError, ValueError):
        raise HTTPException(400, "pictures is how many reference pictures, 0 to 16") from None
    started = time.time()
    try:
        made = write(idea[:IDEA_MOST], edit, pictures, str(body.get("context") or "")[:CONTEXT_MOST], str(body.get("backend") or ""),
                     slate.nearby_endpoint(str(body.get("localEndpoint") or "")), str(body.get("localModel") or ""))
    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "the brain did not answer in time") from None
    except Exception as error:  # the brain's reason goes to the page as it is
        raise HTTPException(502, f"Slate's brain: {str(error)[:400]}") from None
    return {**made, "elapsedMs": int(1000 * (time.time() - started))}
