"""Layers: a Library action on a clip (spark/spark_layers.py, app/static/layers.js). A few words name the things in the
clip; each becomes a layer you can recolour, hide (the background drawn again where it was), or write on, with the
clip's depth for fog, defocus and a warm key, and signs replaced on flat surfaces. Everything is seen live in the
browser on a preview; the final is rendered at the clip's own size, with a folder for DaVinci Resolve.

Three job kinds: "layers" (find the layers and the depth), "layers-clean" (draw the background again under chosen
layers with MiniMax H3, the Library's Remove a person given the layers' matte) and "layers-render" (the final and the
Resolve folder). Planar tracking of a sign's four corners answers at once (/api/layers/pin), from the clip on disk.

Credits: SAM 3.1 by Meta (SAM License), Depth Anything 3 by ByteDance Seed (Apache-2.0), both on ComfyUI's own nodes;
the remover is Akatz Labs' H3 Relay with their Person Remover LoRA on MiniMax H3 (MiniMax H3 Community License)."""
from __future__ import annotations

import colorsys
import json
import math
import os
import re
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException

import remake  # noqa: E402  (a colour swatch's final is drawn again by Remake, edit mode)
import take_names  # noqa: E402  (a take's readable folder and file names, issue #257)

KINDS = ("layers", "layers-clean", "layers-render", "layers-pick")
TITLE = "Layers"
WORDS_MOST = 8
DEPTHS = ("mono", "off")
CLIPS = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
SAM = "Workflows-Comfy/checkpoints/sam3.1_multiplex_fp16.safetensors"
DA3 = {"mono": "Workflows-Comfy/geometry_estimation/depth_anything_3_mono_large.safetensors"}
NODES = "ComfyUI/custom_nodes/studio_layers/__init__.py"
INSTALL = "bash oneshot-setup-spark.sh --layers"
LICENCE = "SAM 3.1 (Meta): SAM License. Depth Anything 3 (ByteDance Seed): Apache-2.0."
# measured on a DGX Spark (GB10), 121 frames, a joint tracking pass and a pass for a crowd (docs/user-guide.md, Layers)
FIND_S = {480: 105, 768: 115, 1080: 125}
PICK_S = 15                                       # one frame through SAM 3.1 (longer the first time: the model loads)
CLEAN_WINDOW_S = {480: 80, 768: 250, 1080: 250}   # one window of 22 frames of the remover
RENDER_S = {480: 6, 768: 8, 1080: 14}
# A colour swatch on the final. The instant recolour (layers_core) can only shift the colours of the pixels there are,
# which never looks like new cloth; so the final draws it again: the clip with every other edit is rendered first, the
# picture editor recolours its first frame, and Remake (remake.py, edit mode) carries that frame through the clip, the
# new colour as real fabric with its own folds and light. About four minutes for five seconds on a Spark (RECAST_SIZE,
# Remake's short edge). "instant": true on the job keeps the quick recolour; so does a clip shorter than Remake takes.
RECAST_SIZE = 480
RECAST_EDIT_S = 30
PERSON = re.compile(r"\b(man|men|woman|women|person|people|guy|guys|girl|girls|boy|boys|child|children|kid|kids|lady|"
                    r"gentleman|actor|actress|someone|pedestrians?|player|dancer|soldier|officer|driver|worker|he|she|"
                    r"him|her|they|figure|character|businessman|businesswoman|cop|policeman|rider|cyclist|runner)\b", re.I)
HUES = ((12, "red"), (40, "orange"), (66, "yellow"), (160, "green"), (195, "teal"), (255, "blue"), (290, "purple"),
        (335, "pink"), (361, "red"))


def hex_rgb(value: str) -> tuple[float, float, float] | None:
    text = str(value or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", text):
        return None
    return tuple(int(text[i:i + 2], 16) / 255 for i in (0, 2, 4))


def lab_rgb(lab) -> tuple[float, float, float]:
    """sRGB 0..1 of a CIE Lab (D65) colour, clipped: the inverse of layers_core.lab_of."""
    fy = (float(lab[0]) + 16) / 116
    f = (fy + float(lab[1]) / 500, fy, fy - float(lab[2]) / 200)
    xyz = [(v ** 3 if v ** 3 > 0.008856 else (v - 16 / 116) / 7.787) * w for v, w in zip(f, (0.95047, 1.0, 1.08883))]
    m = ((3.2404542, -1.5371385, -0.4985314), (-0.9692660, 1.8760108, 0.0415560), (0.0556434, -0.2040259, 1.0572252))
    lin = [max(0.0, sum(r[k] * xyz[k] for k in range(3))) for r in m]
    return tuple(min(1.0, 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055) for v in lin)


def colour_name(rgb) -> str:
    """A plain name an image model reads for an sRGB colour (0..1): "deep red", "navy blue", "light grey"."""
    hue, light, sat = colorsys.rgb_to_hls(*rgb)
    if sat < 0.15 or max(rgb) - min(rgb) < 0.07:
        return ("black" if light < 0.12 else "charcoal grey" if light < 0.3 else "grey" if light < 0.62
                else "light grey" if light < 0.86 else "white")
    name = next(n for top, n in HUES if hue * 360 < top)
    if name == "orange" and light < 0.4:
        return "brown" if light > 0.15 else "dark brown"
    if name == "red" and light > 0.68:
        return "pale pink" if light > 0.85 else "pink"
    if name == "blue" and light < 0.3:
        return "navy blue"
    if name == "yellow" and light < 0.35:
        return "olive"
    shade = "deep " if light < 0.3 else "dark " if light < 0.4 else "pale " if light > 0.82 else "light " if light > 0.68 else ""
    return shade + name


def amount_of(edit: dict) -> float:
    """How much of its new colour a layer's edit asks for, 0 to 1 (1 when it does not say)."""
    value = edit.get("amount")
    return 1.0 if isinstance(value, bool) or not isinstance(value, (int, float)) else min(1.0, max(0.0, float(value)))


def painted(info: dict, edits: dict) -> list[dict]:
    """The shown layers the edits give a colour swatch at its full amount: index, word, swatch and the material it was
    (layers.json). A swatch at part of its amount is the quick colour's alone: only that can be mixed with the layer's own."""
    found = []
    for i, (layer, edit) in enumerate(zip(info.get("layers") or [], (edits or {}).get("layers") or [])):
        if (isinstance(edit, dict) and hex_rgb(edit.get("paint")) and edit.get("show", True) is not False
                and amount_of(edit) >= 0.995):
            found.append({"index": i, "word": str(layer.get("word") or "the layer"), "paint": str(edit["paint"]),
                          "material": layer.get("material")})
    return found


def fill_words(words: list) -> str:
    """What the picture editor is asked, to take things out of one frame (a hidden or moved layer's place, filled in)."""

    names = [" ".join(str(w).split()) for w in words if str(w).strip()]
    things = "the " + names[0] if len(names) == 1 else ", ".join("the " + n for n in names[:-1]) + " and the " + names[-1] if names else "it"
    each = "it was" if len(names) < 2 else "each one was"
    return (f"Remove {things} from the picture. Where {each}, show what is behind: the same surfaces, in the same light. "
            "Keep everything else exactly as it is: the framing, the colours and every other thing in the picture.")


def without_paint(edits: dict, items: list[dict]) -> dict:
    """The edits with the swatches the picture editor and Remake draw taken out."""
    gone = {item["index"] for item in items}
    return {**edits, "layers": [({k: v for k, v in edit.items() if k != "paint"} if i in gone and isinstance(edit, dict) else edit)
                                for i, edit in enumerate(edits.get("layers") or [])]}


def recast_words(items: list[dict]) -> tuple[str, str, str]:
    """(the picture editor's prompt, Remake's change, what Remake keeps) for the painted layers: a person's swatch
    recolours the clothing of the colour measured (their material), never their skin or hair."""
    asks, changes = [], []
    for item in items:
        colour = colour_name(hex_rgb(item["paint"]))
        was = colour_name(lab_rgb(item["material"])) if item.get("material") else ""
        if PERSON.search(item["word"]):
            thing, made = f"the {was + ' ' if was else ''}clothing worn by the {item['word']}", "fabric, folds, shading and light"
        else:
            thing, made = f"the {item['word']}", "material, texture, shading and light"
        asks.append(f"Change the colour of {thing} to {colour}, with the same {made}")
        changes.append(f"{thing} is {colour}")
    keep = "every face, skin and hair, clothing of other colours, the setting, the light and the framing"
    return ". ".join(asks) + f". Keep everything else exactly the same: {keep}.", "; ".join(changes), keep


def recast_frames(info: dict) -> int | None:
    """Remake's frame count for the clip of the bundle, None when it is shorter than Remake takes."""
    seconds = info.get("frames", 0) / max(float(info.get("fps") or 24), 1.0)
    return remake.frames_for(seconds) if seconds >= remake.FRAMES[0] / remake.FPS - 0.01 else None


SUGGEST = ("These are three frames of the same shot at different moments, left to right, so the same things appear in each. List the distinct main things in the shot that someone might "
           "want to select and edit on their own: people, animals, vehicles, objects, signs, and big areas like the sky, water, ground, "
           "trees or buildings. Most important first, at most 8. Use a plain visual name of one to four words that picks it out in the "
           "picture (red mug, woman in a yellow raincoat, river), not what it is doing. Count how many separate ones there are at one "
           "moment of the shot: do not add the frames together. "
           'Reply with only JSON, nothing else: [{"name": "red mug", "count": 1}]')


def parse_suggestions(said) -> list[dict]:
    """The things a model named in a shot: [{name, count}], one each, at most WORDS_MOST; [] when it said nothing usable."""

    text = str(said or "")
    start, end = text.find("["), text.rfind("]")
    try:
        items = json.loads(text[start:end + 1]) if start >= 0 and end > start else []
    except ValueError:
        return []
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        name = item.get("name") if isinstance(item, dict) else item
        if not isinstance(name, str) or not name.strip():
            continue
        name = " ".join(name.split())[:60]
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        count = item.get("count", 1) if isinstance(item, dict) else 1
        count = count if isinstance(count, int) and not isinstance(count, bool) else 1
        out.append({"name": name, "count": max(1, min(16, count))})
    return out[:WORDS_MOST]


def attach(home: Path, pack: Path, spark: bool, inside, relative, media_seconds, lora_file=None):
    """``inside(path)``: the studio folder's path for a request's path (400 outside it); ``relative(path)`` the other
    way. ``lora_file(id, comfy=True)``: the remover LoRA's file (actions.py)."""

    router = APIRouter()
    prefix = Path(os.environ.get("PREFIX", Path.home() / ".local/opt/tensorfold-studio"))

    def models() -> Path:
        return Path(os.environ.get("SPARK_MODELS", Path.home() / "spark-studio-models"))

    def missing(kind: str = "layers", depth: str = "mono") -> str:
        if not spark:
            return "Layers runs on an NVIDIA GPU (a DGX Spark, an RTX Pro 6000), not on a Mac yet."
        if not (prefix / "venv/bin/python").exists() or not (prefix / "ComfyUI/main.py").is_file():
            return f"The studio's engine is not installed here: run `{INSTALL.rsplit(' ', 1)[0]}`."
        if not (models() / SAM).is_file():
            return f"SAM 3.1 is not installed: run `{INSTALL}`."
        if depth in DA3 and not (models() / DA3[depth]).is_file():
            return f"Depth Anything 3 is not installed: run `{INSTALL}`."
        if kind == "layers-clean":
            if lora_file is None or lora_file("person-remover", comfy=True) is None:
                return "Drawing the background again needs the Person Remover LoRA: install it in the LoRA hub."
            if not (prefix / "ComfyUI/custom_nodes/h3-relay").is_dir():
                return "Drawing the background again needs Remove a person: run `bash oneshot-setup-spark.sh --h3-base`."
        return ""

    def media(given, what: str = "a clip") -> Path:
        if not given or not isinstance(given, str):
            raise HTTPException(400, f"choose {what} from the Library first")
        path = inside(given)
        if not path.is_file() or path.suffix.lower() not in CLIPS:
            raise HTTPException(400, f"{given} is not {what} in the studio folder")
        return path

    def bundle_of(given) -> Path:
        """A layers folder from its atlas, its layers.json or the folder itself."""

        if not given or not isinstance(given, str):
            raise HTTPException(400, "find the layers first")
        path = inside(given)
        folder = path if path.is_dir() else path.parent
        if not (folder / "layers.json").is_file():
            raise HTTPException(400, f"{given} is not a layers folder")
        return folder

    def pick_of(given) -> dict:
        """A thing picked on the picture in place of a word: clicks on it (and clicks that take a part away), or a line
        drawn round it; `t` is the player's time in seconds, the places are 0..1 of the picture, x then y."""

        def places(value, least: int, most: int, what: str) -> list:
            good = (isinstance(value, list) and least <= len(value) <= most
                    and all(isinstance(q, (list, tuple)) and len(q) == 2
                            and all(isinstance(n, (int, float)) and not isinstance(n, bool) and 0 <= n <= 1 for n in q) for q in value))
            if not good:
                raise HTTPException(400, what)
            return [[round(float(x), 4), round(float(y), 4)] for x, y in value]

        if not isinstance(given, dict):
            raise HTTPException(400, "a pick is a click on the picture or a line drawn round a thing")
        at = given.get("t", 0)
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 <= at <= 3600:
            raise HTTPException(400, "a pick's time is the second of the clip it was made on")
        if given.get("lasso") is not None:
            return {"t": round(float(at), 3), "lasso": places(given["lasso"], 3, 400, "a drawn line is 3 to 400 places inside the picture")}
        out = {"t": round(float(at), 3), "points": places(given.get("points"), 1, 8, "a pick is one to eight clicks inside the picture")}
        if given.get("minus"):
            out["minus"] = places(given["minus"], 1, 8, "at most eight clicks take a part away")
        return out

    def words_of(given) -> list[dict]:
        if not isinstance(given, list) or not given:
            raise HTTPException(400, "name at least one thing to find: yellow raincoat, umbrella")
        out = []
        for item in given:
            if isinstance(item, str):
                item = {"word": item}
            if not isinstance(item, dict) or not isinstance(item.get("word"), str) or not item["word"].strip():
                raise HTTPException(400, "each layer is a few words")
            most = item.get("most", 1)
            if isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= 16:
                raise HTTPException(400, "most is how many of that thing to find: 1 to 16")
            entry = {"word": " ".join(item["word"].split())[:60], "most": most, "new": bool(item.get("new"))}
            if item.get("pick") is not None:   # picked on the picture: the word is only its name
                entry.update(most=1, new=False, pick=pick_of(item["pick"]))
            out.append(entry)
        if len(out) > WORDS_MOST:
            raise HTTPException(400, f"at most {WORDS_MOST} layers")
        return out

    def size_of(path: Path) -> int:
        try:
            import subprocess

            done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                   "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=20)
            w, h = (int(x) for x in done.stdout.strip().split(",")[:2])
            return min(w, h)
        except Exception:  # noqa: BLE001 - an estimate only
            return 768

    def band(short: int, table: dict) -> int:
        return table[min(table, key=lambda k: abs(k - short))]

    @router.get("/api/layers")
    def state() -> dict:
        why = missing()
        return {"title": TITLE, "ready": not why, "why": why, "clean_why": missing("layers-clean") if not why else why,
                "words_most": WORDS_MOST,
                "depths": list(DEPTHS), "licence": LICENCE}

    @router.get("/api/layers/bundle")
    def bundle(path: str) -> dict:
        folder = bundle_of(path)
        info = json.loads((folder / "layers.json").read_text())
        info["folder"] = relative(folder)
        info["atlas"]["path"] = relative(folder / info["atlas"]["file"])
        saved = folder / "edits.json"
        info["edits"] = json.loads(saved.read_text()) if saved.is_file() else None
        return info

    def ask_about(strip: Path) -> list[dict]:
        """The local vision model first (nothing leaves this machine); Claude Code, where it is signed in here, when that one
        cannot answer now (it is held by a render, or has no vision)."""

        import captions  # beside this file
        import layerlab  # beside this file

        why = "no vision model is set up here"
        try:
            found = parse_suggestions(captions.ask_model(strip, SUGGEST))
            if found:
                return found
            why = "the local vision model named nothing"
        except Exception as error:  # noqa: BLE001 - busy, no vision tower, no server: the next one is asked
            why = str(error)[:200]
        if layerlab.claude_signed_in():
            import shutil
            import subprocess

            binary = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or str(Path.home() / ".local/bin/claude")
            try:
                done = subprocess.run([binary, "-p", f"Look at the image file {strip} with your Read tool. {SUGGEST}", "--allowedTools", "Read", "--model", "sonnet"],
                                      capture_output=True, text=True, timeout=120)
                found = parse_suggestions(done.stdout)
                if found:
                    return found
            except (OSError, subprocess.SubprocessError):
                pass
        raise HTTPException(503, f"The shot could not be looked at now ({why}). Type what to find instead.")

    @router.post("/api/layers/suggest")
    def suggest(body: dict) -> dict:
        """The main things in a clip, to offer as layers. Kept beside the layers, so a clip is looked at once."""

        import hashlib
        import subprocess
        import tempfile

        clip = media(body.get("video"))
        cache = home / "layerlab" / "suggest" / (hashlib.sha1(f"{clip}:{clip.stat().st_mtime}".encode()).hexdigest()[:16] + ".json")
        if cache.is_file() and not body.get("again"):
            return json.loads(cache.read_text())
        with tempfile.TemporaryDirectory(dir=home) as scratch:
            strip = Path(scratch) / "strip.jpg"
            length = (media_seconds(clip) or (0, False))[0] or 1
            shots = [["-ss", f"{length * t:.3f}", "-i", str(clip)] for t in (0.05, 0.5, 0.92)]
            done = subprocess.run(["ffmpeg", "-v", "error", "-y", *sum(shots, []), "-filter_complex", "[0:v]scale=640:-2[a];[1:v]scale=640:-2[b];[2:v]scale=640:-2[c];[a][b][c]hstack=3",
                                   "-frames:v", "1", "-q:v", "3", str(strip)], capture_output=True, text=True, timeout=60)
            if done.returncode or not strip.is_file():
                raise HTTPException(400, "The clip's frames could not be taken")
            answer = {"found": ask_about(strip)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(answer))
        return answer

    @router.get("/api/layers/for")
    def latest(path: str) -> dict:
        """The newest layers made from a clip, so it opens again as it was left; {} when there are none."""

        clip = media(path)
        found = []
        for sheet in (home / "layerlab" / "live").glob("*/layers.json"):
            try:
                if Path(json.loads(sheet.read_text()).get("video") or "") == clip:
                    found.append(sheet)
            except (OSError, ValueError):
                continue
        return {"folder": relative(max(found, key=lambda p: p.stat().st_mtime).parent)} if found else {}

    @router.post("/api/layers/edits")
    def save_edits(body: dict) -> dict:
        """The browser's edits kept beside the layers, so the folder opens again as it was left."""

        folder = bundle_of(body.get("bundle"))
        edits = body.get("edits")
        if not isinstance(edits, dict):
            raise HTTPException(400, "edits is an object")
        text = json.dumps(edits)
        if len(text) > 8_000_000:
            raise HTTPException(400, "the edits are too large")
        (folder / "edits.json").write_text(text)
        return {"saved": True}

    @router.post("/api/layers/pin")
    def pin(body: dict) -> dict:
        """Four corners of a flat surface on one frame, followed through the clip (planar tracking)."""

        folder = bundle_of(body.get("bundle"))
        info = json.loads((folder / "layers.json").read_text())
        frame, corners = body.get("frame"), body.get("corners")
        if isinstance(frame, bool) or not isinstance(frame, int) or not 0 <= frame < info["frames"]:
            raise HTTPException(400, f"frame is 0 to {info['frames'] - 1}")
        if (not isinstance(corners, list) or len(corners) != 4
                or any(not isinstance(c, list) or len(c) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in c) for c in corners)):
            raise HTTPException(400, "corners is four [x, y] points")
        sys.path.insert(0, str(pack / "spark"))
        import layers_core as core

        W, H = info["size"]
        step = 2 if W > 1000 else 1
        frames = core.read_video(folder / "source.mp4", W, H)[:info["frames"], ::step, ::step]
        tracked = core.track_plane(frames, frame, [[x / step, y / step] for x, y in corners])
        return {"corners": [[[x * step, y * step] for x, y in quad] for quad in tracked]}

    def number(params: dict, key: str, default, kind=float):
        value = params.get(key, default)
        if isinstance(value, bool):
            raise HTTPException(400, f"{key} is a number")
        try:
            return kind(value)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{key} is a number")

    def build(kind: str, params: dict, job_id: str) -> tuple[list[str], dict, list[str]]:
        if kind not in KINDS:
            raise HTTPException(400, f"unknown job kind {kind}")
        python, script = str(prefix / "venv/bin/python"), str(pack / "spark/spark_layers.py")
        env = {"PREFIX": str(prefix), "SPARK_MODELS": str(models())}
        if kind == "layers":
            depth = params.get("depth", "mono")
            if depth not in DEPTHS:
                raise HTTPException(400, "depth is mono or off")
            why = missing(kind, depth)
            if why:
                raise HTTPException(400, why)
            clip = media(params.get("video"))
            words = words_of(params.get("words"))
            folder = home / "layerlab" / "live" / job_id  # not under renders/: the Library lists every video there
            command = [python, script, "find", "--video", str(clip), "--words", json.dumps(words), "--depth", depth, "-o", str(folder)]
            return command, env, [str(folder / "layers.json"), str(folder / "atlas.mp4")]
        if kind == "layers-pick":   # what one click or drawn line catches, shown on the picture before the clip is gone through
            why = missing("layers", "off")
            if why:
                raise HTTPException(400, why)
            clip = media(params.get("video"))
            folder = home / "layerlab" / "picks" / job_id
            command = [python, script, "pick", "--video", str(clip), "--pick", json.dumps(pick_of(params.get("pick"))), "-o", str(folder)]
            return command, env, [str(folder / "pick.png")]
        folder = bundle_of(params.get("bundle"))
        pictured = kind == "layers-clean" and params.get("method") == "picture"   # from one clean frame: no remover
        why = missing("layers" if pictured else kind)
        if why:
            raise HTTPException(400, why)
        if kind == "layers-clean":
            info = json.loads((folder / "layers.json").read_text())
            chosen = params.get("layers")
            if (not isinstance(chosen, list) or not chosen
                    or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(info["layers"]) for i in chosen)):
                raise HTTPException(400, "choose the layers to take out")
            if pictured:
                picks = ",".join(str(i) for i in sorted(set(chosen)))
                if params.get("step") == "frame":      # server.layers_fill runs the two steps, the picture editor between them
                    return [python, script, "fill-frame", "--bundle", str(folder), "--layers", picks], env, [str(folder / "fill-frame.png")]
                command = [python, script, "fill", "--bundle", str(folder), "--layers", picks]
                if params.get("picture"):
                    command += ["--picture", str(inside(str(params["picture"])))]
                return command, env, [str(folder / "atlas.mp4"), str(folder / "layers.json")]
            steps = number(params, "steps", 12, int)
            if not 4 <= steps <= 30:
                raise HTTPException(400, "passes is 4 to 30")
            command = [python, script, "clean", "--bundle", str(folder), "--layers", ",".join(str(i) for i in sorted(set(chosen))),
                       "--lora", str(lora_file("person-remover", comfy=True)), "--steps", str(steps),
                       "--seed", str(number(params, "seed", 904234, int))]
            return command, env, [str(folder / "atlas.mp4"), str(folder / "layers.json")]
        edits = params.get("edits")
        if not isinstance(edits, dict):
            raise HTTPException(400, "edits is an object")
        path = folder / f"edits-{job_id}.json"
        path.write_text(json.dumps(edits))
        try:  # the clip the layers were found in names the edited clip's readable folder (#257)
            source = json.loads((folder / "layers.json").read_text()).get("video")
        except (OSError, ValueError, AttributeError):
            source = None
        target = take_names.derived(home, job_id, "edit", source)
        command = [python, script, "render", "--bundle", str(folder), "--edits", str(path), "-o", str(target)]
        outputs = [str(target)]
        if params.get("resolve"):
            pack_zip = target.with_name(target.stem + "-resolve.zip")
            command += ["--resolve", str(pack_zip)]
            outputs.append(str(pack_zip))
        return command, env, outputs

    def title(kind: str, params: dict) -> str:
        if kind == "layers":
            words = ", ".join((w.get("word") if isinstance(w, dict) else str(w)) for w in (params.get("words") or [])[:3])
            name = Path(str(params.get("video") or "")).name
            return f"Layer Lab: {words} in {name}" if name else "Layer Lab"
        if kind == "layers-clean" and params.get("method") == "picture":
            return "Layer Lab: filled in behind what was moved"
        if kind == "layers-pick":
            return "Layer Lab: what the " + ("drawn line" if (params.get("pick") or {}).get("lasso") else "click") + " catches"
        return {"layers-clean": "Layer Lab: background drawn again", "layers-render": "Layer Lab: final"}[kind]

    def source_of(kind: str, params: dict) -> str | None:
        try:
            if kind in ("layers", "layers-pick"):
                return relative(inside(params["video"])) if params.get("video") else None
            folder = bundle_of(params.get("bundle"))
            info = json.loads((folder / "layers.json").read_text())
            return relative(Path(info["video"])) if info.get("video") else None
        except (HTTPException, KeyError, OSError, ValueError):
            return None

    def guess(kind: str, params: dict) -> int | None:
        try:
            if kind == "layers":
                short = size_of(inside(params["video"]))
                return band(short, FIND_S) + 15 * max(0, len(params.get("words") or []) - 2)
            if kind == "layers-pick":
                return PICK_S
            folder = bundle_of(params.get("bundle"))
            short = min(json.loads((folder / "layers.json").read_text())["size"])
            if kind == "layers-clean" and params.get("method") == "picture":
                return RECAST_EDIT_S + 3 * band(short, RENDER_S)     # the picture editor on one frame, then the plate and the atlas
            if kind == "layers-clean":
                frames = json.loads((folder / "layers.json").read_text())["frames"]
                return band(short, CLEAN_WINDOW_S) * (math.ceil((frames + 8) / 21) + 1)     # the windows and the clean first frame
            quick = band(short, RENDER_S) * (6 if kind == "layers-render" and params.get("resolve") else 1)
            info = json.loads((folder / "layers.json").read_text())
            frames = recast_frames(info)
            if params.get("instant") or not frames or not painted(info, params.get("edits") or {}):
                return quick
            return quick + RECAST_EDIT_S + (remake.estimate(frames, RECAST_SIZE) or 0)
        except (HTTPException, KeyError, OSError, ValueError, TypeError):
            return None

    build.bundle_of = bundle_of  # the bundle a final is drawn from, for a swatch's Remake (server.layers_recast)
    return router, build, title, source_of, guess
