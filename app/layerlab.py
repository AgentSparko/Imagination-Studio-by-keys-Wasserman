"""Layer Lab, a Library action on a clip: find a thing in a finished shot by naming it, make it a layer, then delete it
or drag it somewhere else, and the rest of the shot stays as it was.

The way of working and its engine are Josh Daws's Layer Lab (https://github.com/joshdaws/layer-lab, MIT; spark/layerlab).
Here a shot is a folder under <studio>/layerlab/ (its source at 24 fps, up to 14.3 s, the finds, the layers and the
edits), and each step is one job of the studio's queue (kind ``layerlab``, spark/spark_layerlab.py), so it never renders
beside another job and takes its place in the memory checks. A finished edit is also renders/<job>.mp4, in the Library.

The edit's prompt is written by Claude Code where it is signed in on this machine (the job sends it a few stills), and
by the studio's own writer (remake.prompt_for) where it is not. SAM 3.1, the picture model and Viggle Remake run here.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import time
import uuid
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

import remake  # noqa: E402  (the same render, spark/spark_remake.py, and its install and memory numbers)
import windows_cuda  # noqa: E402

KINDS = ("layerlab",)
TITLE = "Layer Lab"
OPS = ("find", "track", "delete", "move")
MOST_SECONDS = 14.3
FPS = 24
PICKS_MOST = 12
TEXT_MOST = 200
LABEL_MOST = 80
SCALE = (0.3, 2.5)
SAM = "Workflows-Comfy/checkpoints/sam3.1_multiplex_fp16.safetensors"
QWEN = "Qwen-Image-2.1-Comfy"
SHOT = re.compile(r"\d{4}-\d{6}-[0-9a-f]{4}\Z")
JOB = re.compile(r"[0-9A-Za-z_-]{1,48}\Z")
CREDIT = ("Layer Lab by Josh Daws (MIT). Tracking: SAM 3.1 (Meta). Rendering: Viggle Remake on MiniMax H3, whose licence "
          "does not cover use in the EU, the UK, South Korea or the US. Label what you publish as AI-generated.")


def valid_frames(count: int) -> int:
    """The frames of the render for a shot of ``count``: the model takes 17n + 5, and a shot is padded up to one of them."""

    return max(90, min(345, 5 + 17 * ((max(count, 90) - 5 + 16) // 17)))


def render_size(count: int) -> int:
    return 736 if valid_frames(count) <= 192 else 480


def claude_signed_in() -> bool:
    binary = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or str(Path.home() / ".local/bin/claude")
    return Path(binary).is_file() and (Path.home() / ".claude/.credentials.json").is_file()


def attach(home: Path, pack: Path, spark: bool, inside, relative, room=None):
    """``room``: the memory a render has here (MB, or None), the server's held_room."""

    router = APIRouter()
    prefix = Path(os.environ.get("PREFIX", Path.home() / ".local/opt/tensorfold-studio"))
    root = home / "layerlab"

    def models() -> Path:
        return Path(os.environ.get("SPARK_MODELS", Path.home() / "spark-studio-models"))

    def missing() -> str:
        """Why Layer Lab cannot run here, or '' when it can."""

        if not spark:
            return "Layer Lab runs on an NVIDIA GPU (a DGX Spark, an RTX Pro 6000) with MiniMax H3, not on a Mac."
        if windows_cuda.active():
            return "Layer Lab is not on native Windows yet: it runs on a DGX Spark or another Linux machine with an NVIDIA GPU."
        if not (prefix / "venv/bin/python").exists() or not (prefix / "ComfyUI/main.py").is_file():
            return "The studio's engine is not installed here."
        if not (prefix / "ComfyUI/comfy_extras/nodes_sam3.py").is_file() or not (models() / SAM).is_file():
            return "Layer Lab needs SAM 3.1: run `bash oneshot-setup-spark.sh --swap`."
        if not (prefix / remake.NODES).is_file() or not (models() / remake.INT8["edit"]).is_file():
            return f"Layer Lab needs Viggle Remake: run `{remake.INSTALL}`."
        if not (models() / QWEN).is_dir():
            return "Layer Lab needs the picture model: run `bash oneshot-setup-spark.sh --image-edit`."
        if importlib.util.find_spec("cv2") is None:
            return "Layer Lab needs OpenCV in the studio's Python environment."
        return ""

    def folder(shot) -> Path:
        if not isinstance(shot, str) or not SHOT.match(shot):
            raise HTTPException(400, "no such shot")
        path = root / shot
        if not (path / "meta.json").is_file():
            raise HTTPException(404, "no such shot")
        return path

    def read(path: Path) -> dict | None:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def part(value, what: str) -> str:
        if not isinstance(value, str) or not JOB.match(value):
            raise HTTPException(400, f"no such {what}")
        return value

    def words(value, most: int, what: str) -> str:
        said = " ".join(str(value or "").split())
        if not said:
            raise HTTPException(400, f"say {what}")
        return said[:most]

    def shots() -> list[dict]:
        found = [read(p) for p in root.glob("*/meta.json")] if root.is_dir() else []
        return sorted([m for m in found if m], key=lambda m: -m.get("created", 0))

    @router.get("/api/layerlab")
    def state() -> dict:
        why = missing()
        return {"title": TITLE, "ready": not why, "why": why, "writer": "Claude Code" if claude_signed_in() else "the studio", "credit": CREDIT}

    @router.get("/api/layerlab/shots")
    def listed() -> list[dict]:
        return shots()

    @router.post("/api/layerlab/shots")
    def make(body: dict) -> dict:
        """The shot of a clip of the studio's: the one already made from it, or a new one."""

        why = missing()
        if why:
            raise HTTPException(400, why)
        clip = inside(body.get("video") or "")
        if clip.suffix.lower() not in remake.CLIPS or not clip.is_file():
            raise HTTPException(400, "pick a video of the studio's")
        source = relative(clip)
        made = next((m for m in shots() if m.get("source") == source), None)
        if made:
            return made
        shot = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        work = root / shot
        (work / "objects").mkdir(parents=True)
        (work / "edits").mkdir()
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-r", str(FPS), "-t", str(MOST_SECONDS), "-c:v", "libx264", "-crf", "12",
                            "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/32)*32:trunc(ih/32)*32", "-c:a", "aac", "-movflags", "+faststart",
                            str(work / "source.mp4")], check=True, capture_output=True, text=True, timeout=300)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "source.mp4"), "-frames:v", "1", "-q:v", "2", str(work / "poster.jpg")],
                           check=True, capture_output=True, text=True, timeout=60)
            said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames",
                                   "-of", "json", str(work / "source.mp4")], check=True, capture_output=True, text=True, timeout=120)
            stream = json.loads(said.stdout)["streams"][0]
            meta = {"id": shot, "title": clip.stem, "source": source, "w": int(stream["width"]), "h": int(stream["height"]), "fps": FPS,
                    "n": int(stream["nb_read_frames"]), "created": time.time()}
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, f"{clip.name} could not be read as a video") from error
        (work / "meta.json").write_text(json.dumps(meta, indent=1))
        return meta

    @router.get("/api/layerlab/shots/{shot}")
    def one(shot: str) -> dict:
        path = folder(shot)
        meta = read(path / "meta.json") or {}
        hidden = set(meta.get("hidden") or [])
        objects = [read(p) for p in path.glob("objects/*/object.json")]
        edits = [read(p) for p in path.glob("edits/*/edit.json")]
        return {"meta": meta, "objects": sorted([o for o in objects if o and o.get("id") not in hidden], key=lambda o: o.get("created", 0)),
                "edits": sorted([e for e in edits if e and e.get("status") == "done" and e.get("id") not in hidden], key=lambda e: -e.get("created", 0))}

    @router.post("/api/layerlab/shots/{shot}/shown")
    def shown(shot: str, body: dict) -> dict:
        """Undo and Redo: the layers and edits listed are these ones. Nothing is deleted; the rest are only left off the list."""

        path = folder(shot)
        ids = body.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise HTTPException(400, "ids is a list")
        wanted = set(ids)
        every = [p.parent.name for p in path.glob("objects/*/object.json")] + [p.parent.name for p in path.glob("edits/*/edit.json")]
        meta = read(path / "meta.json") or {}
        meta["hidden"] = sorted(i for i in every if i not in wanted)
        (path / "meta.json").write_text(json.dumps(meta, indent=1))
        return one(shot)

    def build(kind: str, params: dict, job_id: str) -> tuple[list[str], dict, list[str]]:
        """(command, environment, output paths) for one step; 400 with the reason when it cannot run."""

        if kind not in KINDS:
            raise HTTPException(400, f"unknown job kind {kind}")
        why = missing()
        if why:
            raise HTTPException(400, why)
        op, path = params.get("op"), folder(params.get("shot"))
        if op not in OPS:
            raise HTTPException(400, "a Layer Lab step is find, track, delete or move")
        command = [str(prefix / "venv/bin/python"), str(pack / "spark/spark_layerlab.py"), op, "--shot", path.name, "--id", job_id]
        env = {"PREFIX": str(prefix), "SPARK_MODELS": str(models()), "LAYERLAB_HOME": str(root), "STUDIO_DIR": str(pack)}
        if op == "find":
            command.append("--text=" + words(params.get("text"), TEXT_MOST, "what to find"))
            return command, env, [str(path / "finds" / job_id / "find.json")]
        if op == "track":
            find = part(params.get("find"), "find")
            picks = params.get("picks")
            if not isinstance(picks, list) or not 1 <= len(picks) <= PICKS_MOST or not all(isinstance(p, int) and not isinstance(p, bool) and 0 <= p < PICKS_MOST for p in picks):
                raise HTTPException(400, "pick what belongs to the layer")
            if not (path / "finds" / find / "find.json").is_file():
                raise HTTPException(400, "no such find")
            if not all((path / "finds" / find / f"{pick}.npy").is_file() for pick in picks):
                raise HTTPException(400, "that find has fewer candidates than picked")
            command += ["--find", find, "--label=" + words(params.get("label"), LABEL_MOST, "what the layer is")]
            for pick in picks:
                command += ["--pick", str(pick)]
            return command, env, [str(path / "objects" / job_id / "object.json")]
        layer = part(params.get("layer"), "layer")
        if not (path / "objects" / layer / "object.json").is_file():
            raise HTTPException(400, "no such layer")
        count = int((read(path / "meta.json") or {}).get("n") or 0)
        import memory_guard  # spark/, on the server's path

        fits = memory_guard.remake_check(render_size(count), valid_frames(count), "int8", available_mb=room() if room else None)
        if not fits["fits"]:
            raise HTTPException(400, fits["reason"])
        try:
            dx, dy, scale, seed = float(params.get("dx") or 0), float(params.get("dy") or 0), float(params.get("scale") or 1), int(params.get("seed") or 0)
        except (TypeError, ValueError) as error:
            raise HTTPException(400, "a move is numbers") from error
        if not SCALE[0] <= scale <= SCALE[1] or abs(dx) > 8192 or abs(dy) > 8192 or seed < 0:
            raise HTTPException(400, "that move is out of range")
        target = home / "renders" / f"{job_id}.mp4"
        command += ["--layer", layer, f"--dx={dx:g}", f"--dy={dy:g}", f"--scale={scale:g}", "--seed", str(seed), "-o", str(target)]
        if params.get("shadow") is False:
            command.append("--no-shadow")
        if params.get("lock") is False:
            command.append("--no-lock")
        return command, env, [str(target)]

    def title(params: dict) -> str:
        op, said = params.get("op"), " ".join(str(params.get("text") or params.get("label") or "").split())[:60]
        return f"{TITLE}: {'find' if op == 'find' else 'layer' if op == 'track' else op} {said}".rstrip()

    def source_of(params: dict) -> str | None:
        try:
            return (read(folder(params.get("shot")) / "meta.json") or {}).get("source")
        except HTTPException:
            return None

    def measured(params: dict) -> tuple[int, int] | None:
        """(short edge, frames) of the render a step makes; None for find and track, which render nothing."""

        if params.get("op") not in ("delete", "move"):
            return None
        try:
            count = int((read(folder(params.get("shot")) / "meta.json") or {}).get("n") or 0)
        except HTTPException:
            return None
        return render_size(count), valid_frames(count)

    def guess(params: dict) -> int | None:
        if params.get("op") == "find":
            return 15
        size = measured(params)
        if size:
            return (remake.estimate(size[1], size[0]) or 0) + 120
        return 45 if params.get("op") == "track" else None

    def tidy(job: dict) -> None:
        """A cancelled or failed step leaves nothing half made in its shot."""

        shot = (job.get("params") or {}).get("shot")
        if isinstance(shot, str) and SHOT.match(shot) and JOB.match(job["id"]):
            for name in ("finds", "objects", "edits"):
                shutil.rmtree(root / shot / name / job["id"], ignore_errors=True)

    return router, build, title, source_of, guess, measured, tidy
