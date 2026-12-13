"""Remake, a Library action on a clip: Viggle Remake re-shoots a part of it on MiniMax H3. The camera, the motion, the
timing and the clip's own sound stay; what the painted pictures and the prompt say changes.

Two modes, one LoRA each:
- swap: whole-person replacement. The people of the part become other characters (an invented person, an animal, a
  mascot), as one to four painted pictures show them.
- edit: an object is removed or replaced, or the setting, the weather or the light changes, and the people stay.

A painted picture is a frame of the clip repainted to show the target (the Image room's edit makes one). With a pin
(the frame of the part it was painted from) it is also a keyframe the result passes through. The prompt is MiniMax H3's
six sections (subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape,
non_diegetic_music); ``prompt_for`` writes a plain one from a few words when none is given.

One job of the queue (kind ``remake``) runs spark/spark_remake.py on the studio's ComfyUI with Viggle's node pack.
Weights: ``int8`` (the default) is Viggle's merged int8 transformer for the mode, which carries its LoRA; ``bf16`` is
MiniMax H3's own fl2va transformer with the mode's LoRA beside it. A hub LoRA on the job needs bf16 (the int8 file
cannot take a second LoRA), so a job with one runs on bf16 by itself. Measured on a DGX Spark, the two make the same
clip (38.9 and 40.3 dB apart, swap and edit, 124 frames at 480) at the same speed; int8 needs half the memory.

Its result is renders/<job>.mp4. It runs on a DGX Spark or another NVIDIA GPU (oneshot-setup-spark.sh --remake), not on
a Mac. MiniMax H3 and Viggle's LoRAs and merged files: MiniMax H3 Community License; Viggle's node pack: Apache-2.0.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

import windows_cuda  # noqa: E402  (the native Windows CUDA tier, beside this file)
import take_names  # noqa: E402  (a take's readable folder and file names, issue #257)

KINDS = ("remake",)
TITLE = "Remake"
MODES = ("swap", "edit")
WEIGHTS = ("int8", "bf16")
SIZES = (480, 736, 768)  # the short edge: 832x480, 1280x736 (Viggle's own two), 1376x768 (the studio's Sharp)
SIZE = 480
FPS = 24
FRAMES = (90, 345)  # 17n + 5, n from 5 to 20: 3.75 to 14.4 s
PICTURES_MOST = 4
PROMPT_MOST = 12000
SEED = 0
PICTURES = (".png", ".jpg", ".jpeg", ".webp")
CLIPS = (".mp4", ".mov", ".webm", ".mkv")
# the files on a Spark, under $SPARK_MODELS
FOLDER = "Viggle-Remake-Comfy"
INT8 = {m: f"{FOLDER}/diffusion_models/viggle_remake_{m}_pruned_int8_convrot.safetensors" for m in MODES}
LORA = {m: f"{FOLDER}/loras/viggle_remake_{m}_comfyui.safetensors" for m in MODES}
BASE = "MiniMax-H3-Comfy/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"
NODES = "ComfyUI/custom_nodes/ComfyUI-Viggle-Remake/nodes.py"  # under $PREFIX
INSTALL = "bash oneshot-setup-spark.sh --remake"
INSTALL_CARD = "bash oneshot-setup-rtx-6000.sh --remake"
BASE_INSTALL = "bash oneshot-setup-spark.sh --h3-base"
# Measured on a DGX Spark (GB10), 2026-11-05, a part of 124 frames with two painted pictures pinned, int8: a pass of
# six (PASS) and the prompt, the pictures and the frames encoded and decoded (OVERHEAD), seconds. 480 through the app:
# 236 to 253 s a job; 736: 671 s (88 s a pass); 768 (1376x768): 727 to 760 s (97 to 103 s a pass), the first job
# after a start loading the weights (LOAD). bf16 took 7 % (480) to 11 % (768) longer (BF16). A part of other length
# takes (frames / 124) ** 1.25 of it (226 frames at 480: 66 to 70 s a pass against 32).
PASS = {480: 31.0, 736: 88.0, 768: 100.0}
OVERHEAD = {480: 50.0, 736: 130.0, 768: 130.0}
LOAD = 45.0
BF16 = 1.10
LICENCE = ("Powered by Viggle Remake (https://huggingface.co/Viggle/Viggle-Remake). Viggle Remake (Viggle AI): its LoRAs and merged int8 files are Model Derivatives of MiniMax H3 under the "
           "MiniMax H3 Community License, not licensed for use in the EU, the UK, South Korea or the US; its ComfyUI "
           "nodes: Apache-2.0. Recast only people who have agreed to it, and label what you publish as AI-generated.")


def frames_valid(frames: int) -> bool:
    return FRAMES[0] <= frames <= FRAMES[1] and (frames - 5) % 17 == 0


def frames_for(seconds: float) -> int:
    """The longest frame count the model takes (17n + 5, 90 to 345) that fits in ``seconds`` of clip."""

    n = int((max(0.0, float(seconds)) * FPS - 5) // 17)
    return max(FRAMES[0], min(FRAMES[1], 17 * n + 5))


def estimate(frames: int, size: int, weights: str = "int8", loaded: bool = True) -> int | None:
    """The seconds a remake takes on a DGX Spark, from the measured passes (above); None where none was measured."""

    if PASS.get(size) is None:
        return None
    share = (frames / 124) ** 1.25 * (BF16 if weights == "bf16" else 1.0)
    return int(round((OVERHEAD[size] + 6 * PASS[size]) * share + (0 if loaded else LOAD)))


def stamp(seconds: float) -> str:
    whole = max(0.0, seconds)
    return f"{int(whole // 60):02d}:{whole % 60:06.3f}"


def speech_of(clip: Path, start: float, frames: int, gap: float = 0.6) -> list[tuple[float, float, str]]:
    """What is said in the part, as lines (start, end, words) in seconds from the part's start: the Captions action's
    word transcriber (graphics.transcribe, cached beside the clip). Empty when nothing is said or no speech-to-text tool
    is here: the prompt is then written without lines."""

    try:
        import graphics  # beside this file: faster-whisper as the QA gate finds it

        words = graphics.transcribe(Path(clip))
    except Exception:  # noqa: BLE001 - no tool, no sound, an unreadable clip: the prompt goes without lines
        return []
    end = start + frames / FPS
    lines: list[list] = []
    for w in words:
        if w["end"] <= start or w["start"] >= end:
            continue
        at, to = max(0.0, w["start"] - start), min(end, w["end"]) - start
        if lines and at - lines[-1][1] <= gap:
            lines[-1][1], lines[-1][2] = to, lines[-1][2] + " " + w["word"]
        else:
            lines.append([at, to, w["word"]])
    return [(round(a, 3), round(b, 3), " ".join(s.split())) for a, b, s in lines if s.strip()]


DESCRIBE = ("These are six frames of one video clip, left to right, at {times} seconds. Say what the people in it do, in "
            "order, with the times: every movement (walking, a wave, pointing, turning, sitting), when they talk to the camera, and "
            "how the camera moves (a push-in, a pan). One plain paragraph of at most 80 words, nothing else.")


def describe_part(clip: Path, start: float, frames: int) -> str:
    """What happens in the part, from the Library's local vision model (captions.ask_model), as one paragraph with times.
    RuntimeError with the reason when no local vision model can be asked now."""

    import subprocess
    import tempfile

    import captions  # beside this file: the Library's local vision model, never a remote one

    times = [round(frames / FPS * i / 6, 1) for i in range(6)]
    with tempfile.TemporaryDirectory() as scratch:
        strip = Path(scratch) / "strip.jpg"
        picks = "+".join(f"eq(n\\,{int(t * FPS)})" for t in times)
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(clip), "-vf",
                               f"select={picks},scale=480:-2,tile=6x1", "-frames:v", "1", "-q:v", "3", str(strip)],
                              capture_output=True, text=True)
        if done.returncode or not strip.is_file():
            raise RuntimeError("the frames of the part could not be taken")
        try:
            said = captions.ask_model(strip, DESCRIBE.format(times=", ".join(f"{t:g}" for t in times)))
        except captions.Busy as error:
            raise RuntimeError(f"No local vision model can be asked now ({error}): say what happens yourself.") from None
    return " ".join(str(said or "").split())[:800]


def prompt_for(mode: str, frames: int, pictures: int, pins: list[int] | None, change: str, keep: str = "",
               speech: list[tuple[float, float, str]] | None = None, happens: str = "") -> str:
    """A plain six-section prompt for a part: what changes (``change``), what stays (``keep``), the pictures and their pins.

    Viggle's guide: write it as a description of the target video, not as an instruction, say in retention_analysis
    what changes, and describe each subject well enough to exclude everyone similar. This one is a starting point to
    edit: the detailed_description it writes has no timed events of the clip in it."""

    speech = speech or []
    # what happens in the part, in the person's own words or the vision model's (describe_part): Viggle follows the
    # detailed_description literally, so a wave or a turn it does not name is often left out (measured: a recast that
    # was told only "performs what the person does" walked in without the source's wave)
    happens = " ".join(str(happens or "").split()).rstrip(".")
    moves = ("every step, gesture, wave, turn and change of expression of the person in <Video 1>, with the same timing")
    said = " ".join(f'at {stamp(a)} {"<Subject 1>" if mode == "swap" else "the person"} says: "{s}"' for a, _, s in speech)
    change = " ".join(str(change or "").split()).rstrip(".")
    keep = " ".join(str(keep or "").split()).rstrip(".")
    end = stamp((frames - 1) / FPS)
    names = " and ".join(f"<Picture {i + 1}>" for i in range(pictures)) if pictures > 1 else "<Picture 1>"
    at = [f"at {stamp(p / FPS)} the frame matches <Picture {i + 1}>" for i, p in enumerate(pins or [])]
    if mode == "swap":
        lines = [
            "subject_definitions:",
            "<Video 1> is the source video for the editing task.",
            f"{names} {'are frames' if pictures > 1 else 'is a frame'} of the target video.",
            f"<Subject 1> is {change}, looking exactly as in {names}. They replace the person in <Video 1>.",
            "",
            "summary:",
            f"[video editing + character replacement] The target video is an edited version of <Video 1> in which the person "
            f"becomes <Subject 1>, looking exactly as in {names}. "
            + (f"{keep[0].upper() + keep[1:]} stay unchanged. " if keep else "Everything else in the frame is unchanged. ")
            + "The shots, the camera, the motion, the timing and the actions of <Video 1> are kept.",
            "",
            "retention_analysis:",
            "<Video 1> (source video editing): fully_preserved - the shots and cuts, the camera framing and movement, the "
            "location, the light, and the motion and timing of every action are copied frame for frame.",
            *[f"<Picture {i + 1}> (appears in [Shot 1]): reference - a frame of the target video. <Subject 1>'s look is taken from it."
              for i in range(pictures)],
            "<Subject 1> (appears in [Shot 1]): fully_preserved - their face, hair, body and clothes stay identical in every frame"
            + (", and they speak every line the person in <Video 1> speaks, their lips moving in time with the soundtrack." if speech else "."),
            "",
            "detailed_description:",
            "The target video keeps the look, the light and the camera of <Video 1>.",
            f"[Shot 1] From 00:00.000 to {end}, <Subject 1> performs {moves}, and the camera moves exactly as in <Video 1>"
            + ("; " + ", ".join(at) if at else "") + "."
            + (f" What happens: {happens}." if happens else "")
            + (f" <Subject 1> talks to the camera exactly as the person in <Video 1> does, the mouth opening and closing with every word: {said}." if said else ""),
            f"In every frame <Subject 1> looks exactly as in {names}; nothing of the person they replace shows at any moment. "
            "Only this figure changes, and everything else stays as in <Video 1>.",
        ]
    else:
        lines = [
            "subject_definitions:",
            "<Video 1> is the source video for the target video edit.",
            *[f"<Picture {i + 1}> is a frame of the target video, exactly as the target video shows it at that moment." if pins
              else f"<Picture {i + 1}> is a reference picture of the target video's look." for i in range(pictures)],
            f"<Subject 1> is the setting from <Video 1>, changed: {change}.",
            "",
            "summary:",
            f"[video editing] The target video is an edited version of <Video 1>: {change}, from the very first frame to the "
            "last, with exactly the same framing, motion and timing as <Video 1>."
            + (f" {keep[0].upper() + keep[1:]} stay exactly as in <Video 1>." if keep else ""),
            "",
            "retention_analysis:",
            "<Video 1> (source video editing): fully_preserved - the camera, every person and their motion, and the shape and "
            "position of everything the change does not touch are copied frame for frame.",
            *[(f"<Picture {i + 1}> (target keyframe): fully_preserved - the target video passes through this exact frame." if pins
               else f"<Picture {i + 1}> (reference): reference - the look of the change is taken from <Picture {i + 1}>.") for i in range(pictures)],
            f"<Subject 1> (appears in [Shot 1]): changed - {change}, in every frame and in every part of the frame, including the edges.",
            "",
            "detailed_description:",
            "The target video keeps the look and the camera of <Video 1>. No added captions, titles or logos.",
            f"[Shot 1] From 00:00.000 to {end}, the camera moves exactly as in <Video 1>, and from the very first frame {change}"
            + ("; " + ", ".join(at) if at else "") + f". Every person keeps {moves.replace('of the person in <Video 1>', 'they have in <Video 1>')}"
            + (f". What happens: {happens}" if happens else "")
            + (f"; the people speak exactly as in <Video 1>, {said}." if said else "."),
        ]
    voice = (" with the speech: " + " ".join(f'"{s}"' for _, _, s in speech)) if speech else ""
    lines += ["", "overall_soundscape:", f"The source soundtrack of <Video 1> continues throughout, unchanged{voice}.", "",
              "non_diegetic_music:", "N/A"]
    return "\n".join(lines)


def on_card() -> bool:
    try:
        import sparks

        return sparks.card_face()
    except Exception:  # noqa: BLE001 - no server to ask (a script, a test)
        return False


# What the picture model is told when it repaints a frame of the part (the page's Paint, and the one-press Remake):
# the frame keeps its framing and its pose, so the result can pass through it where it is pinned.
PAINT = {"swap": "Replace the person completely with {change}, in exactly the same pose, position and size in frame, at exactly the same camera distance "
                 "and framing (a close-up stays a close-up). Only one person in the picture. Everything else in the picture stays exactly as it is.",
         "edit": "Keep the picture exactly as it is, with exactly the same framing and camera distance and every person in the same pose, and change only this: {change}."}


def attach(home: Path, pack: Path, spark: bool, inside, relative, media_seconds, room=None, lora_resolve=None, lora_lead=None, queue=None, frame=None):
    """``media_seconds(path)``: (seconds, has sound) of a media file. ``room``: the memory a render has here (MB, or
    None), the server's held_room. ``lora_resolve(specs, target)`` and ``lora_lead(prompt, picked)``: the LoRA hub's
    (loras.py), the files to load and their trigger words put at the start of [Shot 1]."""

    router = APIRouter()
    prefix = Path(os.environ.get("PREFIX", Path.home() / ".local/opt/tensorfold-studio"))

    def models() -> Path:
        return Path(os.environ.get("SPARK_MODELS", Path.home() / "spark-studio-models"))

    def install() -> str:
        return INSTALL_CARD if on_card() else INSTALL

    def have(mode: str, weights: str) -> bool:
        if weights == "int8":
            return (models() / INT8[mode]).is_file()
        return (models() / BASE).is_file() and (models() / LORA[mode]).is_file()

    def missing(mode: str | None = None, weights: str | None = None) -> str:
        """Why a remake (of ``mode`` on ``weights``, or of any kind) cannot run here, or '' when it can."""

        if not spark:
            return "Remake runs on an NVIDIA GPU (a DGX Spark, an RTX Pro 6000) with MiniMax H3, not on a Mac."
        if windows_cuda.active():
            return "Remake is not on native Windows yet: it runs on a DGX Spark or another Linux machine with an NVIDIA GPU."
        if not (prefix / "venv/bin/python").exists() or not (prefix / "ComfyUI/main.py").is_file():
            return f"The studio's engine is not installed here: run `{install().rsplit(' ', 1)[0]}`."
        if not (prefix / NODES).is_file():
            return f"Viggle Remake is not installed: run `{install()}`."
        if mode is None:
            return "" if any(have(m, w) for m in MODES for w in WEIGHTS) else f"Viggle Remake's weights are not installed: run `{install()}`."
        if weights == "bf16" and not (models() / BASE).is_file():
            return f"bf16 needs MiniMax H3's own transformer (fl2va, 40 GB): run `{BASE_INSTALL}`."
        if not have(mode, weights):
            return f"Viggle Remake's {mode} {'int8 model' if weights == 'int8' else 'LoRA'} is not installed: run `{install()}`."
        return ""

    def guard(size: int, frames: int, weights: str) -> dict:
        import memory_guard  # spark/, on the server's path

        return memory_guard.remake_check(size, frames, weights, available_mb=room() if room else None)

    @router.get("/api/remake")
    def state() -> dict:
        why = missing()
        ready = {m: {w: not missing(m, w) for w in WEIGHTS} for m in MODES}
        return {"title": TITLE, "ready": not why, "why": why, "modes": list(MODES), "weights": list(WEIGHTS), "sizes": list(SIZES),
                "size": SIZE, "frames": list(FRAMES), "fps": FPS, "pictures_most": PICTURES_MOST, "seed": SEED, "have": ready,
                "bf16_why": missing("swap", "bf16") if spark else why,
                "estimates": {str(s): {str(n): estimate(n, s) for n in range(FRAMES[0], FRAMES[1] + 1, 17)} for s in SIZES},
                "bf16_factor": BF16,
                "licence": LICENCE}

    @router.post("/api/remake/prompt")
    def write_prompt(body: dict) -> dict:
        mode = body.get("mode") if body.get("mode") in MODES else "swap"
        frames = body.get("frames") if isinstance(body.get("frames"), int) and frames_valid(body["frames"]) else 124
        pictures = body.get("pictures") if isinstance(body.get("pictures"), int) and 1 <= body["pictures"] <= PICTURES_MOST else 1
        pins = body.get("pins") if isinstance(body.get("pins"), list) and all(isinstance(p, int) and not isinstance(p, bool) for p in body["pins"]) else None
        change = body.get("change")
        if not isinstance(change, str) or not change.strip():
            raise HTTPException(400, "say what the part becomes (swap: who; edit: what changes)")
        keep = body.get("keep") if isinstance(body.get("keep"), str) else ""
        happens = body.get("happens") if isinstance(body.get("happens"), str) else ""
        speech = []
        if body.get("video"):
            clip = media(body.get("video"), CLIPS, "a clip")
            start = body.get("start") if isinstance(body.get("start"), (int, float)) and not isinstance(body.get("start"), bool) else 0.0
            speech = speech_of(clip, max(0.0, float(start)), frames)
        return {"prompt": prompt_for(mode, frames, pictures, pins if pins and len(pins) == pictures else None, change[:600], keep[:400], speech,
                                     happens[:800]),
                "speech": [{"start": a, "end": b, "text": s} for a, b, s in speech]}

    @router.post("/api/remake/describe")
    def describe(body: dict) -> dict:
        """What happens in the part, with times, from the local vision model (captions.py): six frames of the part,
        left to right, and their times. 409 when no local vision model can be asked now; the person writes it then."""

        clip = media(body.get("video"), CLIPS, "a clip")
        start = body.get("start") if isinstance(body.get("start"), (int, float)) and not isinstance(body.get("start"), bool) else 0.0
        frames = body.get("frames") if isinstance(body.get("frames"), int) and frames_valid(body["frames"]) else 124
        try:
            return {"happens": describe_part(clip, max(0.0, float(start)), frames)}
        except RuntimeError as error:
            raise HTTPException(409, str(error))

    def media(given, suffixes: tuple, what: str) -> Path:
        if not given or not isinstance(given, str):
            raise HTTPException(400, f"choose {what} from the Library first")
        path = inside(given)
        if not path.is_file() or path.suffix.lower() not in suffixes:
            raise HTTPException(400, f"{given} is not {what} in the studio folder")
        return path

    def number(params: dict, key: str, default, kind=float):
        value = params.get(key)
        if value in (None, ""):
            return default
        if isinstance(value, bool):
            raise HTTPException(400, f"{key} is a number")
        try:
            got = kind(value)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(400, f"{key} is a number")
        if not math.isfinite(got):
            raise HTTPException(400, f"{key} is a number")
        return got

    def settings(params: dict) -> dict:
        """The job's settings checked, with the defaults filled in; 400 with the reason for what cannot be done."""

        mode = params.get("mode", "swap")
        if mode not in MODES:
            raise HTTPException(400, "the mode is swap or edit")
        clip = media(params.get("video"), CLIPS, "a clip")
        given = params.get("pictures")
        if not isinstance(given, list) or not 1 <= len(given) <= PICTURES_MOST:
            raise HTTPException(400, f"give one to {PICTURES_MOST} painted pictures")
        pictures = [media(p, PICTURES, "a picture") for p in given]
        start = number(params, "start", 0.0)
        if start < 0:
            raise HTTPException(400, "the part starts at 0 s or later")
        length, _ = media_seconds(str(clip))
        frames = number(params, "frames", None, int)
        if frames is None:
            if length is None:
                raise HTTPException(400, "give frames: the clip's length could not be read")
            if length - start < FRAMES[0] / FPS - 0.05:
                raise HTTPException(400, f"a remake needs at least {FRAMES[0] / FPS:g} s of clip from the start of the part")
            frames = frames_for(length - start)
        if not frames_valid(frames):
            raise HTTPException(400, f"frames is 17n + 5, from {FRAMES[0]} to {FRAMES[1]} ({FRAMES[0] / FPS:g} to {FRAMES[1] / FPS:g} s)")
        if length is not None and start + frames / FPS > length + 0.05:
            raise HTTPException(400, f"the clip is {length:.1f} s long: {frames} frames from {start:g} s run past its end")
        pins = params.get("pins")
        if pins in (None, [], ""):
            pins = []
        elif not isinstance(pins, list) or any(isinstance(p, bool) or not isinstance(p, int) for p in pins):
            raise HTTPException(400, "pins is a list of frame numbers")
        if pins and len(pins) != len(pictures):
            raise HTTPException(400, "give one pin per picture, in the same order, or none")
        if any(not 0 <= p < frames for p in pins):
            raise HTTPException(400, f"a pin is a frame of the part, 0 to {frames - 1}")
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            change = params.get("change")
            if not isinstance(change, str) or not change.strip():
                raise HTTPException(400, "write the prompt, or say what the part becomes (change)")
            prompt = prompt_for(mode, frames, len(pictures), pins or None, change[:600], str(params.get("keep") or "")[:400],
                                speech_of(clip, start, frames), str(params.get("happens") or "")[:800])
        if len(prompt) > PROMPT_MOST:
            raise HTTPException(400, f"the prompt is at most {PROMPT_MOST} characters")
        size = number(params, "size", SIZE, int)
        if size not in SIZES:
            raise HTTPException(400, "the size is 480, 736 or 768 (the short edge)")
        seed = number(params, "seed", SEED, int)
        if not 0 <= seed < 2 ** 32:
            raise HTTPException(400, "the seed is a whole number from 0")
        loras = []
        if params.get("loras"):
            if lora_resolve is None:
                raise HTTPException(400, "hub LoRAs are not available here")
            loras = lora_resolve(params["loras"], "video")
        weights = params.get("weights", "int8")
        if weights not in WEIGHTS:
            raise HTTPException(400, "weights is int8 or bf16")
        if loras:
            weights = "bf16"  # Viggle's int8 file has its LoRA merged in and takes no other
            if lora_lead is not None:
                prompt = lora_lead(prompt, loras)
        return {"mode": mode, "clip": clip, "pictures": pictures, "pins": pins, "start": round(start, 3), "frames": frames,
                "prompt": prompt.strip(), "size": size, "seed": seed, "weights": weights, "loras": loras}

    def build(kind: str, params: dict, job_id: str) -> tuple[list[str], dict, list[str]]:
        """(command, environment, output paths) for one remake; 400 with the reason when it cannot run."""

        if kind not in KINDS:
            raise HTTPException(400, f"unknown job kind {kind}")
        if not spark:
            raise HTTPException(400, missing())
        chosen = settings(params)
        why = missing(chosen["mode"], chosen["weights"])
        if why:
            raise HTTPException(400, why)
        found = guard(chosen["size"], chosen["frames"], chosen["weights"])
        if not found["fits"]:
            raise HTTPException(400, found["reason"])
        target = take_names.derived(home, job_id, "remake", chosen["clip"])  # its own readable folder (#257)
        work = home / "renders" / f".remake-{job_id}"
        command = [str(prefix / "venv/bin/python"), str(pack / "spark/spark_remake.py"), "--mode", chosen["mode"],
                   "--video", str(chosen["clip"]), "--start", f"{chosen['start']:g}", "--frames", str(chosen["frames"]),
                   "--size", str(chosen["size"]), "--seed", str(chosen["seed"]), "--weights", chosen["weights"],
                   "--work", str(work), "-o", str(target)]
        for picture in chosen["pictures"]:
            command += ["--picture", str(picture)]
        for pin in chosen["pins"]:
            command += ["--pin", str(pin)]
        for item in chosen["loras"]:
            command += ["--lora", f"{item['path']}:{item['strength']:g}"]
        command.append("--prompt=" + chosen["prompt"])  # one argument, whatever the text starts with
        if chosen["weights"] == "int8":
            command += ["--unet", str(models() / INT8[chosen["mode"]])]
        else:
            command += ["--unet", str(models() / BASE), "--remake-lora", str(models() / LORA[chosen["mode"]])]
        env = {"PREFIX": str(prefix), "SPARK_MODELS": str(models())}
        return command, env, [str(target)]

    def title(params: dict) -> str:
        name = Path(str(params.get("video") or "")).name
        mode = "recast" if params.get("mode", "swap") == "swap" else "edit"
        return f"{TITLE} ({mode}): {name}" if name else TITLE

    def source_of(params: dict) -> str | None:
        path = params.get("video")
        try:
            return relative(inside(path)) if path else None
        except HTTPException:
            return None

    def guess(params: dict) -> int | None:
        try:
            frames = int(params.get("frames") or 124)
            size = int(params.get("size") or SIZE)
            weights = "bf16" if params.get("loras") or params.get("weights") == "bf16" else "int8"
            return estimate(frames, size, weights) if frames_valid(frames) and size in SIZES else None
        except (TypeError, ValueError):
            return None

    @router.post("/api/remake/quick")
    def quick(body: dict) -> dict:
        """Remake in one press: the part's first frame is taken and repainted from the words (an Edit job), and the
        remake follows by itself with that picture pinned at frame 0 (``follow``). What cannot be remade is refused
        here, before anything is painted. Returns the Edit job; its ``next`` names the remake once it is queued."""

        if queue is None or frame is None:
            raise HTTPException(501, "Remake in one press is not available here")
        if not isinstance(body, dict):
            raise HTTPException(400, "the request is an object of the remake's settings")
        mode = body.get("mode", "swap")
        if mode not in MODES:
            raise HTTPException(400, "the mode is swap or edit")
        change = body.get("change")
        if not isinstance(change, str) or not change.strip():
            raise HTTPException(400, "say who the person becomes" if mode == "swap" else "say what changes")
        why = missing(mode, body.get("weights", "int8") if body.get("weights") in WEIGHTS else "int8")
        if why:
            raise HTTPException(400, why)
        clip = media(body.get("video"), CLIPS, "a clip")
        start = number(body, "start", 0.0)
        if start < 0:
            raise HTTPException(400, "the part starts at 0 s or later")
        want = {key: body[key] for key in ("video", "start", "frames", "size", "weights", "keep", "happens", "seed", "loras") if body.get(key) is not None}
        want.update(mode=mode, change=" ".join(change.split())[:600])
        # the frames that are painted: the part's first, or up to four moments of the clip (``moments``: [{at, change,
        # where}], or one ``at``), each the moment a note was drawn on, say. The remake passes through each at its frame.
        # ``where`` is the place in that frame; a moment's change is painted in the other moments' frames too (``paint``).
        given = body.get("moments") if body.get("moments") not in (None, "", []) else [{"at": body.get("at")}]
        if not isinstance(given, list) or not all(isinstance(m, dict) for m in given) or len(given) > PICTURES_MOST:
            raise HTTPException(400, f"moments is a list of one to {PICTURES_MOST} objects, each with at (seconds of the clip) and optionally change and where")
        # the part's last frame: a clip's length is rarely one the model takes (17n + 5 frames), so its last moments lie
        # past the part. A note written there is painted on the part's last frame, a fraction of a second earlier.
        whole = media_seconds(str(clip))[0]
        last = frames_for(whole - start) - 1 if whole and body.get("frames") is None else None  # a part of a chosen length keeps its own end
        moments = []
        for one in given:
            at = number(one, "at", start)
            pin = int(round((at - start) * FPS))
            if pin < 0:
                raise HTTPException(400, "a frame to paint is in the part: at is its start or later")
            if last is not None and last < pin <= last + 17 and at <= whole + 0.25:
                pin, at = last, start + last / FPS
            words = " ".join(str(one.get("change") or "").split())[:600] or want["change"]
            moments.append({"at": at, "pin": pin, "change": words, "where": " ".join(str(one.get("where") or "").split())[:200]})
        moments.sort(key=lambda m: m["pin"])
        if len({m["pin"] for m in moments}) != len(moments):
            raise HTTPException(400, "two moments are the same frame: give each its own time")
        first = frame({"path": relative(clip), "at": moments[0]["at"]})["path"]
        chosen = settings({**want, "pictures": [first] * len(moments), "pins": [m["pin"] for m in moments],
                           "prompt": "the remake's own, written when it follows"})
        found = guard(chosen["size"], chosen["frames"], chosen["weights"])
        if not found["fits"]:  # a size this machine has no memory for, said now with what fits, not after the frame is painted
            raise HTTPException(400, found["reason"])
        return paint(want, {"moments": moments, "made": []}, number(body, "seed", SEED, int), first)

    def paint(want: dict, plan: dict, seed: int, taken: str | None = None) -> dict:
        """The Edit job that paints the next moment of a one-press remake. In edit mode a frame is painted with its own
        moment's change, at its place, and with what the other moments change as well: between two pinned frames the
        remake follows them, so a sweater made blue in one frame and left green in the next turned green again
        (measured on a DGX Spark with two notes on one clip)."""

        moment = plan["moments"][len(plan["made"])]
        words = moment["change"].rstrip(". ") + (", " + moment["where"] if moment.get("where") else "")
        others = list(dict.fromkeys(m["change"].rstrip(". ") for m in plan["moments"] if m is not moment and m["change"] != moment["change"]))
        if want["mode"] == "edit" and others:
            words += ". Also, wherever this frame shows the same things: " + "; ".join(others)
        if taken is None:
            taken = frame({"path": want["video"], "at": moment["at"]})["path"]
        title = "Remake: paint the first frame" if not moment["pin"] else f"Remake: paint the frame at {moment['at']:g} s"
        return queue({"kind": "edit", "title": title, "params": {"image": taken, "prompt": PAINT[want["mode"]].format(change=words),
                                                               "seed": seed, "remake": want, "remake_plan": plan}})

    def follow(job: dict) -> None:
        """What follows a painted frame: called when an Edit job that carries ``remake`` is done. The next moment is
        painted, or with all of them painted the remake is queued, each picture pinned at its frame. Never fails that
        job: what went wrong is said in its log."""

        params = job.get("params") or {}
        want = params.get("remake")
        if queue is None or not isinstance(want, dict) or job.get("status") != "done" or not job.get("outputs"):
            return
        try:
            plan = params.get("remake_plan") or {"moments": [{"at": want.get("start") or 0, "pin": 0, "change": want.get("change")}], "made": []}
            made = list(plan["made"]) + [job["outputs"][0]]
            if len(made) < len(plan["moments"]):
                after = paint(want, {"moments": plan["moments"], "made": made}, int(params.get("seed") or SEED))
                job["next"] = after["id"]
                job["log"] = (job.get("log") or "") + f"[studio] the next frame is painted before the remake: {after['id']}\n"
                return
            after = queue({"kind": "remake", "params": {**want, "pictures": made, "pins": [m["pin"] for m in plan["moments"]]}})
            job["next"] = after["id"]
            where = "its first frame" if plan["moments"][-1]["pin"] == 0 else "its frame" if len(made) == 1 else "their frames"
            job["log"] = (job.get("log") or "") + (f"[studio] the remake follows with this picture pinned at {where}: {after['id']}\n" if len(made) == 1
                                                   else f"[studio] the remake follows with the {len(made)} pictures pinned at {where}: {after['id']}\n")
        except Exception as error:  # noqa: BLE001
            job["log"] = (job.get("log") or "") + f"[studio] the remake could not follow: {getattr(error, 'detail', error)}\n"

    build.follow = follow
    build.settings = settings  # a remake's settings checked without building it (revise.py: Restyle and Fix through Remake)
    build.guard = guard
    build.missing = missing  # why Remake cannot run here, for a Layer Lab swatch's final (layers.py, RECAST)
    return router, build, title, source_of, guess
