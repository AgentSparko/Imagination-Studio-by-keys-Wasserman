"""Fix far faces, a Library action on a clip: one person's face, small in the frame and smeared, drawn again.

A video model draws a face from the few tokens its place in the frame gets. Far from the camera that is too few, and
the face comes out soft, melted, or different from frame to frame. The fix crops that person's face large in every
frame, has MiniMax H3 draw the crop again from a few words about them, and pastes the face alone back where it was:
whole while the face is small, fading out as the person comes close, so a close-up stays as the clip has it. The
camera, the motion, everything around the face and the clip's own sound stay.

The studio finds and follows the faces itself (spark/faces_core.py, OpenCV's YuNet detector) and says of each person
whether the fix has something to do: someone large in the frame all through, someone too small to follow, or someone
found in too few frames or turned away for most of the clip is named as such and not fixed. While a head is turned
away the face is left as it is: a redraw there would put a face on the back of a head. One person a job; a clip of up
to 60 s. A clip longer than 345 frames (MiniMax H3's longest) is fixed in overlapping parts in the same job and joined
into one clip (faces_core.parts): the memory check is for its longest part, and the time for all of them.

One job of the queue (kind ``faces``) runs spark/spark_faces.py on the studio's ComfyUI: the crop, the start from
real frames and the paste are ComfyUI-H3-FaceRefine's nodes (Carasibana, MIT), the fade by face size follows PixelAI
Labs' rule, and the weights are the MiniMax H3 files the studio already has (``ROUTES``: the first one installed).
Its result is a new clip in its own folder; the original is not changed. It runs on a DGX Spark or another NVIDIA GPU
(oneshot-setup-spark.sh --faces), not on a Mac.
"""

from __future__ import annotations

import base64
import os
import sys
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException

import windows_cuda  # noqa: E402  (the native Windows CUDA tier, beside this file)
import take_names  # noqa: E402  (a take's readable folder and file names)

KINDS = ("faces",)
TITLE = "Fix far faces"
CLIPS = (".mp4", ".mov", ".webm", ".mkv")
PICTURES = (".png", ".jpg", ".jpeg", ".webp")
FRAMES_MOST = 345  # MiniMax H3's longest clip: one part of the fix
STRENGTHS = {"light": 0.3, "normal": 0.4, "strong": 0.5}
STRENGTH = "normal"
# no word of eyes or of a face toward the camera: the redraw then draws one, whichever way the head is turned
WORDS = "A close view of a person's head, natural and detailed, with natural skin and hair. Realistic film look."
WORDS_MOST = 600
SEED = 0
NODES = "ComfyUI/custom_nodes/ComfyUI-H3-FaceRefine/nodes.py"  # under $PREFIX
DETECTOR = "Faces-Comfy/face_detection_yunet_2023mar.onnx"      # under $SPARK_MODELS
INSTALL = "bash oneshot-setup-spark.sh --faces"
INSTALL_CARD = "bash oneshot-setup-rtx-6000.sh --faces"
# The MiniMax H3 weights the redraw runs on, the first whose files are here: (name, transformer, few-pass adapter or
# None, passes, sampler, memory route). All are files other parts of the studio install; the fix downloads none.
# Compared on one clip (2026-12-13), the four gave the same face: the fastest is first, and the last is the video
# model every Spark install has, so the fix needs no weights of its own. A picture of the person is read by Ref2VA only.
ROUTES = (
    ("MiniMax H3 Ref2VA with its Turbo adapter", "MiniMax-H3-Comfy/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
     "MiniMax-H3-Comfy/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", 4, "er_sde", "bf16", True),
    ("FastH3", "FastH3-Comfy/diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
     None, 8, "er_sde", "int8", False),
)
WEIGHTS_INSTALL = "bash oneshot-setup-spark.sh"
PICTURE_INSTALL = "bash oneshot-setup-spark.sh --ref2va"
# Measured on a DGX Spark (GB10), 2026-12-13, clips of 124 frames at 864x480, the face crop on a canvas of 512: the
# whole job from a stopped ComfyUI, seconds (the weights loaded, the frames encoded, the passes, the paste).
SECONDS = {4: 106.0, 8: 132.0}
LOAD = 45.0
LICENCE = ("The redraw is ComfyUI-H3-FaceRefine by Carasibana (MIT); the fade by face size follows PixelAI Labs' H3 Face "
           "Fix (MIT); faces are found with OpenCV's YuNet (MIT). It runs on MiniMax H3 (MiniMax H3 Community License, "
           "not licensed for use in the EU, the UK, South Korea or the US). Label what you publish as AI-generated.")
ASK = ("This is one person from a film frame, enlarged; they are small and soft in the picture. In one sentence of at "
       "most 35 words, describe them for a painter as a close view: whether a man, a woman or a child and their rough "
       "age, their hair, a beard, glasses or a hat if any, what they wear at the neck and shoulders, and the light. "
       "Describe only what can be seen. Begin with: A close view of")


def attach(home: Path, pack: Path, spark: bool, inside, relative, media_seconds, room=None, look=None):
    """``room``: the memory a render has here (MB, or None), the server's held_room. ``look(picture, ask)``: the
    studio's vision model on one picture (captions.ask_model), or None where there is none."""

    router = APIRouter()
    prefix = Path(os.environ.get("PREFIX", Path.home() / ".local/opt/tensorfold-studio"))
    seen: dict = {}  # the faces of the clips looked at last, by the clip's path, size and time
    lock = threading.Lock()

    def models() -> Path:
        return Path(os.environ.get("SPARK_MODELS", Path.home() / "spark-studio-models"))

    def on_card() -> bool:
        try:
            import sparks
            return bool(sparks.card_face())
        except Exception:  # noqa: BLE001  (a machine without the Sparks module's needs is not a card)
            return False

    def install() -> str:
        return INSTALL_CARD if on_card() else INSTALL

    def route(picture: bool = False) -> tuple | None:
        """The weights the redraw runs on here; with a picture of the person, the first that reads one."""

        for one in ROUTES:
            if (models() / one[1]).is_file() and (one[2] is None or (models() / one[2]).is_file()) and (one[6] or not picture):
                return one
        return None

    def missing() -> str:
        """Why the fix cannot run here, or '' when it can."""

        if not spark:
            return "Fix far faces runs on an NVIDIA GPU (a DGX Spark, an RTX Pro 6000) with MiniMax H3, not on a Mac."
        if windows_cuda.active():
            return "Fix far faces is not on native Windows yet: it runs on a DGX Spark or another Linux machine with an NVIDIA GPU."
        if not (prefix / "venv/bin/python").exists() or not (prefix / "ComfyUI/main.py").is_file():
            return f"The studio's engine is not installed here: run `{install().rsplit(' ', 1)[0]}`."
        if not (prefix / NODES).is_file() or not (models() / DETECTOR).is_file():
            return f"Fix far faces is not installed: run `{install()}`."
        if route() is None:
            return f"The fix redraws with the studio's video model, which is not installed: run `{WEIGHTS_INSTALL}`."
        return ""

    def core():
        if str(pack / "spark") not in sys.path:
            sys.path.insert(0, str(pack / "spark"))
        import faces_core
        return faces_core

    def guard(frames: int, picture: bool = False) -> dict:
        import memory_guard  # spark/, on the server's path

        return memory_guard.faces_check(frames, (route(picture) or ROUTES[-1])[5], available_mb=room() if room else None)

    def clip_of(given) -> Path:
        if not given or not isinstance(given, str):
            raise HTTPException(400, "choose a clip from the Library first")
        path = inside(given)
        if not path.is_file() or path.suffix.lower() not in CLIPS:
            raise HTTPException(400, f"{given} is not a clip in the studio folder")
        return path

    def scan(clip: Path) -> dict:
        """The clip's faces, found and followed (kept for the clips looked at last: the panel, then the job, ask again)."""

        stat = clip.stat()
        key = (str(clip), stat.st_size, stat.st_mtime_ns)
        with lock:
            if key in seen:
                return seen[key]
        fc = core()
        try:
            # one frame past the longest clip the fix takes, so a longer one is known as such without reading it all
            found = fc.detect(clip, models() / DETECTOR, most=fc.longest(fc.rate(clip) or 60.0) + 1)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        tracks = fc.follow(found)
        out = {"found": found, "tracks": tracks, "people": fc.people(found, tracks)}
        with lock:
            seen[key] = out
            while len(seen) > 6:
                seen.pop(next(iter(seen)))
        return out

    def person_of(params: dict, scanned: dict) -> dict:
        """The person the job is for: ``person`` as a number of the panel's list (1 is the first), as a point on their
        face (``{"frame", "x", "y"}``), or none given: the first the fix can help. 400 with the reason otherwise."""

        folk, given = scanned["people"], params.get("person")
        if not folk:
            raise HTTPException(400, "No face was found in this clip.")
        if given in (None, ""):
            if not folk[0]["fix"]:
                raise HTTPException(400, "The fix has no one to help in this clip. " + folk[0]["why"])
            return folk[0]
        if isinstance(given, dict):
            try:
                number = core().nearest(scanned["found"], scanned["tracks"], int(given["frame"]), float(given["x"]), float(given["y"]))
            except (KeyError, TypeError, ValueError):
                raise HTTPException(400, "person is a number of the list, or a point on a face: frame, x and y") from None
            chosen = next((p for p in folk if p["id"] == number), None)
        elif isinstance(given, int) and not isinstance(given, bool):
            chosen = folk[given - 1] if 1 <= given <= len(folk) else None
        else:
            raise HTTPException(400, "person is a number of the list, or a point on a face: frame, x and y")
        if chosen is None:
            raise HTTPException(400, f"there is no such person in this clip: it has {len(folk)}")
        if not chosen["fix"]:
            raise HTTPException(400, chosen["why"])
        return chosen

    def too_long(found: dict) -> bool:
        return found["frames"] > core().longest(found.get("fps") or 0.0)

    def longer() -> str:
        return f"The fix takes a clip of up to {core().LONGEST:g} s: fix a shorter cut of this one."

    def parts(frames: int) -> list[tuple[int, int]]:
        """The parts a clip of ``frames`` is fixed in: one, whole, up to FRAMES_MOST."""

        return core().parts(frames, FRAMES_MOST)

    def settings(params: dict) -> dict:
        """The job's settings checked, with the defaults filled in; 400 with the reason for what cannot be done."""

        clip = clip_of(params.get("video"))
        scanned = scan(clip)
        frames = scanned["found"]["frames"]
        if too_long(scanned["found"]):
            raise HTTPException(400, longer())
        who = person_of(params, scanned)
        strength = params.get("strength", STRENGTH)
        if strength not in STRENGTHS:
            raise HTTPException(400, "the strength is light, normal or strong")
        words = params.get("words")
        if words in (None, ""):
            words = WORDS
        if not isinstance(words, str) or not words.strip() or len(words) > WORDS_MOST:
            raise HTTPException(400, f"the words about the person are at most {WORDS_MOST} characters")
        picture = None
        if params.get("picture"):
            picture = inside(str(params["picture"]))
            if not picture.is_file() or picture.suffix.lower() not in PICTURES:
                raise HTTPException(400, f"{params['picture']} is not a picture in the studio folder")
            if route(True) is None:
                raise HTTPException(400, f"A picture of the person is read by MiniMax H3 Ref2VA, which is not installed (`{PICTURE_INSTALL}`): fix the face without the picture.")
        seed = params.get("seed", SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
            raise HTTPException(400, "the seed is a whole number from 0")
        box = who["box"]
        return {"clip": clip, "frames": frames, "person": who, "at": (who["frame"], (box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                "strength": STRENGTHS[strength], "words": " ".join(words.split()), "picture": picture, "seed": seed}

    def build(kind: str, params: dict, job_id: str) -> tuple[list[str], dict, list[str]]:
        """(command, environment, output paths) for one fix; 400 with the reason when it cannot run."""

        if kind not in KINDS:
            raise HTTPException(400, f"unknown job kind {kind}")
        why = missing()
        if why:
            raise HTTPException(400, why)
        chosen = settings(params)
        # a clip in parts holds one part at a time: the longest is what has to fit
        found = guard(max(end - first for first, end in parts(chosen["frames"])), bool(chosen["picture"]))
        if not found["fits"]:
            raise HTTPException(400, found["reason"])
        _, unet, lora, passes, sampler, _, _ = route(bool(chosen["picture"]))
        fc = core()
        target = take_names.derived(home, job_id, "faces", chosen["clip"])
        work = home / "renders" / f".faces-{job_id}"
        words = ("The person of <Picture 1>. " if chosen["picture"] else "") + chosen["words"]
        command = [str(prefix / "venv/bin/python"), str(pack / "spark/spark_faces.py"), "--video", str(chosen["clip"]),
                   "--at", "{:d}:{:.1f}:{:.1f}".format(*chosen["at"]), "--strength", f"{chosen['strength']:g}",
                   "--detector", str(models() / DETECTOR), "--unet", str(models() / unet), "--steps", str(passes),
                   "--sampler", sampler, "--crop", f"{fc.CROP:g}", "--full", f"{fc.FULL:g}", "--none", f"{fc.NONE:g}",
                   "--seed", str(chosen["seed"]), "--work", str(work), "-o", str(target)]
        if lora:
            command += ["--lora", str(models() / lora)]
        if chosen["picture"]:
            command += ["--picture", str(chosen["picture"])]
        command.append("--words=" + words)  # one argument, whatever the text starts with
        env = {"PREFIX": str(prefix), "SPARK_MODELS": str(models())}
        return command, env, [str(target)]

    def estimate(frames: int) -> int:
        """Seconds for a clip of ``frames``: every part's, the weights loaded once (the model stays loaded between parts)."""

        passes = (route() or ROUTES[-1])[3]
        whole = SECONDS.get(passes, 130.0)
        return int(round(LOAD + sum((whole - LOAD) * max(22, end - first) / 124 for first, end in parts(frames))))

    def title(params: dict) -> str:
        name = Path(str(params.get("video") or "")).name
        return f"{TITLE}: {name}" if name else TITLE

    def source_of(params: dict) -> str | None:
        path = params.get("video")
        try:
            return relative(inside(path)) if path else None
        except HTTPException:
            return None

    def guess(params: dict) -> int | None:
        try:
            return estimate(scan(clip_of(params.get("video")))["found"]["frames"])
        except HTTPException:
            return None

    def pictures(clip: Path, scanned: dict) -> tuple[list[str], str]:
        """Each person as a small picture (their face on the frame where it is largest), and one frame of the clip with
        everyone outlined and numbered, as JPEG data URLs: nothing is written to the Library for a look."""

        import cv2

        folk, found = scanned["people"], scanned["found"]
        wanted = sorted({p["frame"] for p in folk})
        reader, frames, index = cv2.VideoCapture(str(clip)), {}, 0
        try:
            while wanted and index <= wanted[-1]:
                ok, frame = reader.read()
                if not ok:
                    break
                if index in wanted:
                    frames[index] = frame
                index += 1
        finally:
            reader.release()

        def data(image) -> str:
            ok, coded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return "data:image/jpeg;base64," + base64.b64encode(coded.tobytes()).decode("ascii") if ok else ""

        faces = []
        for who in folk:
            frame = frames.get(who["frame"])
            if frame is None:
                faces.append("")
                continue
            x0, y0, x1, y1 = who["box"]
            half = max(x1 - x0, y1 - y0) * 1.5
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            a, b = max(0, int(cx - half)), max(0, int(cy - half))
            crop = frame[b:min(frame.shape[0], int(cy + half)), a:min(frame.shape[1], int(cx + half))]
            faces.append(data(cv2.resize(crop, (192, 192), interpolation=cv2.INTER_CUBIC)) if crop.size else "")
        whole = ""
        if folk and frames.get(folk[0]["frame"]) is not None:
            at = folk[0]["frame"]
            by = 960 / max(1, frames[at].shape[1])
            shown = cv2.resize(frames[at], None, fx=by, fy=by, interpolation=cv2.INTER_AREA if by < 1 else cv2.INTER_CUBIC)
            for number, who in enumerate(folk, 1):
                track = scanned["tracks"][who["id"]]["at"]
                near = min(track, key=lambda f: abs(f - at))
                if abs(near - at) > 12:
                    continue  # not in the picture at that moment
                x0, y0, x1, y1 = (int(round(v * by)) for v in found["boxes"][near][track[near]])
                colour = (90, 220, 120) if who["fix"] else (170, 170, 170)
                cv2.rectangle(shown, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), colour, 2)
                cv2.putText(shown, str(number), (x0 - 3, max(16, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(shown, str(number), (x0 - 3, max(16, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
            whole = data(shown)
        return faces, whole

    @router.get("/api/faces")
    def state() -> dict:
        why = missing()
        one = route()
        return {"title": TITLE, "ready": not why, "why": why, "strengths": list(STRENGTHS), "strength": STRENGTH,
                "frames_most": FRAMES_MOST, "seconds_most": core().LONGEST, "words": WORDS, "words_most": WORDS_MOST, "seed": SEED,
                "runs_on": one[0] if one else None, "picture": route(True) is not None, "describe": look is not None, "licence": LICENCE}

    @router.post("/api/faces/people")
    def who(body: dict) -> dict:
        """The people of a clip, the one the fix helps most first, each with a picture and what the fix would do."""

        why = missing()
        if why:
            raise HTTPException(400, why)
        clip = clip_of(body.get("video"))
        scanned = scan(clip)
        found = scanned["found"]
        faces, whole = pictures(clip, scanned)
        folk = [{"number": n, "fix": p["fix"], "why": p["why"], "seen": p["seen"], "facing": p.get("facing"), "height": p["height"], "frame": p["frame"],
                 "x": round((p["box"][0] + p["box"][2]) / 2, 1), "y": round((p["box"][1] + p["box"][3]) / 2, 1), "picture": faces[n - 1]}
                for n, p in enumerate(scanned["people"], 1)]
        long = too_long(found)
        return {"video": relative(clip), "frames": found["frames"], "size": list(found["size"]), "people": folk, "picture": whole,
                "too_long": long, "parts": 0 if long else len(parts(found["frames"])), "seconds": None if long else estimate(found["frames"]),
                "note": (longer() if long else
                         "No face was found in this clip." if not folk else
                         "" if any(p["fix"] for p in folk) else "The fix has no one to help in this clip: each card says why.")}

    @router.post("/api/faces/describe")
    def describe(body: dict) -> dict:
        """A few words about one person, from the studio's vision model looking at their face: what the redraw draws from."""

        if look is None:
            raise HTTPException(400, "there is no vision model here to describe them: write the words yourself")
        clip = clip_of(body.get("video"))
        scanned = scan(clip)
        who = person_of({"person": body.get("person")}, scanned)
        import cv2
        import tempfile

        faces, _ = pictures(clip, {**scanned, "people": [who]})
        if not faces or not faces[0]:
            raise HTTPException(400, "their face could not be read from the clip")
        with tempfile.TemporaryDirectory(prefix="studio-face-") as scratch:
            picture = Path(scratch) / "face.jpg"
            picture.write_bytes(base64.b64decode(faces[0].split(",", 1)[1]))
            large = cv2.resize(cv2.imread(str(picture)), (512, 512), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(picture), large)
            try:
                said = look(picture, ASK)
            except Exception as error:  # noqa: BLE001  (the model is busy, or not loaded: said, and the words stay the user's)
                raise HTTPException(409, f"The vision model could not look right now ({error}). Write the words yourself.") from None
        words = " ".join(str(said or "").split()).strip().strip('"')
        if not words:
            raise HTTPException(409, "The vision model said nothing. Write the words yourself.")
        if not words.lower().startswith("a close view"):
            words = "A close view of " + words[0].lower() + words[1:]
        return {"words": (words.rstrip(".") + ". Natural, detailed face. Realistic film look.")[:WORDS_MOST]}

    build.settings = settings
    build.missing = missing
    build.guard = guard
    build.parts = parts
    build.scan = scan
    build.route = route
    build.weights = lambda picture=False: (route(picture) or ROUTES[-1])[5]  # the memory guard's name for the weights
    return router, build, title, source_of, guess
