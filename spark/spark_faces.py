#!/usr/bin/env python3
"""Fix one person's far face in a clip, on the studio's ComfyUI (app/faces.py).

The person is the one whose face is nearest ``--at FRAME:X:Y`` (the studio finds and follows the faces itself,
spark/faces_core.py). Their face is cropped large in every frame, MiniMax H3 redraws the crop from ``--words`` (and
``--picture``, a picture of who they are, when one is given) at ``--strength``, and the redrawn face alone is pasted
back: whole while the face is small in the frame, fading out as it comes close, so a close-up stays as it was. The
clip's own sound is what the mouth is drawn to, and it is copied into the result untouched.

A clip longer than one redraw takes (345 frames) is redrawn in parts of 17n + 5 frames that overlap
(faces_core.parts), one after another in this one job, the model loaded once. Each part is cut from the clip
losslessly, and a part where the person has no face to fix (not in the picture, turned away or close all through) is
only copied through the same save. Where two parts share frames the next is crossfaded in, and the frames of all the
parts are encoded once, as a whole clip is.

The crop, the redraw's start from real frames and the paste are ComfyUI-H3-FaceRefine's nodes (Carasibana, MIT); the
pick, the fade and the held sound are the studio's (spark/studio_faces).

Prints ``[tensorfold] stage i/n ...`` and ``[tensorfold] step i/n`` for the job card, and a JSON line at the end.
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

FRAMES_MOST = 345  # MiniMax H3's longest clip (17n + 5)
VAE_FP16 = "minimax_h3_video_vae_fp16.safetensors"  # the redraw starts from encoded frames: the finer encoder where it is installed
NODES = ("H3FaceTrackCrop", "H3InjectVideoLatent", "H3PerFrameDenoise", "H3FaceStitch", "StudioFacePick", "StudioFaceFade",
         "StudioFaceSound", "MiniMaxH3ReferenceToVideo", "LoadVideo", "GetVideoComponents", "CreateVideo", "SaveVideo",
         "SamplerCustomAdvanced", "BasicGuider", "BasicScheduler", "KSamplerSelect")
SAMPLER = "8"  # the node whose passes are the job card's steps
SAVED = "21"
# the saved parts are joined in 10-bit 4:2:2 samples, as ProRes keeps them: the pixels the fix leaves alone keep their depth
JOIN = "yuv422p10le"
# the one encode of the fixed frames: H.264 at a quality the eye cannot tell from them
VIDEO = ["-map", "0:v:0", "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
COPY = ["-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart"]


def say(text: str) -> None:
    print("[tensorfold] " + text, flush=True)


def tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        sys.exit(f"{name} is not installed on this machine (sudo apt install ffmpeg)")
    return found


def probe(path: Path) -> dict:
    done = subprocess.run([tool("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,width,height,avg_frame_rate:format=duration",
                           "-of", "json", str(path)], capture_output=True, text=True)
    try:
        data = json.loads(done.stdout or "{}")
        video = next(s for s in data.get("streams", []) if s.get("codec_type") == "video")
        over, under = (video.get("avg_frame_rate") or "24/1").split("/")
        return {"width": int(video["width"]), "height": int(video["height"]), "seconds": float(data["format"]["duration"]),
                "fps": float(over) / float(under or 1) or 24.0, "rate": f"{over}/{under or 1}" if float(over) else "24/1",
                "sound": any(s.get("codec_type") == "audio" for s in data.get("streams", []))}
    except (StopIteration, KeyError, TypeError, ValueError, ZeroDivisionError):
        sys.exit(f"{path.name} could not be read as a video")


def input_root() -> Path:
    return Path(os.environ.get("SPARK_COMFY_INPUT") or sg.PREFIX / "ComfyUI" / "input")


def put(path: Path) -> str:
    """A file the server reads, linked into its input folder (a clip can be larger than its upload takes)."""

    name = f"studio_{uuid.uuid4().hex[:10]}{Path(path).suffix.lower()}"
    input_root().mkdir(parents=True, exist_ok=True)
    try:
        os.link(Path(path).resolve(), input_root() / name)
    except OSError:
        shutil.copy(path, input_root() / name)
    sg.UPLOADED.append(name)
    return name


def vae_name() -> str:
    try:
        names = sg.call("/object_info/VAELoader")["VAELoader"]["input"]["required"]["vae_name"][0]
    except (OSError, KeyError, ValueError):
        return sg.H3_VAE
    return VAE_FP16 if VAE_FP16 in names else sg.H3_VAE


def graph(args, clip: str, pick: dict, unet: str, lora: str | None, picture: str | None, vae: str, sound: bool, fps: float,
          turned: list | None = None) -> dict:
    """The redraw: the person's crops, encoded as where MiniMax H3 starts from, drawn again and pasted back."""

    model = ["1", 0]
    w = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": sg.H3_TEXT, "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": sg.H3_AUDIO_VAE}},
        "10": {"class_type": "LoadVideo", "inputs": {"file": clip}},
        "11": {"class_type": "GetVideoComponents", "inputs": {"video": ["10", 0]}},
        "12": {"class_type": "StudioFacePick", "inputs": {"pick": json.dumps(pick, separators=(",", ":"))}},
        # the tracker: the studio's boxes (face_pick), so its own detector is never loaded; the crop is three face
        # heights wide on a canvas of up to 768, its place and size smoothed so the pasted face does not shake
        "13": {"class_type": "H3FaceTrackCrop", "inputs": {
            "images": ["11", 0], "face_pick": ["12", 0], "detector": args.detector_name, "confidence": 0.35, "crop_factor": args.crop,
            "canvas_width": 768, "canvas_height": 768, "canvas_mode": "auto_capped_768", "smooth_window": 21,
            "size_smooth_window": 51, "smooth_method": "gaussian", "size_mode": "per_frame", "identity_track": False,
            "identity_threshold": 0.28, "select": "largest_face", "fallback_detector": "none", "fallback_head_frac": 0.5,
            "select_index": 0, "identity_model": "clip_vision", "cut_detection": "none", "cut_threshold": 3.0,
            "absent_shots": "off", "X": 0, "Y": 0, "frame_index": 0}},
        "14": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["3", 0], "vae": ["4", 0], "audio_vae": ["5", 0], "prompt": args.words, "width": ["13", 4], "height": ["13", 5],
            "length": ["13", 6], "ref_image_size": "match"}},
        "15": {"class_type": "H3InjectVideoLatent", "inputs": {"av_latent": ["14", 1], "images": ["13", 0], "vae": ["4", 0]}},
        "16": {"class_type": "StudioFaceSound", "inputs": {"av_latent": ["15", 0], "audio_vae": ["5", 0]}},
        "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": args.sampler}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": args.seed}},
        "18": {"class_type": "VAEDecode", "inputs": {"samples": [SAMPLER, 0], "vae": ["4", 0]}},
        # the paste fades out as the face grows, and where the head is turned away (``turned``, a number a frame)
        "19": {"class_type": "StudioFaceFade", "inputs": {"transform": ["13", 1], "full_below": args.full, "none_above": args.none,
                                                          "crop_factor": args.crop,
                                                          "scale": json.dumps([round(float(v), 3) for v in turned]) if turned else ""}},
        "20": {"class_type": "H3FaceStitch", "inputs": {
            "base_images": ["11", 0], "refined_crops": ["18", 0], "transform": ["19", 0], "paste_region": "face_only",
            "mask_dilation": 24, "feather": 24, "colour_match": 1.0, "blend": 1.0, "undetected_frames": "fade_out",
            "feather_scales_with_crop": False}},
        "22": {"class_type": "CreateVideo", "inputs": {"images": ["20", 0], "fps": float(fps)}},
        # saved as ProRes and encoded once, below: the frames the fix leaves alone lose nothing that can be seen
        SAVED: {"class_type": "SaveVideo", "inputs": {"video": ["22", 0], "filename_prefix": f"studio/faces_{uuid.uuid4().hex[:8]}",
                                                     "format": "mov", "codec": "prores"}},
        "23": {"class_type": "PreviewAny", "inputs": {"source": ["13", 3]}},
    }
    if sound:
        w["16"]["inputs"]["audio"] = ["11", 1]
    if lora:
        w["2"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["2", 0]
    if picture:
        w["30"] = {"class_type": "LoadImage", "inputs": {"image": picture}}
        w["14"]["inputs"]["ref_images.ref_image_0"] = ["30", 0]
    # a small face is redrawn at the strength asked, a larger one more gently (it has detail of its own to keep)
    w["17"] = {"class_type": "H3PerFrameDenoise", "inputs": {
        "model": model, "av_latent": ["16", 0], "transform": ["13", 1], "denoise_multiplier_small_face": 1.0,
        "denoise_multiplier_large_face": 0.35, "scale_mode": "absolute_px", "face_px_small": 30.0, "face_px_large": 120.0,
        "gamma": 1.0, "smooth_frames": 9}}
    w["9"] = {"class_type": "BasicGuider", "inputs": {"model": ["17", 2], "conditioning": ["14", 0]}}
    w["24"] = {"class_type": "BasicScheduler", "inputs": {"model": ["17", 2], "scheduler": "simple", "steps": args.steps, "denoise": args.strength}}
    w[SAMPLER] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["9", 0], "sampler": ["6", 0],
                                                                    "sigmas": ["24", 0], "latent_image": ["17", 0]}}
    return w


def plain(clip: str, fps: float) -> dict:
    """A part with nothing to fix: its frames read and saved as a redrawn part's are, so it meets its neighbours in
    the same colours."""

    return {"10": {"class_type": "LoadVideo", "inputs": {"file": clip}},
            "11": {"class_type": "GetVideoComponents", "inputs": {"video": ["10", 0]}},
            "22": {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "fps": float(fps)}},
            SAVED: {"class_type": "SaveVideo", "inputs": {"video": ["22", 0], "filename_prefix": f"studio/faces_{uuid.uuid4().hex[:8]}",
                                                         "format": "mov", "codec": "prores"}}}


def run_graph(workflow: dict) -> str:
    import urllib.error

    try:
        return asyncio.run(sg.run(workflow, SAMPLER))
    except urllib.error.HTTPError as error:  # the server refused the workflow: its own words say which node and why
        try:
            said = json.loads(error.read() or b"{}")
            nodes = [f"{workflow.get(n, {}).get('class_type', n)}: " + "; ".join(e.get("details") or e.get("message", "") for e in v.get("errors", []))
                     for n, v in (said.get("node_errors") or {}).items()]
            detail = "; ".join(nodes) or (said.get("error") or {}).get("message", "")
        except (ValueError, AttributeError):
            detail = ""
        sys.exit(f"ComfyUI refused the workflow ({error.code}): {detail or error.reason}")
    except KeyboardInterrupt:
        sg.call("/interrupt", {})
        raise


def saved(prompt_id: str) -> tuple[dict, str]:
    record = sg.history_of(prompt_id)
    if record["status"].get("status_str") != "success":
        errors = [m[1] for m in record["status"].get("messages", []) if m[0] == "execution_error"]
        detail = errors[0].get("exception_message", "").strip() if errors else json.dumps(record["status"])[:600]
        sys.exit(f"ComfyUI failed: {detail} (log: {sg.side('log')})")
    outputs = record.get("outputs", {})
    out = outputs.get(SAVED) or {}
    items = [i for key in ("images", "videos", "gifs") for i in out.get(key) or [] if isinstance(i, dict) and i.get("filename")]
    if not items:
        sys.exit("ComfyUI saved no video")
    report = " ".join(str(t) for t in (outputs.get("23") or {}).get("text") or [])
    return items[0], report


def with_sound(picture: Path, source: Path, target: Path, sound: bool, encode: bool = True) -> None:
    """The fixed frames encoded once (H.264 at a quality the eye cannot tell from the frames), with the clip's own
    sound copied in, not encoded again. ``encode=False``: the frames are that encode already, and are copied."""

    video = VIDEO if encode else COPY
    head = [tool("ffmpeg"), "-v", "error", "-y", "-i", str(picture)]
    if not sound:
        done = subprocess.run([*head, *video, "-an", str(target)], capture_output=True, text=True)
    else:
        done = subprocess.run([*head, "-i", str(source), *video, "-map", "1:a:0", "-c:a", "copy", "-shortest", str(target)], capture_output=True, text=True)
        if done.returncode:  # a sound stream MP4 cannot carry as it is: encoded once, rather than lost
            done = subprocess.run([*head, "-i", str(source), *video, "-map", "1:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest", str(target)],
                                  capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"ffmpeg could not save the fixed clip: {done.stderr.strip()[-300:]}")
    picture.unlink(missing_ok=True)


def cut(source: Path, first: int, end: int, fps: float, target: Path, sound: bool) -> None:
    """Frames first..end (end not included) of the clip as a file of their own for one part's redraw: the picture
    kept losslessly (H.264 at qp 0, in the clip's own pixel format) and the sound of those frames with it as PCM."""

    command = [tool("ffmpeg"), "-v", "error", "-y", "-i", str(source), "-map", "0:v:0",
               "-vf", f"trim=start_frame={first}:end_frame={end},setpts=PTS-STARTPTS", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast"]
    if sound:
        command += ["-map", "0:a:0", "-af", f"atrim=start={first / fps:.6f}:end={end / fps:.6f},asetpts=PTS-STARTPTS", "-c:a", "pcm_s16le"]
    else:
        command += ["-an"]
    done = subprocess.run([*command, str(target)], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"ffmpeg could not cut frames {first} to {end - 1} of the clip: {done.stderr.strip()[-300:]}")


def frame_bytes(width: int, height: int) -> int:
    """The size of one frame in JOIN's samples: two bytes each, full-size light and half-width colour."""

    return 2 * (width * height + 2 * ((width + 1) // 2) * height)


def mixed(frames: list[tuple[bytes, float]]) -> bytes:
    """One frame made of the same frame of two parts, each at its share. A frame of one part alone is kept as it is."""

    if len(frames) == 1:
        return frames[0][0]
    import numpy as np

    total = sum(np.frombuffer(data, dtype="<u2").astype(np.float32) * share for data, share in frames)
    return np.clip(np.rint(total), 0, 65535).astype("<u2").tobytes()


def colours(path: Path) -> list[str]:
    """How a saved part says its colours are to be read (matrix, primaries, curve, range), as ffmpeg options: frames sent
    through a pipe lose that, and a clip without it is shown with the wrong matrix at small sizes."""

    done = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=color_space,color_primaries,color_transfer,color_range", "-of", "json", str(path)],
                          capture_output=True, text=True)
    try:
        video = json.loads(done.stdout or "{}")["streams"][0]
    except (KeyError, IndexError, TypeError, ValueError):
        video = {}
    said = []
    for option, key in (("-colorspace", "color_space"), ("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer"),
                        ("-color_range", "color_range")):
        value = video.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-z0-9_-]{2,24}", value) and value not in ("unknown", "unspecified"):
            said += [option, value]
    return said


def join(pieces: list[Path], plan: list[tuple[int, int]], info: dict, target: Path, log: Path) -> int:
    """The parts' saved frames as one clip, encoded once (VIDEO): each frame taken from the part that has it, or
    crossfaded from one to the next where two share it (faces_core.weave). Returns the frames written."""

    size = frame_bytes(info["width"], info["height"])
    readers: dict = {}
    written = 0
    with open(log, "w") as said:
        read_as = colours(pieces[0])
        encoder = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", JOIN, *read_as,
                                    "-s", f"{info['width']}x{info['height']}", "-r", info["rate"], "-i", "-", *VIDEO, *read_as, str(target)],
                                   stdin=subprocess.PIPE, stderr=said)
        try:
            for frame, sources in enumerate(faces_core.weave(plan)):
                here = []
                for index, share in sources:
                    if index not in readers:
                        readers[index] = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-i", str(pieces[index]), "-map", "0:v:0",
                                                           "-f", "rawvideo", "-pix_fmt", JOIN, "-"],
                                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    data = readers[index].stdout.read(size)
                    if len(data) == size:
                        here.append((data, share))
                    if frame == plan[index][1] - 1:  # the part's last frame: its reader is done
                        done = readers.pop(index)
                        done.stdout.close()
                        done.wait()
                if not here:
                    if frame >= plan[-1][0]:
                        break  # the last part came back a frame or two short: the clip ends with it
                    sys.exit(f"the fixed part {sources[0][0] + 1} came back with fewer frames than it was given")
                if len(here) < len(sources):  # one side of a crossfade is missing: the other is the frame
                    here = [(here[0][0], 1.0)]
                encoder.stdin.write(mixed(here))
                written += 1
        except BrokenPipeError:
            pass  # the encoder stopped: its own words are in the log
        finally:
            for reader in readers.values():
                reader.stdout.close()
                reader.kill()
                reader.wait()
            try:
                encoder.stdin.close()
            except BrokenPipeError:
                pass
            encoder.wait()
    if encoder.returncode:
        sys.exit(f"ffmpeg could not save the fixed clip: {log.read_text().strip()[-300:]}")
    return written


def prepare(args, found: dict, seen: int, shown: int) -> tuple:
    """ComfyUI started for this transformer and checked for every node and file the redraw needs: (unet, lora,
    picture, vae)."""

    # one kind per transformer, as Remake does: two of these files held at once leave no room for the render
    sg.ensure_server(f"faces-{Path(args.unet).stem}")
    have = sg.call("/object_info")
    lacking = [n for n in NODES if n not in have]
    if lacking:
        sys.exit(f"this ComfyUI has no {', '.join(lacking)} node: run `bash oneshot-setup-spark.sh --faces` and restart it (bash spark/comfy.sh stop)")
    # the tracker's own detector is a required choice it never loads here (the studio's boxes come with face_pick):
    # whatever name its list holds satisfies it
    spec = have["H3FaceTrackCrop"]["input"]["required"]["detector"]
    names = spec[0] if isinstance(spec[0], list) else (spec[1] or {}).get("options") or []
    args.detector_name = names[0] if names else "face_yolov8m.pt"
    unet = Path(args.unet).name
    if not sg.installed("unet", unet):
        sys.exit(f"ComfyUI does not list {unet}: bash spark/comfy.sh stop, then try again")
    lora = sg.hub_loras([f"{args.lora}:1"])[0][0] if args.lora else None
    if lora and not sg.installed("lora", lora):
        sys.exit(f"ComfyUI does not list the adapter {lora}")
    picture = sg.upload(args.picture) if args.picture else None
    say(f"engine: cuda (ComfyUI, MiniMax H3 {Path(args.unet).stem}{', few-pass adapter' if lora else ''}), "
        f"{args.steps} passes of {args.sampler} at strength {args.strength:g}, {found['frames']} frames, "
        f"the person found in {seen} of them, their face toward the camera in {shown}")
    return unet, lora, picture, vae_name()


def fetched(item: dict, target: Path) -> None:
    """A saved video taken out of ComfyUI's output folder."""

    sg.fetch(item, target)
    root = Path(os.environ.get("SPARK_COMFY_OUTPUT") or sg.PREFIX / "ComfyUI" / "output")
    (root / item.get("subfolder", "") / item["filename"]).unlink(missing_ok=True)


def many(args, info: dict, found: dict, track: dict, turned: list, plan: list, seen: int, shown: int, work: Path,
         target: Path, started: float, took: dict) -> None:
    """A clip longer than one redraw takes, fixed part by part in this one job and joined into one clip."""

    count, total = len(plan), len(plan) + 2
    why = [faces_core.needed(found, track, turned, first, end, args.full, args.none) for first, end in plan]
    # the parts to redraw first, one after another, so the model stays loaded between them; the parts to copy after
    order = [i for i in range(count) if not why[i]] + [i for i in range(count) if why[i]]
    pieces, reports, ready, since = [None] * count, [], None, time.time()
    for stage, index in enumerate(order, 2):
        first, end = plan[index]
        say(f"stage {stage}/{total} " + (f"redrawing the face, part {index + 1} of {count}" if not why[index] else
                                         f"copying part {index + 1} of {count} as it is: {why[index]}"))
        if ready is None:
            ready = prepare(args, found, seen, shown)
        unet, lora, picture, vae = ready
        part = work / f"part{index + 1}.mov"
        cut(Path(args.video), first, end, info["fps"], part, info["sound"])
        name = put(part)
        if why[index]:
            workflow = plain(name, info["fps"])
        else:
            frames, mine = faces_core.within(found, track, first, end)
            workflow = graph(args, name, faces_core.pick(frames, mine), unet, lora, picture, vae, info["sound"], info["fps"], turned[first:end])
        item, report = saved(run_graph(workflow))
        if report:
            reports.append(f"part {index + 1}: {report}")
        pieces[index] = work / f"fixed{index + 1}.mov"
        fetched(item, pieces[index])
        part.unlink(missing_ok=True)  # a lossless part is large: gone as soon as it is redrawn
        (input_root() / name).unlink(missing_ok=True)
    took["redrawing"] = round(time.time() - since, 1)

    say(f"stage {total}/{total} saving the clip")
    since = time.time()
    target.parent.mkdir(parents=True, exist_ok=True)
    silent = work / "joined.mp4"
    frames = join(pieces, plan, info, silent if info["sound"] else target, work / "join.log")
    for piece in pieces:
        piece.unlink(missing_ok=True)
    if info["sound"]:
        with_sound(silent, Path(args.video), target, True, encode=False)
    took["saving"] = round(time.time() - since, 1)
    say(json.dumps({"output": str(target), "engine": "cuda", "model": Path(args.unet).stem, "frames": frames,
                    "parts": [{"first": first, "frames": end - first, "fixed": not why[i], **({"why": why[i]} if why[i] else {})}
                              for i, (first, end) in enumerate(plan)],
                    "found_in": seen, "facing_in": shown, "strength": args.strength, "steps": args.steps, "seed": args.seed, "sound": info["sound"],
                    "tracker": " ".join(reports)[:600], "stages": took, "total_s": round(time.time() - started, 1)}))


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a cancelled job leaves through the cleanup below
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", required=True)
    parser.add_argument("--at", required=True, help="FRAME:X:Y, a point on the person's face in pixels of the clip")
    parser.add_argument("--words", required=True, help="who is in the crop: a close view of their face, in plain words")
    parser.add_argument("--picture", default="", help="a picture of who they are (optional)")
    parser.add_argument("--strength", type=float, default=0.4, help="how much of the face is drawn again, 0.2 to 0.6")
    parser.add_argument("--detector", required=True, help="OpenCV's YuNet face detector (ONNX)")
    parser.add_argument("--unet", required=True, help="the MiniMax H3 transformer the redraw runs on")
    parser.add_argument("--lora", default="", help="its few-pass adapter, when the transformer needs one")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sampler", default="er_sde")
    parser.add_argument("--crop", type=float, default=3.0)
    parser.add_argument("--full", type=float, default=110.0)
    parser.add_argument("--none", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work", default="")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if not 0.2 <= args.strength <= 0.6:
        sys.exit("the strength is 0.2 to 0.6")
    try:
        frame, x, y = (float(v) for v in args.at.split(":"))
    except ValueError:
        sys.exit("--at is FRAME:X:Y")
    for path, what in [(args.video, "clip"), (args.unet, "transformer"), (args.detector, "face detector")] + \
            ([(args.picture, "picture")] if args.picture else []) + ([(args.lora, "adapter")] if args.lora else []):
        if not Path(path).is_file():
            sys.exit(f"no {what} at {path}")
    target = Path(args.output)
    work = Path(args.work) if args.work else target.parent / f".faces-{target.stem}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    started, took = time.time(), {}
    try:
        info = probe(Path(args.video))
        # the stages of a clip in parts, from its length as the container gives it (counted again once it is read)
        guessed = len(faces_core.parts(int(round(info["seconds"] * info["fps"])), FRAMES_MOST))
        say(f"stage 1/{3 if guessed == 1 else guessed + 2} finding the person")
        try:
            found = faces_core.detect(args.video, args.detector, most=faces_core.longest(info["fps"]) + 1)
        except ValueError as error:
            sys.exit(str(error))
        if found["frames"] > faces_core.longest(found.get("fps") or info["fps"]):
            sys.exit(f"the clip is longer than {faces_core.LONGEST:g} s: fix a shorter cut of it")
        plan = faces_core.parts(found["frames"], FRAMES_MOST)
        tracks = faces_core.follow(found)
        chosen = faces_core.nearest(found, tracks, int(frame), x, y)
        if chosen is None:
            sys.exit("no face was found in this clip")
        pick = faces_core.pick(found, tracks[chosen])
        turned = faces_core.facing(found, tracks[chosen])
        seen = len(tracks[chosen]["at"])
        shown = sum(1 for v in turned if v >= 0.5)
        took["finding"] = round(time.time() - started, 1)

        if len(plan) > 1:
            many(args, info, found, tracks[chosen], turned, plan, seen, shown, work, target, started, took)
            return
        say("stage 2/3 redrawing the face")
        since = time.time()
        unet, lora, picture, vae = prepare(args, found, seen, shown)
        workflow = graph(args, put(Path(args.video)), pick, unet, lora, picture, vae, info["sound"], info["fps"], turned)
        prompt_id = run_graph(workflow)
        item, report = saved(prompt_id)
        took["redrawing"] = round(time.time() - since, 1)

        say("stage 3/3 saving the clip")
        target.parent.mkdir(parents=True, exist_ok=True)
        silent = work / "fixed.mov"
        fetched(item, silent)
        with_sound(silent, Path(args.video), target, info["sound"])
        say(json.dumps({"output": str(target), "engine": "cuda", "model": Path(args.unet).stem, "frames": found["frames"],
                        "found_in": seen, "facing_in": shown, "strength": args.strength, "steps": args.steps, "seed": args.seed, "sound": info["sound"],
                        "tracker": report[:600], "stages": took, "total_s": round(time.time() - started, 1)}))
    finally:
        for name in sg.UPLOADED:
            (input_root() / name).unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import faces_core  # noqa: E402  (the faces of the clip, found and followed)
    import spark_generate as sg  # noqa: E402  (ComfyUI's server, uploads, progress)
    main()
