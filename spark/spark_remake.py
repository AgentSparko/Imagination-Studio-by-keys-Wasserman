#!/usr/bin/env python3
"""Remake a part of a clip with Viggle Remake on MiniMax H3, on the studio's ComfyUI (app/remake.py).

The part (``--frames`` frames from ``--start``, at 24 fps, with its own sound) is <Video 1>; each ``--picture`` is a
painted frame (<Picture N>), a keyframe as well where a ``--pin`` gives the frame of the part it was painted from. The
graph is Viggle's own (comfyui/workflows/remake_*_api.json): six passes of euler on the mode's manual sigmas, the
keyframes held for the first four, the part's sound kept as clean target audio.

Weights: ``--weights int8`` loads Viggle's merged int8 transformer for the mode (``--unet``), which carries its LoRA;
``--weights bf16`` loads MiniMax H3's fl2va transformer (``--unet``) and the mode's LoRA (``--remake-lora``) through
ComfyUI's bypass loader, which keeps the LoRA as a branch of its own (merged into the bf16 weights, much of it rounds
away: Viggle's COMFYUI.md). Hub LoRAs (``--lora PATH:STRENGTH``) go on after it, bf16 only.

A stretch longer than one part is given as ``--part`` (one a part, in the order they are made, app/remake.py's
``shared``): each is remade by itself at the same size, with its own pictures and prompt, and opens or ends on the frame
its neighbour made at the join (``carry``), pinned, so the change holds across it. The parts share OVERLAP frames, which
are faded from one into the next, and the joined clip has the clip's own sound.

Prints ``[tensorfold] stage i/n ...`` and ``[tensorfold] step i/n`` for the job card, and a JSON line at the end.
"""

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

FPS = 24
OVERLAP = 5  # frames two parts of a long remake share (app/remake.py)
SIGMAS = {"swap": "1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0",
          "edit": "1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0"}
KEYFRAME_UNTIL = 0.9
SOUND_RATE = 48000
# the video decoder Viggle measured its examples with; the studio's 8-bit one where it is the only one installed
VAE_FP16 = "minimax_h3_video_vae_fp16.safetensors"
NODES = ("StudioRemakeConditioning", "RemakeKeyframeUntil", "RemakeNoise", "ManualSigmas", "LoraLoaderBypassModelOnly",
         "LoadVideo", "GetVideoComponents", "CreateVideo", "SaveVideo", "SamplerCustomAdvanced", "BasicGuider", "KSamplerSelect")


def say(text: str) -> None:
    print("[tensorfold] " + text, flush=True)


def tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        sys.exit(f"{name} is not installed on this machine (sudo apt install ffmpeg)")
    return found


def probe(path: Path) -> dict:
    done = subprocess.run([tool("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                           "-of", "json", str(path)], capture_output=True, text=True)
    try:
        data = json.loads(done.stdout or "{}")
        video = next(s for s in data.get("streams", []) if s.get("codec_type") == "video")
        return {"width": int(video["width"]), "height": int(video["height"]), "seconds": float(data["format"]["duration"]),
                "sound": any(s.get("codec_type") == "audio" for s in data.get("streams", []))}
    except (StopIteration, KeyError, TypeError, ValueError):
        sys.exit(f"{path.name} could not be read as a video")


def cut(video: Path, start: float, frames: int, work: Path, name: str = "part.mp4") -> tuple[Path, dict]:
    """The part as <Video 1>: ``frames`` frames at 24 fps from ``start``, with the clip's sound (or none)."""

    info = probe(video)
    if start + frames / FPS > info["seconds"] + 0.05:
        sys.exit(f"the clip is {info['seconds']:.2f} s long: {frames} frames from {start:g} s run past its end")
    part = work / name
    sound = ["-c:a", "aac", "-b:a", "256k", "-ar", str(SOUND_RATE)] if info["sound"] else ["-an"]
    done = subprocess.run([tool("ffmpeg"), "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video), "-vf", f"fps={FPS}",
                           "-frames:v", str(frames), "-t", f"{frames / FPS:.6f}", "-c:v", "libx264", "-crf", "12", "-preset", "fast",
                           "-pix_fmt", "yuv420p", *sound, str(part)], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"ffmpeg could not cut the part: {done.stderr.strip()[-300:]}")
    return part, info


def still(clip: Path, frame: int, target: Path) -> Path:
    """One frame of a made part as a picture: what the part beside it is pinned to at the join."""

    done = subprocess.run([tool("ffmpeg"), "-v", "error", "-y", "-i", str(clip), "-vf", f"select=eq(n\\,{frame})", "-vsync", "0",
                           "-frames:v", "1", str(target)], capture_output=True, text=True)
    if done.returncode or not target.is_file():
        sys.exit(f"ffmpeg could not take frame {frame} of a made part: {done.stderr.strip()[-300:]}")
    return target


def frames_of(clip: Path) -> int:
    done = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                           "stream=nb_read_packets", "-of", "csv=p=0", str(clip)], capture_output=True, text=True)
    try:
        return int(done.stdout.strip().split(",")[0])
    except (ValueError, IndexError):
        sys.exit(f"{clip.name} could not be read as a video")


def join_filter(lengths: list[int], overlap: int = OVERLAP) -> tuple[str, int]:
    """The ffmpeg filter that joins made parts of ``lengths`` frames, each fading into the next over the ``overlap``
    frames they share, and the frames of the result. A fade starts on the join's first frame, which the later part
    was pinned to, so it opens on the earlier part's own picture."""

    steps = [f"[{i}:v]fps={FPS},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[v{i}]" for i in range(len(lengths))]
    last, total = "v0", lengths[0]
    for index in range(1, len(lengths)):
        # a millisecond before the frame's own time: the fade then starts on that frame and not on the one after
        at = (total - overlap) / FPS - 0.001
        steps.append(f"[{last}][v{index}]xfade=transition=fade:duration={overlap / FPS:.6f}:offset={at:.6f}[x{index}]")
        last, total = f"x{index}", total + lengths[index] - overlap
    return ";".join(steps) + f";[{last}]null[out]", total


def join(made: list[Path], video: Path, start: float, sound: bool, target: Path) -> int:
    """The made parts as one clip, with the clip's own sound over the stretch (the parts' sound is not joined: the
    clip's is the same sound, whole)."""

    script, total = join_filter([frames_of(one) for one in made])
    command = [tool("ffmpeg"), "-v", "error", "-y"]
    for one in made:
        command += ["-i", str(one)]
    if sound:
        command += ["-ss", f"{start:.3f}", "-t", f"{total / FPS:.6f}", "-i", str(video)]
    command += ["-filter_complex", script, "-map", "[out]"]
    if sound:
        command += ["-map", f"{len(made)}:a:0", "-c:a", "aac", "-b:a", "256k", "-ar", str(SOUND_RATE)]
    command += ["-frames:v", str(total), "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(target)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode or not target.is_file():
        sys.exit(f"ffmpeg could not join the parts: {done.stderr.strip()[-300:]}")
    return total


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


def graph(args, part: str, pictures: list[str], unet: str, remake_lora: str | None, loras: list[tuple[str, float]], vae: str) -> dict:
    """Viggle's API graph (remake_<mode>_api.json) with the studio's conditioning node and its weights."""

    w = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": sg.H3_TEXT, "type": "minimax", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": sg.H3_AUDIO_VAE}},
        "7": {"class_type": "LoadVideo", "inputs": {"file": part}},
        "8": {"class_type": "GetVideoComponents", "inputs": {"video": ["7", 0]}},
        "11": {"class_type": "StudioRemakeConditioning",
               "inputs": {"clip": ["4", 0], "vae": ["5", 0], "audio_vae": ["6", 0], "source": ["8", 0], "audio": ["8", 1],
                          "prompt": args.prompt, "pins": ", ".join(str(p) for p in args.pin), "frames": args.frames,
                          "short_edge": args.size}},
        "12": {"class_type": "RemakeNoise", "inputs": {"positive": ["11", 0], "seed": args.seed}},
        "14": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "15": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS[args.mode]}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["12", 0], "guider": ["13", 0], "sampler": ["14", 0],
                                                                 "sigmas": ["15", 0], "latent_image": ["11", 1]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["5", 0]}},
        "18": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "19": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "audio": ["18", 0], "fps": float(FPS)}},
        "20": {"class_type": "SaveVideo", "inputs": {"video": ["19", 0], "filename_prefix": f"studio/remake_{uuid.uuid4().hex[:8]}",
                                                     "format": "mp4", "codec": "h264"}},
    }
    for index, name in enumerate(pictures):
        w[str(30 + index)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        w["11"]["inputs"][f"ref_{index + 1}"] = [str(30 + index), 0]
    model = ["1", 0]
    if remake_lora:  # bf16: the mode's LoRA as a branch of its own
        w["2"] = {"class_type": "LoraLoaderBypassModelOnly", "inputs": {"model": model, "lora_name": remake_lora, "strength_model": 1.0}}
        model = ["2", 0]
    for index, (name, strength) in enumerate(loras):
        node = str(40 + index)
        w[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
        model = [node, 0]
    w["3"] = {"class_type": "RemakeKeyframeUntil", "inputs": {"model": model, "keyframe_until": KEYFRAME_UNTIL}}
    w["13"] = {"class_type": "BasicGuider", "inputs": {"model": ["3", 0], "conditioning": ["11", 0]}}
    return w


def run_graph(workflow: dict) -> str:
    import urllib.error

    try:
        return asyncio.run(sg.run(workflow, "16"))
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


def saved(prompt_id: str, node: str = "20") -> dict:
    record = sg.history_of(prompt_id)
    if record["status"].get("status_str") != "success":
        errors = [m[1] for m in record["status"].get("messages", []) if m[0] == "execution_error"]
        detail = errors[0].get("exception_message", "").strip() if errors else json.dumps(record["status"])[:600]
        sys.exit(f"ComfyUI failed: {detail} (log: {sg.side('log')})")
    out = record.get("outputs", {}).get(node) or {}
    items = [i for key in ("images", "videos", "gifs") for i in out.get(key) or [] if isinstance(i, dict) and i.get("filename")]
    if not items:
        sys.exit("ComfyUI saved no video")
    return items[0]


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a cancelled job leaves through the cleanup below
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=("swap", "edit"), required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--frames", type=int, required=True, help="17n + 5, from 90 to 345; with --part, the whole stretch")
    parser.add_argument("--part", action="append", default=[], help="a part of a longer stretch, as JSON: index, first, frames, pictures, pins, carry, prompt")
    parser.add_argument("--size", type=int, choices=(480, 736, 768), default=480, help="the short edge")
    parser.add_argument("--picture", action="append", default=[], help="a painted frame, one to four")
    parser.add_argument("--pin", action="append", type=int, default=[], help="the frame of the part each picture was painted from")
    parser.add_argument("--prompt", required=True, help="MiniMax H3's six-section prompt")
    parser.add_argument("--weights", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--unet", required=True, help="int8: Viggle's merged file for the mode; bf16: MiniMax H3's fl2va")
    parser.add_argument("--remake-lora", default="", help="bf16: Viggle's LoRA for the mode (ComfyUI layout)")
    parser.add_argument("--lora", action="append", default=[], help="a hub LoRA, PATH:STRENGTH (bf16 only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work", default="")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    try:
        parts = [json.loads(one) for one in args.part]
    except ValueError:
        sys.exit("a part is a JSON object")
    for one in parts:
        if not 90 <= one["frames"] <= 345 or (one["frames"] - 5) % 17 or not 1 <= len(one["pictures"]) <= 4 \
                or (one["pins"] and len(one["pins"]) != len(one["pictures"])) or any(not 0 <= p < one["frames"] for p in one["pins"]) \
                or any(k != "carry" and not 0 <= k < len(args.picture) for k in one["pictures"]):
            sys.exit(f"part {one.get('index')} is not one a remake takes")
    if not parts and (not 90 <= args.frames <= 345 or (args.frames - 5) % 17):
        sys.exit("frames is 17n + 5, from 90 to 345")
    if not 1 <= len(args.picture) <= 4:
        sys.exit("give one to four painted pictures")
    if args.pin and len(args.pin) != len(args.picture):
        sys.exit("give one pin per picture, or none")
    if any(not 0 <= p < args.frames for p in args.pin):
        sys.exit(f"a pin is a frame of the part, 0 to {args.frames - 1}")
    if args.weights == "int8" and (args.remake_lora or args.lora):
        sys.exit("the int8 file carries its LoRA and takes no other: use --weights bf16")
    if args.weights == "bf16" and not args.remake_lora:
        sys.exit("bf16 needs --remake-lora, Viggle's LoRA for the mode")
    for path, what in [(args.video, "clip"), (args.unet, "transformer")] + [(p, "picture") for p in args.picture] + \
            ([(args.remake_lora, "Viggle LoRA")] if args.remake_lora else []):
        if not Path(path).is_file():
            sys.exit(f"no {what} at {path}")
    target = Path(args.output)
    work = Path(args.work) if args.work else target.parent / f".remake-{target.stem}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    started, took = time.time(), {}
    stages = len(parts) + 2 if parts else 3
    try:
        say(f"stage 1/{stages} cutting the part")
        if parts:
            info = probe(Path(args.video))
            if args.start + args.frames / FPS > info["seconds"] + 0.05:
                sys.exit(f"the clip is {info['seconds']:.2f} s long: {args.frames} frames from {args.start:g} s run past its end")
        else:
            part, info = cut(Path(args.video), args.start, args.frames, work)
        took["the part"] = round(time.time() - started, 1)

        say(f"stage 2/{stages} remaking " + (f"part 1 of {len(parts)}" if parts else "the part"))
        since = time.time()
        # one kind per transformer: the swap and edit int8 files and bf16 are each about 21 to 40 GB, and two of them
        # held at once leave no room for the render (measured: ComfyUI kept both int8 files and a bf16 job reached the
        # floor), so a change of file unloads the one before; the same file again stays loaded
        sg.ensure_server(f"remake-{Path(args.unet).stem}")
        have = sg.call("/object_info")
        lacking = [n for n in NODES if n not in have]
        if lacking:
            sys.exit(f"this ComfyUI has no {', '.join(lacking)} node: run `bash oneshot-setup-spark.sh --remake` and restart it (bash spark/comfy.sh stop)")
        unet = Path(args.unet).name
        if not sg.installed("unet", unet):
            sys.exit(f"ComfyUI does not list {unet}: run `bash oneshot-setup-spark.sh --remake`, then bash spark/comfy.sh stop")
        remake_lora = sg.hub_loras([f"{args.remake_lora}:1"])[0][0] if args.remake_lora else None
        loras = sg.hub_loras(args.lora)
        for name in ([remake_lora] if remake_lora else []) + [n for n, _ in loras]:
            if not sg.installed("lora", name):
                sys.exit(f"ComfyUI does not list the LoRA {name}")
        pictures = [sg.upload(p) for p in args.picture]
        vae = vae_name()
        say(f"engine: cuda (ComfyUI, Viggle Remake {args.mode} on MiniMax H3, {args.weights}"
            + (f", {len(loras)} hub LoRA{'s' if len(loras) != 1 else ''}" if loras else "")
            + f"), six passes of euler, {args.frames} frames, short edge {args.size}, {len(args.picture)} picture"
            + ("s" if len(args.picture) != 1 else "") + (f" pinned at {', '.join(map(str, args.pin))}" if args.pin else ""))
        root = Path(os.environ.get("SPARK_COMFY_OUTPUT") or sg.PREFIX / "ComfyUI" / "output")
        target.parent.mkdir(parents=True, exist_ok=True)
        if parts:
            made: dict[int, Path] = {}
            for number, one in enumerate(parts, 1):
                if number > 1:
                    say(f"stage {number + 1}/{stages} remaking part {number} of {len(parts)}")
                    since = time.time()
                cut_part, _ = cut(Path(args.video), args.start + one["first"] / FPS, one["frames"], work, f"part{number}.mp4")
                names = []
                for which in one["pictures"]:
                    if which == "carry":  # the frame the part beside this one made at the join
                        beside = one["carry"]
                        names.append(sg.upload(str(still(made[beside["part"]], beside["frame"], work / f"carry{number}.png"))))
                    else:
                        names.append(pictures[which])
                say(f"part {number} of {len(parts)}: {one['frames']} frames from frame {one['first']}, {len(names)} picture"
                    + ("s" if len(names) != 1 else "") + (f" pinned at {', '.join(map(str, one['pins']))}" if one["pins"] else "")
                    + (", one of them the frame the part beside it made at the join" if one.get("carry") else ""))
                own = argparse.Namespace(**{**vars(args), "prompt": one["prompt"], "pin": one["pins"], "frames": one["frames"]})
                item = saved(run_graph(graph(own, put(cut_part), names, unet, remake_lora, loras, vae)))
                made[one["index"]] = work / f"made{one['index']}.mp4"
                sg.fetch(item, made[one["index"]])
                (root / item.get("subfolder", "") / item["filename"]).unlink(missing_ok=True)
                cut_part.unlink(missing_ok=True)
                took[f"part {number}"] = round(time.time() - since, 1)
            say(f"stage {stages}/{stages} joining the parts")
            since = time.time()
            joined = join([made[index] for index in sorted(made)], Path(args.video), args.start, info["sound"], target)
            took["joining"] = round(time.time() - since, 1)
        else:
            workflow = graph(args, put(part), pictures, unet, remake_lora, loras, vae)
            prompt_id = run_graph(workflow)
            item = saved(prompt_id)
            took["remaking"] = round(time.time() - since, 1)

            say("stage 3/3 saving the clip")
            sg.fetch(item, target)
            (root / item.get("subfolder", "") / item["filename"]).unlink(missing_ok=True)
        say(json.dumps({"output": str(target), "engine": "cuda", "model": f"viggle-remake-{args.mode}", "weights": args.weights,
                        "frames": joined if parts else args.frames, "short_edge": args.size, "pictures": len(args.picture), "pins": args.pin,
                        **({"parts": [one["frames"] for one in sorted(parts, key=lambda one: one["index"])], "overlap": OVERLAP} if parts else {}),
                        "loras": [n for n, _ in loras], "seed": args.seed, "sound": info["sound"], "stages": took,
                        "total_s": round(time.time() - started, 1)}))
    finally:
        for name in sg.UPLOADED:
            (input_root() / name).unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import spark_generate as sg  # noqa: E402  (ComfyUI's server, uploads, progress)
    main()
