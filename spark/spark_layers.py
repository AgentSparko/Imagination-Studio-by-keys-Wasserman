"""Layers, a Library action on a DGX Spark (app/layers.py): a clip split into the things a few words name, each a layer
you can recolour, hide, or write on, with the clip's depth for fog, defocus and a warm key, and signs replaced on flat
surfaces. Three steps, each a job:

    spark_layers.py find   --video clip.mp4 --words '[{"word": "yellow raincoat"}, {"word": "umbrella", "most": 4}]' -o folder
    spark_layers.py clean  --bundle folder --layers 0,2 --lora person-remover.safetensors
    spark_layers.py render --bundle folder --edits edits.json -o final.mp4 [--resolve pack.zip]

find    SAM 3.1 finds each word and follows it (spark/studio_layers: one multiplexed pass for everything on the first
        frame), Depth Anything 3 measures the depth, and the folder gets: source.mp4 (the clip at 24 frames a second),
        one lossless matte a layer, the nearness, a quick clean plate, layers.json (each layer's main colour, how it
        moves, its light) and atlas.mp4, the preview the browser plays (the clip, the depth, the plate and the mattes
        as tiles of one video, so they never drift apart).
clean   the chosen layers taken out and the background drawn again by MiniMax H3 with Akatz Labs' remover (the Library's
        Remove a person, given the layers' matte instead of a person's words); the result is the clean plate the
        hidden layers show, in place of the quick one. The atlas is written again with it.
render  the edits (what the browser shows, app/static/layers.js) at the clip's full size (spark/layers_core.py: the
        same arithmetic as the browser's shader) with the clip's own sound; --resolve also writes a folder for
        DaVinci Resolve: each layer as ProRes 4444 with its matte as alpha, the clean plate, the depth pass, the text and
        signs on their own, and the final picture, zipped.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layers_core as core  # noqa: E402

SAM = "sam3.1_multiplex_fp16.safetensors"
DEPTH = {"mono": "depth_anything_3_mono_large.safetensors"}
NODES = ("StudioLayersFind", "StudioLayersDepth", "LoadDA3Model", "SAM3_Detect")
LONGEST = 1920           # the clip's longest side here; a larger clip is brought down
SECONDS = 15


def say(text: str) -> None:
    print("[tensorfold] " + text, flush=True)


def prepare(video: str, folder: Path, longest: int = LONGEST, frames_most: int = 0) -> dict:
    """The clip at 24 frames a second, sides even and at most `longest`, at most 15 s: folder/source.mp4 (and its
    sound, folder/sound.m4a, when it has one)."""

    import spark_generate as sg

    probe = sg.probe_media(video)
    if probe["video"] is None:
        sys.exit(f"{video} has no picture")
    width, height = probe["video"]
    scale = min(1.0, longest / max(width, height))
    W, H = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    source = folder / "source.mp4"
    done = subprocess.run([core.ffmpeg(), "-v", "error", "-y", "-i", video, "-vf",
                           f"fps={core.FPS},scale={W}:{H}:flags=lanczos:out_color_matrix=bt709:out_range=tv,setsar=1,trim=end_frame={min(SECONDS * core.FPS, frames_most or 10 ** 6)}",
                           "-an", "-c:v", "libx264", "-crf", "10", "-preset", "medium", "-pix_fmt", "yuv420p", *core.BT709, str(source)],
                          capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"the clip could not be read: {done.stderr.strip()[-300:]}")
    sound = None
    if probe.get("audio"):
        sound = folder / "sound.m4a"
        if subprocess.run([core.ffmpeg(), "-v", "error", "-y", "-i", video, "-vn", "-t", str(SECONDS), "-c:a", "aac", "-b:a", "256k",
                           str(sound)], capture_output=True).returncode:
            sound = None
    frames = len(core.read_video(source, W, H, "gray"))
    return {"size": [W, H], "frames": frames, "fps": core.FPS, "sound": sound.name if sound else None}


def find(args) -> None:
    import spark_generate as sg
    import spark_workflows as wf

    started = time.time()
    bundle = Path(args.output)
    bundle.mkdir(parents=True, exist_ok=True)
    words = json.loads(args.words)
    if not isinstance(words, list) or not words or len(words) > 8:
        sys.exit("give one to eight words")
    words = [{"word": str(w["word"]).strip()[:60], "most": max(1, min(16, int(w.get("most") or 1))), "new": bool(w.get("new")),
              **({"pick": dict(w["pick"])} if isinstance(w.get("pick"), dict) else {})}   # picked on the picture: the word is its name
             for w in words if str(w.get("word", "")).strip()]
    timing = {}
    t = time.time()
    clip = prepare(args.video, bundle, args.longest, args.frames)
    W, H = clip["size"]
    timing["prepare_s"] = round(time.time() - t, 2)
    for w in words:
        if w.get("pick"):
            w["pick"]["frame"] = picked_frame(w["pick"], clip["frames"])
    say(f"{clip['frames']} frames of {W}x{H}; finding " + ", ".join(
        f"“{w['word']}”" + (f" (picked on frame {w['pick']['frame'] + 1})" if w.get("pick") else "") for w in words))
    # a person's hair, face, neck and hands, found in the same pass and kept out of their colour (paint_<i>.mkv)
    helpers = [{"word": w, "most": 8, "new": False} for w in core.PROTECT_WORDS] if any(core.PERSON.search(w["word"]) for w in words) else []
    # ComfyUI: SAM 3.1 and Depth Anything 3, with the studio's own two nodes
    sg.ensure_server("layers")
    have = sg.call("/object_info")
    missing = [n for n in NODES + (("StudioLayersPick",) if any(w.get("pick") for w in words) else ()) if n not in have]
    if missing:
        sys.exit(f"ComfyUI has no node {', '.join(missing)}: run `bash spark/setup-layers.sh`, then `bash spark/comfy.sh stop`")
    if SAM not in wf.listed("CheckpointLoaderSimple", "ckpt_name"):
        sys.exit(f"{SAM} is not installed: run `bash spark/setup-layers.sh`")
    depth_model = DEPTH.get(args.depth)
    spec = have["LoadDA3Model"]["input"]["required"]["model_name"]
    listed = spec[1].get("options", []) if spec[0] == "COMBO" else spec[0]      # the newer and the older way of listing
    if depth_model and depth_model not in listed:
        sys.exit(f"Depth Anything 3 ({depth_model}) is not installed: run `bash spark/setup-layers.sh`")
    folder = f"layers_{uuid.uuid4().hex[:8]}"
    w = {"1": {"class_type": "LoadVideo", "inputs": {"file": sg.upload(str(bundle / "source.mp4"))}},
         "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
         "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM}},
         "4": {"class_type": "StudioLayersFind", "inputs": {"images": ["2", 0], "model": ["3", 0], "clip": ["3", 1],
                                                            "words": json.dumps(words + helpers), "threshold": args.threshold,
                                                            "interval": args.interval, "folder": folder}}}
    if depth_model:
        w["5"] = {"class_type": "LoadDA3Model", "inputs": {"model_name": depth_model, "weight_dtype": "default"}}
        w["6"] = {"class_type": "StudioLayersDepth", "inputs": {"images": ["2", 0], "da3_model": ["5", 0],
                                                                "resolution": args.resolution, "stabilise": True, "folder": folder}}
    t = time.time()
    try:
        saved, seconds = wf.execute(w, "4")
    finally:
        sg.forget_uploads()
    timing["comfy_s"] = round(time.time() - t, 2)
    work = bundle / ".work"
    work.mkdir(exist_ok=True)
    for items in saved.values():
        for item in items:
            wf.take(item, work / item["filename"])
    found = json.loads((work / "find.json").read_text())
    timing.update(found["timing"])
    if depth_model:
        timing.update(json.loads((work / "depth.json").read_text()))
    # what each layer is: its main colour, how it moves, its light; the mattes kept without loss
    t = time.time()
    source = core.read_video(bundle / "source.mp4", W, H)
    mattes = [np.load(work / f"matte_{i}.npy") for i in range(len(words))]
    kept = [np.load(work / f"matte_{len(words) + k}.npy") for k in range(len(helpers)) if (work / f"matte_{len(words) + k}.npy").is_file()]
    near = np.load(work / "depth.npy").astype(np.float32) if depth_model else np.full((clip["frames"], H, W), 0.5, np.float32)
    count = min(len(source), *(len(m) for m in mattes + kept), len(near))
    source, mattes, near = source[:count], [m[:count] for m in mattes], near[:count]
    same = core.same_things(mattes)   # a word that found what an earlier word found: one thing, one layer
    for i, j in same.items():
        say(f"“{words[i]['word']}” found the same thing as “{words[j]['word']}”: it is left out")
        mattes[i] = np.zeros_like(mattes[i])
    protect = np.max(np.stack([m[:count] for m in kept]), 0) if kept else None
    paints = []
    for word, matte in zip(words, mattes):
        if protect is None or not core.PERSON.search(word["word"]):
            paints.append(None)
            continue
        # the person without their hair, face, neck and hands, a little grown so no edge of skin takes the colour
        import cv2
        grown = np.stack([cv2.dilate(m, np.ones((5, 5), np.uint8)) for m in protect])
        paints.append((matte.astype(np.uint16) * (255 - grown) // 255).astype(np.uint8))
    layers = []
    small = 2 if W > 1000 else 1
    for i, (word, matte, seen) in enumerate(zip(words, mattes, found["layers"])):
        core.write_video(matte, bundle / f"matte_{i}.mkv", W, H, "gray")
        start = core.first_seen(matte)
        entry = {"word": word["word"], "most": word["most"], "new": word["new"], "objects": seen["objects"],
                 "scores": seen["scores"], "frames_seen": seen["frames_seen"], "cover": seen["mean_cover"], "start": start}
        if word.get("pick"):
            entry["picked"] = word["pick"]
        if i in same:
            entry.update(objects=0, cover=0.0, frames_seen=0, same_as=words[same[i]]["word"])
        if start is None:
            entry.update(hue=0.0, hue_share=0.0, material=None, material_share=0.0, follow=[[1, 0, 0, 0]] * count, light=[0.5] * count, place=None)
        else:
            hue, share = core.main_hue(source, matte)
            material, material_share = core.main_material(source, matte)
            moves = core.follow(source[:, ::small, ::small], matte[:, ::small, ::small], start)
            entry.update(hue=hue, hue_share=share, material=material, material_share=material_share, follow=[[a, b, x * small, y * small] for a, b, x, y in moves],
                         light=core.layer_light(source[:, ::2, ::2], matte[:, ::2, ::2]), place=core.placement(matte, start))
        if paints[i] is not None:
            core.write_video(paints[i], bundle / f"paint_{i}.mkv", W, H, "gray")
        layers.append(entry)
    timing["layer_info_s"] = round(time.time() - t, 2)
    t = time.time()
    core.write_video(((np.clip(n, 0, 1) * 65535 + 0.5).astype(np.uint16) for n in near), bundle / "near.mkv", W, H, "gray16le")
    union = np.max(np.stack(mattes), 0) if mattes else np.zeros((count, H, W), np.uint8)
    plate = core.quick_plate(source, union, mattes=mattes)
    core.write_video(plate, bundle / "plate_quick.mkv", W, H)
    timing["plate_s"] = round(time.time() - t, 2)
    t = time.time()
    layout = core.write_atlas(bundle / "atlas.mp4", source, near, plate, mattes, paints)
    for i, tile in layout.get("paint_tiles", {}).items():
        layers[int(i)]["paint_tile"] = tile
    timing["atlas_s"] = round(time.time() - t, 2)
    focus = 0.7
    if layers and layers[0]["start"] is not None:
        inside = mattes[0][layers[0]["start"]] > 127
        focus = round(float(np.median(near[layers[0]["start"]][inside])), 3)
    timing["total_s"] = round(time.time() - started, 2)
    info = {"version": 1, "size": [W, H], "frames": count, "fps": core.FPS, "sound": clip["sound"], "video": args.video,
            "layers": layers, "hues": [l["hue"] for l in layers], "focus": focus, "depth": args.depth,
            "plate": "quick", "plates": {"quick": "plate_quick.mkv"}, "atlas": {"file": "atlas.mp4", **layout}, "timing": timing}
    (bundle / "layers.json").write_text(json.dumps(info))
    shutil.rmtree(work, ignore_errors=True)
    say(json.dumps({"outputs": [str(bundle / "atlas.mp4"), str(bundle / "layers.json")], "action": "layers",
                    "layers": [{k: l[k] for k in ("word", "objects", "frames_seen", "cover", "hue", "same_as") if k in l} for l in layers], "timing": timing}))


def picked_frame(pick: dict, frames: int) -> int:
    """The frame of the prepared clip (24 a second) a pick was made on: `t` is the player's time in seconds."""

    try:
        at = float(pick.get("t") or 0)
    except (TypeError, ValueError):
        at = 0.0
    return max(0, min(frames - 1, round(at * core.FPS)))


def pick(args) -> None:
    """What one click or drawn line catches on its frame, before the clip is gone through: <output>/pick.png, white
    where the thing is and clear elsewhere, at the size Layers works at. The same frame and the same call as `find`."""

    import cv2
    import spark_generate as sg
    import spark_workflows as wf

    started = time.time()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    chosen = json.loads(args.pick)
    probe = sg.probe_media(args.video)
    if probe["video"] is None:
        sys.exit(f"{args.video} has no picture")
    width, height = probe["video"]
    scale = min(1.0, args.longest / max(width, height))
    W, H = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    at = picked_frame(chosen, SECONDS * core.FPS)
    frame = folder / "frame.png"
    for n in (at, 0):   # past the clip's end: its first frame
        done = subprocess.run([core.ffmpeg(), "-v", "error", "-y", "-i", args.video, "-vf",
                               f"fps={core.FPS},scale={W}:{H}:flags=lanczos:out_color_matrix=bt709:out_range=tv,setsar=1,select=eq(n\\,{n})",
                               "-frames:v", "1", str(frame)], capture_output=True, text=True)
        if not done.returncode and frame.is_file():
            break
    else:
        sys.exit(f"the clip could not be read: {done.stderr.strip()[-300:]}")
    sg.ensure_server("layers")
    have = sg.call("/object_info")
    if "StudioLayersPick" not in have:
        sys.exit("ComfyUI has an older copy of the studio's layer nodes: run `bash spark/comfy.sh stop`, then pick again")
    if SAM not in wf.listed("CheckpointLoaderSimple", "ckpt_name"):
        sys.exit(f"{SAM} is not installed: run `bash spark/setup-layers.sh`")
    name = f"layers_{uuid.uuid4().hex[:8]}"
    w = {"1": {"class_type": "LoadImage", "inputs": {"image": sg.upload(str(frame))}},
         "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM}},
         "4": {"class_type": "StudioLayersPick", "inputs": {"image": ["1", 0], "model": ["3", 0], "pick": json.dumps(chosen), "folder": name}}}
    try:
        saved, _ = wf.execute(w, "4")
    finally:
        sg.forget_uploads()
    for items in saved.values():
        for item in items:
            wf.take(item, folder / item["filename"])
    mask = np.load(folder / "pick.npy")
    cover = float((mask > 127).mean())
    if not cover:
        sys.exit("nothing was caught there: click on the thing itself, or draw a line round it")
    cv2.imwrite(str(folder / "pick.png"), np.dstack([np.full_like(mask, 255)] * 3 + [mask]))
    for name in ("pick.npy", "pick.json", "frame.png"):
        (folder / name).unlink(missing_ok=True)
    say(json.dumps({"outputs": [str(folder / "pick.png")], "action": "layers-pick", "frame": at, "size": [W, H],
                    "cover": round(cover, 5), "seconds": round(time.time() - started, 2)}))


def load_bundle(bundle: Path) -> tuple[dict, np.ndarray, list, np.ndarray]:
    info = json.loads((bundle / "layers.json").read_text())
    W, H = info["size"]
    source = core.read_video(bundle / "source.mp4", W, H)[:info["frames"]]
    mattes = [core.read_video(bundle / f"matte_{i}.mkv", W, H, "gray")[:info["frames"]] for i in range(len(info["layers"]))]
    near = core.read_video(bundle / "near.mkv", W, H, "gray16le")[:info["frames"]].astype(np.float32) / 65535
    return info, source, mattes, near


def load_casts(bundle: Path, info: dict) -> list:
    """What each layer throws on the scene (its shadow, found when the place behind it was filled in), None for a
    layer without one."""
    W, H = info["size"]
    return [core.read_video(bundle / f"cast_{i}.mkv", W, H, "gray")[:info["frames"]] if (bundle / f"cast_{i}.mkv").is_file() else None
            for i in range(len(info["layers"]))]


def bundle_atlas(bundle: Path, info: dict, source, near, plate, mattes) -> None:
    """The bundle's preview written again with this plate, and each layer told which tile holds what it throws."""
    layout = core.write_atlas(bundle / "atlas.mp4", source, near, plate, mattes, load_paints(bundle, info), load_casts(bundle, info))
    for i, layer in enumerate(info["layers"]):
        tile = layout["cast_tiles"].get(str(i))
        if tile is None:
            layer.pop("cast_tile", None)
        else:
            layer["cast_tile"] = tile
    info["atlas"] = {"file": "atlas.mp4", **layout}


def load_paints(bundle: Path, info: dict) -> list:
    """Each layer's paint matte (a person without hair, face and hands), None for a layer without one."""
    W, H = info["size"]
    return [core.read_video(bundle / f"paint_{i}.mkv", W, H, "gray")[:info["frames"]]
            if layer.get("paint_tile") is not None and (bundle / f"paint_{i}.mkv").is_file() else None
            for i, layer in enumerate(info["layers"])]


def clean(args) -> None:
    """The chosen layers removed by MiniMax H3 and the remover LoRA; the plate they show when hidden."""

    import spark_workflows as wf

    started = time.time()
    bundle = Path(args.bundle)
    info, source, mattes, near = load_bundle(bundle)
    W, H = info["size"]
    chosen = sorted({int(x) for x in args.layers.split(",") if x.strip() != ""})
    if not chosen or any(not 0 <= i < len(mattes) for i in chosen):
        sys.exit(f"--layers is a list of layer numbers, 0 to {len(mattes) - 1}")
    union = np.max(np.stack([mattes[i] for i in chosen]), 0)
    with tempfile.TemporaryDirectory(prefix="studio-layers-") as scratch:
        scratch = Path(scratch)
        matte = scratch / "matte.mp4"
        core.write_video(np.repeat(union[..., None], 3, -1), matte, W, H, codec=["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"])
        out = scratch / "clean.mp4"
        removal = Namespace(video=str(bundle / "source.mp4"), person="", matte=str(matte), output=str(out), expand=args.expand,
                            lora=args.lora, clean_frame="", window=args.window, steps=args.steps, seed=args.seed,
                            prompt=args.prompt or wf.REMOVE_PROMPT, silent=True, again=args.again, keep="")
        wf.remove(removal)
        size = wf.sg.probe_media(str(out))["video"]
        drawn = core.read_video(out, size[0], size[1])
        # back to the clip's size: the remover worked on a centre crop at a multiple of 32 (spark_workflows.prepared_source)
        import cv2

        scale = max(size[0] / W, size[1] / H)
        cw, ch = size[0] / scale, size[1] / scale
        x0, y0 = int(round((W - cw) / 2)), int(round((H - ch) / 2))
        quick = core.read_video(bundle / "plate_quick.mkv", W, H)[:info["frames"]]
        plate = quick.copy()
        grown = np.stack([cv2.dilate(u, np.ones((15, 15), np.uint8)) for u in union]).astype(np.float32) / 255
        for t in range(min(len(drawn), len(plate))):
            big = cv2.resize(drawn[t], (int(round(cw)), int(round(ch))), interpolation=cv2.INTER_CUBIC)
            canvas = quick[t].copy()
            canvas[y0:y0 + big.shape[0], x0:x0 + big.shape[1]] = big[:H - y0, :W - x0]
            a = grown[t][..., None]
            plate[t] = (source[t] * (1 - a) + canvas * a).round().astype(np.uint8)
    core.write_video(plate, bundle / "plate_rebuilt.mkv", W, H)
    info["plates"]["rebuilt"] = "plate_rebuilt.mkv"
    info["rebuilt_layers"] = chosen
    info["plate"] = "rebuilt"
    bundle_atlas(bundle, info, source, near, plate, mattes)
    info.setdefault("timing", {})["clean_s"] = round(time.time() - started, 2)
    (bundle / "layers.json").write_text(json.dumps(info))
    say(json.dumps({"outputs": [str(bundle / "atlas.mp4"), str(bundle / "layers.json")], "action": "layers-clean", "layers": chosen,
                    "clean_s": round(time.time() - started, 1)}))


def chosen_of(text: str, count: int) -> list:
    chosen = sorted({int(x) for x in text.split(",") if x.strip() != ""})
    if not chosen or any(not 0 <= i < count for i in chosen):
        sys.exit(f"--layers is a list of layer numbers, 0 to {count - 1}")
    return chosen


def fill_frame(args) -> None:
    """The frame a clean picture is made from, written beside the layers for the picture editor (fill.json says which
    frame, and whether the chosen layers are in it at all)."""

    import cv2

    bundle = Path(args.bundle)
    info, source, mattes, near = load_bundle(bundle)
    chosen = chosen_of(args.layers, len(mattes))
    at, share = core.fill_frame(mattes, chosen)
    cv2.imwrite(str(bundle / "fill-frame.png"), cv2.cvtColor(source[at], cv2.COLOR_RGB2BGR))
    plan = {"at": at, "share": round(share, 5), "edit": share >= core.FILL_EMPTY, "layers": chosen,
            "words": [str(info["layers"][i].get("word") or "") for i in chosen]}
    (bundle / "fill.json").write_text(json.dumps(plan))
    say(f"frame {at + 1} of {info['frames']}: the chosen layers hide {share:.1%} of it"
        + ("" if plan["edit"] else ", so it shows their places empty as it is"))
    say(json.dumps({"outputs": [str(bundle / "fill-frame.png")], "action": "layers-fill-frame", **plan}))


def fill(args) -> None:
    """The plate behind the chosen layers from one clean picture of the clip (layers_core.drawn_plate)."""

    import cv2

    started = time.time()
    bundle = Path(args.bundle)
    info, source, mattes, near = load_bundle(bundle)
    W, H = info["size"]
    chosen = chosen_of(args.layers, len(mattes))
    try:
        plan = json.loads((bundle / "fill.json").read_text())
    except (OSError, ValueError):
        plan = {}
    if plan.get("layers") != chosen:
        sys.exit("the frame was chosen for other layers: choose the frame again")
    at = int(plan["at"])
    picture = source[at]
    if args.picture:
        read = cv2.imread(args.picture, cv2.IMREAD_COLOR)
        if read is None:
            sys.exit(f"no picture at {args.picture}")
        picture = cv2.cvtColor(read, cv2.COLOR_BGR2RGB)
    name = info["plates"].get(info.get("plate", "quick")) or info["plates"]["quick"]
    base = core.read_video(bundle / name, W, H)[:info["frames"]]
    casts = {}
    try:
        plate = core.drawn_plate(source, base, mattes, chosen, picture, at, casts)
    except ValueError as error:
        sys.exit(str(error))
    for i in chosen:  # what each throws on the scene: its shadow goes when it goes
        if i in casts and casts[i].any():
            core.write_video(casts[i], bundle / f"cast_{i}.mkv", W, H, "gray")
            say(f"{info['layers'][i].get('word') or 'layer ' + str(i + 1)}: its shadow goes with it")
        else:
            (bundle / f"cast_{i}.mkv").unlink(missing_ok=True)
    core.write_video(plate, bundle / "plate_drawn.mkv", W, H)
    info["plates"]["drawn"] = "plate_drawn.mkv"
    info["drawn_layers"] = sorted(set(info.get("drawn_layers") or []) | set(chosen))
    info["plate"] = "drawn"
    bundle_atlas(bundle, info, source, near, plate, mattes)
    info.setdefault("timing", {})["fill_s"] = round(time.time() - started, 2)
    (bundle / "layers.json").write_text(json.dumps(info))
    say(json.dumps({"outputs": [str(bundle / "atlas.mp4"), str(bundle / "layers.json")], "action": "layers-fill", "layers": chosen,
                    "frame": at, "fill_s": round(time.time() - started, 1)}))


def render(args) -> None:
    import torch

    started = time.time()
    bundle = Path(args.bundle)
    edits = json.loads(Path(args.edits).read_text())
    info, source, mattes, near = load_bundle(bundle)
    paints = load_paints(bundle, info)
    casts = load_casts(bundle, info)
    W, H = info["size"]
    name = info["plates"].get(edits.get("plate") or info.get("plate", "quick")) or info["plates"]["quick"]
    plate = core.read_video(bundle / name, W, H)[:info["frames"]]
    renderer = core.Renderer(info, edits)
    device = renderer.device
    say(f"rendering {info['frames']} frames of {W}x{H} on {device}: {core.edits_summary(edits)}")
    timing = {"load_s": round(time.time() - started, 2)}
    t = time.time()
    final = np.empty_like(source)
    pack = bool(args.resolve)
    overlays = np.zeros((len(source), H, W, 4), np.uint8) if pack else None
    for i in range(len(source)):
        to = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
        src = to(source[i]).permute(2, 0, 1).float() / 255
        pl = to(plate[i]).permute(2, 0, 1).float() / 255
        mt = torch.stack([to(m[i]).float() / 255 for m in mattes]) if mattes else torch.zeros((0, H, W), device=device)
        nr = to(near[i])
        pt = {k: to(m[i]).float() / 255 for k, m in enumerate(paints) if m is not None}
        ct = {k: to(m[i]).float() / 255 for k, m in enumerate(casts) if m is not None}
        if pack:
            out, colour, alpha = renderer.frame(i, src, pl, mt, nr, overlay=True, paints=pt, casts=ct)
            overlays[i] = (torch.cat([colour, alpha[None]]).permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
        else:
            out = renderer.frame(i, src, pl, mt, nr, paints=pt, casts=ct)
        final[i] = (out.permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
        if i % 24 == 0:
            say(f"step {i + 1}/{len(source)}")
    if device == "cuda":
        torch.cuda.synchronize()
    timing["render_s"] = round(time.time() - t, 2)
    t = time.time()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    sound = str(bundle / info["sound"]) if info.get("sound") and (bundle / info["sound"]).is_file() else None
    core.write_video(final, target, W, H, codec=["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow",
                                                 "-crf", "12", "-pix_fmt", "yuv420p", *core.BT709, "-movflags", "+faststart"],
                     audio=sound)
    timing["encode_s"] = round(time.time() - t, 2)
    outputs = [str(target)]
    if pack:
        t = time.time()
        outputs.append(str(resolve_pack(Path(args.resolve), info, source, mattes, near, plate, final, overlays, edits, sound)))
        timing["resolve_s"] = round(time.time() - t, 2)
    timing["total_s"] = round(time.time() - started, 2)
    say(json.dumps({"outputs": outputs, "action": "layers-render", "timing": timing}))


PRORES_4444 = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16", "-vendor", "apl0"]
PRORES_444 = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuv444p10le", "-vendor", "apl0"]


def resolve_pack(target: Path, info, source, mattes, near, plate, final, overlays, edits, sound) -> Path:
    """A folder for DaVinci Resolve, zipped: stack the files bottom to top as numbered and the picture is the final."""

    import torch

    W, H = info["size"]
    with tempfile.TemporaryDirectory(prefix="studio-resolve-") as scratch:
        folder = Path(scratch) / target.stem
        folder.mkdir()
        core.write_video(plate, folder / "01 clean plate.mov", W, H, codec=PRORES_444)
        # each layer goes to Resolve where it is in the clip: a move made here is Resolve's to make again
        renderer = core.Renderer(info, {**edits, "depth": {}, "signs": [], "layers": [{**layer, "move": None} for layer in edits.get("layers") or []]})
        for i, (layer, matte) in enumerate(zip(info["layers"], mattes)):
            word = "".join(c if c.isalnum() or c in " -" else "_" for c in layer["word"])[:40]

            def frames(i=i, matte=matte):
                for t in range(len(source)):
                    src = torch.from_numpy(source[t]).to(renderer.device).permute(2, 0, 1).float() / 255
                    one = torch.zeros((len(mattes), H, W), device=renderer.device)
                    one[i] = torch.from_numpy(matte[t]).to(renderer.device).float() / 255
                    picture = renderer.frame(t, src, src, one, torch.zeros((H, W), device=renderer.device))
                    rgb = (picture.permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
                    yield np.concatenate([rgb, matte[t][..., None]], -1)
            chosen = edits.get("layers") or []
            hidden = i < len(chosen) and not chosen[i].get("show", True)
            core.write_video(frames(), folder / f"{i + 2:02d} {word}{' (hidden)' if hidden else ''}.mov", W, H, "rgba", PRORES_4444)
        n = len(mattes) + 2
        core.write_video(overlays, folder / f"{n:02d} text and signs.mov", W, H, "rgba", PRORES_4444)
        core.write_video((np.repeat((np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, -1) for d in near),
                         folder / "depth pass (near is white).mov", W, H, codec=PRORES_444)
        core.write_video(final, folder / "final.mov", W, H, codec=["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"],
                         audio=sound)
        (folder / "README.txt").write_text(
            "Layers for DaVinci Resolve\n\n"
            "Put the numbered files on video tracks from the bottom up (01 on track 1). Each layer carries its matte as alpha,\n"
            "with its recolour applied; a hidden layer is included and can be switched off. 'text and signs' is the text and\n"
            "sign replacement alone over transparency. 'depth pass' is the clip's depth, near white and far black, for fog or\n"
            "a depth-of-field effect in the Color page. 'final.mov' is the picture as the studio rendered it.\n\n"
            f"Edits: {core.edits_summary(edits)}\n")
        target.parent.mkdir(parents=True, exist_ok=True)
        made = shutil.make_archive(str(target.with_suffix("")), "zip", folder.parent, folder.name)
    return Path(made)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("find")
    f.add_argument("--video", required=True); f.add_argument("--words", required=True); f.add_argument("-o", "--output", required=True)
    f.add_argument("--depth", choices=("mono", "off"), default="mono")
    f.add_argument("--resolution", type=int, default=756, help="the depth model's longest side (a multiple of 14)")
    f.add_argument("--threshold", type=float, default=0.4); f.add_argument("--interval", type=int, default=4)
    f.add_argument("--longest", type=int, default=LONGEST)
    f.add_argument("--frames", type=int, default=0, help="at most this many frames (0: the clip's, up to 15 s)")
    pk = sub.add_parser("pick")
    pk.add_argument("--video", required=True); pk.add_argument("--pick", required=True); pk.add_argument("-o", "--output", required=True)
    pk.add_argument("--longest", type=int, default=LONGEST)
    c = sub.add_parser("clean")
    c.add_argument("--bundle", required=True); c.add_argument("--layers", required=True); c.add_argument("--lora", required=True)
    c.add_argument("--window", type=int, default=22); c.add_argument("--steps", type=int, default=12)
    c.add_argument("--seed", type=int, default=904234); c.add_argument("--expand", type=int, default=5)
    c.add_argument("--again", type=int, default=3); c.add_argument("--prompt", default="")
    ff = sub.add_parser("fill-frame")
    ff.add_argument("--bundle", required=True); ff.add_argument("--layers", required=True)
    fl = sub.add_parser("fill")
    fl.add_argument("--bundle", required=True); fl.add_argument("--layers", required=True); fl.add_argument("--picture", default="")
    r = sub.add_parser("render")
    r.add_argument("--bundle", required=True); r.add_argument("--edits", required=True); r.add_argument("-o", "--output", required=True)
    r.add_argument("--resolve", default="", help="also write the Resolve folder, zipped, here")
    args = parser.parse_args()
    {"find": find, "pick": pick, "clean": clean, "fill-frame": fill_frame, "fill": fill, "render": render}[args.action](args)


if __name__ == "__main__":
    main()
