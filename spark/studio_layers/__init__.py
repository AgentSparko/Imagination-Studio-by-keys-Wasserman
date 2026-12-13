"""ComfyUI nodes for Layers (app/layers.py, spark/spark_layers.py): the objects a few words name, found and followed
through a clip, and the clip's depth, written as files the studio reads.

StudioLayersFind   each word is found by SAM 3.1 (ComfyUI's own SAM 3 model) on the first frame it appears in; every
                   object found is followed through the clip in one multiplexed tracking pass (SAM 3.1 tracks up to 16
                   objects for the cost of one). A word marked "new" (a crowd: people walking in later) gets its own
                   pass that keeps finding new ones as they enter. Each word's objects become one layer: the tracker's
                   mask (1008x1008) brought to the clip's size and its edge refined against the picture itself (a
                   guided filter), so hair and fingers follow the picture rather than the tracker's grid.
                   A thing can also be picked on the picture in place of a word: a click on it (SAM's point prompt,
                   more clicks add to it or take a part away) or a line drawn round it (what SAM finds in the line's
                   box, kept to the line; the drawn area itself where SAM finds nothing there). It is followed from the
                   frame it was picked on, forwards and backwards.
StudioLayersPick   what one such click or line catches on one frame, as a mask file: the page shows it before the clip
                   is gone through.
StudioLayersDepth  Depth Anything 3 Mono-Large (ComfyUI's own nodes' model), one frame at a time. Each frame's depth is put
                   on one scale with the frames before it, so the depth does not breathe from frame to frame, and its
                   edges are refined against the picture as the masks are.

Both write numpy files (uint8 mattes, float16 nearness) and a timing file into ComfyUI's output folder and list them as
outputs, the way a save node does. spark/comfy.sh copies this folder into ComfyUI/custom_nodes/studio_layers.
"""

import json
import os
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import folder_paths


def _folder(name: str) -> tuple[str, str]:
    sub = os.path.join("studio", name or f"layers_{uuid.uuid4().hex[:8]}")
    path = os.path.join(folder_paths.get_output_directory(), sub)
    os.makedirs(path, exist_ok=True)
    return path, sub


def _record(path: str, sub: str, name: str) -> dict:
    return {"filename": name, "subfolder": sub, "type": "output"}


def box(x: torch.Tensor, r: int) -> torch.Tensor:
    """The mean over a (2r+1) square, edges counted only where the picture is: x is [B, C, H, W]."""

    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def guided(guide: torch.Tensor, p: torch.Tensor, r: int, eps: float, scale: int = 2) -> torch.Tensor:
    """He, Sun and Tang's guided filter, the fast form (worked out at 1/scale, applied at full size): p's edges follow
    guide's. guide and p are [B, 1, H, W] in 0..1."""

    H, W = guide.shape[-2:]
    if scale > 1:
        g = F.interpolate(guide, scale_factor=1 / scale, mode="bilinear", align_corners=False)
        q = F.interpolate(p, size=g.shape[-2:], mode="bilinear", align_corners=False)
        rr = max(1, r // scale)
    else:
        g, q, rr = guide, p, r
    mg, mq = box(g, rr), box(q, rr)
    a = (box(g * q, rr) - mg * mq) / (box(g * g, rr) - mg * mg + eps)
    b = mq - a * mg
    a, b = box(a, rr), box(b, rr)
    if scale > 1:
        a = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
        b = F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
    return a * guide + b


def grow(mask: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(mask, 2 * r + 1, stride=1, padding=r) if r > 0 else mask


def refine(images: torch.Tensor, masks: torch.Tensor, device, chunk: int = 8) -> torch.Tensor:
    """Soft mattes at the picture's size from hard masks at any size: masks [N, h, w] (0/1) -> uint8 [N, H, W].
    The guided filter only changes a band around the mask's edge: well inside stays 1, well outside stays 0."""

    N, H, W = images.shape[0], images.shape[1], images.shape[2]
    r = max(2, round(min(H, W) / 160))
    out = torch.empty((N, H, W), dtype=torch.uint8)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        rgb = images[s:e, ..., :3].to(device, torch.float32).movedim(-1, 1)
        gray = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3])
        m = masks[s:e].to(device, torch.float32).unsqueeze(1)
        if m.shape[-2:] != (H, W):
            m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)
        hard = (m > 0.5).float()
        q = guided(gray, m, r, 1e-3).clamp(0, 1)
        band_out = grow(hard, 2 * r)            # beyond this the matte is 0
        band_in = 1 - grow(1 - hard, 2 * r)     # within this it is 1
        q = torch.maximum(q * band_out, band_in)
        out[s:e] = (q[:, 0] * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu()
    return out


def _encode(clip, word: str, device, dtype):
    from comfy_extras.nodes_sam3 import _extract_text_prompts

    tokens = clip.tokenize(word)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    return _extract_text_prompts(conditioning, device, dtype)


def _detect(sam3, model, frame_hwc: torch.Tensor, prompts, threshold: float, most: int, device, dtype, refine_iterations=2):
    """The objects one text prompt names in one frame: a list of full-size [H, W] masks and their scores."""

    from comfy_extras.nodes_sam3 import _refine_mask

    H, W = frame_hwc.shape[0], frame_hwc.shape[1]
    image_in = comfy.utils.common_upscale(frame_hwc[None, ..., :3].movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")
    frame = image_in.to(device=device, dtype=dtype)
    found = []
    for emb, mask, _ in prompts:
        results = sam3(frame, text_embeddings=emb, text_mask=mask, boxes=None, threshold=threshold, orig_size=(H, W))
        probs = results["scores"][0].sigmoid()
        keep = probs > threshold
        boxes, scores, masks = results["boxes"][0][keep].cpu(), probs[keep].cpu(), results["masks"][0][keep]
        order = scores.argsort(descending=True)[:most]
        for i in order.tolist():
            m = _refine_mask(sam3, frame_hwc.to(device), masks[i], boxes[i], H, W, device, dtype, refine_iterations)
            found.append((m[0].float().cpu(), float(scores[i])))
    return found


def outline(points: list, H: int, W: int, device) -> torch.Tensor:
    """The inside of a closed line (points in 0..1 of the picture, x then y) as a [H, W] bool mask: even-odd fill."""

    Y = ((torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H)[:, None]
    X = ((torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W)[None, :]
    inside = torch.zeros((H, W), dtype=torch.bool, device=device)
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        if y1 != y2:
            inside ^= ((y1 > Y) != (y2 > Y)) & (X < (x2 - x1) * (Y - y1) / (y2 - y1) + x1)
    return inside


def _picked(sam3, frame_hwc: torch.Tensor, pick: dict, device, dtype, refine_iterations: int = 2):
    """What a click or a drawn line on the picture catches in one frame: a full-size [H, W] mask (0/1, CPU), or None.
    pick: {"points": [[x, y], ...], "minus": [[x, y], ...]} or {"lasso": [[x, y], ...]}, all in 0..1 of the picture."""

    H, W = frame_hwc.shape[0], frame_hwc.shape[1]
    image_in = comfy.utils.common_upscale(frame_hwc[None, ..., :3].movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")
    frame = image_in.to(device=device, dtype=dtype)

    def segment(**prompt) -> torch.Tensor:
        logit = sam3.forward_segment(frame, **prompt)
        for _ in range(max(0, refine_iterations - 1)):
            logit = sam3.forward_segment(frame, mask_inputs=logit)
        return F.interpolate(logit.float(), size=(H, W), mode="bilinear", align_corners=False).reshape(-1, H, W)[0] > 0

    lasso = pick.get("lasso")
    if lasso:
        drawn = outline(lasso, H, W, device)
        if not drawn.any():
            return None
        xs, ys = [x for x, _ in lasso], [y for _, y in lasso]
        corners = torch.tensor([[[min(xs) * 1008, min(ys) * 1008], [max(xs) * 1008, max(ys) * 1008]]], device=device, dtype=dtype)
        near = grow(drawn[None, None].float(), max(2, round(min(H, W) / 120)))[0, 0] > 0
        caught = segment(box_inputs=corners) & near
        # a line round a thing catches the thing; a line round a patch of wall is that patch
        mask = caught if caught.sum() >= 0.25 * drawn.sum() else drawn
    else:
        points, minus = list(pick.get("points") or []), list(pick.get("minus") or [])
        if not points:
            return None
        coords = torch.tensor([[[x * 1008, y * 1008] for x, y in points + minus]], dtype=dtype, device=device)
        labels = torch.tensor([[1] * len(points) + [0] * len(minus)], dtype=torch.int32, device=device)
        mask = segment(point_inputs={"point_coords": coords, "point_labels": labels})
    return mask.float().cpu() if mask.any() else None


def _track(sam3, images: torch.Tensor, initial, text_prompts, threshold, most, interval, device, dtype):
    """forward_video over `images` ([N, H, W, C]); returns per-object hard masks [n_obj, N, h, w] (bool, CPU)."""

    from comfy.ldm.sam3.tracker import unpack_masks

    frames_in = images[..., :3].movedim(-1, 1)
    init = initial.unsqueeze(1).to(device=device, dtype=dtype) if initial is not None else None
    result = sam3.forward_video(images=frames_in, initial_masks=init, pbar=comfy.utils.ProgressBar(images.shape[0]),
                                text_prompts=text_prompts, new_det_thresh=threshold, max_objects=most,
                                detect_interval=interval, target_device=device, target_dtype=dtype)
    packed = result["packed_masks"]
    if packed is None:
        return None
    return torch.stack([unpack_masks(packed[:, i]).bool() for i in range(packed.shape[1])])


class StudioLayersFind:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "model": ("MODEL",), "clip": ("CLIP",),
            "words": ("STRING", {"default": "[]", "multiline": True,
                                 "tooltip": 'JSON: [{"word": "yellow raincoat", "most": 1, "new": false}, ...]'}),
            "threshold": ("FLOAT", {"default": 0.4, "min": 0.05, "max": 0.95, "step": 0.01}),
            "interval": ("INT", {"default": 4, "min": 1, "max": 48, "tooltip": "a 'new' word looks for newcomers every N frames"}),
            "folder": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "studio"

    def run(self, images, model, clip, words, threshold, interval, folder):
        wanted = json.loads(words)
        path, sub = _folder(folder)
        N, H, W = images.shape[0], images.shape[1], images.shape[2]
        mm.load_model_gpu(model)
        device = mm.get_torch_device()
        dtype = model.model.get_dtype()
        sam3 = model.model.diffusion_model
        timing, report = {}, []
        started = time.time()
        # 1. each word found where it first appears (the first frame, else every 6th frame after it)
        found = []
        with torch.inference_mode():
            for index, item in enumerate(wanted):
                word, most = str(item["word"]).strip(), int(item.get("most") or 1)
                pick = item.get("pick")
                if pick:    # picked on the picture: the word is only its name
                    at = max(0, min(N - 1, int(pick.get("frame") or 0)))
                    mask = _picked(sam3, images[at], pick, device, dtype)
                    found.append({"index": index, "word": word, "most": 1, "new": False, "anchor": at if mask is not None else None,
                                  "objects": [(mask, 1.0)] if mask is not None else [], "prompts": None})
                    continue
                prompts = _encode(clip, word, device, dtype)
                anchor, objects = None, []
                for f in [0] + list(range(6, N, 6)):
                    objects = _detect(sam3, model, images[f], prompts, threshold, most, device, dtype)
                    if objects:
                        anchor = f
                        break
                found.append({"index": index, "word": word, "most": most, "new": bool(item.get("new")), "anchor": anchor,
                              "objects": objects, "prompts": prompts})
        timing["find_s"] = round(time.time() - started, 2)
        # 2. tracking: every object found on the first frame in one multiplexed pass; a word first seen later is
        # followed forwards and backwards from its frame; a "new" word in a pass of its own that keeps detecting
        started = time.time()
        hard = {i: None for i in range(len(found))}
        passes = 0
        with torch.inference_mode():
            first = [w for w in found if w["anchor"] == 0 and not w["new"] and w["objects"]]
            for group in [first] if first else []:
                masks = torch.stack([m for w in group for m, _ in w["objects"]])
                tracked = _track(sam3, images, masks, None, threshold, masks.shape[0], 1, device, dtype)
                passes += 1
                at = 0
                for w in group:
                    n = len(w["objects"])
                    hard[w["index"]] = tracked[at:at + n].any(0) if tracked is not None else None
                    at += n
            done = {w["index"] for w in first}
            for w in found:
                if w["index"] in done:
                    continue
                if w["new"]:
                    init = torch.stack([m for m, _ in w["objects"]]) if w["anchor"] == 0 and w["objects"] else None
                    tracked = _track(sam3, images, init, [(e, m) for e, m, _ in w["prompts"]], threshold,
                                     max(w["most"], 1), interval, device, dtype)
                    passes += 1
                    hard[w["index"]] = tracked.any(0) if tracked is not None else None
                elif w["objects"]:
                    a = w["anchor"]
                    masks = torch.stack([m for m, _ in w["objects"]])
                    ahead = _track(sam3, images[a:], masks, None, threshold, masks.shape[0], 1, device, dtype)
                    back = _track(sam3, torch.flip(images[:a + 1], [0]), masks, None, threshold, masks.shape[0], 1, device, dtype) if a > 0 else None
                    passes += 2 if a > 0 else 1
                    parts = []
                    if back is not None:
                        parts.append(torch.flip(back.any(0), [0])[:-1])
                    if ahead is not None:
                        parts.append(ahead.any(0))
                    hard[w["index"]] = torch.cat(parts) if parts else None
        timing["track_s"] = round(time.time() - started, 2)
        timing["track_passes"] = passes
        # 3. soft mattes at the clip's size, written one file a layer
        started = time.time()
        records = []
        for w in found:
            masks = hard[w["index"]]
            name = f"matte_{w['index']}.npy"
            if masks is None:
                matte = np.zeros((N, H, W), np.uint8)
            else:
                matte = refine(images, masks, device).numpy()
            np.save(os.path.join(path, name), matte)
            records.append(_record(path, sub, name))
            share = (matte > 127).reshape(N, -1).mean(1)
            report.append({"word": w["word"], "anchor": w["anchor"], "objects": len(w["objects"]), "new": w["new"],
                           "scores": [round(s, 3) for _, s in w["objects"]], "frames_seen": int((share > 0).sum()),
                           "mean_cover": round(float(share.mean()), 4)})
        timing["matte_s"] = round(time.time() - started, 2)
        with open(os.path.join(path, "find.json"), "w") as out:
            json.dump({"layers": report, "timing": timing, "size": [W, H], "frames": N}, out)
        records.append(_record(path, sub, "find.json"))
        return {"ui": {"layers": records}}


class StudioLayersPick:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "model": ("MODEL",),
            "pick": ("STRING", {"default": "{}", "multiline": True,
                                "tooltip": 'JSON: {"points": [[0.4, 0.5]], "minus": []} or {"lasso": [[0.1, 0.1], ...]}, in 0..1 of the picture'}),
            "folder": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "studio"

    def run(self, image, model, pick, folder):
        path, sub = _folder(folder)
        H, W = image.shape[1], image.shape[2]
        mm.load_model_gpu(model)
        device = mm.get_torch_device()
        with torch.inference_mode():
            mask = _picked(model.model.diffusion_model, image[0], json.loads(pick), device, model.model.get_dtype())
        hard = (mask.numpy() > 0.5) if mask is not None else np.zeros((H, W), bool)
        np.save(os.path.join(path, "pick.npy"), hard.astype(np.uint8) * 255)
        with open(os.path.join(path, "pick.json"), "w") as out:
            json.dump({"cover": round(float(hard.mean()), 5), "size": [W, H]}, out)
        return {"ui": {"layers": [_record(path, sub, "pick.npy"), _record(path, sub, "pick.json")]}}


def _stabilise(disparity: list, valid=None) -> list:
    """Each frame's disparity put on the scale of the frames before it (a least-squares scale and shift against the
    previous, already stabilised frame, on a sample of points): a monocular model's per-frame scale no longer makes
    the depth breathe."""

    out = [disparity[0]]
    for i in range(1, len(disparity)):
        cur, ref = disparity[i], out[-1]
        x, y = cur.flatten(), ref.flatten()
        if x.numel() > 50_000:
            pick = torch.randint(0, x.numel(), (50_000,), device=x.device)
            x, y = x[pick], y[pick]
        A = torch.stack([x, torch.ones_like(x)], 1)
        sol = torch.linalg.lstsq(A, y[:, None]).solution
        a, b = float(sol[0]), float(sol[1])
        if not (a > 0 and np.isfinite(a) and np.isfinite(b)):
            a, b = 1.0, 0.0
        out.append(cur * a + b)
    return out


class StudioLayersDepth:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "da3_model": ("DA3_MODEL",),
            "resolution": ("INT", {"default": 756, "min": 140, "max": 2520, "step": 14}),
            "stabilise": ("BOOLEAN", {"default": True}),
            "folder": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "studio"

    def run(self, images, da3_model, resolution, stabilise, folder):
        from comfy.ldm.depth_anything_3 import preprocess as da3_preprocess

        path, sub = _folder(folder)
        N, H, W = images.shape[0], images.shape[1], images.shape[2]
        started = time.time()
        mm.load_model_gpu(da3_model)
        net = da3_model.model.diffusion_model
        device = mm.get_torch_device()
        dtype = net.dtype if net.dtype is not None else torch.float32
        depth, sky = [], []
        with torch.inference_mode():
            for i in range(N):
                x = da3_preprocess.preprocess_image(images[i:i + 1, ..., :3].to(device), process_res=resolution,
                                                    method="upper_bound_resize").to(dtype=dtype)
                out = net(x)
                depth.append(out["depth"].float().reshape(-1, *out["depth"].shape[-2:])[0])
                if "sky" in out:
                    sky.append(out["sky"].float().reshape(-1, *out["sky"].shape[-2:])[0])
            timing_model = time.time() - started
            disparity = [1.0 / d.clamp(min=1e-4) for d in depth]
            if stabilise:
                disparity = _stabilise(disparity)
            stack = torch.stack(disparity)
            sample = stack.flatten()
            if sample.numel() > 2_000_000:
                sample = sample[torch.randint(0, sample.numel(), (2_000_000,), device=sample.device)]
            lo, hi = torch.quantile(sample, 0.01), torch.quantile(sample, 0.99)
            near = ((stack - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)   # 1 near, 0 far, one scale for the clip
            if sky:
                near = torch.where(torch.stack(sky) > 0.5, torch.zeros_like(near), near)
            # to the clip's size, edges refined against the picture
            result = np.empty((N, H, W), np.float16)
            r = max(2, round(min(H, W) / 160))
            for s in range(0, N, 8):
                e = min(N, s + 8)
                rgb = images[s:e, ..., :3].to(device, torch.float32).movedim(-1, 1)
                gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
                d = F.interpolate(near[s:e, None].float(), size=(H, W), mode="bilinear", align_corners=False)
                d = guided(gray, d, r, 4e-3).clamp(0, 1)   # edges from the picture, not its texture
                result[s:e] = d[:, 0].half().cpu().numpy()
        np.save(os.path.join(path, "depth.npy"), result)
        timing = {"depth_s": round(time.time() - started, 2), "depth_model_s": round(timing_model, 2),
                  "resolution": resolution, "stabilised": bool(stabilise)}
        with open(os.path.join(path, "depth.json"), "w") as out:
            json.dump(timing, out)
        return {"ui": {"layers": [_record(path, sub, "depth.npy"), _record(path, sub, "depth.json")]}}


NODE_CLASS_MAPPINGS = {"StudioLayersFind": StudioLayersFind, "StudioLayersDepth": StudioLayersDepth, "StudioLayersPick": StudioLayersPick}
NODE_DISPLAY_NAME_MAPPINGS = {"StudioLayersFind": "Layers: find and follow (SAM 3.1)",
                              "StudioLayersPick": "Layers: what a click or a drawn line catches (SAM 3.1)",
                              "StudioLayersDepth": "Layers: depth (Depth Anything 3)"}
