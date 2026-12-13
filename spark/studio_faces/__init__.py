"""ComfyUI nodes of Fix far faces (app/faces.py, spark/spark_faces.py): what the studio adds around the redraw.

The redraw itself is ComfyUI-H3-FaceRefine by Carasibana (MIT, installed by spark/setup-faces.sh at a pinned commit):
its tracker crops one person's face large, MiniMax H3 redraws the crop, and its stitch pastes the face back. These
three nodes are the studio's own and stand beside it:

- StudioFacePick: the person the studio found and followed (spark/faces_core.py), handed to the tracker in the form
  it takes instead of running a detector of its own.
- StudioFaceFade: how much of the redrawn face is pasted, by the size of the face in the clip: all of it far from the
  camera, none of it close, so a close-up stays as the clip has it. (The rule is PixelAI Labs' Face Size Fade idea.)
- StudioFaceSound: the clip's own sound as the redraw's sound, held still while the picture is drawn, so the mouth
  follows what is said.

spark/comfy.sh copies this folder into ComfyUI/custom_nodes/studio_faces when the FaceRefine pack is installed.
"""

import copy
import json

import torch


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class StudioFacePick:
    CATEGORY = "studio/faces"
    RETURN_TYPES = ("H3FACEPICK",)
    RETURN_NAMES = ("face_pick",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pick": ("STRING", {"multiline": True, "default": "",
                                                 "tooltip": "One person's boxes as JSON (spark/faces_core.py: pick)."})}}

    def run(self, pick):
        try:
            found = json.loads(pick)
        except ValueError as error:
            raise ValueError(f"the pick is not JSON: {error}") from None
        for key in ("boxes", "confs", "frames", "src_size", "picks"):
            if key not in found:
                raise ValueError(f"the pick has no {key}")
        if len(found["boxes"]) != int(found["frames"]) or len(found["confs"]) != int(found["frames"]):
            raise ValueError("the pick's boxes do not cover its frames")
        found["segments"] = [tuple(int(v) for v in s) for s in found.get("segments") or [(0, int(found["frames"]))]]
        found["src_size"] = tuple(int(v) for v in found["src_size"])
        return (found,)


class StudioFaceFade:
    CATEGORY = "studio/faces"
    RETURN_TYPES = ("H3FACEXFORM", "STRING")
    RETURN_NAMES = ("transform", "report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "transform": ("H3FACEXFORM",),
            "full_below": ("FLOAT", {"default": 110.0, "min": 4.0, "max": 4096.0, "step": 1.0,
                                     "tooltip": "A face this high or smaller (on a frame 1080 high) is pasted whole."}),
            "none_above": ("FLOAT", {"default": 180.0, "min": 4.0, "max": 8192.0, "step": 1.0,
                                     "tooltip": "A face this high or larger (on a frame 1080 high) is left as the clip has it."}),
            "crop_factor": ("FLOAT", {"default": 3.0, "min": 1.2, "max": 8.0, "step": 0.1,
                                      "tooltip": "The tracker's crop_factor: the crop is this many face heights."}),
        }, "optional": {
            "scale": ("STRING", {"default": "", "multiline": True,
                                 "tooltip": "A JSON list, one number from 0 to 1 a frame, the paste is multiplied by: "
                                            "the studio's measure of how far the head is turned away. Empty: 1."}),
        }}

    def run(self, transform, full_below, none_above, crop_factor, scale=""):
        out = copy.copy(transform)
        tall = float((transform.get("src_size") or (0, 1080))[1] or 1080)
        low, high = full_below * tall / 1080.0, none_above * tall / 1080.0
        high = max(high, low + 1.0)
        boxes = transform["boxes"]
        before = list(transform.get("weights") or [1.0] * len(boxes))
        by = [max(0.0, min(1.0, float(v))) for v in json.loads(scale)] if isinstance(scale, str) and scale.strip() else []
        weights, whole, none = [], 0, 0
        for index, box in enumerate(boxes):
            face = float(box[3]) / float(crop_factor)
            keep = (1.0 - _smooth((face - low) / (high - low))) * (by[index] if index < len(by) else 1.0)
            whole += keep >= 0.999
            none += keep <= 0.001
            weights.append((before[index] if index < len(before) else 1.0) * keep)
        out["weights"] = weights
        return (out, f"face fade: {len(boxes)} frames, pasted whole in {whole}, left alone in {none}, fading in {len(boxes) - whole - none}")


class StudioFaceSound:
    CATEGORY = "studio/faces"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"av_latent": ("LATENT",), "audio_vae": ("VAE",)},
                "optional": {"audio": ("AUDIO", {"tooltip": "The clip's own sound. Without it the redraw is drawn to silence."})}}

    def run(self, av_latent, audio_vae, audio=None):
        import comfy.nested_tensor

        samples = av_latent.get("samples")
        if samples is None or not getattr(samples, "is_nested", False):
            raise ValueError("StudioFaceSound takes MiniMax H3's joint picture-and-sound latent")
        parts = list(samples.unbind())
        picture, sound = parts[0], parts[1]
        held = torch.zeros_like(sound)
        if audio is not None and audio.get("waveform") is not None and audio["waveform"].shape[-1] > 0:
            import torchaudio

            wave, rate = audio["waveform"][:1], int(audio["sample_rate"])
            wanted = int(getattr(audio_vae, "audio_sample_rate", 32000))
            if rate != wanted:
                wave = torchaudio.functional.resample(wave, rate, wanted)
            heard = audio_vae.encode(wave.movedim(1, -1))
            span = min(heard.shape[-1], held.shape[-1])
            held[..., :span] = heard[..., :span].to(held.device, held.dtype)
        out = dict(av_latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((picture, held, *parts[2:]))
        # the picture is drawn, the sound is not: the sampler leaves a masked-out stream as it was given
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((torch.ones_like(picture), torch.zeros_like(held),
                                                             *[torch.zeros_like(p) for p in parts[2:]]))
        return (out,)


NODE_CLASS_MAPPINGS = {"StudioFacePick": StudioFacePick, "StudioFaceFade": StudioFaceFade, "StudioFaceSound": StudioFaceSound}
NODE_DISPLAY_NAME_MAPPINGS = {"StudioFacePick": "Studio Face Pick", "StudioFaceFade": "Studio Face Fade", "StudioFaceSound": "Studio Face Sound"}
