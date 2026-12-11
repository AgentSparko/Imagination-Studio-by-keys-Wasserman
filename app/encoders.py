"""Which MiniMax H3 text encoder a clip runs with, when nobody named one.

The regular encoder softens or ignores a prompt with weapons, blood or a death in it: a gunshot comes out as a person
standing still, a wound comes out clean. The heretic encoder (qwen3vl_32b_heretic_minimax_h3_nvfp4) follows such a
prompt on FastH3, measured on three DGX Sparks. So a clip whose prompt describes that kind of action gets the heretic
encoder when this machine has it, and every other clip keeps the regular one. A text encoder the person or the agent
names is always kept as it is, and "regular" keeps the regular one.

Only single clips from text or a first frame on FastH3 are chosen for: a clip from reference pictures, a LoRA or the
MiniMax H3 base runs another route, where the choice was not measured.
"""

from __future__ import annotations

import re

HERETIC = "qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors"
KINDS = ("video", "long")

# Words for the action the regular encoder will not draw. "shot" alone is a film word (a close shot, a wide shot in the
# forest, a tracking shot through the corridor, an overhead shot down the stairs), so only a person being shot counts:
# "is shot", "shot dead", or shot in or through a part of the body. "shoot" is left out for the same reason (a photo
# shoot), and "shoots at" does not count when what is aimed at is a basket, a goal or a camera. A killer whale is a whale.
_ACTION = re.compile(
    r"\b("
    r"guns?|gunshots?|gunfire|gunman|gunmen|pistols?|handguns?|revolvers?|rifles?|shotguns?|firearms?|"
    r"bullets?|muzzle flash|bullet wounds?|"
    r"(?:is|was|gets|got|being|been) shot|shot dead|shot (?:in|through) (?:the|his|her|their) (?:head|chest|back|heart|stomach|neck|face|leg|arm|shoulder)|"
    r"shoots? (?:him|her|them|at(?! (?:the |a |an )?(?:basket|hoop|rim|goal|net|target|camera|lens|stars?|moon)\b))|"
    r"blood(?:y|ied|stained)?|bleed(?:s|ing)?|gore|gory|"
    r"kill(?:s|ed|ing)?|killers?(?! whales?\b)|murder(?:s|ed|ing|er)?|slaughter(?:s|ed)?|massacre|execut(?:es|ed|ion)|"
    r"stab(?:s|bed|bing)?|slash(?:es|ed)? (?:his|her|their) throat|"
    r"corpses?|dead bod(?:y|ies)|wounds?|wounded|"
    r"decapitat\w*|dismember\w*|tortur\w*|"
    r"overdos\w*|cocaine|heroin"
    r")\b",
    re.IGNORECASE,
)


def needs_heretic(prompt: str) -> bool:
    """Whether a prompt describes violent or mature action the regular encoder softens."""
    return bool(_ACTION.search(prompt or ""))


def choose(kind: str, params: dict, offered: dict, environment: str = "regular") -> dict:
    """The job's settings with a text encoder chosen for it, or the same settings when there is nothing to choose:
    a text encoder already named, a machine-wide one (TEXT_ENCODER), another route, or no heretic file here."""

    if kind not in KINDS or params.get("text_encoder") not in (None, ""):
        return params
    if environment not in ("", "regular"):
        return params
    if params.get("references") or params.get("reference_videos") or params.get("reference_audios") \
            or params.get("loras") or params.get("base") == "h3":
        return params
    if HERETIC not in offered or not needs_heretic(params.get("prompt") or ""):
        return params
    return {**params, "text_encoder": HERETIC, "text_encoder_chosen": "auto"}
