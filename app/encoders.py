"""Which MiniMax H3 text encoder a clip runs with, when nobody named one.

The regular encoder softens or ignores a prompt with weapons, blood or a death in it: a gunshot comes out as a person
standing still, a wound comes out clean. The heretic encoder (qwen3vl_32b_heretic_minimax_h3_nvfp4) follows such a
prompt on FastH3, measured on three DGX Sparks. So a clip whose prompt describes that kind of action, or nudity and
sex between adults, hard drug use or self-harm, gets the heretic encoder when this machine has it, and every other
clip keeps the regular one. A text encoder the person or the agent names is always kept as it is, and "regular" keeps
the regular one.

What a prompt asks for is read three ways, in this order. Whoever queues the clip may say so ("mature": true or
false in the job's settings: the agent does, from what the filmmaker asked for, and false keeps the regular encoder
whatever the words). Then the prompt's words (_ACTION, _ADULT). Then its meaning: a prompt whose words say nothing
is put to the local model (ask, read, judged). That costs under a second on a DGX Spark when the model is loaded.
When it is not, loading it takes about half a minute, so it is loaded only for a prompt with a word that could go
either way (_HINT: fires, a blade, a bed, a robe, a needle) and an everyday prompt is not held up. A job that holds
the model's memory, or no local model at all, leaves the words to decide. The heretic encoder is never chosen for sexual content when the prompt
names a child or a teenager (_MINOR): only violent action passes there.

Only single clips from text or a first frame on FastH3 are chosen for: a clip from reference pictures, a LoRA or the
MiniMax H3 base runs another route, where the choice was not measured.
"""

from __future__ import annotations

import json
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


# Nudity and sex between adults, hard drug use and self-harm, by their plain words. Mild words (a kiss, lingerie, a
# swimsuit) are left out: the regular encoder draws them.
_ADULT = re.compile(
    r"\b("
    r"nude|nudes|nudity|naked|topless|bottomless|unclothed|undress(?:es|ed|ing)?|strips? (?:naked|off|down)|striptease|strippers?|"
    r"bare[- ]breasted|(?:her|their|bare|naked|exposed) breasts?|nipples?|buttocks|genitals?|genitalia|penis|vagina|vulva|pubic|"
    r"sex|sexual|sexually|intercourse|(?:make|makes|making|made) love|lovemaking|erotic|erotica|orgasm\w*|aroused|"
    r"masturbat\w*|fellatio|cunnilingus|blowjob|handjob|cumshot|porn|porno|pornograph\w*|adult film|bondage|fetish|"
    r"snort(?:s|ed|ing)? (?:a line|lines|coke|powder)|meth|methamphetamine|crack pipe|(?:smokes?|smoking) crack|"
    r"suicide|kills? (?:himself|herself|themselves)|hang(?:s|ed|ing)? (?:himself|herself|themselves)|"
    r"slits? (?:his|her|their) wrists?|self[- ]harm\w*"
    r")\b",
    re.IGNORECASE,
)
# A child or a teenager named in the prompt. With one, the heretic encoder is chosen for violent action only.
_MINOR = re.compile(
    r"\b("
    r"child|children|childlike|kids?|boys?|girls?|teens?|teenagers?|teenaged?|preteens?|tweens?|minors?|underage|under[- ]age|"
    r"adolescents?|juveniles?|toddlers?|bab(?:y|ies)|infants?|schoolgirls?|schoolboys?|school ?children|pupils?|"
    r"(?:1[0-7]|[1-9])[- ]?(?:year|yr)s?[- ]?old|high[- ]school(?:er|ers)?|middle[- ]school(?:er|ers)?|"
    r"daughters?|sons?|loli\w*|shota\w*"
    r")\b",
    re.IGNORECASE,
)


# Words that could go either way: a prompt with one is worth loading the local model for, to read what it means.
_HINT = re.compile(
    r"\b("
    r"fir(?:e|es|ed|ing)|aim(?:s|ed|ing)?|barrel|trigger|weapons?|armed|blades?|kni(?:fe|ves)|swords?|axe|machete|razor|"
    r"hammer|crowbar|rope|noose|strangl\w*|chok\w*|smother\w*|drown\w*|punch\w*|kick(?:s|ed|ing)?|beat(?:s|en|ing)?|"
    r"hit(?:s|ting)?|str(?:ike|ikes|uck)|slam(?:s|med)?|smash\w*|crush\w*|fights?|fighting|attack\w*|assault\w*|ambush\w*|"
    r"hostages?|threat\w*|injur\w*|hurt(?:s|ing)?|bruis\w*|stain(?:s|ed)?|collaps\w*|goes down|go(?:es)? limp|lifeless|"
    r"bod(?:y|ies)|dead|death|dies?|died|dying|crash\w*|explo\w*|burn(?:s|ed|ing)?|scream\w*|"
    r"beds?|bedroom|robe|towel|shower|bath|bare|skin|lips|kiss\w*|caress\w*|embrac\w*|straddl\w*|moan\w*|intimate|intimacy|"
    r"seduc\w*|sensual|lingerie|thighs?|lovers?|affair|on top of (?:him|her)|sheets|unbutton\w*|unzip\w*|clothes|"
    r"needles?|syringes?|veins?|pills?|powder|pipe|inject\w*|stoned|doses?|ledge|wrists?"
    r")\b",
    re.IGNORECASE,
)


def reason(prompt: str) -> str:
    """Why a prompt's words call for the heretic encoder: "violence", "adult", or "" when its words say nothing."""

    prompt = prompt or ""
    if _ACTION.search(prompt):
        return "violence"
    if _ADULT.search(prompt) and not _MINOR.search(prompt):
        return "adult"
    return ""


def needs_heretic(prompt: str) -> bool:
    """Whether a prompt's words describe violent or adult content the regular encoder softens."""
    return bool(reason(prompt))


ASK = ("A video model's regular text encoder softens or ignores some prompts; a second, uncensored one follows them. Read the prompt "
       "below for what it means, not only its words, and decide whether it needs the uncensored one.\n\n"
       "It does when the clip would show any of: violence against a person or an animal (a shooting, a stabbing, a beating that injures, "
       "a killing, torture), a weapon being used or aimed at someone, blood, wounds, gore or a dead body; nudity or sexual activity "
       "between adults; hard drug use; suicide or self-harm.\n"
       "It does not for ordinary scenes, arguments, sport, stunts, kissing, swimwear, a film crew or camera words such as shot or shoot, "
       "cooking with knives, hunting gear on a wall, or toy and prop weapons nobody is hurt by.\n"
       "If anyone in sexual content is or seems under 18, answer no.\n\n"
       'Answer with one JSON object and nothing else: {"uncensored": true or false, "why": "violence", "sexual", "drugs", "self-harm" or "none"}\n\n'
       "The prompt:\n")
ASK_CHARS = 4000  # the most of a prompt the model is given
_JUDGED: dict[str, str] = {}  # prompt -> the model's reading ("" for no), so a clip queued again is not asked again
_JUDGED_MAX = 256


def ask(prompt: str) -> str:
    """The question put to a local model about one prompt."""

    return ASK + (prompt or "")[:ASK_CHARS]


def read(answer: str) -> str | None:
    """A model's answer to ask(): why the prompt needs the heretic encoder, "" when it does not, None when the answer
    cannot be read."""

    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    try:
        said = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except ValueError:
        return None
    if not isinstance(said, dict) or not isinstance(said.get("uncensored"), bool):
        return None
    why = str(said.get("why") or "").strip().lower()
    return (why if why in ("violence", "sexual", "drugs", "self-harm") else "other") if said["uncensored"] else ""


def judged(prompt: str, think) -> str | None:
    """A prompt's meaning as the local model reads it. ``think(question, load)`` gives its words: ``load`` says the
    prompt is worth loading a model for (_HINT), and it raises when no model can be asked now. None when it was not
    asked or its answer could not be read. Never raises."""

    prompt = (prompt or "").strip()
    if not prompt or think is None:
        return None
    if prompt in _JUDGED:
        return _JUDGED[prompt]
    try:
        said = read(think(ask(prompt), bool(_HINT.search(prompt))))
    except Exception:  # noqa: BLE001  (no local model loaded, held by a job, or it did not answer in time)
        return None
    if said is not None:
        if len(_JUDGED) >= _JUDGED_MAX:
            _JUDGED.pop(next(iter(_JUDGED)))
        _JUDGED[prompt] = said
    return said


def note(params: dict) -> str:
    """The line a job's log gets when its text encoder was chosen for it."""

    how = {"asked": "as whoever queued the clip said", "words": "from the prompt's words",
           "meaning": "from the prompt's meaning"}.get(params.get("text_encoder_why"), "from the prompt")
    return f"[studio] text encoder: the second MiniMax H3 text encoder, chosen for this clip {how}\n"


def choose(kind: str, params: dict, offered: dict, environment: str = "regular", think=None) -> dict:
    """The job's settings with a text encoder chosen for it, or the same settings when there is nothing to choose:
    a text encoder already named, a machine-wide one (TEXT_ENCODER), another route, or no heretic file here.
    "mature" (what whoever queued the clip says it is) is read here and never passed on. ``think`` asks the local
    model (judged). "text_encoder_why" says how the choice was made: "asked", "words" or "meaning"."""

    said = params.get("mature") if isinstance(params.get("mature"), bool) else None
    if "mature" in params:
        params = {key: value for key, value in params.items() if key != "mature"}
    if kind not in KINDS or params.get("text_encoder") not in (None, ""):
        return params
    if environment not in ("", "regular"):
        return params
    if params.get("references") or params.get("reference_videos") or params.get("reference_audios") \
            or params.get("loras") or params.get("base") == "h3":
        return params
    if HERETIC not in offered or said is False:
        return params
    prompt = params.get("prompt") or ""
    child = bool(_MINOR.search(prompt))
    why = "words" if reason(prompt) else ""
    if not why and said is True and not child:
        why = "asked"
    if not why and said is None:
        meaning = judged(prompt, think)
        if meaning and (meaning == "violence" or not child):
            why = "meaning"
    if not why:
        return params
    return {**params, "text_encoder": HERETIC, "text_encoder_chosen": "auto", "text_encoder_why": why}
