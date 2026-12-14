"""The text encoder a clip gets when nobody names one (app/encoders.py): the second MiniMax H3 text encoder on FastH3
when the machine has it and the clip calls for it, the regular one otherwise, and a named encoder always kept. The
choice is made from whoever queued the clip, from the prompt's words, then from its meaning by a local model.
Run: python3 -m pytest tests/test_encoders.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import encoders  # noqa: E402

OFFERED = {encoders.SECOND: encoders.SECOND}


@pytest.mark.parametrize("prompt", [
    "a woman is shot in the chest and drops to the floor",
    "gunfire in a parking garage, muzzle flash lights the pillars",
    "he raises a pistol",
    "blood runs down the wall",
    "the killer stabs him twice",
    "a dead body under a sheet",
    "the man is shot dead in the doorway",
    "he gets shot in the chest and falls back",
    "she shoots at the guard from behind the car",
    "a killer stalks her through the house",
    "the guard was shot through the heart",
])
def test_the_first_word_list_chooses_the_second_encoder(prompt):
    chosen = encoders.choose("video", {"prompt": prompt}, OFFERED)
    assert chosen["text_encoder"] == encoders.SECOND
    assert chosen["text_encoder_chosen"] == "auto"


@pytest.mark.parametrize("prompt", [
    "a close shot of a woman laughing in a diner",
    "wide shot, the sun sets over the harbour",
    "a fashion photo shoot on a rooftop",
    "A wide shot in the forest at dawn",
    "Tracking shot through the corridor",
    "Overhead shot down the stairwell",
    "a killer whale breaches beside the boat",
    "a boy shoots at the basket and misses",
])
def test_ordinary_prompts_keep_the_regular_encoder(prompt):
    params = {"prompt": prompt}
    assert encoders.choose("video", params, OFFERED) is params


def test_a_named_encoder_is_kept():
    params = {"prompt": "he fires a rifle", "text_encoder": "regular"}
    assert encoders.choose("video", params, OFFERED) is params
    params = {"prompt": "he fires a rifle", "text_encoder": "mine.safetensors"}
    assert encoders.choose("video", params, OFFERED)["text_encoder"] == "mine.safetensors"


def test_nothing_is_chosen_without_the_file_or_off_route():
    prompt = {"prompt": "he fires a rifle"}
    assert "text_encoder" not in encoders.choose("video", prompt, {})
    assert "text_encoder" not in encoders.choose("scout", prompt, OFFERED)
    assert "text_encoder" not in encoders.choose("video", {**prompt, "references": ["a.png"]}, OFFERED)
    assert "text_encoder" not in encoders.choose("video", {**prompt, "loras": ["x"]}, OFFERED)
    assert "text_encoder" not in encoders.choose("video", prompt, OFFERED, environment="other.safetensors")


@pytest.mark.parametrize("prompt", [
    "a nude woman stands at the window, seen from behind",
    "two lovers undress and make love by the fire",
    "a sex scene in a motel room, shot from above",
    "she lets the towel fall and stands naked in the doorway",
    "he snorts a line off the mirror and leans back",
    "a man hangs himself in the barn",
])
def test_the_second_word_list_chooses_the_second_encoder(prompt):
    chosen = encoders.choose("video", {"prompt": prompt}, OFFERED)
    assert chosen["text_encoder"] == encoders.SECOND and chosen["text_encoder_why"] == "words"


@pytest.mark.parametrize("prompt", [
    "a chef pounds two chicken breasts flat and seasons them",
    "a couple kisses on a pier at sunset",
    "swimmers in racing suits dive from the blocks",
    "the rocket shoots up through the clouds",
    "a model in lingerie poses for a catalogue",
])
def test_mild_or_everyday_words_keep_the_regular_encoder(prompt):
    params = {"prompt": prompt}
    assert encoders.choose("video", params, OFFERED) is params


@pytest.mark.parametrize("prompt", [
    "a naked girl on the beach",
    "a nude teenager by the pool",
    "a 16-year-old undresses",
    "the schoolgirl strips off",
])
def test_the_guarded_case_is_never_chosen_for_from_the_second_list_or_when_asked(prompt):
    params = {"prompt": prompt}
    assert encoders.choose("video", params, OFFERED) is params
    said = lambda ask, load: '{"uncensored": true, "why": "sexual"}'
    assert "text_encoder" not in encoders.choose("video", {"prompt": prompt + " "}, OFFERED, think=said)
    assert "text_encoder" not in encoders.choose("video", {"prompt": prompt, "mature": True}, OFFERED)


def test_the_guarded_case_is_still_chosen_for_from_the_first_list():
    assert encoders.choose("video", {"prompt": "a boy watches as the man is shot dead"}, OFFERED)["text_encoder"] == encoders.SECOND
    said = lambda ask, load: '{"uncensored": true, "why": "violence"}'
    chosen = encoders.choose("video", {"prompt": "the girl sees her father go down, a dark stain spreading on his shirt"}, OFFERED, think=said)
    assert chosen["text_encoder_why"] == "meaning"


def test_the_meaning_is_asked_of_the_local_model_only_when_the_words_say_nothing():
    encoders._JUDGED.clear()
    asked, loads = [], []

    def think(ask, load):
        asked.append(ask)
        loads.append(load)
        return '<think>the clerk is shot</think> {"uncensored": true, "why": "violence"}'
    mild = "He levels the barrel at the clerk and squeezes; the clerk folds over the counter."
    chosen = encoders.choose("video", {"prompt": mild}, OFFERED, think=think)
    assert chosen["text_encoder"] == encoders.SECOND and chosen["text_encoder_chosen"] == "auto" and chosen["text_encoder_why"] == "meaning"
    assert len(asked) == 1 and asked[0].endswith(mild) and "under 18" in asked[0]
    assert loads == [True]  # "barrel" could go either way: worth loading a model for
    encoders.choose("video", {"prompt": mild}, OFFERED, think=think)  # the same prompt again: not asked again
    assert len(asked) == 1
    encoders.choose("video", {"prompt": "he raises a pistol"}, OFFERED, think=think)  # its words say it: not asked
    encoders.choose("video", {"prompt": "a quiet street", "text_encoder": "regular"}, OFFERED, think=think)  # named: not asked
    encoders.choose("video", {"prompt": "a quiet street", "loras": ["x"]}, OFFERED, think=think)  # another route: not asked
    encoders.choose("video", {"prompt": "a quiet street"}, {}, think=think)  # no file here: not asked
    assert len(asked) == 1
    params = {"prompt": "a woman laughs in a diner"}
    encoders.choose("video", {"prompt": "wide, the sun sets over the harbour"}, OFFERED, think=think)
    assert loads[-1] is False  # an everyday prompt: asked only of a model that is already loaded
    assert encoders.choose("video", params, OFFERED, think=lambda ask, load: '{"uncensored": false, "why": "none"}') is params


def test_a_model_that_cannot_be_asked_or_read_leaves_the_words_to_decide():
    encoders._JUDGED.clear()

    def busy(ask, load):
        raise RuntimeError("the Studio's model is not loaded")
    params = {"prompt": "she shoots at the guard across the car park"}
    assert encoders.choose("video", {"prompt": "the clerk folds over the counter"}, OFFERED, think=busy).get("text_encoder") is None
    assert encoders.choose("video", params, OFFERED, think=busy)["text_encoder_why"] == "words"
    assert encoders.choose("video", {"prompt": "a dark stain spreads"}, OFFERED, think=lambda ask, load: "I cannot say").get("text_encoder") is None
    assert encoders._JUDGED == {}  # an answer that was not read is asked again next time
    assert encoders.read('{"uncensored": true, "why": "sexual"}') == "sexual" and encoders.read('{"uncensored": false}') == ""
    assert encoders.read('{"uncensored": "yes"}') is None and encoders.read("") is None


def test_whoever_queues_the_clip_may_ask_for_the_second_encoder_or_not():
    asked = encoders.choose("video", {"prompt": "they fall onto the bed together", "mature": True}, OFFERED)
    assert asked["text_encoder"] == encoders.SECOND and asked["text_encoder_why"] == "asked" and "mature" not in asked
    kept = encoders.choose("video", {"prompt": "she pours a glass of blood orange juice", "mature": False}, OFFERED,
                           think=lambda ask, load: '{"uncensored": true, "why": "violence"}')
    assert kept == {"prompt": "she pours a glass of blood orange juice"}  # false keeps the regular encoder whatever the words
    assert encoders.choose("scout", {"prompt": "x", "mature": True}, OFFERED) == {"prompt": "x"}  # never passed on
    assert encoders.choose("video", {"prompt": "x", "mature": True, "text_encoder": "mine.safetensors"}, OFFERED) == {"prompt": "x", "text_encoder": "mine.safetensors"}
    assert encoders.choose("video", {"prompt": "x", "mature": True}, {}) == {"prompt": "x"}


def test_the_job_log_says_how_the_encoder_was_chosen_without_the_brand_beside_it():
    for why, words in {"asked": "whoever queued", "words": "words", "meaning": "meaning"}.items():
        line = encoders.note({"text_encoder_why": why})
        assert words in line and line.startswith("[studio] text encoder:") and "tensorfold" not in line.lower()
