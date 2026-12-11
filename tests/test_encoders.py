"""The text encoder a clip gets when nobody names one (app/encoders.py): the heretic encoder for violent or mature
action on FastH3 when the machine has it, the regular one otherwise, and a named encoder always kept.
Run: python3 -m pytest tests/test_encoders.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import encoders  # noqa: E402

OFFERED = {encoders.HERETIC: encoders.HERETIC}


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
def test_violent_action_gets_the_heretic_encoder(prompt):
    chosen = encoders.choose("video", {"prompt": prompt}, OFFERED)
    assert chosen["text_encoder"] == encoders.HERETIC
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
