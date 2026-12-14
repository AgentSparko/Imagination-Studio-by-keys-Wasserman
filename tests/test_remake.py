"""Remake (app/remake.py, spark/spark_remake.py, spark/studio_remake, spark/setup-remake.sh, app/static/remake.js): the
settings a remake takes and refuses, int8 by default and bf16 by itself with a hub LoRA, the prompt it writes, the graph
it sends to ComfyUI for each kind of weights, the memory check, a long stretch remade in parts and the installer. Nothing is rendered: ComfyUI and the
studio around the action are stood in for.
Run: python3 -m pytest tests/test_remake.py."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "spark"))
import remake  # noqa: E402

spec = importlib.util.spec_from_file_location("spark_remake", ROOT / "spark/spark_remake.py")
spark_remake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spark_remake)

IDLE_SPARK = {"MemTotal": 124_500, "MemAvailable": 118_000, "MemFree": 118_000}  # MB: an idle DGX Spark


@pytest.fixture(autouse=True)
def keep_environment(monkeypatch):
    import memory_guard

    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: dict(IDLE_SPARK))
    monkeypatch.setattr(memory_guard, "device", lambda fresh=False: None)
    monkeypatch.setattr(memory_guard, "server_pid", lambda: None)
    monkeypatch.delenv("STUDIO_ROOM_MB", raising=False)
    saved = {k: os.environ.get(k) for k in ("SPARK_MODELS", "PREFIX")}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def stand_in(tmp_path, spark=True, length=8.0, installed=True, base=True, loras=None, queue=None, frame=None):
    home = tmp_path / "home"
    for name in ("renders", "uploads"):
        (home / name).mkdir(parents=True, exist_ok=True)
    (home / "uploads/clip.mp4").write_bytes(b"clip")
    (home / "uploads/a.png").write_bytes(b"png")
    (home / "uploads/b.png").write_bytes(b"png")
    models, prefix = tmp_path / "models", tmp_path / "prefix"
    (prefix / "venv/bin").mkdir(parents=True)
    (prefix / "venv/bin/python").write_text("")
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    if installed:
        files = list(remake.INT8.values()) + list(remake.LORA.values()) + ([remake.BASE] if base else [])
        for one in files:
            (models / one).parent.mkdir(parents=True, exist_ok=True)
            (models / one).write_bytes(b"x")
        (prefix / remake.NODES).parent.mkdir(parents=True)
        (prefix / remake.NODES).write_text("")
    os.environ["SPARK_MODELS"], os.environ["PREFIX"] = str(models), str(prefix)

    def inside(path):
        found = (home / str(path)).resolve()
        if not str(found).startswith(str(home.resolve())):
            raise HTTPException(400, "outside the studio folder")
        return found

    def resolve(picked, target="video"):
        return [{"id": p["id"], "path": str(tmp_path / f"{p['id']}.safetensors"), "strength": float(p.get("strength", 1)),
                 "lead": "80s_horror_wk", "trigger": "80s_horror_wk", "comma": False} for p in picked]

    def lead(prompt, picked):
        return prompt.replace("[Shot 1] ", "[Shot 1] 80s_horror_wk. ", 1)

    router, build, title, source, guess = remake.attach(home, ROOT, spark, inside, lambda p: str(Path(p).relative_to(home.resolve())),
                                                        lambda path: (length, True), None, resolve, lead, queue=queue, frame=frame)
    return SimpleNamespace(home=home, router=router, build=build, title=title, source=source, guess=guess, models=models, prefix=prefix)


GOOD = {"mode": "swap", "video": "uploads/clip.mp4", "pictures": ["uploads/a.png", "uploads/b.png"], "pins": [12, 100], "frames": 124,
        "change": "a tall woman with silver braids in a teal sweater"}


def arg(command, flag):
    return command[command.index(flag) + 1]


def test_frames_are_seventeen_n_plus_five_from_90_to_345():
    assert [n for n in range(80, 360) if remake.frames_valid(n)] == list(range(90, 346, 17))
    assert remake.frames_for(5.2) == 124 and remake.frames_for(20) == 345 and remake.frames_for(1) == 90


def test_a_remake_runs_int8_by_default_with_its_pictures_pins_and_a_written_prompt(tmp_path):
    s = stand_in(tmp_path)
    command, env, outputs = s.build("remake", dict(GOOD), "job1")
    assert command[1].endswith("spark/spark_remake.py") and arg(command, "--mode") == "swap"
    assert arg(command, "--weights") == "int8" and arg(command, "--unet").endswith("viggle_remake_swap_pruned_int8_convrot.safetensors")
    assert "--remake-lora" not in command and "--lora" not in command
    assert [command[i + 1] for i, c in enumerate(command) if c == "--picture"] == [str(s.home / "uploads/a.png"), str(s.home / "uploads/b.png")]
    assert [command[i + 1] for i, c in enumerate(command) if c == "--pin"] == ["12", "100"]
    assert arg(command, "--frames") == "124" and arg(command, "--size") == "480" and arg(command, "--seed") == "0"
    prompt = next(c for c in command if c.startswith("--prompt="))[len("--prompt="):]
    for section in ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:"):
        assert section in prompt
    assert "a tall woman with silver braids" in prompt and "00:00.500 the frame matches <Picture 1>" in prompt
    out = Path(outputs[0])  # its own readable folder under renders, named for a remake of the clip (#257)
    assert len(outputs) == 1 and out.parent.parent.parent == s.home / "renders" and out.name.endswith("_remake-clip_job1.mp4")
    assert out.parent.name == out.stem and env["SPARK_MODELS"] == str(s.models)


def test_bf16_loads_the_base_and_the_modes_lora_and_a_hub_lora_switches_to_it_by_itself(tmp_path):
    s = stand_in(tmp_path)
    command, _, _ = s.build("remake", {**GOOD, "mode": "edit", "weights": "bf16"}, "job2")
    assert arg(command, "--weights") == "bf16" and arg(command, "--unet").endswith("minimax_h3_fl2va_pruned_bf16.safetensors")
    assert arg(command, "--remake-lora").endswith("viggle_remake_edit_comfyui.safetensors")
    command, _, _ = s.build("remake", {**GOOD, "weights": "int8", "loras": [{"id": "horror", "strength": 0.8}]}, "job3")
    assert arg(command, "--weights") == "bf16" and arg(command, "--lora") == f"{tmp_path / 'horror.safetensors'}:0.8"
    assert "[Shot 1] 80s_horror_wk. " in next(c for c in command if c.startswith("--prompt="))  # the LoRA's trigger leads the shot


def test_a_prompt_of_ones_own_is_sent_as_it_is(tmp_path):
    s = stand_in(tmp_path)
    mine = "subject_definitions:\n<Video 1> is ...\n\nsummary:\n..."
    command, _, _ = s.build("remake", {**GOOD, "prompt": mine, "change": ""}, "job4")
    assert "--prompt=" + mine in command


@pytest.mark.parametrize("change, said", [
    ({"mode": "both"}, "swap or edit"),
    ({"pictures": []}, "one to 4 painted pictures"),
    ({"pictures": ["uploads/a.png"] * 5}, "one to 4 painted pictures"),
    ({"pictures": ["uploads/clip.mp4"]}, "is not a picture"),
    ({"video": None}, "choose a clip"),
    ({"frames": 100}, "17n + 5"),
    ({"frames": 360}, "17n + 5"),
    ({"frames": 226}, "run past its end"),
    ({"start": 4}, "run past its end"),
    ({"start": -1}, "0 s or later"),
    ({"pins": [12]}, "one pin per picture"),
    ({"pins": [12, 124]}, "a pin is a frame of the part"),
    ({"pins": [True, 3]}, "list of frame numbers"),
    ({"change": "", "prompt": ""}, "write the prompt"),
    ({"prompt": "x" * 12001}, "at most 12000"),
    ({"size": 600}, "480, 736 or 768"),
    ({"seed": -1}, "whole number"),
    ({"weights": "fp8"}, "int8 or bf16"),
])
def test_what_a_remake_refuses(tmp_path, change, said):
    s = stand_in(tmp_path)
    with pytest.raises(HTTPException) as refused:
        s.build("remake", {**GOOD, **change}, "job")
    assert said in refused.value.detail


def test_frames_default_to_the_longest_part_the_clip_has(tmp_path):
    s = stand_in(tmp_path, length=8.0)
    command, _, _ = s.build("remake", {**{k: v for k, v in GOOD.items() if k not in ("frames", "pins")}}, "job")
    assert arg(command, "--frames") == "192"  # 8 s is 192 frames, 17 x 11 + 5
    command, _, _ = stand_in(tmp_path / "less", length=7.9).build("remake", {**{k: v for k, v in GOOD.items() if k not in ("frames", "pins")}}, "job")
    assert arg(command, "--frames") == "175"  # 7.9 s is 189.6 frames: the count below
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "short", length=3.0).build("remake", {**{k: v for k, v in GOOD.items() if k not in ("frames", "pins")}}, "job")
    assert "at least 3.75 s" in refused.value.detail


def test_where_it_cannot_run_it_says_how_to_install(tmp_path):
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "mac", spark=False).build("remake", dict(GOOD), "job")
    assert "not on a Mac" in refused.value.detail
    with pytest.raises(HTTPException) as refused:
        stand_in(tmp_path / "bare", installed=False).build("remake", dict(GOOD), "job")
    assert "oneshot-setup-spark.sh --remake" in refused.value.detail
    s = stand_in(tmp_path / "nobase", base=False)
    assert s.build("remake", dict(GOOD), "job")[0]  # int8 needs no base transformer
    with pytest.raises(HTTPException) as refused:
        s.build("remake", {**GOOD, "weights": "bf16"}, "job")
    assert "--h3-base" in refused.value.detail


def test_the_state_the_panel_reads(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    s = stand_in(tmp_path, base=False)
    app = FastAPI()
    app.include_router(s.router)
    state = TestClient(app).get("/api/remake").json()
    assert state["ready"] and state["have"]["swap"] == {"int8": True, "bf16": False} and "--h3-base" in state["bf16_why"]
    assert state["sizes"] == [480, 736, 768] and state["estimates"]["480"]["124"] == remake.estimate(124, 480)
    assert "Powered by Viggle Remake" in state["licence"] and "MiniMax H3 Community License" in state["licence"]
    written = TestClient(app).post("/api/remake/prompt", json={"mode": "edit", "frames": 124, "pictures": 1, "pins": None,
                                                                "change": "a heavy snowfall"}).json()["prompt"]
    assert "a heavy snowfall" in written and "<Picture 1> (reference)" in written
    assert TestClient(app).post("/api/remake/prompt", json={"mode": "edit"}).status_code == 400


def test_title_source_and_estimate(tmp_path):
    s = stand_in(tmp_path)
    assert s.title(GOOD) == "Remake (recast): clip.mp4" and s.title({**GOOD, "mode": "edit"}) == "Remake (edit): clip.mp4"
    assert s.source(GOOD) == "uploads/clip.mp4" and s.guess({"frames": 124}) == remake.estimate(124, 480)
    assert s.guess({"frames": 124, "loras": [{"id": "x"}]}) == remake.estimate(124, 480, "bf16") > remake.estimate(124, 480)
    assert remake.estimate(124, 768) > remake.estimate(124, 736) > remake.estimate(124, 480)
    assert s.guess({"frames": 100}) is None and s.guess({"frames": "x"}) is None


def test_the_memory_guard_refuses_what_does_not_fit_and_says_what_does(tmp_path):
    import memory_guard

    assert memory_guard.remake_check(480, 124, "int8", available_mb=118_000)["fits"]
    tight = memory_guard.remake_check(768, 124, "bf16", available_mb=memory_guard.REMAKE_ESTIMATE[(768, "int8")] + 20_000)
    assert not tight["fits"] and tight["nearest"] == {"weights": "int8"} and "int8 fits" in tight["reason"]
    longer = memory_guard.remake_check(480, 345, "int8", available_mb=118_000)
    assert longer["need_mb"] == memory_guard.REMAKE_ESTIMATE[(480, "int8")] + (345 - 124) * memory_guard.REMAKE_FRAMES_MB[480]


# ---------------------------------------------------------------- the graph it sends

class FakeComfy:
    H3_TEXT, H3_VAE, H3_AUDIO_VAE = "text.safetensors", "video_vae_int8.safetensors", "audio_vae.safetensors"
    PREFIX = Path("/nowhere")

    def __init__(self):
        self.UPLOADED = []


def graph(monkeypatch, weights="int8", mode="swap", loras=(), pins=(12, 100)):
    monkeypatch.setattr(spark_remake, "sg", FakeComfy(), raising=False)
    args = SimpleNamespace(mode=mode, prompt="the six sections", pin=list(pins), frames=124, size=768, seed=7)
    return spark_remake.graph(args, "in_part.mp4", ["up_a.png", "up_b.png"], "unet.safetensors",
                              "hub_viggle_remake_swap_comfyui.safetensors" if weights == "bf16" else None, list(loras), "vae16.safetensors")


def test_the_int8_graph_is_viggles_with_the_studios_conditioning_and_no_lora(monkeypatch):
    w = graph(monkeypatch)
    assert w["1"]["inputs"]["unet_name"] == "unet.safetensors" and "2" not in w
    assert w["3"] == {"class_type": "RemakeKeyframeUntil", "inputs": {"model": ["1", 0], "keyframe_until": 0.9}}
    c = w["11"]
    assert c["class_type"] == "StudioRemakeConditioning" and c["inputs"]["short_edge"] == 768 and c["inputs"]["frames"] == 124
    assert c["inputs"]["pins"] == "12, 100" and c["inputs"]["ref_1"] == ["30", 0] and c["inputs"]["ref_2"] == ["31", 0]
    assert c["inputs"]["source"] == ["8", 0] and c["inputs"]["audio"] == ["8", 1] and w["7"]["inputs"]["file"] == "in_part.mp4"
    assert w["14"]["inputs"]["sampler_name"] == "euler" and w["15"]["inputs"]["sigmas"] == spark_remake.SIGMAS["swap"]
    assert w["12"]["inputs"] == {"positive": ["11", 0], "seed": 7} and w["13"]["inputs"]["model"] == ["3", 0]
    assert w["5"]["inputs"]["vae_name"] == "vae16.safetensors" and w["19"]["inputs"]["fps"] == 24.0


def test_the_bf16_graph_puts_the_modes_lora_on_the_bypass_loader_then_the_hubs(monkeypatch):
    w = graph(monkeypatch, weights="bf16", mode="edit", loras=[("hub_horror.safetensors", 0.8)], pins=())
    assert w["2"] == {"class_type": "LoraLoaderBypassModelOnly", "inputs": {"model": ["1", 0], "lora_name": "hub_viggle_remake_swap_comfyui.safetensors",
                                                                              "strength_model": 1.0}}
    assert w["40"]["class_type"] == "LoraLoaderModelOnly" and w["40"]["inputs"]["model"] == ["2", 0] and w["40"]["inputs"]["strength_model"] == 0.8
    assert w["3"]["inputs"]["model"] == ["40", 0] and w["11"]["inputs"]["pins"] == ""
    assert w["15"]["inputs"]["sigmas"] == spark_remake.SIGMAS["edit"]


def test_the_sigmas_are_viggles_own():
    # comfyui/workflows/remake_{swap,edit}_api.json at revision 21665fa7
    assert spark_remake.SIGMAS == {"swap": "1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0",
                                   "edit": "1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0"}


def test_the_script_refuses_a_second_lora_on_int8(tmp_path, monkeypatch):
    for one in ("clip.mp4", "a.png", "unet.safetensors"):
        (tmp_path / one).write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["spark_remake.py", "--mode", "swap", "--video", str(tmp_path / "clip.mp4"), "--frames", "124",
                                      "--picture", str(tmp_path / "a.png"), "--prompt", "p", "--unet", str(tmp_path / "unet.safetensors"),
                                      "--lora", "x.safetensors:1", "-o", str(tmp_path / "out.mp4")])
    with pytest.raises(SystemExit) as stopped:
        spark_remake.main()
    assert "takes no other" in str(stopped.value)


# ---------------------------------------------------------------- the installer

@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="the installer is bash")
def test_setup_remake_fetches_checks_and_lists_the_folder_once(tmp_path):
    prefix, models, bin_ = tmp_path / "prefix", tmp_path / "models", tmp_path / "bin"
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    (prefix / "ComfyUI/extra_model_paths.yaml").write_text("studio:\n  base_path: /m\n  diffusion_models: |\n    FastH3-Comfy/diffusion_models\n")
    bin_.mkdir()
    # curl writes the file's name into it; sha256sum always agrees; comfy.sh is not there
    (bin_ / "curl").write_text('#!/bin/bash\nout=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; echo data > "$out"\n')
    (bin_ / "sha256sum").write_text("#!/bin/bash\ncat >/dev/null; exit 0\n")
    for tool in ("curl", "sha256sum"):
        (bin_ / tool).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PREFIX": str(prefix), "SPARK_MODELS": str(models)}
    done = subprocess.run(["bash", str(ROOT / "spark/setup-remake.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    for one in list(remake.INT8.values()) + list(remake.LORA.values()) + ["FastH3-Comfy/vae/minimax_h3_video_vae_fp16.safetensors"]:
        assert (models / one).is_file()
    assert (prefix / remake.NODES).is_file() and (prefix / "ComfyUI/custom_nodes/ComfyUI-Viggle-Remake/LICENSE-CODE").is_file()
    yaml = (prefix / "ComfyUI/extra_model_paths.yaml").read_text()
    assert yaml.count("viggle_remake:") == 1 and "  diffusion_models: diffusion_models" in yaml
    assert yaml.startswith("studio:\n  base_path: /m\n  diffusion_models: |\n    FastH3-Comfy/diffusion_models\n")  # the studio's own list kept
    again = subprocess.run(["bash", str(ROOT / "spark/setup-remake.sh"), "--verify"], env=env, capture_output=True, text=True)
    assert again.returncode == 0 and (prefix / "ComfyUI/extra_model_paths.yaml").read_text() == yaml


def test_the_oneshot_template_lists_the_remake_folders():
    text = (ROOT / "oneshot-setup-cuda.sh").read_text()
    assert "    Viggle-Remake-Comfy/diffusion_models\n" in text and "    Viggle-Remake-Comfy/loras\n" in text
    assert "--remake) REMAKE=1;;" in text and 'bash "$HERE/spark/setup-remake.sh"' in text


def test_the_studio_node_only_widens_the_size():
    text = (ROOT / "spark/studio_remake/__init__.py").read_text()
    assert '"max": 768' in text and "RemakeConditioning" in text and "def run" not in text


def test_each_transformer_is_its_own_server_kind_so_a_change_unloads_the_one_before():
    # two of the 21 to 40 GB files held at once reached the memory floor on a DGX Spark (2026-11-05)
    text = (ROOT / "spark/spark_remake.py").read_text()
    assert 'sg.ensure_server(f"remake-{Path(args.unet).stem}")' in text


def test_what_is_said_in_the_part_becomes_timed_lines_the_new_person_speaks(tmp_path, monkeypatch):
    import graphics

    words = [{"word": "Hello", "start": 0.2, "end": 0.6}, {"word": "there.", "start": 0.7, "end": 1.0},
             {"word": "Morning!", "start": 2.2, "end": 2.8}, {"word": "The", "start": 3.0, "end": 3.1},
             {"word": "boats", "start": 3.2, "end": 3.5}, {"word": "later", "start": 9.0, "end": 9.4}]
    monkeypatch.setattr(graphics, "transcribe", lambda clip: words)
    lines = remake.speech_of(tmp_path / "clip.mp4", start=2.0, frames=124)  # 2.0 to 7.17 s of the clip
    assert lines == [(0.2, 1.5, "Morning! The boats")]
    prompt = remake.prompt_for("swap", 124, 1, [12], "a sailor", speech=lines)
    assert 'at 00:00.200 <Subject 1> says: "Morning! The boats"' in prompt and "lips moving in time with the soundtrack" in prompt
    assert 'unchanged with the speech: "Morning! The boats"' in prompt
    edit = remake.prompt_for("edit", 124, 1, None, "a heavy snowfall", speech=lines)
    assert 'the people speak exactly as in <Video 1>, at 00:00.200 the person says: "Morning! The boats"' in edit
    assert "says:" not in remake.prompt_for("swap", 124, 1, None, "a sailor")  # nothing said: no lines


def test_a_queued_remake_without_a_prompt_hears_its_part(tmp_path, monkeypatch):
    import graphics

    monkeypatch.setattr(graphics, "transcribe", lambda clip: [{"word": "Ahoy!", "start": 1.0, "end": 1.4}])
    s = stand_in(tmp_path)
    command, _, _ = s.build("remake", dict(GOOD), "job")
    assert 'at 00:01.000 <Subject 1> says: "Ahoy!"' in next(c for c in command if c.startswith("--prompt="))


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="the installer is bash")
def test_setup_remake_links_the_fp16_decoder_from_the_training_install(tmp_path):
    prefix, models, bin_ = tmp_path / "prefix", tmp_path / "models", tmp_path / "bin"
    (prefix / "ComfyUI").mkdir(parents=True)
    (prefix / "ComfyUI/main.py").write_text("")
    (models / "Train-H3/vae").mkdir(parents=True)
    (models / "Train-H3/vae/minimax_h3_video_vae_fp16.safetensors").write_bytes(b"vae")
    bin_.mkdir()
    (bin_ / "curl").write_text('#!/bin/bash\nout=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; echo data > "$out"\n')
    (bin_ / "sha256sum").write_text("#!/bin/bash\ncat >/dev/null; exit 0\n")
    for tool in ("curl", "sha256sum"):
        (bin_ / tool).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PREFIX": str(prefix), "SPARK_MODELS": str(models)}
    done = subprocess.run(["bash", str(ROOT / "spark/setup-remake.sh")], env=env, capture_output=True, text=True)
    vae = models / "FastH3-Comfy/vae/minimax_h3_video_vae_fp16.safetensors"
    assert done.returncode == 0 and vae.is_symlink() and vae.read_bytes() == b"vae" and "linked from Train-H3" in done.stdout


def test_what_happens_goes_into_the_shot_and_every_gesture_is_named_without_it():
    told = remake.prompt_for("swap", 124, 2, [12, 100], "a sailor", happens="waves from 0.6 s to 2.6 s, then talks in a close-up")
    assert "What happens: waves from 0.6 s to 2.6 s, then talks in a close-up." in told
    plain = remake.prompt_for("swap", 124, 1, None, "a sailor")
    assert "every step, gesture, wave, turn and change of expression of the person in <Video 1>, with the same timing" in plain
    edit = remake.prompt_for("edit", 124, 1, None, "snow", happens="he waves")
    assert "Every person keeps every step, gesture, wave, turn and change of expression they have in <Video 1>" in edit and "What happens: he waves" in edit


def test_describe_asks_the_local_vision_model_with_the_frames_times_or_says_why_not(tmp_path, monkeypatch):
    import captions
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    s = stand_in(tmp_path)
    app = FastAPI()
    app.include_router(s.router)
    asked = []
    monkeypatch.setattr(remake, "describe_part", lambda clip, start, frames: asked.append((clip.name, start, frames)) or "He waves, then talks.")
    r = TestClient(app).post("/api/remake/describe", json={"video": "uploads/clip.mp4", "start": 1, "frames": 124})
    assert r.json() == {"happens": "He waves, then talks."} and asked == [("clip.mp4", 1.0, 124)]

    def busy(clip, start, frames):
        raise RuntimeError("No local vision model can be asked now (none set up): say what happens yourself.")
    monkeypatch.setattr(remake, "describe_part", busy)
    r = TestClient(app).post("/api/remake/describe", json={"video": "uploads/clip.mp4"})
    assert r.status_code == 409 and "say what happens yourself" in r.json()["detail"]
    assert "{times}" in remake.DESCRIBE and captions.ask_model.__defaults__ == (captions.ASK,)  # the Library's caption question unchanged


def test_with_a_workload_governor_bolt_gives_way_before_a_job_starts_the_renderer(monkeypatch):
    import contextlib
    import tempfile
    os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
    import server

    monkeypatch.delenv("SPARK_GOVERNOR", raising=False)
    assert not server.governed_start("remake")  # no governor: Bolt's room is the memory guard's alone
    monkeypatch.setenv("SPARK_GOVERNOR", "/somewhere/governor")

    def down(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(server.urllib.request, "urlopen", down)
    # the governor refuses a renderer's start beside an untracked resident (Bolt) at any size (measured on a DGX Spark)
    assert server.governed_start("remake") and server.governed_start("swap") and server.governed_start("video")
    assert not server.governed_start("music")
    monkeypatch.setattr(server.urllib.request, "urlopen", lambda *a, **k: contextlib.nullcontext())
    assert not server.governed_start("remake")  # the renderer runs inside its reservation: Bolt may stay beside it


def test_one_press_paints_the_first_frame_and_the_remake_follows_with_it_pinned(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    queued, taken = [], []

    def queue(body):
        queued.append(body)
        return {"id": f"job-{len(queued)}", **body}

    def frame(body):
        taken.append(body)
        return {"path": "uploads/a.png"}

    s = stand_in(tmp_path, queue=queue, frame=frame)
    monkeypatch.setattr(remake, "speech_lines", lambda *a, **k: [], raising=False)
    app = FastAPI()
    app.include_router(s.router)
    client = TestClient(app)
    made = client.post("/api/remake/quick", json={"mode": "swap", "video": "uploads/clip.mp4", "start": 1, "frames": 124, "size": 480,
                                                  "change": "  an old sailor   with a white beard ", "seed": 5}).json()
    assert taken == [{"path": "uploads/clip.mp4", "at": 1.0}]                          # the part's own first frame
    paint = queued[0]
    assert paint["kind"] == "edit" and paint["params"]["image"] == "uploads/a.png" and paint["params"]["seed"] == 5
    assert paint["params"]["prompt"] == remake.PAINT["swap"].format(change="an old sailor with a white beard")
    want = paint["params"]["remake"]
    assert want == {"video": "uploads/clip.mp4", "start": 1, "frames": 124, "size": 480, "seed": 5, "mode": "swap", "change": "an old sailor with a white beard"}
    assert made["id"] == "job-1" and len(queued) == 1                                  # nothing is remade before the picture is

    job = {"id": "job-1", "status": "done", "outputs": ["scouts/painted.png"], "params": paint["params"], "log": ""}
    s.build.follow(job)
    assert queued[1] == {"kind": "remake", "params": {**want, "pictures": ["scouts/painted.png"], "pins": [0]}}
    assert job["next"] == "job-2" and "job-2" in job["log"]
    # the frame of a moment: painted where a note was drawn, and the remake passes through it at that frame
    client.post("/api/remake/quick", json={"mode": "edit", "video": "uploads/clip.mp4", "start": 1, "at": 3.5, "frames": 124, "change": "the helicopter is red"})
    moment = queued[2]
    assert taken[-1] == {"path": "uploads/clip.mp4", "at": 3.5} and moment["title"] == "Remake: paint the frame at 3.5 s"
    s.build.follow({"id": "job-3", "status": "done", "outputs": ["scouts/moment.png"], "params": moment["params"], "log": ""})
    assert queued[3]["params"]["pins"] == [60] and queued[3]["params"]["pictures"] == ["scouts/moment.png"]
    late = client.post("/api/remake/quick", json={"mode": "edit", "video": "uploads/clip.mp4", "start": 1, "at": 7, "frames": 124, "change": "x"})
    assert late.status_code == 400 and len(queued) == 4                               # a moment outside the part: refused, nothing painted
    # a note in a clip's last moments, past the longest part the model takes (17n + 5 frames): painted on the part's last frame
    client.post("/api/remake/quick", json={"mode": "edit", "video": "uploads/clip.mp4", "at": 7.99, "change": "the helicopter is red"})
    s.build.follow({"id": "job-5", "status": "done", "outputs": ["scouts/end.png"], "params": queued[4]["params"], "log": ""})
    assert queued[5]["params"]["pins"] == [remake.frames_for(8.0) - 1] and taken[-1] == {"path": "uploads/clip.mp4", "at": (remake.frames_for(8.0) - 1) / remake.FPS}
    # two notes at two moments: each is painted with its own words at its place and with the other's change too (a change
    # that one frame has and the next has not is lost between them), one after the other, then one remake passes through both
    del queued[2:]
    client.post("/api/remake/quick", json={"mode": "edit", "video": "uploads/clip.mp4", "start": 1, "frames": 124, "change": "two helicopters are red",
                                           "moments": [{"at": 5, "change": "the last helicopter is red."}, {"at": 2, "change": "the near helicopter is red", "where": "top right"}]})
    one = queued[2]
    assert one["title"] == "Remake: paint the frame at 2 s" and one["params"]["prompt"] == remake.PAINT["edit"].format(change="the near helicopter is red, top right. Also, wherever this frame shows the same things: the last helicopter is red")
    first = {"id": "job-3", "status": "done", "outputs": ["scouts/one.png"], "params": one["params"], "log": ""}
    s.build.follow(first)
    two = queued[3]
    assert two["kind"] == "edit" and two["title"] == "Remake: paint the frame at 5 s" and taken[-1] == {"path": "uploads/clip.mp4", "at": 5.0}
    assert two["params"]["prompt"] == remake.PAINT["edit"].format(change="the last helicopter is red. Also, wherever this frame shows the same things: the near helicopter is red") and first["next"] == "job-4"
    s.build.follow({"id": "job-4", "status": "done", "outputs": ["scouts/two.png"], "params": two["params"], "log": ""})
    assert queued[4]["kind"] == "remake" and queued[4]["params"]["pictures"] == ["scouts/one.png", "scouts/two.png"] and queued[4]["params"]["pins"] == [24, 96]
    assert queued[4]["params"]["change"] == "two helicopters are red"
    same = client.post("/api/remake/quick", json={"mode": "edit", "video": "uploads/clip.mp4", "frames": 124, "change": "x", "moments": [{"at": 2}, {"at": 2}]})
    assert same.status_code == 400 and "its own time" in same.json()["detail"] and len(queued) == 5
    del queued[2:]
    for other in ({**job, "status": "failed"}, {**job, "outputs": []}, {**job, "params": {"image": "uploads/a.png"}}):
        s.build.follow(other)                                                          # a failed paint, or an Edit of its own: no remake
    assert len(queued) == 2

    def refuses(body):
        raise HTTPException(400, "the queue is closed")
    (tmp_path / "second").mkdir()
    closed = stand_in(tmp_path / "second", queue=refuses, frame=frame)
    late = {"id": "job-9", "status": "done", "outputs": ["scouts/painted.png"], "params": paint["params"], "log": ""}
    closed.build.follow(late)                                                          # never fails the paint job: it says why
    assert "next" not in late and "could not follow: the queue is closed" in late["log"]


@pytest.mark.parametrize("change, said", [({"change": " "}, "say who the person becomes"), ({"mode": "edit", "change": ""}, "say what changes"),
                                          ({"frames": 91}, "17n + 5"), ({"video": "uploads/none.mp4"}, "clip"), ({"start": 7.5, "frames": 124}, "past its end")])
def test_one_press_refuses_before_anything_is_painted(tmp_path, change, said):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    queued = []
    s = stand_in(tmp_path, queue=lambda body: queued.append(body) or {"id": "x"}, frame=lambda body: {"path": "uploads/a.png"})
    app = FastAPI()
    app.include_router(s.router)
    r = TestClient(app).post("/api/remake/quick", json={"mode": "swap", "video": "uploads/clip.mp4", "frames": 124, "change": "an old sailor", **change})
    assert r.status_code == 400 and said in r.json()["detail"] and not queued


def test_one_press_says_what_fits_before_painting_when_the_size_does_not(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    queued = []
    s = stand_in(tmp_path, queue=lambda body: queued.append(body) or {"id": "x"}, frame=lambda body: {"path": "uploads/a.png"})
    monkeypatch.setitem(sys.modules, "memory_guard", NS(remake_check=lambda size, frames, weights, available_mb=None: {
        "fits": size == 480, "reason": "" if size == 480 else "Remake at Sharp needs about 111 GB. 480p fits: choose it in the panel."}))
    app = FastAPI()
    app.include_router(s.router)
    body = {"mode": "edit", "video": "uploads/clip.mp4", "frames": 124, "change": "the helicopter is red"}
    r = TestClient(app).post("/api/remake/quick", json={**body, "size": 768})
    assert r.status_code == 400 and "480p fits" in r.json()["detail"] and not queued
    assert TestClient(app).post("/api/remake/quick", json={**body, "size": 480}).status_code == 200 and len(queued) == 1


def test_the_page_paints_with_the_same_words_as_one_press():
    page = (ROOT / "app/static/remake.js").read_text()
    for mode in ("swap", "edit"):
        before, after = remake.PAINT[mode].split("{change}")
        assert before in page and after in page
    assert "/api/remake/quick" in page and "More control" in page


def test_an_agent_remakes_a_clip_in_one_call_and_is_told_what_followed(monkeypatch):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("studio_mcp_remake", ROOT / "mcp/studio-mcp.py")
    mcp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcp)
    sent = []
    monkeypatch.setattr(mcp, "call", lambda method, path, body=None, **_: sent.append((method, path, body)) or
                        {"id": "j1", "kind": "edit", "status": "queued", "outputs": [], "next": "j2"})
    listed = {t["name"]: t for t in mcp.answer({"method": "tools/list"})["tools"]}
    assert listed["remake_clip"]["inputSchema"]["required"] == ["video", "mode", "change"]
    reply = mcp.answer({"method": "tools/call", "params": {"name": "remake_clip", "arguments": {
        "video": "renders/a.mp4", "mode": "edit", "change": "the nearer helicopter is bright red", "start": 4, "seconds": 5.2, "keep": ""}}})
    assert not reply.get("isError"), reply
    assert json.loads(reply["content"][0]["text"])["next"] == "j2"                      # the remake that follows the painted frame
    sent = [one for one in sent if one[:2] != ("GET", "/api/state")]
    assert sent == [("POST", "/api/remake/quick", {"video": "renders/a.mp4", "mode": "edit", "change": "the nearer helicopter is bright red", "start": 4, "frames": 124})]
    import agents
    import review
    assert "remake_clip" in agents.MAKERS and "remake_clip" in agents.STUDIO_TOOLS
    assert "remake_clip" in (ROOT / "app/review.py").read_text() and review is not None


# ---------------------------------------------------------------- a stretch longer than one part

def test_a_long_stretch_is_shared_out_in_parts_of_about_one_length_that_overlap():
    assert remake.parts_of(345) == [(0, 345)] and remake.parts_of(124, 294) == [(0, 124)]
    for frames, most in ((379, 345), (379, 294), (719, 345), (1433, 345), (345, 294), (1042, 158)):
        parts = remake.parts_of(frames, most)
        assert len(parts) > 1 and parts[0][0] == 0 and parts[-1][0] + parts[-1][1] == frames, (frames, most)   # the whole stretch
        assert all(remake.frames_valid(n) and n <= most for _, n in parts)                                       # each one a remake takes
        assert all(b[0] == a[0] + a[1] - remake.OVERLAP for a, b in zip(parts, parts[1:]))                       # neighbours share the overlap
        assert max(n for _, n in parts) - min(n for _, n in parts) <= 17                                         # about one length
    assert remake.parts_of(379, 345) == [(0, 192), (187, 192)]
    # memory for hardly more than the shortest part: what cannot be shared out is left off the end
    assert remake.parts_of(107, 90) == [(0, 90)]
    assert remake.frames_long(16.0) == 379 and remake.frames_long(500) == remake.frames_long(remake.LONGEST) == 1433
    assert remake.frames_take(379) and remake.frames_take(124) and not remake.frames_take(380) and not remake.frames_take(1450)
    assert [remake.size_for(*size) for size in ((1376, 768), (1920, 1080), (1280, 720), (832, 480), (720, 1280))] == [768, 768, 736, 480, 736]


def test_each_part_is_given_its_pictures_and_the_frame_its_neighbour_made_at_the_join():
    parts = [(0, 192), (187, 192), (374, 192)]
    # one picture pinned at the very start: the first part is made first, each one after opens on the frame before it
    first, second, third = remake.shared(parts, [0], 1)
    assert first == {"index": 0, "first": 0, "frames": 192, "pictures": [0], "pins": [0], "carry": None}
    assert second == {"index": 1, "first": 187, "frames": 192, "pictures": ["carry"], "pins": [0], "carry": {"part": 0, "frame": 187}}
    assert third["carry"] == {"part": 1, "frame": 187} and third["pictures"] == ["carry"]
    # a note late in the clip: its part is made first, and the parts before it end on the frame the next one made
    made = remake.shared(parts, [400], 1)
    assert [one["index"] for one in made] == [2, 1, 0] and made[0]["pins"] == [26] and made[0]["carry"] is None
    assert made[1] == {"index": 1, "first": 187, "frames": 192, "pictures": ["carry"], "pins": [187], "carry": {"part": 2, "frame": 0}}
    assert made[2]["carry"] == {"part": 1, "frame": 0} and made[2]["pins"] == [187]
    # pictures in two parts, in the order of their frames, the carried frame among them
    made = remake.shared(parts, [300, 10, 500], 3)
    assert [one["index"] for one in made] == [0, 1, 2]
    assert made[1]["pictures"] == ["carry", 0] and made[1]["pins"] == [0, 113] and made[2]["pictures"] == ["carry", 2] and made[2]["pins"] == [0, 126]
    # a picture pinned on the join's own frame stands in for the carried one; one in the overlap is both parts'
    made = remake.shared(parts, [5, 187, 190], 3)
    assert made[0]["pictures"] == [0, 1, 2] and made[0]["pins"] == [5, 187, 190]
    assert made[1]["pictures"] == [1, 2] and made[1]["pins"] == [0, 3] and made[1]["carry"] is None
    # four pictures of its own leave a part no room for the carried frame
    made = remake.shared(parts, [1, 200, 210, 220, 230][:1] + [200, 210, 220], 4)
    assert made[1]["pictures"] == ["carry", 1, 2, 3] and len(remake.shared(parts, [200, 210, 220, 230], 4)[0]["pictures"]) == 4
    crowded = remake.shared([(0, 192), (187, 192)], [3, 200, 210, 220], 4)
    assert crowded[1]["pictures"] == ["carry", 1, 2, 3]
    full = remake.shared([(0, 192), (187, 192)], [200, 210, 220, 230], 4)
    assert full[0]["index"] == 1 and full[0]["pictures"] == [0, 1, 2, 3] and full[1]["pictures"] == ["carry"]
    # pictures without pins are the look of the whole stretch: all of them to every part, nothing carried
    loose = remake.shared(parts, [], 2)
    assert [one["pictures"] for one in loose] == [[0, 1]] * 3 and all(one["carry"] is None and one["pins"] == [] for one in loose)


def test_a_clip_longer_than_one_part_is_remade_whole_in_parts(tmp_path, monkeypatch):
    import graphics
    import json

    monkeypatch.setattr(graphics, "transcribe", lambda clip: [{"word": "Ahoy!", "start": 1.0, "end": 1.4}, {"word": "Land!", "start": 12.0, "end": 12.5}])
    s = stand_in(tmp_path, length=16.0)
    params = {"mode": "edit", "video": "uploads/clip.mp4", "pictures": ["uploads/a.png", "uploads/b.png"], "pins": [0, 300],
              "change": "the nearer helicopter is bright red", "size": 480}
    command, _, _ = s.build("remake", params, "job")
    assert arg(command, "--frames") == "379"                                       # the whole clip, not its first 14.4 s
    parts = [json.loads(c[len("--part="):]) for c in command if c.startswith("--part=")]
    assert [(one["index"], one["first"], one["frames"]) for one in parts] == [(0, 0, 192), (1, 187, 192)]
    assert parts[0]["pictures"] == [0] and parts[1]["pictures"] == ["carry", 1] and parts[1]["pins"] == [0, 113]
    assert parts[1]["carry"] == {"part": 0, "frame": 187}
    # a prompt a part: its own length, its own pictures at their frames, the lines said in it at its own times
    assert "From 00:00.000 to 00:07.958" in parts[0]["prompt"] and "<Picture 2>" not in parts[0]["prompt"]
    assert 'at 00:01.000 the person says: "Ahoy!"' in parts[0]["prompt"] and "Land!" not in parts[0]["prompt"]
    assert "at 00:00.000 the frame matches <Picture 1>, at 00:04.708 the frame matches <Picture 2>" in parts[1]["prompt"]
    assert 'at 00:04.208 the person says: "Land!"' in parts[1]["prompt"] and "Ahoy!" not in parts[1]["prompt"]
    assert [command[i + 1] for i, c in enumerate(command) if c == "--pin"] == ["0", "300"]
    assert next(c for c in command if c.startswith("--prompt="))[len("--prompt="):] == parts[0]["prompt"]
    assert s.guess({k: v for k, v in params.items()}) == 2 * remake.estimate(192, 480)
    # frames of one's own asking, past one part: taken as 17n + 5, refused otherwise and past a minute
    assert arg(s.build("remake", {**params, "frames": 362}, "job")[0], "--frames") == "362"
    for frames in (360, 1450):
        with pytest.raises(HTTPException) as refused:
            s.build("remake", {**params, "frames": frames}, "job")
        assert "17n + 5" in refused.value.detail and "in parts" in refused.value.detail
    # a prompt of one's own is the prompt of one part: the clip's first 14.4 s, as before
    command, _, _ = s.build("remake", {**params, "pins": [0, 300], "prompt": "the six sections, my own"}, "job")
    assert arg(command, "--frames") == "345" and not any(c.startswith("--part=") for c in command)
    with pytest.raises(HTTPException) as refused:
        s.build("remake", {**params, "frames": 379, "prompt": "the six sections, my own"}, "job")
    assert "remade in parts, with the prompt the studio writes" in refused.value.detail


def test_a_part_too_long_for_the_memory_at_its_size_is_remade_in_shorter_parts(tmp_path, monkeypatch):
    import json
    import memory_guard

    s = stand_in(tmp_path, length=14.5)
    params = {"mode": "edit", "video": "uploads/clip.mp4", "pictures": ["uploads/a.png"], "pins": [0], "change": "snow falls", "size": 768}
    most = s.build.longest(768, "int8")
    assert not memory_guard.remake_check(768, 345, "int8")["fits"] and 175 <= most < 345 and remake.frames_valid(most)  # an idle Spark
    command, _, _ = s.build("remake", params, "job")
    parts = [json.loads(c[len("--part="):]) for c in command if c.startswith("--part=")]
    assert arg(command, "--frames") == "345" and arg(command, "--size") == "768"       # the clip's own size, not a smaller one
    assert [(one["first"], one["frames"]) for one in parts] == [(0, 175), (170, 175)]
    assert s.build.longest(480, "int8") == 345
    # a prompt of one's own cannot be shared out: refused as before, with what fits
    with pytest.raises(HTTPException) as refused:
        s.build("remake", {**params, "prompt": "my own six sections", "frames": 345}, "job")
    assert "needs about" in refused.value.detail
    # no room for the shortest part at this size: refused with the guard's words
    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: {"MemTotal": 124_500, "MemAvailable": 60_000, "MemFree": 60_000})
    with pytest.raises(HTTPException) as refused:
        s.build("remake", params, "job")
    assert "needs about" in refused.value.detail and s.build.longest(768, "int8") == 0


def test_one_press_remakes_at_the_clips_own_size_and_a_note_late_in_a_long_clip_is_in_it(tmp_path, monkeypatch):
    import json
    import memory_guard
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    queued = []
    s = stand_in(tmp_path, length=16.0, queue=lambda body: queued.append(body) or {"id": f"job-{len(queued)}", **body},
                 frame=lambda body: {"path": "uploads/a.png"})
    probed = {"width": 1376, "height": 768}
    monkeypatch.setattr(remake.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(remake.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps({"streams": [probed]}), returncode=0))
    app = FastAPI()
    app.include_router(s.router)
    client = TestClient(app)
    body = {"mode": "edit", "video": "uploads/clip.mp4", "change": "the helicopter is red"}
    assert client.post("/api/remake/quick", json={**body, "at": 15.2}).status_code == 200
    want = queued[-1]["params"]["remake"]
    assert want["size"] == 768 and "frames" not in want                              # the clip's own size, the whole clip
    assert queued[-1]["params"]["remake_plan"]["moments"][0]["pin"] == 365           # 15.2 s, past one part's 14.4 s
    (s.home / "scouts").mkdir()
    (s.home / "scouts/painted.png").write_bytes(b"png")
    s.build.follow({"id": "job-1", "status": "done", "outputs": ["scouts/painted.png"], "params": queued[-1]["params"], "log": ""})
    command, _, _ = s.build("remake", queued[-1]["params"], "job")
    parts = [json.loads(c[len("--part="):]) for c in command if c.startswith("--part=")]
    assert arg(command, "--frames") == "379" and arg(command, "--size") == "768" and [one["index"] for one in parts] == [1, 0]
    assert parts[0]["pins"] == [365 - parts[0]["first"]] and parts[1]["carry"] == {"part": 1, "frame": 0}
    # a note in the clip's last moments, past the last frame the parts reach: painted on that frame
    client.post("/api/remake/quick", json={**body, "at": 15.99})
    assert queued[-1]["params"]["remake_plan"]["moments"][0]["pin"] == 378
    # 480 asked for is the quick one: taken as asked
    client.post("/api/remake/quick", json={**body, "size": 480})
    assert queued[-1]["params"]["remake"]["size"] == 480
    # the studio's own choice gives way to the next size a part fits at; a clip that cannot be read is remade at 480
    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: {"MemTotal": 124_500, "MemAvailable": 80_000, "MemFree": 80_000})
    assert s.build.longest(768, "int8") == 0 and s.build.longest(480, "int8")
    client.post("/api/remake/quick", json=body)
    assert queued[-1]["params"]["remake"]["size"] == 480
    monkeypatch.setattr(memory_guard, "meminfo", lambda text=None: dict(IDLE_SPARK))
    monkeypatch.setattr(remake.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="", returncode=1))
    client.post("/api/remake/quick", json=body)
    assert queued[-1]["params"]["remake"]["size"] == 480


def test_the_script_joins_made_parts_with_a_fade_over_the_frames_they_share():
    script, total = spark_remake.join_filter([192, 192])
    assert total == 379 and spark_remake.OVERLAP == remake.OVERLAP
    assert "[v0][v1]xfade=transition=fade:duration=0.208333:offset=7.790667[x1]" in script and script.endswith("[x1]null[out]")
    script, total = spark_remake.join_filter([192, 192, 175])
    assert total == 192 + 187 + 170 and "[x1][v2]xfade=transition=fade:duration=0.208333:offset=15.582333[x2]" in script
    assert spark_remake.join_filter([124])[1] == 124


def test_the_script_makes_the_parts_in_order_each_pinned_to_its_neighbours_frame(tmp_path, monkeypatch):
    import json

    for one in ("clip.mp4", "a.png", "unet.safetensors"):
        (tmp_path / one).write_bytes(b"x")
    ran, cuts, stills, joined, said = [], [], [], [], []

    class Comfy(FakeComfy):
        def __init__(self):
            super().__init__()
            self.PREFIX = tmp_path

        def ensure_server(self, kind): pass
        def call(self, path, body=None): return {n: {} for n in spark_remake.NODES} if path == "/object_info" else {}
        def installed(self, kind, name): return True
        def hub_loras(self, given): return []
        def upload(self, path): return "up_" + Path(path).name
        def fetch(self, item, target): Path(target).write_bytes(b"made")
        def side(self, name): return "log"

    monkeypatch.setattr(spark_remake, "sg", Comfy(), raising=False)
    monkeypatch.setattr(spark_remake, "probe", lambda path: {"width": 1376, "height": 768, "seconds": 17.0, "sound": True})

    def cut(video, start, frames, work, name="part.mp4"):
        cuts.append((round(start, 3), frames, name))
        (work / name).write_bytes(b"cut")
        return work / name, {"sound": True}

    monkeypatch.setattr(spark_remake, "cut", cut)
    monkeypatch.setattr(spark_remake, "put", lambda path: "in_" + Path(path).name)
    monkeypatch.setattr(spark_remake, "vae_name", lambda: "vae16.safetensors")
    monkeypatch.setattr(spark_remake, "still", lambda clip, frame, target: stills.append((Path(clip).name, frame)) or target)
    monkeypatch.setattr(spark_remake, "run_graph", lambda workflow: ran.append(workflow) or f"id{len(ran)}")
    monkeypatch.setattr(spark_remake, "saved", lambda prompt_id: {"filename": prompt_id + ".mp4", "subfolder": "studio"})
    monkeypatch.setattr(spark_remake, "join", lambda made, video, start, sound, target: joined.append(([m.name for m in made], start, sound)) or 379)
    monkeypatch.setattr(spark_remake, "say", said.append)
    parts = remake.shared([(0, 192), (187, 192)], [300], 1)                         # the note's part first, the one before it after
    for one in parts:
        one["prompt"] = f"prompt of part {one['index']}"
    monkeypatch.setattr(sys, "argv", ["spark_remake.py", "--mode", "edit", "--video", str(tmp_path / "clip.mp4"), "--start", "1", "--frames", "379",
                                      "--size", "768", "--picture", str(tmp_path / "a.png"), "--pin", "300", "--prompt", "p",
                                      "--unet", str(tmp_path / "unet.safetensors"), "--work", str(tmp_path / "work"), "-o", str(tmp_path / "out.mp4"),
                                      *["--part=" + json.dumps(one) for one in parts]])
    spark_remake.main()
    assert cuts == [(1 + 187 / 24, 192, "part1.mp4"), (1.0, 192, "part2.mp4")] or [c[1:] for c in cuts] == [(192, "part1.mp4"), (192, "part2.mp4")]
    assert [round(c[0], 3) for c in cuts] == [round(1 + 187 / 24, 3), 1.0]
    assert stills == [("made1.mp4", 0)]                                              # the later part's first frame, for the part before it
    first, second = (w["11"]["inputs"] for w in ran)
    assert first["prompt"] == "prompt of part 1" and first["pins"] == "113" and first["frames"] == 192 and first["short_edge"] == 768
    assert second["prompt"] == "prompt of part 0" and second["pins"] == "187" and ran[1]["30"]["inputs"]["image"] == "up_carry2.png"
    assert ran[0]["30"]["inputs"]["image"] == "up_a.png"
    assert joined == [(["made0.mp4", "made1.mp4"], 1.0, True)]                       # joined in the clip's order, with the clip's sound
    assert "stage 1/4 cutting the part" in said and "stage 2/4 remaking part 1 of 2" in said and "stage 3/4 remaking part 2 of 2" in said
    assert "stage 4/4 joining the parts" in said
    done = json.loads(said[-1])
    assert done["frames"] == 379 and done["parts"] == [192, 192] and done["overlap"] == 5
    # a part that is not one a remake takes is refused before anything runs
    bad = dict(parts[0], frames=200)
    monkeypatch.setattr(sys, "argv", ["spark_remake.py", "--mode", "edit", "--video", str(tmp_path / "clip.mp4"), "--frames", "379",
                                      "--picture", str(tmp_path / "a.png"), "--prompt", "p", "--unet", str(tmp_path / "unet.safetensors"),
                                      "-o", str(tmp_path / "out.mp4"), "--part=" + json.dumps(bad)])
    with pytest.raises(SystemExit) as stopped:
        spark_remake.main()
    assert "not one a remake takes" in str(stopped.value)
