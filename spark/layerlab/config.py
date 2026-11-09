"""Where Layer Lab finds things inside the studio. app/layerlab.py sets these for each job; the defaults are the studio's own."""
import os
import shutil


def _path(name, default):
    return os.path.expanduser(os.environ.get(name, default))


STUDIO_DIR = _path("STUDIO_DIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PREFIX = _path("PREFIX", "~/.local/opt/tensorfold-studio")
STUDIO_PY = _path("STUDIO_PY", os.path.join(PREFIX, "venv", "bin", "python"))
COMFYUI_DIR = _path("COMFYUI_DIR", os.path.join(PREFIX, "ComfyUI"))
SPARK_MODELS = _path("SPARK_MODELS", "~/spark-studio-models")
PROJECTS = _path("LAYERLAB_HOME", os.path.join(_path("STUDIO_HOME", "~/ImaginationStudio"), "layerlab"))
SAM_CKPT = _path("SAM_CKPT", os.path.join(SPARK_MODELS, "Workflows-Comfy", "checkpoints", "sam3.1_multiplex_fp16.safetensors"))
VIGGLE_EDIT = os.path.join(SPARK_MODELS, "Viggle-Remake-Comfy", "diffusion_models", "viggle_remake_edit_pruned_int8_convrot.safetensors")
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "opus")


def claude_signed_in():
    """Claude Code is on this machine with a sign-in stored (nothing is asked of the network here)."""
    return os.path.isfile(CLAUDE_BIN) and os.path.isfile(os.path.expanduser("~/.claude/.credentials.json"))
