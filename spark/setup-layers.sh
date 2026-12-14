#!/bin/bash
# The pieces behind the Library's "Layers" on a DGX Spark (app/layers.py, spark/spark_layers.py).
#   bash spark/setup-layers.sh            # fetch what is missing (oneshot-setup-spark.sh --layers runs this)
#   bash spark/setup-layers.sh --verify   # check, download nothing
#   SAM 3.1 (Meta), Comfy-Org's single file            1.7 GB   SAM License   (shared with Remove a person and Swap)
#   Depth Anything 3 Mono-Large (ByteDance Seed)       1.3 GB   Apache-2.0    (the clip's depth)
# Both run on ComfyUI's own nodes; the studio's two nodes (spark/studio_layers) are copied in when ComfyUI starts
# (spark/comfy.sh). Removing a layer and drawing the background again uses the Library's Remove a person
# (spark/setup-workflows.sh: Akatz Labs' H3 Relay and the Person Remover LoRA, with MiniMax H3 Ref2VA).
# Each file is checked against its SHA-256 and never written over.
# Environment: PREFIX, SPARK_MODELS.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv, where the installer puts it
PREFIX="${PREFIX:-$HOME/.local/opt/tensorfold-studio}"
MODELS="${SPARK_MODELS:-$HOME/spark-studio-models}"
VERIFY=0
for arg in "$@"; do case "$arg" in --verify) VERIFY=1;; *) echo "usage: setup-layers.sh [--verify]" >&2; exit 2;; esac; done
COMFY="$PREFIX/ComfyUI"
[ -f "$COMFY/main.py" ] || { echo "no ComfyUI at $COMFY: run oneshot-setup-spark.sh first" >&2; exit 1; }
bad=0

# get <repository> <revision> <file in it> <folder under $MODELS/Workflows-Comfy> <sha256>
get() {
  local repo="$1" rev="$2" file="$3" dir="$MODELS/Workflows-Comfy/$4" sum="$5" name
  name="$(basename "$file")"
  if [ -s "$dir/$name" ]; then echo "  ✓ $name"; return 0; fi
  if [ "$VERIFY" = 1 ]; then echo "  ! missing: $dir/$name"; bad=1; return 0; fi
  mkdir -p "$dir"
  curl -fL --retry 5 -C - -sS -o "$dir/$name.part" "https://huggingface.co/$repo/resolve/$rev/$file"
  echo "$sum  $dir/$name.part" | sha256sum -c --quiet - || { echo "  ! $name: checksum mismatch" >&2; rm -f "$dir/$name.part"; exit 1; }
  mv -n "$dir/$name.part" "$dir/$name"; echo "  ✓ $name (downloaded)"; touch "$PREFIX/workflows.restart"
}
get Comfy-Org/sam3.1 7bb8374780a725b4353ed31f3a9395c9742b5621 checkpoints/sam3.1_multiplex_fp16.safetensors checkpoints \
  9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03
DA3=8265be070134dc7459217308cdc03109bde199b0
get Comfy-Org/Depth-Anything-3 $DA3 geometry_estimation/depth_anything_3_mono_large.safetensors geometry_estimation \
  9b44eda5bedba5b4e125686fdb79d1db309c1b9785277576eb930f885b008f96

# ComfyUI reads these folders from extra_model_paths.yaml. What is missing goes into a section of its own (an install
# from before Layers has no geometry_estimation folder; setup-workflows.sh or setup-swap.sh may have added checkpoints)
YAML="$COMFY/extra_model_paths.yaml"
add=""
for kind in checkpoints geometry_estimation; do
  grep -q "Workflows-Comfy/$kind" "$YAML" 2>/dev/null || add="$add $kind"
done
if [ -n "$add" ]; then
  if [ "$VERIFY" = 1 ]; then echo "  ! $YAML does not list Workflows-Comfy/{${add# }}"; bad=1
  elif grep -q "^studio_layers:" "$YAML" 2>/dev/null; then echo "  ! $YAML has a studio_layers section without{$add}: fix it by hand" >&2; bad=1
  else
    printf 'studio_layers:\n  base_path: %s\n' "$MODELS" >> "$YAML"
    for kind in $add; do printf '  %s: |\n    Workflows-Comfy/%s\n' "$kind" "$kind" >> "$YAML"; done
    echo "  ✓ Workflows-Comfy/{${add# }} added to extra_model_paths.yaml"; touch "$PREFIX/workflows.restart"
  fi
fi
# OpenCV for following a layer and a sign (Lucas-Kanade and RANSAC) and for the quick fill: the version requirements.lock
# pins, without its windowing libraries
if "$PREFIX/venv/bin/python" -c "import cv2" 2>/dev/null; then echo "  ✓ OpenCV"
elif [ "$VERIFY" = 1 ]; then echo "  ! OpenCV is missing from the studio's environment"; bad=1
elif command -v uv >/dev/null && uv pip install -q --python "$PREFIX/venv/bin/python" --only-binary :all: "opencv-python-headless==4.14.0.94"; then echo "  ✓ OpenCV (installed)"
elif "$PREFIX/venv/bin/python" -m pip install -q --only-binary :all: "opencv-python-headless==4.14.0.94"; then echo "  ✓ OpenCV (installed)"
else echo "  ! OpenCV could not be installed into $PREFIX/venv"; bad=1; fi
if [ -e "$PREFIX/workflows.restart" ] && bash "$(dirname "$0")/comfy.sh" status | grep -q running; then
  echo "  restart ComfyUI to load the new models: bash spark/comfy.sh stop (the next job starts it)"
fi
exit $bad
