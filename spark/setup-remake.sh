#!/bin/bash
# The pieces behind the Library's "Remake" on a DGX Spark (app/remake.py, spark/spark_remake.py): Viggle Remake's
# ComfyUI node pack and its two modes' weights, from Viggle/Viggle-Remake at a pinned revision.
#   bash spark/setup-remake.sh            # fetch what is missing (oneshot-setup-spark.sh --remake runs this)
#   bash spark/setup-remake.sh --verify   # check, download nothing
#   node pack (nodes.py, __init__.py)          Viggle AI, 12 KB        Apache-2.0
#   swap and edit, merged int8 (the default)   Viggle AI, 2 x 21 GB    MiniMax H3 Community License (Model Derivatives)
#   swap and edit LoRAs for bf16 (ComfyUI)     Viggle AI, 2 x 3.8 GB   MiniMax H3 Community License (Model Derivatives)
#   MiniMax H3's fp16 video decoder            Comfy-Org, 5.2 GB       MiniMax H3 Community License (linked when Train-H3 has it)
# The int8 files carry their LoRA and need nothing else. bf16 (chosen in the panel, and for a job with a hub LoRA) also
# needs MiniMax H3's own fl2va transformer: oneshot-setup-spark.sh --h3-base. MiniMax H3 and its derivatives are not
# licensed for use in the European Union, the United Kingdom, South Korea or the United States (the MiniMax H3 Community
# License's Excluded Territories). Each file is checked against its SHA-256 and never written over.
# Environment: PREFIX, SPARK_MODELS, REMAKE_BF16=0 (leave the two bf16 LoRAs out).
set -euo pipefail
PREFIX="${PREFIX:-$HOME/.local/opt/tensorfold-studio}"
MODELS="${SPARK_MODELS:-$HOME/spark-studio-models}"
REPO=Viggle/Viggle-Remake
REV=21665fa7a1e038e0a5312fb15f37b18d0f06f117
VERIFY=0
for arg in "$@"; do case "$arg" in --verify) VERIFY=1;; *) echo "usage: setup-remake.sh [--verify]" >&2; exit 2;; esac; done
bad=0
[ "$VERIFY" = 1 ] || echo "  Viggle Remake's weights: MiniMax H3 Community License, not licensed for use in the EU, the UK, South Korea or the US (https://huggingface.co/$REPO/blob/$REV/LICENSE)"

# get <file in the repository> <folder> <sha256>: downloaded to its folder unless it is there
get() {
  local file="$1" dir="$2" sum="$3" name
  name="$(basename "$file")"
  if [ -s "$dir/$name" ]; then echo "  ✓ $name"; return 0; fi
  if [ "$VERIFY" = 1 ]; then echo "  ! missing: $dir/$name"; bad=1; return 0; fi
  mkdir -p "$dir"
  curl -fL --retry 5 -C - -sS -o "$dir/$name.part" "https://huggingface.co/$REPO/resolve/$REV/$file"
  echo "$sum  $dir/$name.part" | sha256sum -c --quiet - || { echo "  ! $name: checksum mismatch" >&2; rm -f "$dir/$name.part"; exit 1; }
  mv -n "$dir/$name.part" "$dir/$name"; echo "  ✓ $name (downloaded)"; [ ! -d "$PREFIX" ] || touch "$PREFIX/workflows.restart"
}

if [ -f "$PREFIX/ComfyUI/main.py" ]; then
  NODES="$PREFIX/ComfyUI/custom_nodes/ComfyUI-Viggle-Remake"
  get comfyui/ComfyUI-Viggle-Remake/__init__.py "$NODES" 4c0f96b0f0006df5a559d09d44b8d521a32d7992383223310b5ba2a3f88e3e42
  get comfyui/ComfyUI-Viggle-Remake/nodes.py "$NODES" e4dc1b975c0886fd635ea535d1c9007b1fbd6a61c89f95fed48ca7dec78d0e08
  get LICENSE-CODE "$NODES" c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
  get NOTICE "$NODES" 056dbf3d048e41160dd7dce83ee0ac19960c4514c23caef4213cea43a307385b
else
  echo "  ! the studio's ComfyUI is not installed at $PREFIX: bash oneshot-setup-spark.sh first"; bad=1
fi
DIR="$MODELS/Viggle-Remake-Comfy"
get int8/viggle_remake_swap_pruned_int8_convrot.safetensors "$DIR/diffusion_models" 7ba8cf79f8f09944f743f99b69d85300a70a4bc9493156cb1fff3a68a9716a47
get int8/viggle_remake_edit_pruned_int8_convrot.safetensors "$DIR/diffusion_models" ff13b0b61d1e0e702e21de6a2bbc284b9e0006a31f3cd047daec303dab6b3155
if [ "${REMAKE_BF16:-1}" != 0 ]; then
  get comfyui/viggle_remake_swap_comfyui.safetensors "$DIR/loras" 9967f1cd71a81d9263d1148e3eebb951e24579d9388b9ae671b966ca1f0a1c3b
  get comfyui/viggle_remake_edit_comfyui.safetensors "$DIR/loras" 98709d3f1c1a7a8b524d373868b245138e658e2e44ab47bc61ffb40b3dd545f9
fi
get LICENSE "$DIR" 59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44
# MiniMax H3's fp16 video decoder: what Viggle measured its examples with, so a remake renders the same on every
# machine (spark_remake.py uses it where ComfyUI lists it). Linked from the training install's copy when that is here,
# else fetched from Comfy-Org's repack (5.2 GB).
VAE=FastH3-Comfy/vae/minimax_h3_video_vae_fp16.safetensors
VAE_SUM=7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
if [ -s "$MODELS/$VAE" ]; then echo "  ✓ $(basename "$VAE")"
elif [ "$VERIFY" = 1 ]; then echo "  ! missing: $MODELS/$VAE"; bad=1
elif [ -s "$MODELS/Train-H3/vae/minimax_h3_video_vae_fp16.safetensors" ]; then
  mkdir -p "$MODELS/FastH3-Comfy/vae"; ln -s "$MODELS/Train-H3/vae/minimax_h3_video_vae_fp16.safetensors" "$MODELS/$VAE"
  echo "  ✓ $(basename "$VAE") (linked from Train-H3)"; [ ! -d "$PREFIX" ] || touch "$PREFIX/workflows.restart"
else
  mkdir -p "$MODELS/FastH3-Comfy/vae"
  curl -fL --retry 5 -C - -sS -o "$MODELS/$VAE.part" "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/54472221d27c695fca9621b0c3ed52f06c4af707/vae/minimax_h3_video_vae_fp16.safetensors"
  echo "$VAE_SUM  $MODELS/$VAE.part" | sha256sum -c --quiet - || { echo "  ! $(basename "$VAE"): checksum mismatch" >&2; rm -f "$MODELS/$VAE.part"; exit 1; }
  mv -n "$MODELS/$VAE.part" "$MODELS/$VAE"; echo "  ✓ $(basename "$VAE") (downloaded)"; [ ! -d "$PREFIX" ] || touch "$PREFIX/workflows.restart"
fi
[ -s "$MODELS/MiniMax-H3-Comfy/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors" ] \
  || echo "  (bf16, for a remake with a hub LoRA: MiniMax H3's fl2va transformer is not here; bash oneshot-setup-spark.sh --h3-base adds it, 40 GB)"

# ComfyUI reads the folder from extra_model_paths.yaml: oneshot-setup-cuda.sh writes it there; an install from before
# that gets a section of its own (a second diffusion_models or loras key under the studio's section would replace that
# section's list, not add to it)
YAML="$PREFIX/ComfyUI/extra_model_paths.yaml"
if [ -f "$PREFIX/ComfyUI/main.py" ] && ! grep -q "Viggle-Remake-Comfy" "$YAML" 2>/dev/null; then
  if [ "$VERIFY" = 1 ]; then echo "  ! $YAML does not list Viggle-Remake-Comfy"; bad=1; else
    printf 'viggle_remake:\n  base_path: %s\n  diffusion_models: diffusion_models\n  loras: loras\n' "$DIR" >> "$YAML"
    echo "  ✓ Viggle-Remake-Comfy added to extra_model_paths.yaml"; touch "$PREFIX/workflows.restart"
  fi
fi
if [ -e "$PREFIX/workflows.restart" ] && [ -f "$(dirname "$0")/comfy.sh" ] && bash "$(dirname "$0")/comfy.sh" status | grep -q running; then
  echo "  restart ComfyUI to see the new files: bash spark/comfy.sh stop (the next render starts it)"
fi
exit $bad
