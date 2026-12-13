#!/bin/bash
# The pieces behind the Library's "Fix far faces" on a DGX Spark (app/faces.py, spark/spark_faces.py): the node pack
# that crops a face large, starts MiniMax H3 from real frames and pastes the face back, and the detector the studio
# finds faces with.
#   bash spark/setup-faces.sh            # fetch what is missing (oneshot-setup-spark.sh --faces runs this)
#   bash spark/setup-faces.sh --verify   # check, download nothing
#   ComfyUI-H3-FaceRefine (the node pack)   Carasibana, 41 MB with its examples   MIT
#   YuNet face detector (ONNX)              OpenCV Zoo, 230 KB                    MIT
# The pack is cloned from its author's repository at a pinned commit into ComfyUI/custom_nodes; nothing of it is copied
# into this pack. Its own Python requirements (a detector and an identity model of other licences) are not installed:
# the studio hands it the boxes of the person it found, so it never loads them. The redraw runs on the video weights
# the studio already has (Ref2VA with its Turbo adapter where --ref2va put it, else FastH3); this script downloads no
# model weights but the detector, which is checked against its SHA-256 and never written over.
# Environment: PREFIX, SPARK_MODELS.
set -euo pipefail
PREFIX="${PREFIX:-$HOME/.local/opt/tensorfold-studio}"
MODELS="${SPARK_MODELS:-$HOME/spark-studio-models}"
PACK=ComfyUI-H3-FaceRefine
REPO=https://github.com/Carasibana/ComfyUI-H3-FaceRefine
COMMIT=d8521d14fe0d721d80cd9417fff5a559cbc21aba
ZOO=48b10fa505aeb51fbd127fc60a5c660040e823b7
DETECTOR=face_detection_yunet_2023mar.onnx
DETECTOR_SUM=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
VERIFY=0
for arg in "$@"; do case "$arg" in --verify) VERIFY=1;; *) echo "usage: setup-faces.sh [--verify]" >&2; exit 2;; esac; done
bad=0

if [ -f "$PREFIX/ComfyUI/main.py" ]; then
  dir="$PREFIX/ComfyUI/custom_nodes/$PACK"
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ]; then echo "  ✓ $PACK @ ${COMMIT:0:8}"
  elif [ "$VERIFY" = 1 ]; then echo "  ! $PACK is missing or not at ${COMMIT:0:8}"; bad=1
  else
    [ -d "$dir/.git" ] || git clone -q "$REPO" "$dir"
    git -C "$dir" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$dir" fetch -q origin
    git -C "$dir" checkout -q "$COMMIT"
    echo "  ✓ $PACK @ ${COMMIT:0:8} (new: restart ComfyUI to load it)"; touch "$PREFIX/workflows.restart"
  fi
else
  echo "  ! the studio's ComfyUI is not installed at $PREFIX: bash oneshot-setup-spark.sh first"; bad=1
fi

dir="$MODELS/Faces-Comfy"
if [ -s "$dir/$DETECTOR" ]; then echo "  ✓ $DETECTOR"
elif [ "$VERIFY" = 1 ]; then echo "  ! missing: $dir/$DETECTOR"; bad=1
else
  mkdir -p "$dir"
  curl -fL --retry 5 -sS -o "$dir/$DETECTOR.part" "https://github.com/opencv/opencv_zoo/raw/$ZOO/models/face_detection_yunet/$DETECTOR"
  echo "$DETECTOR_SUM  $dir/$DETECTOR.part" | sha256sum -c --quiet - || { echo "  ! $DETECTOR: checksum mismatch" >&2; rm -f "$dir/$DETECTOR.part"; exit 1; }
  mv -n "$dir/$DETECTOR.part" "$dir/$DETECTOR"; echo "  ✓ $DETECTOR (downloaded)"
fi

if [ -e "$PREFIX/workflows.restart" ] && [ -f "$(dirname "$0")/comfy.sh" ] && bash "$(dirname "$0")/comfy.sh" status | grep -q "^running"; then
  echo "  restart ComfyUI to see the new nodes: bash spark/comfy.sh stop (the next render starts it)"
fi
exit $bad
