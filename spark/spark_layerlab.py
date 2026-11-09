#!/usr/bin/env python3
"""Layer Lab's jobs (app/layerlab.py), one of the queue each: find what a few words name on a shot's first frame, track
the picked parts through the shot as a layer, or delete or move a layer in the finished shot.

The work is Layer Lab's (spark/layerlab, from joshdaws/layer-lab, MIT): SAM 3.1 finds and tracks, the picture model
paints keyframes, Viggle Remake renders the shot through them (spark_remake.py), and the untouched pixels are kept.

Prints ``[tensorfold] stage i/n ...`` for the job card.
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "layerlab"))


class Stages:
    def __init__(self, most: int):
        self.at, self.most = 0, most

    def __call__(self, *said) -> None:
        self.at = min(self.at + 1, self.most)
        print(f"[tensorfold] stage {self.at}/{self.most} " + " ".join(str(s) for s in said), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("op", choices=("find", "track", "delete", "move"))
    parser.add_argument("--shot", required=True)
    parser.add_argument("--id", required=True, help="the job: the find, the layer or the edit it makes")
    parser.add_argument("--text", default="")
    parser.add_argument("--find", default="")
    parser.add_argument("--pick", action="append", type=int, default=[])
    parser.add_argument("--label", default="object")
    parser.add_argument("--layer", default="")
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-shadow", action="store_true")
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-o", "--output", default="")
    args = parser.parse_args()

    import pipeline  # after the path above; it imports numpy and OpenCV

    if args.op == "find":
        print("[tensorfold] stage 1/1 finding " + args.text, flush=True)
        pipeline.find(args.shot, args.id, args.text)
    elif args.op == "track":
        pipeline.track(args.shot, args.id, args.find, args.pick, args.label, log=Stages(2))
    else:
        done = pipeline.run_edit(args.shot, args.id, args.layer, args.op, args.dx, args.dy, args.scale, not args.no_shadow, not args.no_lock, args.seed, log=Stages(9))
        shutil.copy(pipeline.P(args.shot, "edits", done["id"], "final.mp4"), args.output)


if __name__ == "__main__":
    main()
