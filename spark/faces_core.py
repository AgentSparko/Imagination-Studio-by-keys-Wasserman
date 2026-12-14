"""Faces of a clip, found and followed: what Fix far faces (app/faces.py, spark/spark_faces.py) works from.

A video model draws a face from the few tokens its place in the frame gets, and a face far from the camera gets too
few: it comes out smeared, or changes from frame to frame. The fix redraws one person's face large and pastes it back,
so the studio first has to know who is in the clip, where, and how large.

- ``detect``: every frame's faces, with OpenCV's own detector (YuNet, a 230 KB ONNX file read by ``cv2.FaceDetectorYN``).
  The frame is enlarged first, because the faces this is for are the small ones.
- ``follow``: the boxes joined into people, one track each, by where a face was a moment before.
- ``people``: each person's size, how much of the clip they are in, and whether the fix has anything to do for them.
- ``pick``: one person's boxes in the form the redraw's tracker takes instead of running a detector of its own.
- ``parts``: a clip longer than one redraw takes, as the overlapping parts it is redrawn in; ``weave``: how the parts'
  frames are joined back into one clip, crossfaded where two share frames.

Nothing here needs a GPU or ComfyUI. Sizes are face heights in pixels of the clip; the rules are written for a frame
1080 high and scale with the clip's own height (``at_1080``).
"""

from __future__ import annotations

import math
from pathlib import Path

DETECTOR = "face_detection_yunet_2023mar.onnx"
DETECTOR_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SCORE = 0.6       # a face the detector is this sure of
ENLARGE = 2.0     # the frame is enlarged by this before it is searched (never past LONG_EDGE)
LONG_EDGE = 2048
FRAMES_MOST = 400
GAP = 12          # a person lost for up to this many frames is the same person when found again nearby
# face heights on a frame 1080 high. Under TINY the clip holds too little of the face to draw it again from: measured
# on a face of 45 to 56 (20 to 25 px on a clip 480 high), the redraw gave another face (her glasses went) and no gain,
# where faces of 95 and more came back clearly better. From FULL down the redraw is pasted whole, between FULL and
# NONE it fades out, and from NONE up the face is left as the clip has it
TINY, FULL, NONE = 75.0, 110.0, 180.0
SEEN = 0.6        # a person the fix can follow is found in at least this share of the clip's frames
CROP = 3.0        # the redrawn square is this many face heights wide
# How far a head is turned, read from the detector's two eye points: their distance across the face's width, about
# 0.4 for a face toward the camera and 0.25 in three-quarter view, near 0 in profile and for a head turned away. The
# detector cannot tell a profile from the back of a cheek, and a redraw of a head turned away puts a face on it, so
# the fix is whole from TURN_FULL, none below TURN_NONE (measured on a clip of a man turning: 0.00 to 0.10 while turned
# away, 0.21 to 0.29 once his face shows).
TURN_NONE, TURN_FULL = 0.10, 0.20
TURN_SMOOTH = 9   # frames the turn is averaged over, so the fix comes and goes without a flicker
FACING = 0.3      # a person the fix helps shows their face in at least this share of their frames
PART = 345        # the most frames one redraw takes: MiniMax H3's longest clip (17n + 5)
OVERLAP = 12      # frames two parts of a long clip share at least: the face is crossfaded over them (half a second at 24 fps)
LONGEST = 60.0    # seconds: the longest clip the fix takes, in parts
NOTHING = 0.02    # a part where the paste would be at most this much of the redrawn face all through is left as it is


def at_1080(height: float, frame_height: int) -> float:
    return height * 1080.0 / max(1, frame_height)


def detect(path, model, enlarge: float = ENLARGE, score: float = SCORE, most: int = FRAMES_MOST) -> dict:
    """Every frame's faces: ``{"size": (w, h), "frames": n, "fps": f, "boxes": [[(x0, y0, x1, y1), ...], ...],
    "confs": [[c, ...], ...], "turns": [[t, ...], ...]}``, boxes in pixels of the clip and ``turns`` the distance
    between each face's eyes across its width (see TURN_NONE). Raises ValueError with the reason when it cannot."""

    import cv2  # the studio's own OpenCV: imported here so the rest of this file needs nothing

    if not Path(model).is_file():
        raise ValueError(f"the face detector is not installed ({Path(model).name})")
    reader = cv2.VideoCapture(str(path))
    if not reader.isOpened():
        raise ValueError(f"{Path(path).name} could not be read as a video")
    fps = float(reader.get(cv2.CAP_PROP_FPS) or 0.0)
    boxes, confs, turns, size, finder, by = [], [], [], None, None, 1.0
    try:
        while len(boxes) < most:
            ok, frame = reader.read()
            if not ok:
                break
            if size is None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
                by = max(1.0, min(float(enlarge), LONG_EDGE / max(size)))
                wide, tall = int(round(size[0] * by)), int(round(size[1] * by))
                finder = cv2.FaceDetectorYN.create(str(model), "", (wide, tall), float(score), 0.3, 5000)
            if by != 1.0:
                frame = cv2.resize(frame, (wide, tall), interpolation=cv2.INTER_CUBIC)
            _, faces = finder.detect(frame)
            here, sure, turned = [], [], []
            for face in ([] if faces is None else faces):
                x, y, w, h = (float(v) / by for v in face[:4])
                x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(size[0]), x + w), min(float(size[1]), y + h)
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    here.append((round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)))
                    sure.append(round(float(face[-1]), 3))
                    turned.append(round(abs(float(face[6]) - float(face[4])) / max(1e-6, float(face[2])), 3) if len(face) >= 15 else 1.0)
            boxes.append(here)
            confs.append(sure)
            turns.append(turned)
    finally:
        reader.release()
    if size is None or not boxes:
        raise ValueError(f"{Path(path).name} has no frames to read")
    return {"size": size, "frames": len(boxes), "fps": fps, "boxes": boxes, "confs": confs, "turns": turns}


def _near(box, last, gap: int) -> float | None:
    """How far ``box`` is from where a person's face last was (in face heights), or None when it is not theirs."""

    cx, cy, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]
    lx, ly, lh = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2, last[3] - last[1]
    reach = max(h, lh) * (0.6 + 0.12 * gap)  # a face moves; the longer it was lost, the farther it may be
    apart = math.hypot(cx - lx, cy - ly)
    if apart > reach or not 0.5 <= h / max(lh, 1e-6) <= 2.0:
        return None
    return apart / max(h, lh, 1e-6)


def follow(found: dict, gap: int = GAP) -> list[dict]:
    """The boxes joined into people: ``[{"at": {frame: index of the box in that frame}}, ...]``, the person seen in
    the most frames first. A face is the person it is nearest to among those seen within ``gap`` frames."""

    tracks: list[dict] = []
    for frame, boxes in enumerate(found["boxes"]):
        live = [t for t in tracks if frame - t["last"] <= gap + 1]
        pairs = []
        for index, box in enumerate(boxes):
            for track in live:
                apart = _near(box, track["box"], frame - track["last"] - 1)
                if apart is not None:
                    pairs.append((apart, index, id(track), track))
        taken, given = set(), set()
        for apart, index, key, track in sorted(pairs, key=lambda p: p[:3]):
            if index in taken or key in given:
                continue
            taken.add(index)
            given.add(key)
            track["at"][frame], track["last"], track["box"] = index, frame, boxes[index]
        for index, box in enumerate(boxes):
            if index not in taken:
                tracks.append({"at": {frame: index}, "last": frame, "box": box})
    out = [{"at": t["at"]} for t in tracks]
    out.sort(key=lambda t: (-len(t["at"]), min(t["at"])))
    return out


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def people(found: dict, tracks: list[dict] | None = None, most: int = 8) -> list[dict]:
    """Each person of the clip, the one the fix would help most first: where their face is (``frame``, ``box``), how
    large (``height``: smallest, usual, largest), the share of frames they are found in (``seen``), and whether the
    fix has something to do (``fix``) with the reason in ``why``."""

    tracks = follow(found) if tracks is None else tracks
    total, tall = found["frames"], found["size"][1]
    out = []
    for number, track in enumerate(tracks):
        frames = sorted(track["at"])
        heights = [found["boxes"][f][track["at"][f]][3] - found["boxes"][f][track["at"][f]][1] for f in frames]
        seen = len(frames) / total
        if len(frames) < 3 or seen < 0.1:
            continue  # a face in a frame or two is the detector's doubt, not a person
        small, usual, large = min(heights), _median(heights), max(heights)
        toward = facing(found, track)
        shown = sum(1 for f in frames if toward[f] >= 0.5) / len(frames)
        # the frame to show them on: the one where their face is largest, which is also the easiest to recognise,
        # among those where it is toward the camera when there are any
        front = [i for i, f in enumerate(frames) if toward[f] >= 0.5] or range(len(frames))
        best = frames[max(front, key=lambda i: heights[i])]
        if at_1080(small, tall) >= NONE:
            fix, why = False, "Their face is large in the frame all through: the fix leaves large faces as they are."
        elif seen < SEEN:
            fix, why = False, f"Found in {round(seen * 100)}% of the frames only: the fix would come and go."
        elif at_1080(usual, tall) < TINY:
            fix, why = False, ("Their face is too small for the fix: the clip holds too little of it to draw again, and a redraw "
                               "would change who they are. Frame them larger, or fix a larger version of the clip.")
        elif shown < FACING:
            fix, why = False, "Turned away from the camera for most of the clip: the fix draws a face only where one shows."
        else:
            far = sum(1 for h in heights if at_1080(h, tall) < NONE) / len(heights)
            fix, why = True, ("Far from the camera all through." if far > 0.98 else
                              f"Far from the camera in {round(far * 100)}% of their frames: the fix fades out as they come close.")
            if shown < 0.9:
                why += f" Left as they are while turned away ({round((1 - shown) * 100)}% of their frames)."
        out.append({"id": number, "frame": best, "box": [round(v, 1) for v in found["boxes"][best][track["at"][best]]],
                    "first": frames[0], "frames": len(frames), "seen": round(seen, 3), "facing": round(shown, 3),
                    "height": {"small": round(small, 1), "usual": round(usual, 1), "large": round(large, 1)},
                    "fix": fix, "why": why})
    # who the fix helps most: fixable first, then the face that is small for longest but still followed
    out.sort(key=lambda p: (not p["fix"], -p["seen"], p["height"]["usual"]))
    return out[:most]


def nearest(found: dict, tracks: list[dict], frame: int, x: float, y: float) -> int | None:
    """The person whose face is nearest to the point (x, y) on ``frame`` (or on the nearest frame they are in)."""

    best, chosen = None, None
    for number, track in enumerate(tracks):
        if len(track["at"]) < 3:
            continue
        at = min(track["at"], key=lambda f: abs(f - frame))
        box = found["boxes"][at][track["at"][at]]
        apart = math.hypot((box[0] + box[2]) / 2 - x, (box[1] + box[3]) / 2 - y) / max(1.0, box[3] - box[1]) + abs(at - frame) * 0.05
        if best is None or apart < best:
            best, chosen = apart, number
    return chosen


def pick(found: dict, track: dict) -> dict:
    """One person's boxes as the redraw's tracker takes them (its ``face_pick``): their box alone in each frame they
    are found in, and the frame it locks on. With the other faces left out there is no one to confuse them with."""

    total = found["frames"]
    boxes = [[list(found["boxes"][f][track["at"][f]])] if f in track["at"] else [] for f in range(total)]
    confs = [[float(found["confs"][f][track["at"][f]])] if f in track["at"] else [] for f in range(total)]
    lock = min(track["at"])
    return {"version": 1, "boxes": boxes, "confs": confs, "segments": [[0, total]],
            "picks": [{"segment": [0, total], "frame": lock, "box": 0, "index": 0, "absent": False}],
            "frames": total, "src_size": [int(found["size"][0]), int(found["size"][1])],
            "detector": DETECTOR, "confidence": SCORE, "select": "manual", "select_index": 0, "rank_by": "manual"}


def facing(found: dict, track: dict, smooth: int = TURN_SMOOTH) -> list[float]:
    """For every frame of the clip, how much of the fix one person's face takes for the way their head is turned: 1
    toward the camera, 0 in profile or turned away, smooth between and over time. A frame they are not found in takes
    the nearest one's. A clip read without the eye points (``turns``) is all 1."""

    total, turns = found["frames"], found.get("turns")
    if not turns or not track["at"]:
        return [1.0] * total
    seen = sorted(track["at"])
    raw, at = [], 0
    for frame in range(total):
        while at + 1 < len(seen) and abs(seen[at + 1] - frame) <= abs(seen[at] - frame):
            at += 1
        near = seen[at]
        t = max(0.0, min(1.0, (float(turns[near][track["at"][near]]) - TURN_NONE) / (TURN_FULL - TURN_NONE)))
        raw.append(t * t * (3.0 - 2.0 * t))
    half = max(0, int(smooth) // 2)
    return [sum(raw[max(0, f - half):f + half + 1]) / len(raw[max(0, f - half):f + half + 1]) for f in range(total)]


def fade(height: float, frame_height: int, full: float = FULL, none: float = NONE) -> float:
    """How much of the redrawn face is pasted for a face ``height`` pixels high: 1 far away, 0 close, smooth between."""

    low, high = full * frame_height / 1080.0, none * frame_height / 1080.0
    t = max(0.0, min(1.0, (height - low) / max(1e-6, high - low)))
    return 1.0 - t * t * (3.0 - 2.0 * t)


def rate(path) -> float:
    """The clip's frames a second as its container says, or 0.0 when it cannot be read (nothing is raised)."""

    try:
        import cv2
    except ImportError:
        return 0.0
    reader = cv2.VideoCapture(str(path))
    try:
        return float(reader.get(cv2.CAP_PROP_FPS) or 0.0) if reader.isOpened() else 0.0
    finally:
        reader.release()


def longest(fps: float) -> int:
    """The most frames of a clip the fix takes at ``fps`` (LONGEST seconds; 24 frames a second when it is not known)."""

    return int(round(LONGEST * (fps if fps and fps > 0 else 24.0)))


def parts(frames: int, most: int = PART, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """A clip of ``frames`` as the parts it is redrawn in: (first frame, end frame) of each, the end not included, in
    the clip's order. A clip of ``most`` frames or fewer is one part, whole. A longer one is cut into parts that cover
    every frame, each 17n + 5 frames (the counts MiniMax H3 takes, as a whole clip of 345 is), of about one length
    (they differ by 17 frames at most), two neighbours sharing at least ``overlap`` frames (at most 16 more, which is
    where the counts leave room)."""

    if frames <= most:
        return [(0, frames)]
    top = 17 * ((most - 5) // 17) + 5
    count = -(-(frames - overlap) // (top - overlap))
    units = -(-(frames + (count - 1) * overlap - 5 * count) // 17)
    each, more = divmod(units, count)
    lengths = [17 * (each + (1 if index < more else 0)) + 5 for index in range(count)]
    spare = sum(lengths) - (count - 1) * overlap - frames  # 0 to 16 frames: the joins share them out
    out, first = [], 0
    for index, length in enumerate(lengths):
        out.append((first, first + length))
        first += length - overlap - spare // (count - 1) - (1 if index < spare % (count - 1) else 0)
    return out


def blend(shared: int) -> list[float]:
    """The next part's share of each frame two parts share, rising in even steps from the first to the last, so the
    face crosses from one redraw to the next without a jump and neither part is dropped at once (3 frames shared:
    0.25, 0.5, 0.75)."""

    return [(index + 1) / (shared + 1) for index in range(shared)]


def weave(plan: list[tuple[int, int]]) -> list[list[tuple[int, float]]]:
    """For each frame of the clip, the parts it is made of and the share of each: one part, whole, where only it has
    the frame; two where they overlap, the later one crossfaded in by ``blend``. Each part's frames are taken in their
    order, every one once."""

    out = []
    for frame in range(plan[-1][1]):
        here = [index for index, (first, end) in enumerate(plan) if first <= frame < end]
        if len(here) == 1:
            out.append([(here[0], 1.0)])
            continue
        before, after = here[0], here[-1]  # neighbours only: an overlap is far shorter than a part
        share = blend(plan[before][1] - plan[after][0])[frame - plan[after][0]]
        out.append([(before, 1.0 - share), (after, share)])
    return out


def within(found: dict, track: dict, first: int, end: int) -> tuple[dict, dict]:
    """The faces of frames first..end (end not included) as a clip of their own, and one person's track in it: what a
    part's pick is made from."""

    part = {"size": found["size"], "frames": end - first, "fps": found.get("fps", 0.0),
            "boxes": found["boxes"][first:end], "confs": found["confs"][first:end]}
    if found.get("turns"):
        part["turns"] = found["turns"][first:end]
    return part, {"at": {f - first: index for f, index in track["at"].items() if first <= f < end}}


def needed(found: dict, track: dict, turned: list[float], first: int, end: int, full: float = FULL, none: float = NONE) -> str:
    """Why the fix has nothing to do for one person in frames first..end of the clip, or '' when it has: they are not
    in the picture there, or turned away or close to the camera all through it, so the paste would show nothing of
    the redrawn face (``turned``: ``facing`` of the whole clip)."""

    at = [f for f in sorted(track["at"]) if first <= f < end]
    if len(at) < 3:
        return "they are not in the picture there"
    tall = found["size"][1]
    sizes = [fade(found["boxes"][f][track["at"][f]][3] - found["boxes"][f][track["at"][f]][1], tall, full, none) for f in at]
    toward = [turned[f] for f in at]
    if max(s * t for s, t in zip(sizes, toward)) > NOTHING:
        return ""
    if max(toward) <= NOTHING:
        return "they are turned away there"
    if max(sizes) <= NOTHING:
        return "their face is large in the frame there"
    return "they are turned away or close to the camera there"
