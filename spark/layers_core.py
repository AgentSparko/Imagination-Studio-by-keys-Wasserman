"""Layers' arithmetic, shared by the job (spark/spark_layers.py) and the server (app/layers.py): what is worked out once
from the found layers (each layer's main colour, how it moves, a quick clean plate), the preview atlas the browser
plays, planar tracking of a sign, and the final render. The final render does exactly what the browser's shader does
(app/static/layers.js), at the clip's full size: the same colour arithmetic, the same depth effects with the same taps,
the same text and sign placement (the browser's own text pictures are what is placed).

Coordinates: pixels of the clip at its full size, origin top left. Nearness: 0 far, 1 near (depth's inverse, one
scale for the whole clip)."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

FPS = 24
TILE_MOST = 960          # the preview atlas: each tile at most this wide
COLS_MOST = 4            # and at most four tiles a row (3840 wide, inside every browser's decoder)
HUE_TOLERANCE = 40.0     # "only its main colour": hues within this many degrees of the layer's own
# a 16-tap Poisson disk (unit radius): the defocus samples, the same in layers.js
TAPS = [(-0.613392, 0.617481), (0.170019, -0.040254), (-0.299417, 0.791925), (0.645680, 0.493210),
        (-0.651784, 0.717887), (0.421003, 0.027070), (-0.817194, -0.271096), (-0.705374, -0.668203),
        (0.977050, -0.108615), (0.063326, 0.142369), (0.203528, 0.214331), (-0.667531, 0.326090),
        (-0.098422, -0.295755), (-0.885922, 0.215369), (0.566637, 0.605213), (0.039766, -0.396100)]
DEFOCUS_MOST = 0.014     # the largest blur radius, as a share of the picture's width
WARM = (0.22, 0.08, -0.12)
PLATE_OPEN = 0.25        # the quick plate takes a point from another frame only where its layer is away this share of the clip
SAME_THING = 0.8         # two words that found this much of the same points (shared over either) found one thing: the first keeps it
FILL_EMPTY = 0.0005      # a frame where the chosen layers hide less than this share of the picture shows the place empty as it is
FILL_CHANGED = 0.09      # the picture editor's frame may differ this much (mean, of full range) from the clip's where nothing was taken out
GROW = 0.003             # what is taken out (a hidden layer, a moved one from where it was) is this share of the width wider


# --------------------------------------------------------------------------------------------------- reading, writing
def ffmpeg() -> str:
    import shutil

    return shutil.which("ffmpeg") or "ffmpeg"


def read_video(path: Path | str, width: int, height: int, pix: str = "rgb24", vf: str = "") -> np.ndarray:
    channels = {"rgb24": 3, "gray": 1, "gray16le": 1}[pix]
    dtype = np.uint16 if pix == "gray16le" else np.uint8
    command = [ffmpeg(), "-v", "error", "-i", str(path)] + (["-vf", vf] if vf else []) + ["-f", "rawvideo", "-pix_fmt", pix, "pipe:1"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype).reshape(-1, height, width, channels)
    return frames[..., 0] if channels == 1 else frames


def write_video(frames, path: Path | str, width: int, height: int, pix: str = "rgb24", codec: list | None = None, fps: int = FPS,
                audio: str | None = None) -> None:
    """frames: an iterable of uint8 (or uint16 for gray16le) arrays, or one array. Lossless FFV1 by default."""

    codec = codec or ["-c:v", "ffv1", "-level", "3"]
    command = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
    if audio:
        command += ["-i", audio, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "256k", "-shortest"]
    command += codec + [str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in (frames if not isinstance(frames, np.ndarray) else [frames]):
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    error = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {path}: {error[-400:]}")


# BT.709, said in the file: a browser converts an untagged clip with whichever matrix it guesses, and the preview would
# not be the colours the final is rendered from
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
H264_WEB = ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "14",
            "-pix_fmt", "yuv420p", *BT709, "-movflags", "+faststart"]


# ------------------------------------------------------------------------------------------------- what a layer is
PAINT_MOST = 1.6                      # a painted layer's brightest shade, against the layer's own light
PAINT_LEAVE = (2.2, 3.5)              # what is this much brighter than the layer keeps its own colour: a highlight, or sky seen through rotor blades
# A swatch recolours the layer's material: the colour most of the layer is made of (a suit's grey, a car's paint),
# measured in Lab when the layers are found. A point counts as that material by its distance in Lab, lightness
# counted at MATERIAL_L_WEIGHT (shade changes lightness, not what a thing is made of): within MATERIAL_NEAR fully, past
# MATERIAL_FAR not at all, so skin, a white shirt or a tie inside a person keep their own colour.
MATERIAL_L_WEIGHT = 0.5
# A person's colour is their clothes': hair, face, neck and hands are found with them (SAM, the same pass) and kept out
# of the paint matte, so a swatch on "the man" recolours his suit and never his skin or hair.
PERSON = re.compile(r"\b(man|men|woman|women|person|people|guy|guys|girl|girls|boy|boys|child|children|kid|kids|lady|"
                    r"gentleman|actor|actress|someone|pedestrians?|player|dancer|soldier|officer|driver|worker|he|she|"
                    r"him|her|they|figure|character|businessman|businesswoman|cop|policeman|rider|cyclist|runner)\b", re.I)
PROTECT_WORDS = ("hair", "face", "neck", "hand")
MATERIAL_NEAR, MATERIAL_FAR = 7.0, 15.0
PAINT_LIGHT = 0.55                    # how far the material's lightness moves to the swatch's (shade and texture stay)
JOIN_ODD = 60.0                 # levels of 255: a point round a filled place that differs more from the clean picture than
                                # this is no tone to carry into the place (something else the editor took out)
CAST_ODD = 24.0                 # and one that differs this much (and three times what is usual round the thing) may be
                                # its shadow, when it is joined to the thing
CAST_REACH = 0.6                # of a thing's longer side: how far from it its shadow or reflection is looked for
CAST_MOST = 1.5                 # times the thing's own size: more than that is no shadow, the editor changed the picture
CAST_STAYS = 0.6                # a thing covers this much of its own place on a frame (IoU): its shadow is still there too
PAINT_HUE = (0.18, 0.35, 0.3)         # a thing's own colour in another light (a glossy mug's bright reflections, a car's sky side) is
                                      # its material too: points of the layer's main hue, from this saturation, fully from the next; for a
                                      # layer at least this share of one hue, and never a person (a blue shirt under a blue suit stays)
PAINT_TEXTURE = 0.6                   # how much of the material's own colour variation stays under the new colour


def hue_of(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """h (degrees), s, v of uint8 or float 0..1 RGB, the same formula as the shader's."""

    c = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx, mn = c.max(-1), c.min(-1)
    d = mx - mn
    safe = np.where(d > 1e-6, d, 1.0)
    h = np.where(mx == r, np.mod((g - b) / safe, 6.0), np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = np.where(d > 1e-6, h * 60.0, 0.0)
    s = np.where(mx > 1e-6, d / np.where(mx > 1e-6, mx, 1.0), 0.0)
    return h, s, mx


def lab_of(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of uint8 or float 0..1 sRGB, [..., 3]; the same formula as torch_lab and the shader's lab()."""

    c = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array(SRGB_TO_XYZ, np.float32).T / np.array(D65, np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 1e-9)), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def main_material(frames: np.ndarray, matte: np.ndarray, step: int = 4) -> tuple[list[float] | None, float]:
    """The colour most of a layer is made of, in Lab: the peak of an (a, b) histogram over the matte's points every
    `step`th frame, then the median lightness and mean colour of the points near it. Returns ([L, a, b], the share of
    the layer's points that are that material); (None, 0) when the layer has too few points."""

    picked = frames[::step, ::2, ::2]
    use = matte[::step, ::2, ::2] > 200
    if use.sum() < 50:
        return None, 0.0
    lab = lab_of(picked[use])
    lab = lab[(lab[:, 0] > 4) & (lab[:, 0] < 97)]  # crushed shadows and blown highlights say nothing of the material
    if len(lab) < 50:
        return None, 0.0
    bins, ea, eb = np.histogram2d(lab[:, 1], lab[:, 2], bins=40, range=[[-80, 80], [-80, 80]])
    smooth = bins.copy()
    for axis in (0, 1):
        smooth = 2 * smooth + np.roll(smooth, 1, axis) + np.roll(smooth, -1, axis)
    ia, ib = np.unravel_index(int(smooth.argmax()), smooth.shape)
    centre = np.array([(ea[ia] + ea[ia + 1]) / 2, (eb[ib] + eb[ib + 1]) / 2], np.float32)
    near = np.hypot(lab[:, 1] - centre[0], lab[:, 2] - centre[1]) < MATERIAL_NEAR
    chosen = lab[near]
    light = float(np.median(chosen[:, 0]))
    same = near & (np.abs(lab[:, 0] - light) * MATERIAL_L_WEIGHT < MATERIAL_FAR)
    material = [round(light, 2), round(float(chosen[:, 1].mean()), 2), round(float(chosen[:, 2].mean()), 2)]
    return material, round(float(same.mean()), 3)


def main_hue(frames: np.ndarray, matte: np.ndarray, step: int = 4) -> tuple[float, float]:
    """The layer's main colour: the peak of a hue histogram over its coloured points (saturation above 0.18, weighted
    by saturation and the matte), every `step`th frame. Returns (hue in degrees, share of its points that are that
    colour); (0, 0) for a grey layer."""

    picked = frames[::step]
    weight = matte[::step].astype(np.float32) / 255.0
    h, s, v = hue_of(picked)
    use = (weight > 0.5) & (s > 0.18) & (v > 0.12)
    if use.sum() < 50:
        return 0.0, 0.0
    bins = np.histogram(h[use], bins=72, range=(0, 360), weights=(s * weight)[use])[0]
    smooth = 2 * bins + np.roll(bins, 1) + np.roll(bins, -1)
    centre = (int(smooth.argmax()) + 0.5) * 5.0
    # the hues near the peak, averaged round the circle with their weights: the peak to a degree, not a 5 degree bin
    off = (h[use] - centre + 180.0) % 360.0 - 180.0
    close = np.abs(off) <= 10.0
    w = (s * weight)[use][close]
    hue = float((centre + (off[close] * w).sum() / max(w.sum(), 1e-6)) % 360.0)
    near = np.minimum(np.abs(h[use] - hue), 360 - np.abs(h[use] - hue)) < HUE_TOLERANCE
    return round(hue, 1), round(float(near.mean()), 3)


def luminance(frames: np.ndarray) -> np.ndarray:
    c = frames.astype(np.float32) / 255.0
    return 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]


def layer_light(frames: np.ndarray, matte: np.ndarray) -> list[float]:
    """Each frame's mean luminance inside the layer: what tracked text is shaded against."""

    out = []
    lum = luminance(frames)
    for i in range(len(frames)):
        w = matte[i].astype(np.float32) / 255.0
        total = w.sum()
        out.append(round(float((lum[i] * w).sum() / total), 4) if total > 10 else None)
    filled = [x for x in out if x is not None]
    fallback = float(np.median(filled)) if filled else 0.5
    return [x if x is not None else round(fallback, 4) for x in out]


def follow(frames: np.ndarray, matte: np.ndarray, start: int) -> list[list[float]]:
    """How the layer moves: for each frame, the similarity (a, b, tx, ty) that takes points of frame `start` to that
    frame (x' = a x - b y + tx, y' = b x + a y + ty). Points inside the layer are followed from frame to frame (Lucas
    and Kanade's optical flow), and each step's similarity is fitted to them with RANSAC; where too few points hold, the
    layer's own centre and size carry the step instead."""

    import cv2

    N = len(frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    same = [1.0, 0.0, 0.0, 0.0]
    out = [None] * N
    out[start] = same

    def centre(i):
        m = matte[i] > 127
        if m.sum() < 30:
            return None
        ys, xs = np.nonzero(m)
        return float(xs.mean()), float(ys.mean()), math.sqrt(float(m.sum()))

    def step(i, j):
        """The similarity from frame i to frame j (neighbours)."""
        inside = cv2.erode((matte[i] > 127).astype(np.uint8), np.ones((5, 5), np.uint8))
        points = cv2.goodFeaturesToTrack(gray[i], 300, 0.01, 6, mask=inside) if inside.any() else None
        if points is not None and len(points) >= 8:
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], points, None, winSize=(21, 21), maxLevel=3)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], moved, None, winSize=(21, 21), maxLevel=3)
            good = (ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(back - points, axis=2)[:, 0] < 1.0)
            if good.sum() >= 6:
                m, _ = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if m is not None:
                    return [float(m[0, 0]), float(m[1, 0]), float(m[0, 2]), float(m[1, 2])]
        a, b = centre(i), centre(j)
        if a is None or b is None:
            return same
        k = b[2] / a[2] if a[2] > 0 else 1.0
        return [k, 0.0, b[0] - k * a[0], b[1] - k * a[1]]

    def compose(s, t):
        """t after s."""
        a1, b1, x1, y1 = s
        a2, b2, x2, y2 = t
        return [a2 * a1 - b2 * b1, b2 * a1 + a2 * b1, a2 * x1 - b2 * y1 + x2, b2 * x1 + a2 * y1 + y2]

    for i in range(start, N - 1):
        out[i + 1] = compose(out[i], step(i, i + 1))
    for i in range(start, 0, -1):
        out[i - 1] = compose(out[i], step(i, i - 1))
    return [[round(v, 5) for v in t] for t in out]


def first_seen(matte: np.ndarray) -> int | None:
    seen = np.nonzero((matte > 127).reshape(len(matte), -1).sum(1) > 30)[0]
    return int(seen[0]) if len(seen) else None


def placement(matte: np.ndarray, frame: int) -> dict:
    """Where text sits on a layer at first: across its middle, 60 % of its width, a quarter as tall."""

    ys, xs = np.nonzero(matte[frame] > 127)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w = 0.6 * (x1 - x0 + 1)
    return {"x": round(float(xs.mean()), 1), "y": round(float(y0 + 0.5 * (y1 - y0)), 1), "w": round(float(w), 1), "h": round(float(w / 4), 1)}


# --------------------------------------------------------------------------------------------- the quick clean plate
def quick_plate(frames: np.ndarray, union: np.ndarray, reach: int = 24, mattes: list | None = None) -> np.ndarray:
    """A clean plate without a model, the way a browser editor would make one: each hidden point takes the nearest
    frame (within `reach`) where the same point is not covered, when the camera holds still and the layer leaves the
    point open for a good part of the clip (PLATE_OPEN); what no frame shows is filled in from its edges (OpenCV's
    Telea inpainting). A moving camera gets the inpainting alone.

    With `mattes` (one a layer) each layer's place is filled by itself, the smallest layer first: a mug on a table is
    filled from the table round it, where one fill for everything at once would reach past the whole table. A bigger
    layer's place is filled after, from the picture with the smaller ones already gone, and leaves their fill alone."""

    import cv2

    N, H, W = union.shape
    grow = np.ones((9, 9), np.uint8)
    cover = lambda matte: np.stack([cv2.dilate((m > 64).astype(np.uint8), grow) > 0 for m in matte])  # noqa: E731
    covered = cover(union)
    step = max(1, min(H, W) // 90)
    small = luminance(frames[:, ::step, ::step])
    open_ = ~covered[:, ::step, ::step]
    moves = []
    for i in range(1, N):
        both = open_[i] & open_[i - 1]
        if both.sum() >= 20:
            moves.append(float(np.abs(small[i][both] - small[i - 1][both]).mean()))
    still = bool(moves) and float(np.median(moves)) < 0.02
    scale = max(1, W // 480)              # a fill from the edges is soft anyway: worked out at about 480 wide
    out = frames.copy()
    each = sorted(mattes, key=lambda m: float((m > 64).mean())) if mattes else [None]
    blocked = np.zeros((N, H, W), bool)   # the layers whose places are filled so far: never what another place is filled from
    for matte in each:
        holes = covered if matte is None else cover(matte) & ~blocked   # a smaller layer's place keeps its own fill
        blocked |= holes
        # another frame shows what is behind a point only where the layer is away from it for a good part of the clip.
        # A point it nearly always covers is open only while something passes in front of it (a ball before a mug) or
        # its matte flickers: taking that would stamp the passer-by into the plate, so the edges fill it instead
        seen = (1 - holes.mean(0)) >= PLATE_OPEN
        for t in range(N):
            hole = holes[t].copy()
            if not hole.any():
                continue
            if still:
                for d in range(1, reach + 1):
                    for u in (t - d, t + d):
                        if 0 <= u < N:
                            take = hole & ~blocked[u] & seen
                            if take.any():
                                out[t][take] = frames[u][take]
                                hole &= ~take
                    if not hole.any():
                        break
            if hole.any():  # only the part of the picture round the hole is worked on
                ys, xs = np.nonzero(hole)
                y0, y1 = max(0, ys.min() - 16 * scale) // scale * scale, min(H, ys.max() + 17 * scale)
                x0, x1 = max(0, xs.min() - 16 * scale) // scale * scale, min(W, xs.max() + 17 * scale)
                part, gap = out[t][y0:y1, x0:x1], hole[y0:y1, x0:x1]
                size = (max(1, part.shape[1] // scale), max(1, part.shape[0] // scale))
                small_f = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
                small_h = cv2.resize(gap.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)
                filled = cv2.inpaint(small_f, small_h, 5, cv2.INPAINT_TELEA)
                filled = cv2.resize(filled, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR)
                part[gap] = filled[gap]
    return out


# ------------------------------------------------------------------------------------------------------ the atlas
def same_things(mattes: list) -> dict:
    """{layer: the earlier layer it is the same thing as}: two words that both found one thing (a "ball" that is not
    in the first frame yet lands on the apple that is)."""

    same, solid = {}, [m > 64 for m in mattes]
    for i in range(1, len(solid)):
        if not solid[i].any():
            continue
        for j in range(i):
            if j in same:
                continue
            either = float((solid[i] | solid[j]).sum())
            if either and float((solid[i] & solid[j]).sum()) / either >= SAME_THING:
                same[i] = j
                break
    return same


def fill_frame(mattes: list, chosen: list) -> tuple[int, float]:
    """The frame a clean picture is made from, and the share of it the chosen layers hide there: the frame where they
    hide the least, so the picture editor has the least to make up (nothing, where a thing comes into the shot late)."""

    union = np.max(np.stack([mattes[i] for i in chosen]), 0)
    share = (union > 64).reshape(len(union), -1).mean(1)
    at = int(np.argmin(share))
    return at, float(share[at])


def settle(still: np.ndarray, moving: np.ndarray, open_: np.ndarray | None = None, start: np.ndarray | None = None) -> np.ndarray:
    """Where each point of `still` is in `moving`: a 2x3 affine (shift, zoom, roll) that maps `still`'s points to
    `moving`'s, measured where `open_` (of `moving`) is true. The identity when the two cannot be matched."""

    import cv2

    H, W = still.shape[:2]
    k = max(1, W // 360)
    grey = lambda a: cv2.GaussianBlur(cv2.cvtColor(a[::k, ::k], cv2.COLOR_RGB2GRAY), (5, 5), 0)  # noqa: E731
    warp = np.eye(2, 3, dtype=np.float32) if start is None else start.astype(np.float32).copy()
    warp[:, 2] /= k
    mask = None if open_ is None else np.ascontiguousarray(open_[::k, ::k].astype(np.uint8) * 255)
    try:
        _, warp = cv2.findTransformECC(grey(still), grey(moving), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), mask, 5)
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32) if start is None else start.astype(np.float32)
    warp[:, 2] *= k
    corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float32)
    if np.abs(corners @ warp.T - corners[:, :2]).max() < 0.3:   # a camera that holds still: the picture is not resampled at all
        return np.eye(2, 3, dtype=np.float32)
    return warp


def membrane(values: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """`values` ([h, w, c], float) with its `unknown` points filled by the smooth surface through the known ones round
    them (Laplace's equation, worked out coarse first): each part of the edge counts for what is near it, where a fill
    marched in from the edge would draw one dark stretch of it across the whole place as a wedge."""

    import cv2

    h, w = unknown.shape
    out = values.astype(np.float32).copy()
    if not unknown.any():
        return out
    coarse = min(h, w) > 24
    if coarse:
        known = (~unknown).astype(np.float32)
        size = ((w + 1) // 2, (h + 1) // 2)
        share = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
        small = cv2.resize(out * known[..., None], size, interpolation=cv2.INTER_AREA)
        small = small.reshape(size[1], size[0], -1) / np.maximum(share, 1e-3)[..., None]
        guess = cv2.resize(membrane(small, share < 0.999), (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, -1)
        out[unknown] = guess[unknown]
    else:
        out[unknown] = out[~unknown].mean(0) if (~unknown).any() else 0.0
    for _ in range(60 if coarse else 400):
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out[unknown] = ((p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4)[unknown]
    return out


def thrown(frame: np.ndarray, clean: np.ndarray, matte: np.ndarray, never: np.ndarray | None = None) -> np.ndarray:
    """What a thing throws on the scene on one frame, its shadow or its reflection in a table: where the frame differs
    from the clean picture (the same frame with the thing taken out) far more than the two differ round the thing,
    joined to the thing and within reach of it. Bool [H, W]; never the thing itself, nor what is in `never`. Nothing
    when it comes to more than a shadow could be (the editor changed the picture there)."""

    import cv2

    none = np.zeros(matte.shape, bool)
    m = matte > 64
    if not m.any():
        return none
    place = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(m)
    r = max(8, int(CAST_REACH * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)))
    reach = cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    ring = reach & ~place
    if never is not None:
        ring &= ~never
    if ring.sum() < 50:
        return none
    tone = cv2.blur(frame.astype(np.float32), (5, 5)).mean(-1) - cv2.blur(clean.astype(np.float32), (5, 5)).mean(-1)
    middle = float(np.median(tone[ring]))
    spread = float(np.median(np.abs(tone[ring] - middle))) * 1.4826
    odd = (np.abs(tone - middle) > max(CAST_ODD, 3 * spread)) & ring
    odd = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    _, label = cv2.connectedComponents((odd | place).astype(np.uint8), connectivity=8)
    cast = np.isin(label, np.unique(label[m])) & ~place
    if cast.sum() > CAST_MOST * m.sum():
        return none
    return cast


def drawn_plate(source: np.ndarray, plate: np.ndarray, mattes: list, chosen: list, picture: np.ndarray, at: int,
                casts: dict | None = None) -> np.ndarray:
    """The plate with the chosen layers' places filled from one clean picture: frame `at` of the clip with those layers
    taken out (the picture editor's, or the frame itself where it shows the place empty). The picture is laid over
    its frame and joined to it at the place's edge, then follows the camera through the clip (shift, zoom and roll,
    measured on what is no layer), takes each frame's light from round the place, and is put only where the chosen
    layers are on that frame. Another layer that stands still in the clean picture belongs to it (the table under a
    mug, a man someone walks past); one that moves would be left standing where that frame had it, so the plate
    given keeps its own fill there.

    What a chosen layer throws on the scene (`thrown`: the shadow under a mug, which the editor took out with it) is
    filled too, on the frames where the layer still stands in its place, and given back in `casts` when a dict is
    passed: {layer: uint8 [N, H, W]}, the matte that takes the shadow away with the layer."""

    import cv2

    N, H, W = mattes[0].shape if mattes else source.shape[:3]
    grow = np.ones((9, 9), np.uint8)
    cover = lambda m: cv2.dilate((m > 64).astype(np.uint8), grow) > 0  # noqa: E731
    union = np.max(np.stack([mattes[i] for i in chosen]), 0)
    rest = [m for i, m in enumerate(mattes) if i not in chosen]
    every = np.max(np.stack(mattes), 0)
    if picture.shape[:2] != (H, W):
        picture = cv2.resize(picture, (W, H), interpolation=cv2.INTER_AREA if picture.shape[1] > W else cv2.INTER_CUBIC)
    # the editor's picture over its own frame, measured where nothing was taken out
    wide = cv2.dilate((union[at] > 64).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    lay = settle(source[at], picture, ~wide)
    clean = cv2.warpAffine(picture, lay, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    same = ~wide
    if same.sum() >= 50:
        changed = float(np.abs(clean[same].astype(np.float32) - source[at][same]).mean()) / 255
        if changed > FILL_CHANGED:
            raise ValueError(f"the picture editor changed the rest of the picture too ({changed:.2f} of the range): the fill is left as it was")
    there = np.ones((H, W), bool)   # what of the clean picture may be used: not another layer that moves through it
    moving = np.zeros((N, H, W), np.uint8)
    for m in rest:
        here = m[at] > 64
        if not here.any():
            moving = np.maximum(moving, m)
            continue
        kept = [float((here & (m[t] > 64)).sum()) / max(1.0, float((here | (m[t] > 64)).sum())) for t in range(0, N, max(1, N // 24))]
        if float(np.median(kept)) < 0.5:
            there &= ~cover(m[at])
            moving = np.maximum(moving, m)
    # the clean picture is the clip's own frame, with the editor's work only where the things were, and that made to
    # meet the frame round it: how the two differ at the place's edge is carried smoothly across the place
    # (membrane), so a table the editor drew a shade paler joins the table that is there. Where they differ far more
    # than they do round the rest of the place, the editor took something else out as well (the thing's shadow, its
    # reflection in the table): that is no tone to carry in, and it would darken the whole place
    place = cv2.dilate((union[at] > 64).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    shadows = {}
    for i in chosen:
        shadow = thrown(source[at], clean, mattes[i][at], cover(moving[at]) | (union[at] > 64))
        if shadow.any():
            shadows[i] = shadow
            place |= cv2.dilate(shadow.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            if casts is not None:
                casts[i] = np.zeros((N, H, W), np.uint8)
    if place.any():
        ys, xs = np.nonzero(place)
        y0, y1, x0, x1 = max(0, ys.min() - 24), min(H, ys.max() + 25), max(0, xs.min() - 24), min(W, xs.max() + 25)
        differ = source[at][y0:y1, x0:x1].astype(np.float32) - clean[y0:y1, x0:x1]
        unknown = (place | cover(moving[at]))[y0:y1, x0:x1]
        if (~unknown).sum() >= 50:
            tone = differ.mean(-1)
            middle = float(np.median(tone[~unknown]))
            spread = float(np.median(np.abs(tone[~unknown] - middle))) * 1.4826
            unknown = unknown | (np.abs(tone - middle) > max(JOIN_ODD, 3 * spread))
        joined = (clean[y0:y1, x0:x1] + membrane(differ, unknown)).clip(0, 255).astype(np.uint8)
        clean = source[at].copy()
        clean[y0:y1, x0:x1][place[y0:y1, x0:x1]] = joined[place[y0:y1, x0:x1]]
    else:
        clean = source[at].copy()
    out = plate.copy()
    order = list(range(at, N)) + list(range(at - 1, -1, -1))
    path, last = {}, np.eye(2, 3, dtype=np.float32)
    for t in order:
        if t == at - 1:
            last = path.get(at, np.eye(2, 3, dtype=np.float32))
        last = path[t] = settle(source[t], source[at], ~cover(every[at]), last) if t != at else np.eye(2, 3, dtype=np.float32)
        hole = cover(union[t])
        fixed = not np.abs(last - np.eye(2, 3)).max()
        carry = lambda a: a if fixed else cv2.warpAffine(a.astype(np.uint8), last, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0  # noqa: E731
        for i, shadow in shadows.items():   # its shadow, while the thing still stands where the clean frame had it
            was, now = carry(mattes[i][at] > 64), mattes[i][t] > 64
            if (was & now).sum() < CAST_STAYS * max(1, (was | now).sum()):
                continue
            lies = carry(shadow) & ~cover(moving[t]) & ~now
            # up to the thing itself: its rim was no place to look for a shadow, and would be left as a dark line
            lies |= (cv2.dilate(lies.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & cover(mattes[i][t]) & ~now & ~cover(moving[t])
            hole |= cv2.dilate(lies.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            if casts is not None:
                soft = cv2.GaussianBlur(cv2.dilate(lies.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (7, 7), 0)
                casts[i][t] = (soft * 255).round().astype(np.uint8)
        if not hole.any():
            continue
        back = clean if fixed else cv2.warpAffine(clean, last, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        use = there if fixed else cv2.warpAffine(there.astype(np.uint8), last, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        ys, xs = np.nonzero(hole)
        y0, y1, x0, x1 = max(0, ys.min() - 40), min(H, ys.max() + 41), max(0, xs.min() - 40), min(W, xs.max() + 41)
        part = back[y0:y1, x0:x1].astype(np.float32)
        # this frame's light: what is round the place in the clip against the same points of the clean picture. The
        # middle of the points' own ratios, so a ball that rolls past the place is not its light
        gap = hole[y0:y1, x0:x1]
        ring = (cv2.dilate(gap.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~gap & ~cover(moving[t])[y0:y1, x0:x1] & use[y0:y1, x0:x1]
        if ring.sum() >= 30:
            gain = np.median((source[t][y0:y1, x0:x1][ring].astype(np.float32) + 4) / (part[ring] + 4), 0)
            part = part * np.clip(gain, 0.6, 1.6)
        inside = gap & use[y0:y1, x0:x1]                    # soft towards the place's edge, and nothing past it
        a = (cv2.GaussianBlur(gap.astype(np.float32), (7, 7), 0) * inside)[..., None]
        out[t][y0:y1, x0:x1] = (out[t][y0:y1, x0:x1] * (1 - a) + part * a).round().clip(0, 255).astype(np.uint8)
    return out


def tile_size(width: int, height: int) -> tuple[int, int]:
    w = min(width, TILE_MOST)
    w -= w % 2
    h = int(round(height * w / width))
    return w, h - h % 2


def atlas_layout(count: int, width: int, height: int) -> dict:
    tw, th = tile_size(width, height)
    cols = min(COLS_MOST, count)
    rows = math.ceil(count / cols)
    return {"tile": [tw, th], "cols": cols, "rows": rows, "size": [tw * cols, th * rows]}


def write_atlas(path: Path, source: np.ndarray, near: np.ndarray, plate: np.ndarray, mattes: list[np.ndarray],
                paints: list | None = None, casts: list | None = None) -> dict:
    """The preview the browser plays: one video whose frames are tiles side by side, so every pass stays on the same
    frame: the clip, its nearness, the clean plate, one matte a layer, then the paint matte of each person layer
    (``paints``, None for a layer without one; a layer's tile number is in layout["paint_tiles"]), then what each
    layer throws on the scene (``casts``, the same way; layout["cast_tiles"])."""

    extra = [(i, m) for i, m in enumerate(paints or []) if m is not None]
    thrown_ = [(i, m) for i, m in enumerate(casts or []) if m is not None]

    import cv2

    N, H, W = source.shape[:3]
    layout = atlas_layout(3 + len(mattes) + len(extra) + len(thrown_), W, H)
    tw, th = layout["tile"]
    cols = layout["cols"]

    def frames():
        for t in range(N):
            canvas = np.zeros((layout["size"][1], layout["size"][0], 3), np.uint8)
            tiles = [source[t], np.repeat((near[t].astype(np.float32) * 255).clip(0, 255).astype(np.uint8)[..., None], 3, -1), plate[t]]
            tiles += [np.repeat(m[t][..., None], 3, -1) for m in mattes]
            tiles += [np.repeat(m[t][..., None], 3, -1) for _, m in extra + thrown_]
            for k, tile in enumerate(tiles):
                r, c = divmod(k, cols)
                canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
            yield canvas

    write_video(frames(), path, layout["size"][0], layout["size"][1], codec=H264_WEB)
    layout["order"] = (["source", "near", "plate"] + [f"matte_{i}" for i in range(len(mattes))] + [f"paint_{i}" for i, _ in extra]
                       + [f"cast_{i}" for i, _ in thrown_])
    layout["paint_tiles"] = {str(i): 3 + len(mattes) + k for k, (i, _) in enumerate(extra)}
    layout["cast_tiles"] = {str(i): 3 + len(mattes) + len(extra) + k for k, (i, _) in enumerate(thrown_)}
    return layout


# ------------------------------------------------------------------------------------------------------ a sign
def track_plane(frames: np.ndarray, frame: int, corners: list) -> list:
    """Four corners of a flat surface (a sign, a screen, a wall) on frame `frame`, followed through the clip: points
    inside the four corners are followed from frame to frame and a homography fitted to them with RANSAC carries the
    corners on. Returns the corners on every frame ([[x, y] x 4] a frame)."""

    import cv2

    N = len(frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    H, W = gray[0].shape
    out = [None] * N
    out[frame] = np.array(corners, np.float32)

    def step(i, j, quad):
        region = np.zeros((H, W), np.uint8)
        centre = quad.mean(0)
        grown = centre + (quad - centre) * 1.15
        cv2.fillConvexPoly(region, grown.round().astype(np.int32), 1)
        points = cv2.goodFeaturesToTrack(gray[i], 400, 0.005, 5, mask=region)
        if points is None or len(points) < 8:
            return quad
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], points, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], moved, None, winSize=(21, 21), maxLevel=3)
        good = (ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(back - points, axis=2)[:, 0] < 1.0)
        if good.sum() < 8:
            return quad
        h, _ = cv2.findHomography(points[good], moved[good], cv2.RANSAC, 2.0)
        if h is None:
            return quad
        return cv2.perspectiveTransform(quad[None], h)[0]

    for i in range(frame, N - 1):
        out[i + 1] = step(i, i + 1, out[i])
    for i in range(frame, 0, -1):
        out[i - 1] = step(i, i - 1, out[i])
    return [[[round(float(x), 2), round(float(y), 2)] for x, y in q] for q in out]


def homography_to_unit(quad) -> np.ndarray:
    """The 3x3 matrix that takes a picture point to the unit square of the sign (0..1 across, 0..1 down), so the sign's
    own picture is sampled where it lands."""

    import cv2

    return cv2.getPerspectiveTransform(np.array(quad, np.float32), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))


# ------------------------------------------------------------------------------------------------------ the render
def decode_png(data: str) -> np.ndarray:
    """A data URL or a path of a PNG -> float RGBA [h, w, 4] in 0..1 (straight alpha)."""

    import base64
    import io

    from PIL import Image

    if data.startswith("data:"):
        raw = base64.b64decode(data.split(",", 1)[1])
        picture = Image.open(io.BytesIO(raw))
    else:
        picture = Image.open(data)
    return np.asarray(picture.convert("RGBA")).astype(np.float32) / 255.0


class Renderer:
    """The browser's shader at full size, on the GPU when there is one (torch), a frame at a time."""

    def __init__(self, info: dict, edits: dict, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.info, self.edits = info, edits
        self.W, self.H = info["size"]
        self.layers = edits.get("layers") or []
        self.text = {}
        for i, layer in enumerate(self.layers):
            text = layer.get("text") or {}
            if text.get("png"):
                self.text[i] = torch.from_numpy(decode_png(text["png"])).to(self.device).permute(2, 0, 1)[None]
        self.signs = []
        for sign in edits.get("signs") or []:
            if sign.get("png") and sign.get("corners"):
                picture = torch.from_numpy(decode_png(sign["png"])).to(self.device).permute(2, 0, 1)[None]
                self.signs.append((picture, [homography_to_unit(q) for q in sign["corners"]], float(sign.get("opacity", 1))))
        ys, xs = torch.meshgrid(torch.arange(self.H, device=self.device, dtype=torch.float32) + 0.5,
                                torch.arange(self.W, device=self.device, dtype=torch.float32) + 0.5, indexing="ij")
        self.xs, self.ys = xs, ys

    def sample(self, picture, u, v, padding: str = "zeros"):
        """picture [1, C, h, w] at unit coordinates u, v ([H, W]) with bilinear filtering; outside -> 0 (or, with
        padding "border", the nearest edge, as the browser's clamped texture reads)."""

        torch = self.torch
        grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)[None]
        return torch.nn.functional.grid_sample(picture, grid, mode="bilinear", padding_mode=padding, align_corners=False)[0]

    def move(self, i: int, t: int):
        """(dx, dy, scale, cx, cy) for a layer the edits move or resize, None for one left where it is. The move is in
        the clip's pixels; the layer turns about its own middle (px, py on its first frame, kept with the move),
        followed to this frame."""

        m = self.layers[i].get("move") if i < len(self.layers) else None
        if not isinstance(m, dict):
            return None
        dx, dy, s = float(m.get("x") or 0), float(m.get("y") or 0), min(4.0, max(0.2, float(m.get("s") or 1)))
        if abs(dx) <= 0.5 and abs(dy) <= 0.5 and abs(s - 1) <= 0.005:
            return None
        layer = self.info["layers"][i]
        place = layer.get("place") or {"x": self.W / 2, "y": self.H / 2}
        x, y = float(m.get("px", place["x"])), float(m.get("py", place["y"]))
        a, b, tx, ty = layer["follow"][t]
        return dx, dy, s, a * x - b * y + tx, b * x + a * y + ty

    def grown(self, a):
        """A matte a little wider (GROW of the width) and full sooner: what is taken out leaves no rim of itself."""

        torch = self.torch
        r = max(1, round(GROW * self.W))
        wide = torch.nn.functional.pad(a[None, None], (r, r, r, r))[0, 0]
        H, W = a.shape
        most = torch.stack([a, wide[r:r + H, :W], wide[r:r + H, 2 * r:], wide[:H, r:r + W], wide[2 * r:, r:r + W]]).amax(0)
        return (most * 2).clamp(0, 1)

    def styled(self, i: int, t: int, out, a, pa, xs, ys):
        """Layer i's own edits on the picture `out` ([3, H, W]) where the layer covers `a`: its swatch and hue, as much
        as its amount says, and its text. xs, ys: the clip's point each pixel of `out` shows. Returns the picture and
        the text alone (colour, alpha) or None."""

        torch = self.torch
        layer, info = self.layers[i], self.info["layers"][i]
        amount = min(1.0, max(0.0, float(layer.get("amount", 1) if layer.get("amount") is not None else 1)))
        paint = hex_colour(layer.get("paint"))
        material = info.get("material")
        if paint is not None and material:  # the layer's material in the new colour, its light, shade and texture kept
            changed, weight = paint_material(torch, out, torch.tensor(paint, dtype=out.dtype, device=out.device), material, paint_hue(info))
            out = out * (1 - pa * weight * amount)[None] + changed * (pa * weight * amount)[None]
        elif paint is not None:  # layers found before materials were measured: the layer in one colour, as before
            colour = torch.tensor(paint, dtype=out.dtype, device=out.device)[:, None, None]
            ratio = (0.299 * out[0] + 0.587 * out[1] + 0.114 * out[2]) / max(info["light"][t], 0.05)
            changed = (colour * ratio.clamp(0, PAINT_MOST)).clamp(0, 1)
            weight = (a * (1 - smoothstep(torch, PAINT_LEAVE[0], PAINT_LEAVE[1], ratio)) * amount)[None]
            out = out * (1 - weight) + changed * weight
        hue, sat = float(layer.get("hue", 0)), float(layer.get("sat", 1))
        if hue != 0 or sat != 1:
            h, s, v = rgb_to_hsv(torch, out)
            weight = a * amount
            hues = self.info.get("hues") or []
            if layer.get("main_only") and i < len(hues) and info.get("hue_share", 1):
                d = torch.abs(h - hues[i])
                d = torch.minimum(d, 360 - d)
                weight = weight * (1 - smoothstep(torch, HUE_TOLERANCE * 0.5, HUE_TOLERANCE, d)) * smoothstep(torch, 0.06, 0.18, s)
            changed = hsv_to_rgb(torch, torch.remainder(h + hue, 360.0), (s * sat).clamp(0, 1), v)
            out = out * (1 - weight) + changed * weight
        if i not in self.text:
            return out, None
        text = layer.get("text") or {}
        ta, tb, tx, ty = info["follow"][t]
        # the point in the layer's own first frame that lands here: the similarity's inverse
        px, py = xs - tx, ys - ty
        k = ta * ta + tb * tb
        qx, qy = (ta * px + tb * py) / k, (-tb * px + ta * py) / k
        u = (qx - float(text["x"])) / float(text["w"]) + 0.5
        v = (qy - float(text["y"])) / float(text["h"]) + 0.5
        picture = self.sample(self.text[i], u, v)
        lum = 0.299 * out[0] + 0.587 * out[1] + 0.114 * out[2]
        shade = (lum / max(info["light"][t], 0.05)).clamp(0.35, 1.5)
        alpha = picture[3] * a * float(text.get("opacity", 1))
        return out * (1 - alpha) + picture[:3] * shade * alpha, (picture[:3] * shade, alpha)

    def frame(self, t: int, source, plate, mattes, near, overlay: bool = False, paints: dict | None = None,
              casts: dict | None = None):
        """source, plate: float [3, H, W] in 0..1; mattes: float [L, H, W]; near: float [H, W]. Returns [3, H, W];
        with `overlay`, also the text and signs alone ([3, H, W] colour, [H, W] alpha, straight). `casts`: what a
        layer throws on the scene ({layer: float [H, W]}), taken away with a layer that is hidden or moved."""

        torch = self.torch
        out = source.clone()
        ov_c, ov_a = torch.zeros_like(source), torch.zeros_like(near)
        count = min(len(self.layers), mattes.shape[0], len(self.info.get("layers") or []))
        shown = [bool(self.layers[i].get("show", True)) for i in range(count)]
        moves = [self.move(i, t) if shown[i] else None for i in range(count)]
        # what stays where it is, the shown layers that have not been moved, is never taken away with another layer
        # (the woman stays when the pedestrians, her among them, are hidden)
        still = [i for i in range(count) if shown[i] and moves[i] is None]
        keep = mattes[still].amax(0) if still else torch.zeros_like(near)
        for i in range(count):  # taken out: the hidden layers, and the moved ones from where they were
            if not shown[i] or moves[i] is not None:
                gone = self.grown(mattes[i]) * (1 - keep)
                out = out * (1 - gone) + plate * gone
                if casts and casts.get(i) is not None:  # its shadow goes with it, whatever it lay on
                    out = out * (1 - casts[i]) + plate * casts[i]
        for i in range(count):  # each shown layer's edits where it is; a moved one drawn where it was put
            if not shown[i]:
                continue
            pa = paints[i] if paints and paints.get(i) is not None else None  # a person: without hair, face and hands
            if moves[i] is None:
                out, text = self.styled(i, t, out, mattes[i], mattes[i] if pa is None else pa, self.xs, self.ys)
                if text is not None:
                    ov_c, ov_a = ov_c * (1 - text[1]) + text[0] * text[1], ov_a * (1 - text[1]) + text[1]
                continue
            dx, dy, scale, cx, cy = moves[i]
            qx, qy = cx + (self.xs - cx - dx) / scale, cy + (self.ys - cy - dy) / scale
            u, v = qx / self.W, qy / self.H
            a = self.sample(mattes[i][None, None], u, v)[0]
            piece, text = self.styled(i, t, self.sample(source[None], u, v, "border"), a,
                                      a if pa is None else self.sample(pa[None, None], u, v)[0], qx, qy)
            out = out * (1 - a) + piece * a
            if text is not None:
                alpha = text[1] * a
                ov_c, ov_a = ov_c * (1 - alpha) + text[0] * alpha, ov_a * (1 - alpha) + alpha
        for picture, homographies, opacity in self.signs:
            m = torch.tensor(homographies[t], dtype=torch.float32, device=self.device)
            w = m[2, 0] * self.xs + m[2, 1] * self.ys + m[2, 2]
            u = (m[0, 0] * self.xs + m[0, 1] * self.ys + m[0, 2]) / w
            v = (m[1, 0] * self.xs + m[1, 1] * self.ys + m[1, 2]) / w
            sample = self.sample(picture, u, v)
            alpha = sample[3] * opacity
            out = out * (1 - alpha) + sample[:3] * alpha
            ov_c, ov_a = ov_c * (1 - alpha) + sample[:3] * alpha, ov_a * (1 - alpha) + alpha
        if overlay:
            return self.depth(out, near), (ov_c / ov_a.clamp(min=1e-4)).clamp(0, 1), ov_a.clamp(0, 1)
        return self.depth(out, near)

    def depth(self, picture, near):
        torch = self.torch
        d = self.edits.get("depth") or {}
        if d.get("show"):
            return near[None].expand(3, -1, -1).clone()
        out = picture
        defocus = float(d.get("defocus", 0)) / 100
        if defocus > 0:
            focus = float(d.get("focus", self.info.get("focus", 0.7)))
            coc = ((near - focus).abs() * 2.5).clamp(0, 1)
            radius = defocus * DEFOCUS_MOST * coc                       # share of the width
            u0, v0 = self.xs / self.W, self.ys / self.H
            total = picture.clone()
            weight = torch.ones_like(near)
            stack = torch.cat([picture, coc[None]], 0)[None]
            for ox, oy in TAPS:
                u = u0 + ox * radius
                v = v0 + oy * radius * self.W / self.H
                tap = self.sample(stack, u, v, "border")
                # a tap counts where its own blur reaches this point: a sharp subject does not smear onto the background
                dist = math.hypot(ox, oy) * radius
                w = ((tap[3] * defocus * DEFOCUS_MOST) / (dist + 1e-4)).clamp(0, 1)
                total = total + tap[:3] * w
                weight = weight + w
            out = total / weight
        fog = float(d.get("fog", 0)) / 100
        if fog > 0:
            colour = torch.tensor(d.get("fog_color") or [0.62, 0.66, 0.72], dtype=torch.float32, device=self.device)[:, None, None]
            f = fog * 0.9 * (1 - near).clamp(0, 1) ** 1.5
            out = out * (1 - f) + colour * f
        warm = float(d.get("warm", 0)) / 100
        if warm > 0:
            k = warm * near.clamp(0, 1) ** 1.2
            tint = torch.tensor(WARM, dtype=torch.float32, device=self.device)[:, None, None]
            out = out * (1 + k * tint) + k * 0.03
        return out.clamp(0, 1)


SRGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
XYZ_TO_SRGB = ((3.2404542, -1.5371385, -0.4985314), (-0.9692660, 1.8760108, 0.0415560), (0.0556434, -0.2040259, 1.0572252))
D65 = (0.95047, 1.0, 1.08883)


def torch_lab(torch, c):
    """CIE Lab of float [3, H, W] sRGB in 0..1, as [3, H, W] (L, a, b)."""

    lin = torch.where(c <= 0.04045, c / 12.92, ((c.clamp(min=0) + 0.055) / 1.055) ** 2.4)
    m = torch.tensor(SRGB_TO_XYZ, dtype=c.dtype, device=c.device)
    xyz = torch.einsum("ij,jhw->ihw", m, lin) / torch.tensor(D65, dtype=c.dtype, device=c.device)[:, None, None]
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-9) ** (1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
    return torch.stack([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


def torch_rgb(torch, lab):
    """sRGB in 0..1 of [3, H, W] Lab; the inverse of torch_lab, clipped to the screen's colours."""

    fy = (lab[0] + 16.0) / 116.0
    f = torch.stack([fy + lab[1] / 500.0, fy, fy - lab[2] / 200.0])
    xyz = torch.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787)
    xyz = xyz * torch.tensor(D65, dtype=lab.dtype, device=lab.device)[:, None, None]
    lin = torch.einsum("ij,jhw->ihw", torch.tensor(XYZ_TO_SRGB, dtype=lab.dtype, device=lab.device), xyz).clamp(min=0)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-9) ** (1.0 / 2.4) - 0.055).clamp(0, 1)


def paint_hue(info: dict) -> float | None:
    """The hue a swatch also follows on this layer (PAINT_HUE), or None."""

    if info.get("paint_tile") is not None or float(info.get("hue_share") or 0) < PAINT_HUE[2] or info.get("hue") is None:
        return None
    return float(info["hue"])


def paint_material(torch, out, colour, material, hue=None):
    """(the recoloured picture, how much of each point is the material) for a swatch on a layer whose material was
    measured: the material's points take the swatch's colour, keep their own light and shade (moved PAINT_LIGHT of
    the way to the swatch's lightness) and PAINT_TEXTURE of their own colour variation; other colours stay."""

    lab = torch_lab(torch, out)
    want = torch_lab(torch, colour.reshape(3, 1, 1))[:, 0, 0]
    ml, ma, mb = (float(v) for v in material)
    d = torch.sqrt(((lab[0] - ml) * MATERIAL_L_WEIGHT) ** 2 + (lab[1] - ma) ** 2 + (lab[2] - mb) ** 2)
    own = weight = 1 - smoothstep(torch, MATERIAL_NEAR, MATERIAL_FAR, d)
    if hue is not None:  # the same colour in another light: recoloured too, without the material's texture
        h, s, _ = rgb_to_hsv(torch, out)
        dh = torch.abs(h - hue)
        dh = torch.minimum(dh, 360 - dh)
        weight = torch.maximum(weight, (1 - smoothstep(torch, HUE_TOLERANCE * 0.5, HUE_TOLERANCE, dh)) * smoothstep(torch, PAINT_HUE[0], PAINT_HUE[1], s))
    light = (lab[0] + (want[0] - ml) * PAINT_LIGHT).clamp(0, 100)
    # colour fades out in the deepest shadow and the brightest highlight, as a real dyed surface does
    keep = smoothstep(torch, 2.0, 16.0, light) * (1 - smoothstep(torch, 90.0, 99.0, light))
    # a dyed surface in shade carries less colour than the swatch in full light: the swatch's colour scales with
    # how light the point is against the swatch, as a deep red cloth is a darker, duller red in its folds
    keep = keep * (light / max(float(want[0]), 1.0)).clamp(0.3, 1.0)
    a = want[1] * keep + (lab[1] - ma) * PAINT_TEXTURE * own
    b = want[2] * keep + (lab[2] - mb) * PAINT_TEXTURE * own
    return torch_rgb(torch, torch.stack([light, a, b])), weight


def smoothstep(torch, e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def rgb_to_hsv(torch, c):
    r, g, b = c[0], c[1], c[2]
    mx, _ = c.max(0)
    mn, _ = c.min(0)
    d = mx - mn
    safe = torch.where(d > 1e-6, d, torch.ones_like(d))
    h = torch.where(mx == r, torch.remainder((g - b) / safe, 6.0), torch.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = torch.where(d > 1e-6, h * 60.0, torch.zeros_like(h))
    s = torch.where(mx > 1e-6, d / torch.where(mx > 1e-6, mx, torch.ones_like(mx)), torch.zeros_like(mx))
    return h, s, mx


def hsv_to_rgb(torch, h, s, v):
    def f(n):
        k = torch.remainder(n + h / 60.0, 6.0)
        return v - v * s * torch.clamp(torch.minimum(torch.minimum(k, 4 - k), torch.ones_like(k)), min=0)
    return torch.stack([f(5.0), f(3.0), f(1.0)])


def hex_colour(value) -> tuple[float, float, float] | None:
    """#rrggbb as three numbers from 0 to 1; None for anything else."""

    if not isinstance(value, str) or len(value) != 7 or value[0] != "#":
        return None
    try:
        return int(value[1:3], 16) / 255, int(value[3:5], 16) / 255, int(value[5:7], 16) / 255
    except ValueError:
        return None


def edits_summary(edits: dict) -> str:
    parts = []
    for i, layer in enumerate(edits.get("layers") or []):
        if not layer.get("show", True):
            parts.append(f"layer {i} hidden")
        elif layer.get("paint") or layer.get("hue") or layer.get("sat", 1) != 1:
            parts.append(f"layer {i} recoloured")
        m = layer.get("move") if layer.get("show", True) else None
        if isinstance(m, dict) and (abs(float(m.get("x") or 0)) > 0.5 or abs(float(m.get("y") or 0)) > 0.5 or abs(float(m.get("s") or 1) - 1) > 0.005):
            parts.append(f"layer {i} moved")
        if (layer.get("text") or {}).get("png"):
            parts.append(f"text on layer {i}")
    d = edits.get("depth") or {}
    for key in ("fog", "defocus", "warm"):
        if float(d.get(key, 0)):
            parts.append(f"{key} {d[key]}")
    if edits.get("signs"):
        parts.append(f"{len(edits['signs'])} sign(s)")
    return ", ".join(parts) or "no edits"


def dumps(data) -> str:
    return json.dumps(data, separators=(",", ":"))
