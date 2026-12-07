"""Preflight a ViewNeXt scene JSON before rendering: warn about parts of the move that may render badly. Warn only:
it never changes the file and always exits 0.

    python preflight_scene.py scene.json [more.json ...]

Prints the warnings and writes them to <scene>.preflight.txt next to each JSON. Frames are given as video frames
(0-based, as the node counts them) and, when the JSON records its Blender source, as Blender frames.

Checks (thresholds are at the top; the ones marked "heuristic" are guesses to flag frames worth a look, not limits
from upstream):
  contexts       more than 4 photos (video mode was trained with 1-4, upstream README); none with near_depth;
                 near_depths far apart (max/min above NEAR_SPREAD, heuristic)
  turn           camera rotation per frame above TURN_MAX degrees (upstream fetch_mipnerf360.py: video mode is meant
                 for smooth paths of about 1-2 degrees per frame), and total turn above TURN_TOTAL
  speed          camera travel per frame, in the model's unit (2 x the contexts' geometric-mean near_depth, as the
                 node normalises), above SPEED_FACTOR x the move's median (heuristic: a stretch much faster than the rest)
  jerk           a sudden change in rotation or travel between neighbouring frames (a kink or a jump in the keys)
  coverage       frames whose view no photo fully shares (heuristic, the Scene node's photo-picking test): each of 9
                 points on a 3 x 3 grid of the frame, near_depth deep, must fall inside some context photo, seen from
                 directions at most COVER_ANGLE apart (viewnext_coverage.py)
  zoom           focal length changing by more than ZOOM_STEP per frame, or a total zoom range above ZOOM_RANGE
                 (user renders: about 7% per frame followed, up to 29% per frame not)
  roll           camera roll against the photos' mean "up" above ROLL_MAX degrees (heuristic)
  framing        trajectory aspect different from a photo's (the node centre-crops one of them)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the node pack: numpy-only modules below
from viewnext_coverage import COVER_ANGLE, grid_points, view_angles  # noqa: E402
from viewnext_upstream.scene import OPENGL_TO_OPENCV  # noqa: E402

TRAINED_CONTEXTS = 4
NEAR_SPREAD = 3.0
TURN_MAX = 2.0
TURN_TOTAL = 180.0
SPEED_FACTOR = 1.5
JERK_TURN = 0.5            # degrees per frame, change of the per-frame turn between neighbouring frames
JERK_STEP = 0.5            # fraction: change of the per-frame travel relative to the move's median travel
ZOOM_STEP = 0.02
ZOOM_RANGE = 1.5
ROLL_MAX = 15.0


def rotation_angle(Ra, Rb):
    """Angle (degrees) of the rotation from Ra to Rb, accurate near zero."""
    M = Ra.T @ Rb
    s = np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2
    return math.degrees(math.atan2(s, (np.trace(M) - 1) / 2))


def ranges(flags):
    """[(first, last)] runs of True."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def load(spec, root=None):
    """OpenCV c2w for contexts and trajectory, context K/size/near, trajectory K list and size."""
    flip = OPENGL_TO_OPENCV if spec.get("convention", "opencv") == "opengl" else np.eye(4)
    traj = [np.asarray(p, dtype=np.float64) for p in spec["trajectory"]]
    traj = [np.vstack([p, [0, 0, 0, 1]]) if p.shape == (3, 4) else p for p in traj]
    frames = int(spec.get("frames", len(traj)))
    if len(traj) != frames:
        from viewnext_upstream.video_layout import interpolate_trajectory
        traj = list(interpolate_trajectory(np.stack(traj), spec["keyframes"], frames))
    traj = np.stack([p @ flip for p in traj])
    if spec.get("mode") == "path":
        source = spec.get("source") if isinstance(spec.get("source"), dict) else {}
        size = source.get("render_size", [1024, 576])
        f = size[0] / 2 / math.tan(math.radians(spec["fov_x"]) / 2)
        K = [[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]]
        contexts = [dict(c2w=np.eye(4), K=np.array(K), size=size, near=spec.get("near_depth"), name="photo (path origin)")]
    else:
        contexts = []
        for i, c in enumerate(spec["contexts"]):
            size = c.get("size") or _image_size(root, c.get("image"))
            if size is None:                                   # unknown: assume the principal point is centred
                size = [round(2 * c["K"][0][2]), round(2 * c["K"][1][2])]
            contexts.append(dict(c2w=np.asarray(c["c2w"], dtype=np.float64) @ flip, K=np.asarray(c["K"], dtype=np.float64),
                                 size=size, near=c.get("near_depth"),
                                 name=f"{i}: {Path(c.get('image', '')).name or '?'}"))
    size = spec.get("trajectory_size") or contexts[0]["size"]
    tK = spec.get("trajectory_K")
    if tK is None and spec.get("trajectory_fov_x"):
        tK = [[[size[0] / 2 / math.tan(math.radians(v) / 2), 0, size[0] / 2],
               [0, size[0] / 2 / math.tan(math.radians(v) / 2), size[1] / 2], [0, 0, 1]] for v in spec["trajectory_fov_x"]]
    tK = np.asarray(tK if tK is not None else contexts[0]["K"], dtype=np.float64)
    if tK.ndim == 2:
        tK = np.repeat(tK[None], len(traj), 0)
    return contexts, traj, tK, size


def preflight(path):
    spec = json.loads(Path(path).read_text())
    contexts, traj, tK, size = load(spec, Path(path).parent)
    src = spec.get("source") if isinstance(spec.get("source"), dict) else {}
    b0, bfps = src.get("blender_frames", [None])[0], src.get("blender_fps")

    def label(a, b=None):
        b = a if b is None else b
        text = f"frame {a}" if a == b else f"frames {a}-{b}"
        if b0 is not None and bfps:
            ba, bb = (b0 + v * bfps / 24.0 for v in (a, b))
            text += f" (Blender {ba:g})" if a == b else f" (Blender {ba:g}-{bb:g})"
        return text

    warn, info = [], []
    n = len(traj)
    info.append(f"{path}: {len(contexts)} context(s), {n} frames, trajectory {size[0]}x{size[1]}")

    # Contexts and scale.
    if len(contexts) > TRAINED_CONTEXTS:
        warn.append(f"contexts: {len(contexts)} photos; video mode was trained with 1-{TRAINED_CONTEXTS} (upstream README)")
    nears = [c["near"] for c in contexts if c["near"]]
    if not nears:
        warn.append("contexts: no near_depth in the JSON; the node will estimate or use its manual value")
        unit = None
    else:
        unit = 2 * math.exp(sum(math.log(v) for v in nears) / len(nears))
        if max(nears) / min(nears) > NEAR_SPREAD:
            warn.append(f"contexts: near_depths range {min(nears):.3g}..{max(nears):.3g} (x{max(nears) / min(nears):.1f}); "
                        f"check the far/near photos really see the same scene scale")
        info.append(f"model unit (2 x geomean near_depth): {unit:.4g}")

    # Turn, speed, jerk.
    turn = np.array([rotation_angle(traj[i, :3, :3], traj[i + 1, :3, :3]) for i in range(n - 1)])
    step = np.linalg.norm(np.diff(traj[:, :3, 3], axis=0), axis=1)
    if n > 1:
        info.append(f"turn per frame: median {np.median(turn):.2f}, max {turn.max():.2f} deg; total {turn.sum():.0f} deg")
        for a, b in ranges(turn > TURN_MAX):
            warn.append(f"turn: {label(a, b + 1)} turn up to {turn[a:b + 1].max():.2f} deg/frame "
                        f"(> {TURN_MAX:g}; upstream suggests about 1-2)")
        if turn.sum() > TURN_TOTAL:
            warn.append(f"turn: {turn.sum():.0f} deg in total; long turning moves give the model more to invent")
        med = np.median(step)
        if unit:
            info.append(f"travel per frame: median {med / unit:.4f}, max {step.max() / unit:.4f} model units")
        if med > 0:
            for a, b in ranges(step > SPEED_FACTOR * med):
                warn.append(f"speed: {label(a, b + 1)} travel up to {step[a:b + 1].max() / med:.1f}x the move's median "
                            f"per frame")
        if n > 2:
            dturn = np.array([abs(turn[i + 1] - turn[i]) for i in range(n - 2)])
            dstep = np.abs(np.diff(step)) / (med if med > 0 else 1)
            for a, b in ranges((dturn > JERK_TURN) | (dstep > JERK_STEP)):
                warn.append(f"jerk: {label(a + 1, b + 1)} sudden change in motion (turn change up to "
                            f"{dturn[a:b + 1].max():.2f} deg/frame, travel change up to {dstep[a:b + 1].max():.0%} of "
                            f"the median); a key kink or a jump")

    # Coverage: a 3 x 3 grid of points per frame, near_depth deep, each seen by some photo from a similar direction.
    if unit:
        focus = unit / 2
        worst, missing, nearest = [], [], []
        for i in range(n):
            points = grid_points(traj[i], tK[i], size, focus)
            eyes = np.repeat(traj[i, :3, 3][None], len(points), axis=0)
            angles = np.stack([view_angles(points, eyes, c["c2w"], c["K"], c["size"]) for c in contexts])
            best = angles.min(axis=0)                                  # per point, the best photo's angle
            worst.append(best.max())
            missing.append(int(np.isinf(best).sum()))
            centre = angles[:, len(points) // 2]
            nearest.append(contexts[int(centre.argmin())]["name"] if np.isfinite(centre.min()) else None)
        for a, b in ranges([w > COVER_ANGLE for w in worst]):
            seen = [worst[i] for i in range(a, b + 1) if np.isfinite(worst[i])]
            detail = (f"up to {max(missing[a:b + 1])} of 9 grid points inside no photo" if max(missing[a:b + 1])
                      else f"best photo up to {max(seen):.0f} deg off")
            warn.append(f"coverage: {label(a, b)} part of the view no context photo shares ({detail}); the model "
                        f"invents that part")
        if any(nearest):
            info.append("nearest photo per frame (centre): " + ", ".join(
                f"{a}-{b} {nearest[a]}" for a, b in _runs(nearest)))

    # Zoom.
    fx = tK[:, 0, 0] / size[0]
    if fx.max() / fx.min() > 1 + 1e-4:
        info.append(f"lens: fx/width {fx.min():.3f}..{fx.max():.3f} (zoom x{fx.max() / fx.min():.2f})")
        rel = np.abs(np.diff(fx)) / fx[:-1]
        for a, b in ranges(rel > ZOOM_STEP):
            warn.append(f"zoom: {label(a, b + 1)} focal length changes up to {rel[a:b + 1].max():.1%} per frame")
        if fx.max() / fx.min() > ZOOM_RANGE:
            warn.append(f"zoom: total range x{fx.max() / fx.min():.2f}; in user renders a slow zoom was followed and a fast one was not")

    # Roll against the photos' mean up (OpenCV up is -y).
    up = -np.mean([c["c2w"][:3, 1] for c in contexts], axis=0)
    if np.linalg.norm(up) > 0.5 and len(contexts) > 1:
        up /= np.linalg.norm(up)
        roll = np.degrees(np.arcsin(np.clip(traj[:, :3, 0] @ up, -1, 1)))
        for a, b in ranges(np.abs(roll) > ROLL_MAX):
            warn.append(f"roll: {label(a, b)} rolled up to {np.abs(roll[a:b + 1]).max():.0f} deg against the photos' up")

    # Framing.
    aspect = size[0] / size[1]
    for c in contexts:
        if c["size"] and abs(c["size"][0] / c["size"][1] / aspect - 1) > 0.01:
            warn.append(f"framing: photo {c['name']} is {c['size'][0]}x{c['size'][1]}, the move {size[0]}x{size[1]}; "
                        f"the node centre-crops to the canvas, so framing differs from Blender")

    lines = [*info, ""] + ([f"WARNING {w}" for w in warn] or ["no warnings"])
    text = "\n".join(lines) + "\n"
    print(text)
    Path(path).with_suffix(".preflight.txt").write_text(text)


def _image_size(root, image):
    if not image or root is None:
        return None
    file = Path(image) if Path(image).is_absolute() else root / image
    if not file.exists():
        return None
    try:
        from PIL import Image
        with Image.open(file) as im:
            return list(im.size)
    except Exception:
        return None


def _runs(values):
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            if values[start] is not None:
                out.append((start, i - 1))
            start = i
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    for p in sys.argv[1:]:
        try:
            preflight(p)
        except Exception as e:      # warn only: never fail the caller
            print(f"WARNING {p}: preflight could not read it: {e}")
