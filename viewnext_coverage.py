"""Which context photo shares which part of a frame's view (heuristic), for the Scene node's per-clip photo picking
and tools/preflight_scene.py. numpy only, so the tool can import it outside ComfyUI.

Each frame is tested on a 3 x 3 grid of points (the centres of a 3 x 3 split of its image), each ``focus`` deep in the
frame's camera. A photo serves a point when the point falls inside the photo (COVER_MARGIN kept as border) and the
two cameras see it from directions less than COVER_ANGLE apart. Cameras are OpenCV c2w (+z forward) with pixel K.
"""
import numpy as np

COVER_ANGLE = 30.0                  # degrees
COVER_MARGIN = 0.05                 # fraction of the photo kept as border
COVER_GRID = (1 / 6, 1 / 2, 5 / 6)  # grid point fractions of width / height; index 4 is the image centre


def grid_points(c2w, K, size, focus):
    """The frame's 9 grid points in world space, row by row."""
    width, height = size
    pix = np.array([[u * width, v * height, 1.0] for v in COVER_GRID for u in COVER_GRID])
    return (pix @ np.linalg.inv(K).T * focus) @ np.asarray(c2w)[:3, :3].T + np.asarray(c2w)[:3, 3]


def view_angles(points, eyes, c2w, K, size):
    """Degrees between the frame's ray (from ``eyes``) and the photo's ray to each point; inf where the point is not
    inside the photo."""
    c2w = np.asarray(c2w)
    m = np.linalg.inv(c2w)
    q = points @ m[:3, :3].T + m[:3, 3]
    z = np.where(q[:, 2] > 1e-6, q[:, 2], np.nan)
    uv = (q @ np.asarray(K).T)[:, :2] / z[:, None]
    width, height = size
    with np.errstate(invalid="ignore"):
        inside = ((uv[:, 0] >= COVER_MARGIN * width) & (uv[:, 0] <= (1 - COVER_MARGIN) * width)
                  & (uv[:, 1] >= COVER_MARGIN * height) & (uv[:, 1] <= (1 - COVER_MARGIN) * height))
    a, b = points - eyes, points - c2w[:3, 3]
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))
    return np.where(inside, angle, np.inf)


def pick_contexts(contexts, cameras, focus, count):
    """Indices of up to ``count`` contexts (objects with c2w, K, size) that best serve the grid points of ``cameras``:
    a point's score is 1 - angle / COVER_ANGLE (0 when not served). Greedy: each pick adds the most to the summed
    per-point best score, and picking stops when no photo adds anything. Returns (indices in pick order, points
    covered, points). When no photo serves any point, the one whose viewing direction is closest on average is taken
    alone."""
    points = np.concatenate([grid_points(cam.c2w, cam.K, cam.size, focus) for cam in cameras])
    eyes = np.repeat(np.stack([cam.c2w[:3, 3] for cam in cameras]), len(COVER_GRID) ** 2, axis=0)
    quality = np.stack([np.maximum(0.0, 1.0 - view_angles(points, eyes, ctx.c2w, ctx.K, ctx.size) / COVER_ANGLE)
                        for ctx in contexts])
    chosen, best = [], np.zeros(len(points))
    while len(chosen) < min(count, len(contexts)):
        gains = [-1.0 if i in chosen else float(np.maximum(best, quality[i]).sum() - best.sum())
                 for i in range(len(contexts))]
        i = int(np.argmax(gains))
        if gains[i] <= 0:
            break
        chosen.append(i)
        best = np.maximum(best, quality[i])
    if not chosen:
        forward = np.stack([cam.c2w[:3, 2] for cam in cameras])
        heading = [np.arccos(np.clip(forward @ ctx.c2w[:3, 2], -1.0, 1.0)).mean() for ctx in contexts]
        chosen = [int(np.argmin(heading))]
    return chosen, int((best > 0).sum()), len(points)
