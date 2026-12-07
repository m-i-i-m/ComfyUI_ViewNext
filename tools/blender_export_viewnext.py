"""Export a Blender camera move (+ context photos) as a ViewNeXt scene JSON for the 'ViewNeXt Scene' node.

Run inside Blender (Text Editor > Run Script, after editing DEFAULTS below), or headless:

    blender scene.blend --background --python blender_export_viewnext.py -- --out X:/path/scene.json
        [--camera CamMove] [--start 1] [--end 120]
        [--context CamA@1=X:/photos/a.png] [--context CamB@1]  [--render-contexts]
        [--caption "A large empty warehouse ..."] [--near-depth 8.5]
    blender scene.blend --background --python blender_export_viewnext.py -- --out X:/path/move.json --path-only [--level]

What it writes (the node's format; see viewnext_nodes.ViewNeXtScene):
  convention "opengl"   Blender cameras look down -Z with +Y up; the node flips to OpenCV itself.
  contexts[i]           image path, c2w (camera matrix_world, scale removed, metres), K (pixels of that image),
                        near_depth = MEDIAN camera-space depth of the scene geometry the camera sees (upstream's
                        definition: the camera translations are normalised by 2 x this value), found by ray casts.
  trajectory            one pose per output frame, resampled from Blender's frame rate to H3's 24 fps.
  frames                number of trajectory poses. The node pads to the next 17n + 5 with the last pose.
  trajectory_K/_size    the moving camera's pixel K at the render resolution: one 3x3, or one per frame when the
                        lens is animated (zoom, shift).

--all-contexts: every camera that carries a photo (custom property viewnext_photo, as blender_import_da3.py sets),
sorted by name, at --start; the moving camera is left out. ViewNeXt's video mode was trained with 1-4 contexts
(image mode 1-7), so more than 4 prints a warning.
--context CAM[@FRAME][=IMAGE]: a context view is camera CAM at Blender frame FRAME (default --start). Its photo is
IMAGE; without one, --render-contexts renders it with the scene's render settings next to --out, else the script
stops. With no --context at all: the moving camera at --start, i.e. the clip starts on the photo; in a scene made
by blender_import_moge.py that photo is the imported one (scene property viewnext_photo).
Camera custom properties (set by blender_import_da3.py): viewnext_photo is the camera's photo when IMAGE is not given,
and viewnext_near_depth (scene units) is used when the ray casts find no faces, e.g. a scene that is only a point
cloud.

--path-only: the camera MOVE alone, for any photo. No contexts, no renders, no scene depth. The poses are written
relative to the start (frame 0 becomes "where the photo was taken") with the lens as "fov_x" (degrees, horizontal),
plus "trajectory_fov_x" (one per frame) when the focal length is animated, and "near_depth": the median scene depth
seen from the start view (the level view with --level), i.e. the path's own scale, used by the node when
use_json_near_depth is on.
In ComfyUI connect the photo as context_images and set near_depth (the photo's median scene depth in the path's units,
metres; larger = the same path moves less).
  default   the photo IS frame 0's view, tilt included; the move is expressed in frame 0's own axes.
  --level   the photo is a LEVEL camera at frame 0's position and heading. The path keeps Blender's tilts relative to
            the horizon (a frame 0 looking 26 deg down starts 26 deg below the photo's view), and travel that is
            horizontal in Blender stays horizontal. Use it when the photo is a level shot.

Only perspective cameras. Units: positions and near_depth are converted to metres with the scene's unit scale.
Pixel convention: centres at u + 0.5 (upstream cameras.py / prope.py), so an unshifted camera has cx = W / 2.
"""
import argparse
import json
import math
import os
import statistics
import sys

import bpy
from mathutils import Matrix, Vector

H3_FPS = 24.0
RAY_GRID = (96, 54)        # rays per context for near_depth (columns, rows)
MIN_HITS = 50              # upstream's MIN_POINTS for the median-depth rule
VIDEO_TRAINED_CONTEXTS = 4 # upstream README: "1-7 context photos for image mode and 1-4 for video mode"

# For running from Blender's Text Editor (no command line): edit these.
DEFAULTS = {
    "out": "//viewnext_scene.json",   # '//' = next to the .blend
    "camera": None,                   # None = the scene camera
    "start": None, "end": None,       # None = the scene frame range
    "context": [],                    # e.g. ["Camera@1=//photos/front.png"]
    "all_contexts": False,            # True = every camera with a viewnext_photo property (see --all-contexts)
    "render_contexts": True,
    "caption": "",
    "near_depth": None,               # metres; None = measure by ray casting
    "path_only": False,               # True = export the camera move alone (see --path-only)
    "level": False,                   # with path_only: the photo is a level shot (see --level)
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    if argv is None:
        return argparse.Namespace(**DEFAULTS)
    ap = argparse.ArgumentParser(prog="blender_export_viewnext.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera")
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--context", action="append", default=[])
    ap.add_argument("--all-contexts", action="store_true",
                    help="every camera carrying a photo (viewnext_photo, e.g. from blender_import_da3.py), by name")
    ap.add_argument("--render-contexts", action="store_true")
    ap.add_argument("--caption", default="")
    ap.add_argument("--near-depth", type=float)
    ap.add_argument("--path-only", action="store_true")
    ap.add_argument("--level", action="store_true")
    return ap.parse_args(argv)


def render_size(scene):
    pct = scene.render.resolution_percentage / 100.0
    return round(scene.render.resolution_x * pct), round(scene.render.resolution_y * pct)


def pixel_K(cam, scene, width, height):
    """OpenCV pixel intrinsics of a Blender perspective camera at width x height (centres at u + 0.5)."""
    data = cam.data
    if data.type != "PERSP":
        raise ValueError(f"{cam.name}: only perspective cameras are supported, not {data.type}")
    ax, ay = scene.render.pixel_aspect_x, scene.render.pixel_aspect_y
    aspect = ay / ax
    fit = data.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if ax * width >= ay * height else "VERTICAL"
    sensor = data.sensor_height if data.sensor_fit == "VERTICAL" else data.sensor_width
    view = width if fit == "HORIZONTAL" else aspect * height
    fx = data.lens / sensor * view
    fy = fx / aspect
    cx = width / 2.0 - data.shift_x * view
    cy = height / 2.0 + data.shift_y * view / aspect
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def pose(cam, unit):
    """matrix_world with scale removed, translation in metres, as a 4x4 list (OpenGL camera axes)."""
    loc, rot, _ = cam.matrix_world.decompose()
    m = rot.to_matrix().to_4x4()
    m.translation = loc * unit
    return [list(row) for row in m]


def world_pose(cam, unit):
    """matrix_world with scale removed and translation in metres, as a mathutils Matrix."""
    loc, rot, _ = cam.matrix_world.decompose()
    m = rot.to_matrix().to_4x4()
    m.translation = loc * unit
    return m


def level_frame(m):
    """A level camera (OpenGL axes, world +Z up) at m's position, facing m's heading."""
    forward = m.to_3x3() @ Vector((0.0, 0.0, -1.0))
    heading = Vector((forward.x, forward.y, 0.0))
    if heading.length < 1e-6:                      # looking straight up or down: use the camera's up as heading
        up = m.to_3x3() @ Vector((0.0, 1.0, 0.0))
        heading = Vector((up.x, up.y, 0.0)) * (1.0 if forward.z < 0 else -1.0)
    heading.normalize()
    world_up = Vector((0.0, 0.0, 1.0))
    right = heading.cross(world_up).normalized()
    out = Matrix.Identity(4)
    for row in range(3):
        out[row][0], out[row][1], out[row][2] = right[row], world_up[row], -heading[row]
    out.translation = m.translation
    return out


def set_frame(scene, frame):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame - whole)


def median_scene_depth(cam, scene, K, width, height, unit, matrix=None):
    """Median z-depth (metres) of the geometry hit by a grid of rays through the camera's image (or through a
    camera at ``matrix``, Blender units, OpenGL axes)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    loc, rot, _ = (matrix if matrix is not None else cam.matrix_world).decompose()
    R = rot.to_matrix()
    forward = R @ Vector((0.0, 0.0, -1.0))
    (fx, _, cx), (_, fy, cy), _ = K
    depths = []
    cols, rows = RAY_GRID
    for r in range(rows):
        v = (r + 0.5) * height / rows
        for c in range(cols):
            u = (c + 0.5) * width / cols
            # OpenCV ray (x right, y down, z forward) -> Blender camera axes (x right, y up, -z forward)
            d_cam = Vector(((u - cx) / fx, -(v - cy) / fy, -1.0))
            direction = (R @ d_cam).normalized()
            hit, location, *_ = scene.ray_cast(depsgraph, loc, direction)
            if hit:
                depths.append((location - loc).dot(forward) * unit)
    if len(depths) < MIN_HITS:
        return None, len(depths)
    return statistics.median(depths), len(depths)


def depth_source(hits):
    """Log text for where near_depth came from: a ray count, or a description."""
    return hits if isinstance(hits, str) else f"{hits} rays"


def stored_depth(cam, unit):
    """near_depth stored on the camera by an importer, in metres; None if absent. The value is in the importer's
    units, so it is multiplied by the camera's world scale: a scene parented under a uniformly scaled empty keeps its
    depth in step with its (scaled) positions."""
    value = cam.get("viewnext_near_depth")
    if value is None:
        return None
    scale = cam.matrix_world.to_scale()
    if max(scale) - min(scale) > 1e-4 * max(scale):
        print(f"WARNING: {cam.name} has non-uniform world scale {tuple(round(x, 4) for x in scale)}: its stored "
              f"near_depth is scaled by the mean")
    return float(value) * (sum(scale) / 3.0) * unit


def resolve_path(path):
    return os.path.normpath(bpy.path.abspath(path))


def image_size(path):
    image = bpy.data.images.load(path, check_existing=True)
    size = tuple(image.size)
    if size == (0, 0):
        raise ValueError(f"Could not read {path}")
    return size


def main():
    args = parse_args()
    scene = bpy.context.scene
    unit = scene.unit_settings.scale_length or 1.0
    out = resolve_path(args.out)
    out_dir = os.path.dirname(out) or "."
    os.makedirs(out_dir, exist_ok=True)

    mover = bpy.data.objects[args.camera] if args.camera else scene.camera
    if mover is None or mover.type != "CAMERA":
        raise ValueError("No camera: pass --camera or set the scene camera")
    start = scene.frame_start if args.start is None else args.start
    end = scene.frame_end if args.end is None else args.end
    blender_fps = scene.render.fps / scene.render.fps_base
    width, height = render_size(scene)

    # Trajectory: resample Blender frames start..end to 24 fps.
    count = int(math.floor((end - start) / blender_fps * H3_FPS + 1e-6)) + 1
    trajectory, Ks, mats = [], [], []
    for i in range(count):
        set_frame(scene, start + i * blender_fps / H3_FPS)
        trajectory.append(pose(mover, unit))
        mats.append(world_pose(mover, unit))
        Ks.append(pixel_K(mover, scene, width, height))
    zoom = any(abs(k[r][c] - Ks[0][r][c]) > 1e-3 * Ks[0][0][0] for k in Ks for r, c in ((0, 0), (1, 1), (0, 2), (1, 2)))
    if zoom:
        print(f"NOTE: {mover.name}'s lens changes over the move (fx {min(k[0][0] for k in Ks):.1f}.."
              f"{max(k[0][0] for k in Ks):.1f} px): writing one K per frame. Run "
              f"preflight_scene.py to see how fast the focal length changes")

    if args.path_only:
        set_frame(scene, float(start))
        loc, rot, _ = mover.matrix_world.decompose()
        start_view = rot.to_matrix().to_4x4()
        start_view.translation = loc
        if args.level:
            start_view = level_frame(start_view)
        if args.near_depth:
            near, hits = args.near_depth, "given"
        else:
            near, hits = median_scene_depth(mover, scene, Ks[0], width, height, unit, start_view)
            if near is None and stored_depth(mover, unit) is not None:
                near, hits = stored_depth(mover, unit), f"{mover.name}'s viewnext_near_depth property"
                print(f"NOTE: no faces to ray cast; near_depth from {hits}, measured from where the importer "
                      f"placed {mover.name}: right only if the move starts there")
            if near is None:
                print(f"WARNING: only {hits} rays from the start view hit geometry; no near_depth written")
        write_path(args, out, mover, start, end, blender_fps, unit, mats, Ks, width, height, near, hits, zoom)
        return

    # Contexts.
    photo = scene.get("viewnext_photo")        # set by blender_import_moge.py
    if getattr(args, "all_contexts", False):
        if args.context:
            raise ValueError("Give --context or --all-contexts, not both")
        owners = sorted((o for o in scene.objects if o.type == "CAMERA" and o.get("viewnext_photo") and o != mover),
                        key=lambda o: o.name)
        if not owners:
            raise ValueError("--all-contexts: no camera has a viewnext_photo property (import with "
                             "blender_import_da3.py, or use --context)")
        seen, specs = set(), []
        for o in owners:                                 # a copied camera (e.g. MoveCamera) shares its photo
            if o["viewnext_photo"] not in seen:
                seen.add(o["viewnext_photo"])
                specs.append(f"{o.name}@{start}")
    else:
        specs = args.context or [f"{mover.name}@{start}" + (f"={photo}" if photo else "")]
    if len(specs) > VIDEO_TRAINED_CONTEXTS:
        print(f"WARNING: {len(specs)} contexts; ViewNeXt's video mode was trained with 1-{VIDEO_TRAINED_CONTEXTS}. "
              f"More is untested: pick the {VIDEO_TRAINED_CONTEXTS} or fewer photos nearest the path for a "
              f"trained setup")
    contexts = []
    saved_camera, saved_path = scene.camera, scene.render.filepath
    for index, spec in enumerate(specs):
        name, _, image = spec.partition("=")
        name, _, frame = name.partition("@")
        cam = bpy.data.objects[name]
        frame = float(frame) if frame else float(start)
        set_frame(scene, frame)
        if not image and cam.get("viewnext_photo"):
            image = cam["viewnext_photo"]
        if image:
            image = resolve_path(image)
        elif args.render_contexts:
            image = os.path.join(out_dir, f"context_{index:02d}_{name}_f{frame:g}.png")
            settings = scene.render.image_settings
            saved_format = settings.file_format
            scene.camera = cam
            scene.render.filepath = image
            settings.file_format = "PNG"
            bpy.ops.render.render(write_still=True)
            scene.camera, scene.render.filepath, settings.file_format = saved_camera, saved_path, saved_format
            set_frame(scene, frame)
        else:
            raise ValueError(f"Context {spec}: give a photo (CAM@FRAME=IMAGE) or pass --render-contexts")
        K = pixel_K(cam, scene, width, height)
        iw, ih = image_size(image)
        if (iw, ih) != (width, height):
            if abs(iw / ih - width / height) > 0.01:
                print(f"WARNING: {image} is {iw}x{ih}, render is {width}x{height}: different aspect, K scaled anyway")
            K = [[K[0][0] * iw / width, 0.0, K[0][2] * iw / width],
                 [0.0, K[1][1] * ih / height, K[1][2] * ih / height], [0.0, 0.0, 1.0]]
        if args.near_depth:
            near, hits = args.near_depth, "given"
        else:
            near, hits = median_scene_depth(cam, scene, pixel_K(cam, scene, width, height), width, height, unit)
            if near is None and stored_depth(cam, unit) is not None:
                near, hits = stored_depth(cam, unit), "camera property"
            if near is None:
                print(f"WARNING: {name}: only {hits} rays hit geometry; near_depth left out (the node will estimate)")
        item = {"image": image.replace("\\", "/"), "size": [iw, ih], "c2w": pose(cam, unit), "K": K}
        if near is not None:
            item["near_depth"] = near
        contexts.append(item)
        print(f"context {index}: {name} @ frame {frame:g}, {iw}x{ih}, near_depth "
              f"{'-' if near is None else f'{near:.3f} m'} ({depth_source(hits)})")

    spec = {
        "convention": "opengl",
        "caption": args.caption,
        "contexts": contexts,
        "frames": count,
        "trajectory": trajectory,
        "trajectory_K": Ks if zoom else Ks[0],
        "trajectory_size": [width, height],
        "source": {"blend": bpy.data.filepath, "camera": mover.name, "blender_frames": [start, end],
                   "blender_fps": blender_fps, "unit_scale": unit},
    }
    with open(out, "w") as f:
        json.dump(spec, f, indent=1)
    n = (count - 5 + 16) // 17
    print(f"wrote {out}: {len(contexts)} context(s), {count} frames at 24 fps "
          f"(set frames to {max(22, 17 * n + 5)} or more for one clip)")


def write_path(args, out, mover, start, end, blender_fps, unit, mats, Ks, width, height, near=None, hits=0,
               zoom=False):
    """The camera move relative to its start (or to a level camera there with --level), plus the lens."""
    reference = level_frame(mats[0]) if args.level else mats[0]
    inverse = reference.inverted()
    trajectory = [[list(row) for row in inverse @ m] for m in mats]
    fx, cx, cy = Ks[0][0][0], Ks[0][0][2], Ks[0][1][2]
    if abs(cx - width / 2) > 0.5 or abs(cy - height / 2) > 0.5:
        print(f"WARNING: {mover.name} has lens shift; path-only keeps only the field of view (centred lens)")
    fov_x = math.degrees(2 * math.atan(width / 2 / fx))
    length = sum((b.translation - a.translation).length for a, b in zip(mats, mats[1:]))
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, (mats[0].to_3x3() @ Vector((0, 0, -1))).z))))
    spec = {
        "mode": "path",
        "convention": "opengl",
        "caption": args.caption,
        "level": bool(args.level),
        "fov_x": fov_x,
        **({"trajectory_fov_x": [math.degrees(2 * math.atan(width / 2 / k[0][0])) for k in Ks]} if zoom else {}),
        **({"near_depth": near} if near is not None else {}),
        "frames": len(trajectory),
        "trajectory": trajectory,
        "source": {"blend": bpy.data.filepath, "camera": mover.name, "blender_frames": [start, end],
                   "blender_fps": blender_fps, "unit_scale": unit, "render_size": [width, height],
                   "start_tilt_deg": tilt, "path_length_m": length},
    }
    with open(out, "w") as f:
        json.dump(spec, f, indent=1)
    n = (len(trajectory) - 5 + 16) // 17
    print(f"wrote {out}: camera path, {len(trajectory)} frames at 24 fps, fov_x {fov_x:.1f} deg, path {length:.2f} m, "
          f"start tilt {tilt:+.1f} deg{' (level: kept relative to the horizon)' if args.level else ''}, "
          f"near_depth {'-' if near is None else f'{near:.3f} m ({depth_source(hits)})'}; "
          f"frames {max(22, 17 * n + 5)} for one clip")


if __name__ == "__main__":
    main()
