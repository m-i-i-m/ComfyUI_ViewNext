"""Key the active camera through the other selected cameras: one keyframe per camera, matching its position,
rotation and field of view (lens and lens shift), spread evenly over the scene's frame range.

Run in Blender's Text Editor (Run Script) after selecting the cameras: the ACTIVE object (the last one clicked, with
the light-orange outline) is the camera that gets animated; every other selected camera becomes one key. Blender does
not record the order objects were selected in, so the keys follow ORDER below:
  "name"     the cameras sorted by name (DA3_00_..., DA3_01_..., or any naming of your own)
  "nearest"  start at the first camera by name, then always the nearest camera not used yet (the start does not
             depend on where the animated camera is, so a rerun gives the same order)
Running it again deletes ALL keys on the animated camera (object and camera data) and keys it afresh, so change the
selection or the frame range and run again to update.

Keys sit at evenly spaced frames from the scene's start to end frame (rounded to whole frames). With one camera the
key is at the start frame. With more cameras than frames, they take consecutive frames from the start, past the end
if needed, and a warning is printed.

Field of view: the lens is converted to the animated camera's own sensor (its sensor size and fit stay as they are),
so its angle equals the source camera's angle along the source's fitted axis. Lens shift is copied (it is a fraction
of the fitted sensor side, so it carries over unchanged).
Rotation: keyed in the animated camera's rotation mode; Euler keys are made compatible with the previous key and
quaternion keys keep the same hemisphere, so the interpolation never spins the long way round.
Log: each run appends its cameras (frame, name, lens, shift) to the Text Editor block LOG_TEXT, with the time, the
animated camera, the order and the frame range, so earlier selections can be read back and reselected.
SMOOTH: True gives every key auto (non-clamped) handles, so the camera moves through the keys without stopping at
each one; False keeps Blender's default (ease in and out at every key).
"""
import datetime
import math

import bpy
from mathutils import Matrix

ORDER = "name"      # "name" or "nearest"
SMOOTH = True
LOG_TEXT = "viewnext_key_log"   # Text Editor block each run appends to (its cameras, frames, lenses)


def fitted_sensor(cam_data, scene):
    """(fitted axis, sensor size along it in mm) for a camera at the scene's render aspect."""
    fit = cam_data.sensor_fit
    if fit == "AUTO":
        r = scene.render
        w = r.resolution_x * r.pixel_aspect_x
        h = r.resolution_y * r.pixel_aspect_y
        return ("HORIZONTAL" if w >= h else "VERTICAL"), cam_data.sensor_width
    return fit, cam_data.sensor_height if fit == "VERTICAL" else cam_data.sensor_width


def matched_lens(mover, source, scene):
    """Lens for the mover giving the source camera's angle (along the source's fitted axis)."""
    s_fit, s_size = fitted_sensor(source.data, scene)
    m_fit, m_size = fitted_sensor(mover.data, scene)
    angle = 2 * math.atan(s_size / (2 * source.data.lens))
    if m_fit != s_fit:        # mover fits the other axis: convert the angle through the render aspect
        r = scene.render
        aspect = (r.resolution_x * r.pixel_aspect_x) / (r.resolution_y * r.pixel_aspect_y)
        half = math.tan(angle / 2)
        half = half / aspect if s_fit == "HORIZONTAL" else half * aspect
        angle = 2 * math.atan(half)
    return m_size / (2 * math.tan(angle / 2))


def ordered(cameras, mover):
    if ORDER == "name":
        return sorted(cameras, key=lambda o: o.name)
    if ORDER != "nearest":
        raise ValueError('ORDER must be "name" or "nearest"')
    left = sorted(cameras, key=lambda o: o.name)
    chain = [left.pop(0)]
    here = chain[0].matrix_world.translation.copy()
    while left:
        nxt = min(left, key=lambda o: (o.matrix_world.translation - here).length)
        chain.append(nxt)
        left.remove(nxt)
        here = nxt.matrix_world.translation.copy()
    return chain


def key_frames(count, start, end):
    if count == 1:
        return [start]
    if end - start < count - 1:
        print(f"WARNING: {count} cameras but only {end - start + 1} frames ({start}-{end}): one key per frame from "
              f"{start}, ending at {start + count - 1}")
        return [start + i for i in range(count)]
    return [round(start + i * (end - start) / (count - 1)) for i in range(count)]


def main(context=None):
    context = context or bpy.context
    scene = context.scene
    context.view_layer.update()     # world matrices current (parents, constraints) before reading them
    mover = context.view_layer.objects.active
    if mover is None or mover.type != "CAMERA":
        raise ValueError("Make the camera to animate the active object (click it last)")
    sources = [o for o in context.selected_objects if o.type == "CAMERA" and o != mover]
    if not sources:
        raise ValueError("Select the cameras to key through, then the camera to animate last")
    if any(o.data.type != "PERSP" for o in sources + [mover]):
        raise ValueError("Only perspective cameras")
    sources = ordered(sources, mover)
    frames = key_frames(len(sources), scene.frame_start, scene.frame_end)

    mover.animation_data_clear()
    mover.data.animation_data_clear()
    scale = mover.matrix_world.to_scale()
    previous = None
    lines = []
    for frame, source in zip(frames, sources):
        loc, rot, _ = source.matrix_world.decompose()
        world = rot.to_matrix().to_4x4() @ Matrix.Diagonal(scale).to_4x4()     # keep the mover's own scale
        world.translation = loc
        mover.matrix_world = world
        if mover.rotation_mode == "QUATERNION":
            q = mover.rotation_quaternion.copy()
            if previous is not None and q.dot(previous) < 0:
                q.negate()
            mover.rotation_quaternion = q
            previous = q
            rot_path = "rotation_quaternion"
        elif mover.rotation_mode == "AXIS_ANGLE":
            rot_path = "rotation_axis_angle"
        else:
            if previous is not None:
                mover.rotation_euler = mover.rotation_euler.to_matrix().to_euler(mover.rotation_mode, previous)
            previous = mover.rotation_euler.copy()
            rot_path = "rotation_euler"
        mover.data.lens = matched_lens(mover, source, scene)
        mover.data.shift_x, mover.data.shift_y = source.data.shift_x, source.data.shift_y
        mover.keyframe_insert("location", frame=frame)
        mover.keyframe_insert(rot_path, frame=frame)
        for path in ("lens", "shift_x", "shift_y"):
            mover.data.keyframe_insert(path, frame=frame)
        line = (f"key {frame}: {source.name} (lens {mover.data.lens:.2f} mm, shift {source.data.shift_x:.4f} "
                f"{source.data.shift_y:.4f})")
        lines.append(line)
        print(line)

    if SMOOTH:
        for owner in (mover, mover.data):
            for fcurve in _fcurves(owner):
                for point in fcurve.keyframe_points:
                    point.handle_left_type = point.handle_right_type = "AUTO"
                fcurve.update()
    scene.frame_set(scene.frame_current)
    summary = f"{mover.name}: {len(sources)} keys, frames {frames[0]}-{frames[-1]} ({ORDER} order)"
    print(summary)
    log = bpy.data.texts.get(LOG_TEXT) or bpy.data.texts.new(LOG_TEXT)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.cursor_set(len(log.lines) - 1, character=len(log.lines[-1].body))
    block = [f"# {stamp}  {summary}"] + [f"  {line}" for line in lines]
    block.append("  cameras: " + " ".join(s.name for s in sources))
    log.write(("\n" if log.as_string().strip() else "") + "\n".join(block) + "\n")


def _fcurves(owner):
    """F-curves of an ID's action (Blender 4.4+ layered actions, and the older flat list)."""
    anim = owner.animation_data
    if anim is None or anim.action is None:
        return []
    action = anim.action
    if hasattr(action, "layers") and action.layers:
        slot = anim.action_slot
        curves = []
        for layer in action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(slot) if slot is not None else None
                if bag is not None:
                    curves.extend(bag.fcurves)
        return curves
    return list(action.fcurves)


if __name__ == "__main__":
    main()
