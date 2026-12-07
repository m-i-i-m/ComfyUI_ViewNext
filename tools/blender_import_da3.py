"""Import a Depth Anything 3 result (predictions.npz + scene.glb) into Blender as real cameras + a colored point cloud.

DA3's scene.glb has no glTF cameras: its "cameras" are wireframe pyramids (line meshes), and its point cloud is bare
vertices, which Blender shows without color. This script builds what the GLB can't carry:

Run inside Blender (Text Editor > Run Script, after setting NPZ below), or headless:

    blender --background --python blender_import_da3.py -- --npz <DA3 output>/predictions.npz
        [--glb <DA3 output>/scene.glb | --no-glb] [--point-radius 0.004] [--frames 243] [--save shot.blend]
        [--full-res]

What you get:
  - one camera per DA3 view, "DA3_00_<photo>", "DA3_01_<photo>", ..., posed from the npz extrinsics (world-to-camera,
    OpenCV axes). <photo> is the input file's name: DA3 stores no names, but its views are the run's images/ folder in
    sorted order (checked on pixels), so with that folder present and the same count, view i = the i-th file.
    Without it the names are just DA3_00, DA3_01, ...
    and lensed from its intrinsics (horizontal fit: fx sets the lens, cx/cy the shift; DA3's fy is not used).
    Placed with the GLB's own alignment (scene extras "hf_alignment"), so each sits exactly on its pyramid.
  - each view's image as DA3 saw it (the npz "images", e.g. 756x504: the size its K is for) saved as
    viewnext_views/view_NN.png next to the npz, set as that camera's background.
  - on each camera, custom properties viewnext_photo (that PNG; with --full-res the original photo from the run's
    images/ folder, which the exporter scales K to) and viewnext_near_depth (median DA3 depth of
    the view). blender_export_viewnext.py uses them: --context DA3_03@1 needs no image path, and since points have
    no faces to ray cast, near_depth comes from the property.
  - the GLB (unless --no-glb) in collection "DA3": DA3_points (shown as colored points: Mesh to Points + a material
    reading its colors; view in Material Preview or Rendered) and the pyramids DA3_frustum_NN (not rendered).
  - "MoveCamera": a copy of the first camera keyed at frame 1, the scene camera. Animate it, then export:

    blender shot.blend --background --python blender_export_viewnext.py -- --out //scene.json
        [--context DA3_00_IMG_0855@1 --context DA3_07_IMG_0870@1 ...]

  - render resolution = the DA3 image size, 24 fps, frames 1..--frames, view transform Standard (so the points
    show the photo colors; AgX washes them out).

Units are DA3's: metres only with a metric model (DA3NESTED-*); otherwise an arbitrary but consistent scale, which is
fine because near_depth is measured in the same units.
"""
import argparse
import json
import os
import re
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix

NPZ = ""                   # for the Text Editor: path of predictions.npz
FULL_RES = False           # for the Text Editor: True = viewnext_photo is the original photo (see --full-res)
SENSOR_MM = 36.0
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])                    # OpenCV camera axes <-> Blender camera axes
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic")
GLTF_TO_BLENDER = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)   # Y-up -> Z-up


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    if argv is None:
        return argparse.Namespace(npz=NPZ, glb=None, no_glb=False, point_radius=0.004, frames=243, save=None,
                                  full_res=FULL_RES)
    ap = argparse.ArgumentParser(prog="blender_import_da3.py")
    ap.add_argument("--npz", required=True, help="DA3 predictions.npz")
    ap.add_argument("--glb", help="DA3 scene.glb (default: scene.glb next to the npz)")
    ap.add_argument("--no-glb", action="store_true", help="cameras only")
    ap.add_argument("--point-radius", type=float, default=0.004, help="radius of the displayed points")
    ap.add_argument("--frames", type=int, default=243, help="scene frame range 1..N (24 fps)")
    ap.add_argument("--save", help="save the .blend here")
    ap.add_argument("--full-res", action="store_true",
                    help="viewnext_photo = the original photo in images/ instead of DA3's downsized view")
    return ap.parse_args(argv)


def glb_alignment(path):
    """The 4x4 DA3 baked into the GLB's vertices (world -> GLB), from the scene extras."""
    with open(path, "rb") as f:
        head = f.read(20)
        if head[:4] != b"glTF":
            raise ValueError(f"{path} is not a binary glTF")
        length = struct.unpack("<I", head[12:16])[0]
        gltf = json.loads(f.read(length))
    extras = gltf["scenes"][gltf.get("scene", 0)].get("extras") or {}
    return np.array(extras["hf_alignment"], float) if "hf_alignment" in extras else None


def input_photos(folder, count):
    """The run's images/ folder in sorted order (= DA3's view order), or [] if it doesn't hold one photo per view."""
    images = os.path.join(folder, "images")
    files = sorted(f for f in os.listdir(images) if f.lower().endswith(IMAGE_EXT)) if os.path.isdir(images) else []
    if files and len(files) != count:
        print(f"WARNING: {images} has {len(files)} images for {count} views; not matched to the views")
        return []
    return [os.path.join(images, f) for f in files]


def camera_names(files, count):
    """DA3_NN_<input photo>; DA3_NN without the input photos."""
    if not files:
        return [f"DA3_{i:02d}" for i in range(count)]
    # '@' and '=' would break the exporter's --context CAM@FRAME=IMAGE
    return [f"DA3_{i:02d}_" + re.sub(r"[@=\s]", "_", os.path.splitext(os.path.basename(f))[0])
            for i, f in enumerate(files)]


def to4(m):
    out = np.eye(4)
    out[:3, :4] = m
    return out


def save_png(pixels, path):
    h, w, _ = pixels.shape
    image = bpy.data.images.new(os.path.basename(path), w, h, alpha=True)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = pixels[::-1].astype(np.float32) / 255.0          # Blender images are stored bottom-up
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = path
    image.file_format = "PNG"
    image.save()
    return image


def show_points(obj, radius):
    """Bare vertices draw nothing: turn them into points with a material that reads their imported colors."""
    attrs = obj.data.color_attributes
    mat = bpy.data.materials.new("DA3_points")
    mat.use_nodes = True
    nt = mat.node_tree
    if attrs:
        color = nt.nodes.new("ShaderNodeVertexColor")
        color.layer_name = attrs[0].name
        # The colors are photo colors, already lit: emit them (black base, so scene light adds nothing) so they show
        # as captured.
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(color.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    else:
        print("WARNING: the GLB importer brought in no point colors; points stay white")
    group = bpy.data.node_groups.new("DA3_points", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, gout = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
    to_points = group.nodes.new("GeometryNodeMeshToPoints")
    to_points.inputs["Radius"].default_value = radius
    set_mat = group.nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = mat
    group.links.new(gin.outputs[0], to_points.inputs["Mesh"])
    group.links.new(to_points.outputs["Points"], set_mat.inputs["Geometry"])
    group.links.new(set_mat.outputs["Geometry"], gout.inputs[0])
    obj.modifiers.new("DA3_points", "NODES").node_group = group


def make_camera(scene, collection, name, K, width, height, world, photo, near):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR_MM
    data.lens = K[0, 0] / width * SENSOR_MM
    data.shift_x = -(K[0, 2] - width / 2.0) / width
    data.shift_y = (K[1, 2] - height / 2.0) / width
    data.clip_start = 0.01
    data.clip_end = max(1000.0, 50.0 * near)
    data.show_background_images = True
    background = data.background_images.new()
    background.image = photo
    background.alpha = 0.5
    background.display_depth = "FRONT"
    camera = bpy.data.objects.new(name, data)
    collection.objects.link(camera)
    camera.matrix_world = Matrix(world.tolist())
    camera["viewnext_photo"] = bpy.path.abspath(photo.filepath_raw).replace("\\", "/")
    camera["viewnext_near_depth"] = float(near)
    return camera


def main():
    args = parse_args()
    if not args.npz:
        raise ValueError("Set NPZ (Text Editor) or pass --npz")
    npz = os.path.normpath(bpy.path.abspath(args.npz))
    folder = os.path.dirname(npz)
    pred = np.load(npz)
    images, depths = pred["images"], pred["depths"]
    extr, intr = pred["extrinsics"].astype(float), pred["intrinsics"].astype(float)
    count, height, width = depths.shape
    scene = bpy.context.scene

    glb = None if args.no_glb else os.path.normpath(bpy.path.abspath(args.glb or os.path.join(folder, "scene.glb")))
    align = glb_alignment(glb) if glb and os.path.exists(glb) else None
    if align is None:
        # No GLB: put the first camera at the origin, upright (the GLB alignment does the same plus a centering shift).
        align = FLIP @ to4(extr[0])
        if glb and not args.no_glb:
            print(f"WARNING: {glb} not found or has no hf_alignment; cameras only, first camera at the origin")
            glb = None
    base = GLTF_TO_BLENDER @ align

    collection = bpy.data.collections.new("DA3")
    scene.collection.children.link(collection)
    if glb:
        others = [o.name for o in scene.objects if o.type == "MESH"]
        if others:
            print(f"WARNING: the scene already has meshes {others[:5]}: the exporter's ray casts hit them too")
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb)
        imported = [o for o in bpy.data.objects if o not in before]
        for obj in imported:
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            collection.objects.link(obj)
            if obj.type != "MESH":
                continue
            if len(obj.data.polygons) == 0 and len(obj.data.edges) == 0:
                obj.name = "DA3_points"
                show_points(obj, args.point_radius)
            else:
                # DA3 names them geometry_1.. in view order (geometry_0 is the cloud); import order is not that.
                match = re.match(r"geometry_(\d+)", obj.name)
                obj.name = f"DA3_frustum_{int(match.group(1)) - 1:02d}" if match else "DA3_frustum"
                obj.hide_render = True

    views = os.path.join(folder, "viewnext_views")
    os.makedirs(views, exist_ok=True)
    cameras, aspect = [], []
    files = input_photos(folder, count)
    names = camera_names(files, count)
    if args.full_res and not files:
        raise ValueError("--full-res needs the run's images/ folder next to the npz with one photo per view")
    for i in range(count):
        valid = depths[i][depths[i] > 0]
        near = float(np.median(valid)) if valid.size else 1.0
        photo = save_png(images[i], os.path.join(views, f"view_{i:02d}.png"))
        world = base @ np.linalg.inv(to4(extr[i])) @ FLIP
        cameras.append(make_camera(scene, collection, names[i], intr[i], width, height, world, photo, near))
        if args.full_res:
            cameras[-1]["viewnext_photo"] = files[i].replace("\\", "/")
        aspect.append(abs(intr[i][1, 1] / intr[i][0, 0] - 1.0))

    mover = cameras[0].copy()
    mover.data = cameras[0].data.copy()
    mover.name = mover.data.name = "MoveCamera"
    collection.objects.link(mover)
    for key in ("viewnext_photo", "viewnext_near_depth"):
        mover[key] = cameras[0][key]
    scene.camera = mover

    scene.render.resolution_x, scene.render.resolution_y = int(width), int(height)
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    scene.render.fps, scene.render.fps_base = 24, 1.0
    scene.view_settings.view_transform = "Standard"      # AgX/Filmic would wash out the photo colors of the points
    scene.frame_start, scene.frame_end = 1, max(1, args.frames)
    scene.frame_set(1)
    mover.keyframe_insert("location", frame=1)
    mover.keyframe_insert("rotation_euler", frame=1)
    scene["viewnext_photo"] = cameras[0]["viewnext_photo"]

    if args.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.normpath(bpy.path.abspath(args.save)))
    near_all = [c["viewnext_near_depth"] for c in cameras]
    print(f"imported {count} DA3 views at {width}x{height}{' + ' + os.path.basename(glb) if glb else ''}: "
          f"cameras {names[0]}..{names[-1]}, images in {views}, median depth {min(near_all):.3f}.."
          f"{max(near_all):.3f}; fy differs from fx by up to {100 * max(aspect):.1f}% (fx used); "
          f"MoveCamera = {names[0]} at frame 1")


if __name__ == "__main__":
    main()
