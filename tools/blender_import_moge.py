"""Import a photo's MoGe mesh and camera (from ComfyUI's 'ViewNeXt Save MoGe Camera') into Blender, ready to animate.

Run inside Blender (Text Editor > Run Script, after setting CAMERA_JSON below), or headless:

    blender --background --python blender_import_moge.py -- --camera-json <ComfyUI output>/viewnext/moge_00001_camera.json
        [--save X:/shots/photo_scene.blend] [--frames 243]

What you get:
  - the textured mesh (GLB). ComfyUI writes it in glTF axes with the photo's camera at the origin looking down -Z;
    Blender's importer turns that into Z-up, so the photo was taken from the origin looking down +Y.
  - camera "PhotoCamera" at the origin looking down +Y, lens from the photo's field of view (36 mm sensor,
    horizontal fit), keyed at frame 1 so frame 1 is exactly the photo's view. The photo is its camera background
    (in front, half transparent) so you can check that it lines up with the mesh.
  - render resolution = photo size, 24 fps, frames 1..--frames.
  - scene properties viewnext_photo / viewnext_near_depth, which blender_export_viewnext.py uses: with no
    --context it takes the scene camera at the start frame with this photo.

Then animate PhotoCamera from frame 1 on (keep frame 1 where it is: that's the photo) and export:

    blender photo_scene.blend --background --python blender_export_viewnext.py -- --out X:/shots/scene.json

Units are MoGe's: metres with a MoGe-2 metric model.
"""
import argparse
import json
import math
import os
import sys

import bpy

CAMERA_JSON = ""          # for the Text Editor: path of the *_camera.json
SENSOR_MM = 36.0
CAMERA_NAME = "PhotoCamera"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    if argv is None:
        return argparse.Namespace(camera_json=CAMERA_JSON, save=None, frames=243)
    ap = argparse.ArgumentParser(prog="blender_import_moge.py")
    ap.add_argument("--camera-json", required=True)
    ap.add_argument("--save", help="save the .blend here")
    ap.add_argument("--frames", type=int, default=243, help="scene frame range 1..N (24 fps)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    if not args.camera_json:
        raise ValueError("Set CAMERA_JSON (Text Editor) or pass --camera-json")
    path = os.path.normpath(bpy.path.abspath(args.camera_json))
    folder = os.path.dirname(path)
    with open(path) as handle:
        info = json.load(handle)
    if info.get("format") != "viewnext-moge-camera-v1":
        raise ValueError(f"{path} is not a ViewNeXt MoGe camera file")
    photo = os.path.join(folder, info["photo"])
    mesh = os.path.join(folder, info["mesh"])
    width, height = info["image_size"]
    scene = bpy.context.scene

    others = [o.name for o in scene.objects if o.type == "MESH"]
    if others:
        print(f"WARNING: the scene already has meshes {others[:5]}: the exporter's near_depth ray casts hit "
              f"them too. Start from an empty file (File > New > General, delete the cube) for this photo.")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=mesh)
    imported = [o for o in bpy.data.objects if o not in before]
    for obj in imported:
        obj.name = "MoGe_" + obj.name

    data = bpy.data.cameras.new(CAMERA_NAME)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR_MM
    data.lens = SENSOR_MM / 2.0 / math.tan(math.radians(info["fov_x"]) / 2.0)
    K = info["K"]
    data.shift_x = -(K[0][2] - width / 2.0) / width
    data.shift_y = (K[1][2] - height / 2.0) / width
    data.clip_start = 0.01
    data.clip_end = max(1000.0, 50.0 * info["near_depth"])
    data.show_background_images = True
    background = data.background_images.new()
    background.image = bpy.data.images.load(photo, check_existing=True)
    background.alpha = 0.5
    background.display_depth = "FRONT"
    camera = bpy.data.objects.new(CAMERA_NAME, data)
    scene.collection.objects.link(camera)
    camera.location = (0.0, 0.0, 0.0)
    camera.rotation_mode = "XYZ"
    camera.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    scene.camera = camera

    scene.render.resolution_x, scene.render.resolution_y = int(width), int(height)
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    scene.render.fps, scene.render.fps_base = 24, 1.0
    scene.frame_start, scene.frame_end = 1, max(1, args.frames)
    scene.frame_set(1)
    camera.keyframe_insert("location", frame=1)
    camera.keyframe_insert("rotation_euler", frame=1)
    scene["viewnext_photo"] = photo.replace("\\", "/")
    scene["viewnext_near_depth"] = float(info["near_depth"])

    if args.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.normpath(bpy.path.abspath(args.save)))
    print(f"imported {os.path.basename(mesh)} ({len(imported)} objects), camera {CAMERA_NAME}: "
          f"{width}x{height}, fov_x {info['fov_x']:.1f} deg (lens {data.lens:.2f} mm), "
          f"median depth {info['near_depth']:.3f}; frame 1 = the photo")


if __name__ == "__main__":
    main()
