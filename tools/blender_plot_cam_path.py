"""Draw the active camera's motion path as a red curve (<camera>_path): one point per frame of the scene's range.
Run in Blender's Text Editor with the animated camera active; running again replaces the curve."""
import bpy

cam = bpy.context.view_layer.objects.active
scene = bpy.context.scene
saved = scene.frame_current
points = []
for f in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(f)
    points.append(cam.matrix_world.translation.copy())
scene.frame_set(saved)

name = f"{cam.name}_path"
old = bpy.data.objects.get(name)
if old:                                   # rerun replaces the old curve
    data = old.data
    bpy.data.objects.remove(old)
    if data.users == 0:
        bpy.data.curves.remove(data)
curve = bpy.data.curves.new(name, "CURVE")
curve.dimensions = "3D"
spline = curve.splines.new("POLY")        # passes exactly through every frame's position
spline.points.add(len(points) - 1)
for p, co in zip(spline.points, points):
    p.co = (*co, 1.0)
curve.bevel_depth = 0.15                  # thickness; 0 = line only

obj = bpy.data.objects.new(name, curve)   # create the object first...
scene.collection.objects.link(obj)        # ...then link and set it up
mat = bpy.data.materials.get("path_red") or bpy.data.materials.new("path_red")
mat.diffuse_color = (1.0, 0.05, 0.05, 1.0)   # the color Solid mode shows by default
obj.data.materials.clear()
obj.data.materials.append(mat)