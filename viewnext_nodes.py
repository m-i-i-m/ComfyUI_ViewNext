"""ComfyUI nodes for ViewNeXt (camera-controlled novel-view video on MiniMax H3)."""
import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.sd
import folder_paths
from comfy.patcher_extension import WrappersMP

from comfy_extras.nodes_minimax_h3 import _empty_av_latent

from . import viewnext_adapter as adapter
from .viewnext_coverage import pick_contexts
from .viewnext_forward import OPTIONS_KEY, WRAPPER_KEY, nvs_forward
from .viewnext_upstream import scene as upstream_scene
from .viewnext_upstream.near_depth import estimate
from .viewnext_upstream.video_layout import interpolate_trajectory, video_latent_count

log = logging.getLogger("ViewNeXt")


class ViewNeXtApplyAdapter:
    """LoRA patches + per-block camera branches + the NVS forward wrapper on a MiniMax H3 FL2VA model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 FL2VA diffusion model (UNETLoader)."}),
            "adapter_name": (folder_paths.get_filename_list("model_patches"),
                             {"tooltip": "From models/model_patches: viewnext.safetensors (50 steps) or viewnext-6step.safetensors (6 steps). Not a plain LoRA; LoraLoader would drop the camera branches."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "ViewNeXt"

    def apply(self, model, adapter_name):
        path = folder_paths.get_full_path_or_raise("model_patches", adapter_name)
        diffusion_model = model.get_model_object("diffusion_model")
        if not hasattr(diffusion_model, "audio_patch_proj"):
            raise ValueError("ViewNeXt needs the MiniMax H3 video model (FL2VA), not the image model")
        config, lora, branch_states = adapter.load(path, diffusion_model.hidden_size, len(diffusion_model.blocks),
                                                   diffusion_model.blocks[0].attn.heads)
        patched, _ = comfy.sd.load_lora_for_models(model, None, lora, 1.0, 0.0)
        loaded = sum(len(v) > len(model.patches.get(k, ())) for k, v in patched.patches.items())
        if loaded < len(lora) // 2:
            raise ValueError(f"Only {loaded} of {len(lora) // 2} LoRA modules found a weight in the model")
        eps = getattr(diffusion_model.blocks[0].attn.q_norm, "eps", 1e-5) or 1e-5
        branches = adapter.build_branches(config, branch_states, diffusion_model.hidden_size, eps, torch.bfloat16)
        state = {"config": config, "branches": branches}

        def wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
            transformer_options = transformer_options or {}
            scene = transformer_options.get(OPTIONS_KEY)
            if scene is None:
                raise ValueError("ViewNeXt: connect the model through 'ViewNeXt Scene' before sampling")
            if state.get("scene_id") != scene["id"]:
                state.update(scene=scene, scene_id=scene["id"], geometry=None)
            device = x[0].device
            for branch in branches:
                if branch.qkv_down.weight.device != device:
                    branch.to(device)
            return nvs_forward(executor.class_obj, x, timestep, context, transformer_options, state)

        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, wrapper)
        log.info("ViewNeXt: %s, %d LoRA modules, %d camera branches", adapter_name, loaded, len(branches))
        return (patched,)


def _to_pil(image):
    array = (image.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array[..., :3])


def _to_tensor(pil):
    return torch.from_numpy(np.asarray(pil).astype(np.float32) / 255.0)[None]


def chained_chunks(count, chunk):
    """[start, stop) clips of at most ``chunk`` frames, each starting on the previous clip's last frame (one frame of
    overlap), so a clip can be conditioned on the frame before it. The first clip matches the unchained split."""
    if count < 1 or chunk < 2:
        raise ValueError("Need a nonempty trajectory and clips of at least 2 frames")
    out, start = [], 0
    while True:
        stop = min(count, start + chunk)
        out.append((start, stop))
        if stop >= count:
            return out
        start = stop - 1


def _centred_K(fov_x, width, height):
    """Pixel K of a centred lens with horizontal field of view ``fov_x`` (degrees)."""
    focal = width / 2.0 / math.tan(math.radians(float(fov_x)) / 2.0)
    return [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]


def _read_spec(scene_json):
    text = scene_json.strip()
    if text.startswith("{"):
        return json.loads(text), None
    path = Path(text.strip('"'))
    return json.loads(path.read_text()), path.parent


class ViewNeXtScene:
    """Posed context images + a camera trajectory -> the model with this clip's scene, and its empty AV latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Output of 'ViewNeXt Apply Adapter'."}),
            "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
            "scene_json": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "Path to a ViewNeXt scene.json, or its JSON text (upstream format: "
                                                 "contexts with c2w/K/near_depth, trajectory, keyframes, frames)."}),
            "width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
            "height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
            "frames": ("INT", {"default": 39, "min": 22, "max": 362, "step": 17,
                               "tooltip": "Length of the video this render makes, in frames (17n + 5, max 362). "
                                          "Set it to cover the whole camera move; a move longer than this is split "
                                          "into clips of this length (pick one with chunk_index), each generated "
                                          "from the context photos alone. Upstream's evaluated setting: 39."}),
            "chunk_index": ("INT", {"default": 0, "min": 0, "max": 999,
                                    "tooltip": "Only for moves longer than 'frames': which clip of the move to "
                                               "render (0 = the start)."}),
        }, "optional": {
            "context_images": ("IMAGE", {"tooltip": "The context photos in scene order. Without it the JSON's image "
                                                    "paths are read. Any size: each context's K is rescaled from the "
                                                    "size it was exported at. A camera-path scene (--path-only) "
                                                    "needs exactly one photo here."}),
            "near_depth": ("FLOAT", {"default": 10.0, "min": 0.001, "max": 1e6, "step": 0.01,
                                     "tooltip": "Manual scale: the median scene depth of the photo(s), in the path's "
                                                "units (metres from Blender). Camera moves are measured in units of "
                                                "2 x this value: smaller = the same path moves more. Used when "
                                                "use_json_near_depth is off, or when the JSON has none."}),
            "use_json_near_depth": ("BOOLEAN", {"default": True,
                                                "tooltip": "On: the scale stored in the JSON (measured in Blender: the "
                                                           "path keeps its own scale). Off: the manual near_depth."}),
            "previous_frame": ("IMAGE", {"tooltip": "Chain clips: the decoded frames of the previous clip (its last "
                                                    "frame is used). Clips then overlap by one frame: this clip "
                                                    "starts on that frame's camera, with the frame added as one more "
                                                    "context. Render clips in order; leave it empty for chunk 0."}),
            "contexts_per_clip": ("INT", {"default": 0, "min": 0, "max": 999,
                                          "tooltip": "0 = every context in the scene. N = for each clip, the N "
                                                     "photos that best share that clip's views (heuristic, as "
                                                     "preflight's coverage check), so a scene can hold many photos. "
                                                     "The chained previous frame comes on top: 3 keeps chained clips "
                                                     "at 4 contexts. The scale (near depth) stays the whole scene's, "
                                                     "so every clip moves at the same speed."}),
        }}

    RETURN_TYPES = ("MODEL", "LATENT", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("model", "latent", "caption", "frames", "used_frames", "skip_frames")
    OUTPUT_TOOLTIPS = ("", "", "", "Frames generated (17n + 5).",
                       "New frames that follow the trajectory. The clip is padded to 17n + 5 by holding the last "
                       "camera; keep this many (core 'Image From Batch', length), starting at skip_frames.",
                       "Frames to drop from the start: 1 for a chained clip (its first frame repeats the previous "
                       "clip's last), else 0 (core 'Image From Batch', batch_index).")
    FUNCTION = "build"
    CATEGORY = "ViewNeXt"

    def build(self, model, vae, scene_json, width, height, frames, chunk_index, context_images=None,
              near_depth=10.0, use_json_near_depth=True, previous_frame=None, contexts_per_clip=0):
        clip_len = frames
        if (clip_len - 5) % 17:
            raise ValueError("frames must be 17n + 5")
        spec, root = _read_spec(scene_json)
        flip = upstream_scene.OPENGL_TO_OPENCV if spec.get("convention", "opencv") == "opengl" else np.eye(4)
        if spec.get("mode") == "path":
            spec = self._path_contexts(spec, context_images)
        items = spec["contexts"]
        if context_images is not None:
            if len(context_images) != len(items):
                raise ValueError(f"{len(context_images)} context images for {len(items)} contexts in the scene")
            images = [_to_pil(img) for img in context_images]
            items = [self._fit_K(item, root, image.size) for item, image in zip(items, images)]
        else:
            if root is None:
                raise ValueError("JSON text has no folder to read image paths from: connect context_images")
            images = [Image.open(root / item["image"]).convert("RGB") for item in items]
        contexts = [upstream_scene.View(upstream_scene._pose(item["c2w"], flip), upstream_scene._intrinsics(item["K"]),
                                        image.size, image, item.get("near_depth"))
                    for item, image in zip(items, images)]
        trajectory = self._trajectory(spec, flip, contexts[0])
        has_previous = previous_frame is not None
        chunks = (chained_chunks(len(trajectory), clip_len) if has_previous
                  else upstream_scene.trajectory_chunks(len(trajectory), clip_len))
        if chunk_index >= len(chunks):
            raise ValueError(f"The trajectory has {len(chunks)} clips of {clip_len} frames"
                             + (" (chained: overlapping by one frame)" if has_previous else ""))
        chained = has_previous and chunk_index > 0          # chunk 0 has no previous clip: previous_frame unused
        start, stop = chunks[chunk_index]
        targets = trajectory[start:stop]
        frames = upstream_scene.clip_frames(len(targets), clip_len)
        cameras = list(targets) + [targets[-1]] * (frames - len(targets))
        if frames > len(targets):
            log.info("ViewNeXt: clip %d holds %d trajectory frames, padded to %d (trim to used_frames)",
                     chunk_index, len(targets), frames)

        depths = [c.near_depth for c in contexts]
        if not use_json_near_depth:
            depths = [float(near_depth)] * len(contexts)
            log.info("ViewNeXt: manual near_depth %g", near_depth)
        elif any(d is None for d in depths):
            if spec.get("mode") == "path":
                depths = [float(near_depth)]
                log.warning("ViewNeXt: the camera path has no near_depth; using the manual value %g", near_depth)
            else:
                estimated, rules = estimate(contexts, trajectory, use_sift=len(contexts) > 1, log=log.info)
                depths = [float(d) for d in estimated]
                log.warning("ViewNeXt: near depth not in the scene; estimated %s by %s (pass near_depth for metric "
                            "depth)", depths, rules)

        scale = float(np.exp(np.mean(np.log(depths))))          # the geomean rule's unit, the same for every clip
        picked = ""
        if contexts_per_clip and len(contexts) > contexts_per_clip:
            chosen, covered, total = pick_contexts(contexts, targets, scale, contexts_per_clip)
            stem = lambda i: Path(items[i].get("image") or f"context {i}").stem
            names = [stem(i) for i in chosen]
            log.info("ViewNeXt: clip %d (trajectory frames %d-%d): contexts %s (%s), %d of %d grid points covered "
                     "(3 x 3 per frame)", chunk_index, start, stop - 1, chosen, ", ".join(names), covered, total)
            if len(chunks) > 1 and chunk_index == len(chunks) - 1:     # the last clip: what the whole move used
                used = sorted(set(chosen).union(*(pick_contexts(contexts, trajectory[a:b], scale, contexts_per_clip)[0]
                                                  for a, b in chunks[:-1])))
                log.info("ViewNeXt: the %d clips used %d of %d photos: %s", len(chunks), len(used), len(contexts),
                         ", ".join(stem(i) for i in used))
            contexts = [contexts[i] for i in chosen]
            depths = [scale] * len(contexts)                    # geomean rule: the unit stays the scene's
            picked = ":pick" + ",".join(map(str, chosen))

        if chained:     # the previous clip's last frame, at its trajectory camera, as one more context
            frame = _to_pil(previous_frame[-1])
            cam = trajectory[start]
            K_frame = upstream_scene.canvas_K(cam.K, cam.size, *frame.size)
            contexts.append(upstream_scene.View(cam.c2w, K_frame, frame.size, frame, scale))
            depths = [*depths, scale]                           # at the geomean: the unit is unchanged
            log.info("ViewNeXt: chained clip %d: previous clip's last frame (%dx%d) added as context %d at "
                     "trajectory frame %d", chunk_index, frame.size[0], frame.size[1], len(contexts) - 1, start)

        canvas = [upstream_scene.canvas_image(c.image, width, height) for c in contexts]
        c2w = np.stack([c.c2w for c in contexts] + [t.c2w for t in cameras]).astype(np.float32)
        K = np.stack([upstream_scene.canvas_K(v.K, v.size, width, height) for v in contexts + cameras]).astype(np.float32)

        latents = []
        for pil in canvas:
            z = vae.encode(_to_tensor(pil))
            if z.ndim != 5 or z.shape[2] != 1 or z.shape[1] != 24:
                raise ValueError(f"Expected a [1, 24, 1, h, w] H3 video latent from the VAE, got {list(z.shape)}")
            latents.append(z)
        context_latents = torch.cat(latents, dim=2).to(comfy.model_management.intermediate_device())

        latent, frame_count = _empty_av_latent(width, height, frames)
        if frame_count != frames or latent["samples"].unbind()[0].shape[2] != video_latent_count(frames):
            raise ValueError(f"ComfyUI's H3 latent for {frames} frames does not match the 17n + 5 clip")

        prev = f":prev{float(previous_frame[-1].double().sum()):.6f}" if chained else ""
        scene = {"id": f"{id(self)}:{chunk_index}:{hash(scene_json)}:{width}x{height}:{frames}{picked}{prev}",
                 "num_context": len(contexts), "num_frames": frames, "c2w": c2w, "K": K,
                 "near_depths": depths, "context_latents": context_latents}
        out = model.clone()
        out.model_options = dict(out.model_options)
        out.model_options["transformer_options"] = dict(out.model_options.get("transformer_options", {}))
        out.model_options["transformer_options"][OPTIONS_KEY] = scene
        skip = 1 if chained else 0
        return (out, latent, spec.get("caption") or "", frames, len(targets) - skip, skip)

    @staticmethod
    def _path_contexts(spec, context_images):
        """A camera-path scene: the connected photo becomes the one context, at the path's origin (identity pose in
        the path's own convention), with a centred lens of the path's horizontal field of view at the photo's size."""
        if context_images is None or len(context_images) != 1:
            raise ValueError("A camera-path scene needs exactly one photo in context_images")
        height, width = int(context_images.shape[1]), int(context_images.shape[2])
        K = _centred_K(spec["fov_x"], width, height)
        spec = dict(spec, contexts=[{"c2w": np.eye(4).tolist(), "K": K, "near_depth": spec.get("near_depth")}])
        log.info("ViewNeXt: camera path, %d frames, fov_x %.1f deg, photo %dx%d%s", spec["frames"],
                 spec["fov_x"], width, height, " (level)" if spec.get("level") else "")
        return spec

    @staticmethod
    def _fit_K(item, root, size):
        """The context's K rescaled from the size it was exported at (its "size", else its image file's) to the size
        of the photo actually connected. Unchanged when that size is unknown or the same."""
        source = item.get("size")
        if source is None and item.get("image") and root is not None and (root / item["image"]).exists():
            with Image.open(root / item["image"]) as image:
                source = image.size
        if source is None or tuple(source) == tuple(size):
            return item
        sx, sy = size[0] / source[0], size[1] / source[1]
        if abs(sx / sy - 1) > 0.01:
            log.warning("ViewNeXt: context photo is %dx%d, exported at %dx%d (different aspect): K stretched to fit; "
                        "a cropped photo needs a matching K", size[0], size[1], source[0], source[1])
        K = np.asarray(item["K"], dtype=np.float64).copy()
        K[0] *= sx
        K[1] *= sy
        return dict(item, K=K.tolist())

    @staticmethod
    def _trajectory(spec, flip, first):
        if not spec.get("trajectory"):
            raise ValueError("The scene has no trajectory (video mode needs one)")
        keys = [upstream_scene._pose(p, flip) for p in spec["trajectory"]]
        frames = int(spec.get("frames", len(keys)))
        key_frames = spec.get("keyframes", list(range(frames)) if len(keys) == frames else None)
        if key_frames is None:
            raise ValueError("Give one trajectory pose per frame, or 'keyframes' saying where each pose sits")
        dense = len(keys) == frames and list(key_frames) == list(range(frames))
        if dense:
            poses = np.stack(keys)
        else:
            poses = interpolate_trajectory(np.stack(keys), key_frames, frames)
        size = tuple(spec.get("trajectory_size", first.size))
        Ks = ViewNeXtScene._trajectory_Ks(spec, first, size, len(keys))
        if len(Ks) == 1:
            Ks = Ks * frames
        elif not dense:                     # one K per key pose: linear between keys, held outside them
            stack = np.stack(Ks).reshape(len(Ks), 9)
            Ks = [np.array([np.interp(f, key_frames, stack[:, i]) for i in range(9)]).reshape(3, 3)
                  for f in range(frames)]
        return [upstream_scene.View(pose, K, size) for pose, K in zip(poses, Ks)]

    @staticmethod
    def _trajectory_Ks(spec, first, size, count):
        """The moving camera's lens: [K] for the whole move, or one K per trajectory pose (a zoom). From
        "trajectory_K" (one 3x3, or a list of them), else from a path's "trajectory_fov_x" (degrees per pose,
        centred lens at the photo's size), else the first context's K."""
        given = spec.get("trajectory_K")
        if given is None and spec.get("trajectory_fov_x") is not None:
            given = [_centred_K(fov, *size) for fov in spec["trajectory_fov_x"]]
        if given is None:
            return [first.K]
        array = np.asarray(given, dtype=np.float64)
        if array.shape == (3, 3):
            return [upstream_scene._intrinsics(array)]
        if array.ndim != 3 or array.shape[1:] != (3, 3) or len(array) != count:
            raise ValueError(f"trajectory_K: one 3x3, or one per trajectory pose ({count}), not shape "
                             f"{list(array.shape)}")
        return [upstream_scene._intrinsics(K) for K in array]


class ViewNeXtSceneSimple(ViewNeXtScene):
    """'ViewNeXt Scene Chunk' without the clip options: one clip of 'frames' frames from the start of the move."""

    @classmethod
    def INPUT_TYPES(cls):
        full = ViewNeXtScene.INPUT_TYPES()
        required = {k: v for k, v in full["required"].items() if k != "chunk_index"}
        required["frames"] = ("INT", {"default": 39, "min": 22, "max": 362, "step": 17,
                                      "tooltip": "Length of the video, in frames (17n + 5, max 362)."})
        optional = {k: full["optional"][k] for k in ("context_images", "near_depth", "use_json_near_depth")}
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("MODEL", "LATENT", "STRING", "INT")
    RETURN_NAMES = ("model", "latent", "caption", "frames")
    OUTPUT_TOOLTIPS = ("", "", "", "Frames generated (17n + 5).")
    FUNCTION = "build_simple"

    def build_simple(self, model, vae, scene_json, width, height, frames, **optional):
        return self.build(model, vae, scene_json, width, height, frames, 0, **optional)[:4]


class ViewNeXtSaveMoGeCamera:
    """A photo's MoGe geometry -> files for Blender: the photo, its textured mesh (GLB, camera at the origin looking
    down -Z with +Y up, as core 'Convert MoGe Point Map to Mesh' makes it) and camera.json (field of view, pixel K,
    photo size, median depth). tools/blender_import_moge.py builds the matching Blender camera from camera.json."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "moge_geometry": ("MOGE_GEOMETRY", {"tooltip": "From 'Run MoGe Inference' (perspective photo)."}),
            "filename_prefix": ("STRING", {"default": "viewnext/moge"}),
            "decimation": ("INT", {"default": 1, "min": 1, "max": 8,
                                   "tooltip": "Mesh vertex stride (1 = one vertex per depth pixel)."}),
            "discontinuity_threshold": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 1.0, "step": 0.01,
                                                  "tooltip": "Drop mesh faces across depth jumps larger than this "
                                                             "fraction (as in 'Convert MoGe Point Map to Mesh')."}),
        }}

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT")
    RETURN_NAMES = ("camera_json", "fov_x", "near_depth")
    OUTPUT_TOOLTIPS = ("Full path of the written camera.json (for blender_import_moge.py --camera-json).",
                       "Horizontal field of view of the photo, degrees.",
                       "Median depth of the photo's valid pixels (MoGe units: metres with MoGe-2).")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "ViewNeXt"

    def save(self, moge_geometry, filename_prefix, decimation, discontinuity_threshold):
        from comfy_extras.nodes_moge import MoGePointMapToMesh
        from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
        intrinsics = moge_geometry.get("intrinsics")
        if intrinsics is None or "depth" not in moge_geometry:
            raise ValueError("Needs a perspective MoGe geometry with intrinsics and depth (not a panorama)")
        if moge_geometry["image"].shape[0] != 1:
            raise ValueError("One photo at a time: the MoGe geometry holds a batch")
        image = moge_geometry["image"][0]
        height, width = int(image.shape[0]), int(image.shape[1])
        Kn = intrinsics[0].double().cpu().numpy()
        K = [[float(Kn[0, 0]) * width, 0.0, float(Kn[0, 2]) * width],
             [0.0, float(Kn[1, 1]) * height, float(Kn[1, 2]) * height], [0.0, 0.0, 1.0]]
        fov_x = math.degrees(2 * math.atan(0.5 / float(Kn[0, 0])))
        fov_y = math.degrees(2 * math.atan(0.5 / float(Kn[1, 1])))
        depth = moge_geometry["depth"][0].float()
        valid = torch.isfinite(depth) & (depth > 0)
        if "mask" in moge_geometry:
            valid &= moge_geometry["mask"][0].to(valid.device).bool()
        if int(valid.sum()) < 50:
            raise ValueError("MoGe found almost no valid depth in this photo")
        near_depth = float(depth[valid].median())

        out = MoGePointMapToMesh.execute(moge_geometry, 0, decimation, discontinuity_threshold, True)
        mesh = out.result[0] if hasattr(out, "result") else out[0]
        glb = mesh_item_to_glb_bytes(mesh, 0)
        if glb is None:
            raise ValueError("The MoGe mesh is empty")

        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height)
        stem = f"{name}_{counter:05}"
        photo_file, mesh_file, json_file = f"{stem}_photo.png", f"{stem}_mesh.glb", f"{stem}_camera.json"
        _to_pil(image).save(os.path.join(folder, photo_file))
        with open(os.path.join(folder, mesh_file), "wb") as f:
            f.write(glb)
        camera = {"format": "viewnext-moge-camera-v1", "photo": photo_file, "mesh": mesh_file,
                  "image_size": [width, height], "fov_x": fov_x, "fov_y": fov_y, "K": K,
                  "near_depth": near_depth,
                  "mesh_axes": "glTF: photo camera at the origin looking down -Z, +Y up (OpenCV x, -y, -z)",
                  "units": "MoGe units (metres for MoGe-2 metric models)"}
        path = os.path.join(folder, json_file)
        with open(path, "w") as f:
            json.dump(camera, f, indent=1)
        log.info("ViewNeXt: %s (%dx%d, fov_x %.1f deg, median depth %.3f)", path, width, height, fov_x, near_depth)
        return {"ui": {"text": [path]}, "result": (path, fov_x, near_depth)}


NODE_CLASS_MAPPINGS = {
    "ViewNeXtApplyAdapter": ViewNeXtApplyAdapter,
    "ViewNeXtScene": ViewNeXtScene,
    "ViewNeXtSceneSimple": ViewNeXtSceneSimple,
    "ViewNeXtSaveMoGeCamera": ViewNeXtSaveMoGeCamera,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ViewNeXtApplyAdapter": "ViewNeXt Apply Adapter",
    "ViewNeXtScene": "ViewNeXt Scene Chunk",
    "ViewNeXtSceneSimple": "ViewNeXt Scene",
    "ViewNeXtSaveMoGeCamera": "ViewNeXt Save MoGe Camera (for Blender)",
}
