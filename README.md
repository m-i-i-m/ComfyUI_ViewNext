# ComfyUI ViewNeXt

Camera-controlled novel-view video from photos with **MiniMax H3** in ComfyUI: a port of
[ViewNeXt](https://github.com/phai-lab/ViewNext) onto ComfyUI's own H3 model. Give it one or more posed photos and a
camera path; it renders the video that camera would see.

> **Experimental, vibe coded with Claude.** Not an official ViewNeXt or MiniMax release. The camera math matches
> upstream in tests and renders follow their cameras, but the full forward pass hasn't been compared number for
> number with the original. See [DEVELOPMENT.md](DEVELOPMENT.md) for what is verified.

## Requirements

- ComfyUI with native MiniMax H3 support.
- H3 **FL2VA** diffusion model, H3 video VAE, H3 text encoder (`CLIPLoader`, type `minimax`).
- A ViewNeXt adapter from [Journey9ni/ViewNeXt](https://huggingface.co/Journey9ni/ViewNeXt) in
  **`models/model_patches`** (any `model_patches` folder ComfyUI knows, including `extra_model_paths.yaml` ones):
  - `viewnext.safetensors`: the paper's model, about 50 steps.
  - `viewnext-6step.safetensors`: distilled for 6 steps; use it instead of the other, not with it.

  It's a model patch, not a LoRA: load it only with `ViewNeXt Apply Adapter` (`LoraLoader` would drop the camera
  branches).
- Optional: Blender 4.x/5.x for the camera tools; a MoGe model for the photo → 3D workflow.

## Install

Copy `ComfyUI_ViewNext` into `ComfyUI/custom_nodes/` and restart. No extra Python dependencies.

## Nodes

| Node | Does |
| :--- | :--- |
| **ViewNeXt Apply Adapter** | Adds the adapter (LoRA, camera branches, ViewNeXt forward) to an H3 FL2VA model. |
| **ViewNeXt Scene** | Reads a scene JSON and the photos; outputs the model carrying the scene, the empty latent, the caption, `frames` and `used_frames`. |
| **ViewNeXt Save MoGe Camera (for Blender)** | Writes a photo, its MoGe mesh and `camera.json` for `blender_import_moge.py`. |

```
UNETLoader (FL2VA) ─ ViewNeXt Apply Adapter ─┐
VAELoader (H3 video VAE) ────────────────────┤
                              ViewNeXt Scene ─ model ─ BasicGuider ─┐
CLIPLoader (minimax) ─ CLIPTextEncode (caption) ───────┘           │
RandomNoise, KSamplerSelect, sigmas ─ SamplerCustomAdvanced (latent from Scene)
  ─ LTXVSeparateAVLatent ─ VAEDecode ─ Image From Batch (length = used_frames) ─ save video (24 fps)
```

- No CFG (`BasicGuider`), shift 12. `frames` is the video length (17n + 5, max 362); clips are padded by holding the
  last camera, so trim to `used_frames`. The audio half stays silent.
- `workflow/MMH3_ViewNext_Basic_01.json` is a working one-photo example with a MoGe → Blender branch. It also uses
  KJNodes, VideoHelperSuite, rgthree and H3 helper nodes; point its loaders at your own files.

## Scene JSON

Upstream's format: OpenCV `c2w` and pixel `K` per photo (`"convention": "opengl"` flips the axes).

```json
{
  "convention": "opencv",
  "caption": "about 300 words describing what the photos show",
  "contexts": [{"image": "photo.png", "size": [1920, 1080], "c2w": [[...]], "K": [[...]], "near_depth": 8.5}],
  "frames": 124,
  "keyframes": [0, 62, 123],
  "trajectory": [[...4x4...], [...], [...]]
}
```

- **`trajectory`:** one pose per frame, or key poses plus `keyframes` (slerped the short way round: key at least
  every 90°). `trajectory_K` may be one 3×3 or one per frame (zoom).
- **`K`** is for the photo at its `size`; a photo of another size connected to `context_images` gets K rescaled.
- **`near_depth`** is the median scene depth a photo sees. Moves are measured in units of 2 × `near_depth`
  (geometric mean over the photos): smaller makes the same move travel further. `use_json_near_depth` off uses the
  node's manual value instead.
- **Caption:** about 300 words on what the photos show (setting, objects, materials, light; no camera moves). A blank
  caption tends to give flat white unseen areas.
- **Path files** (`"mode": "path"`) carry only a move: connect exactly one photo to `context_images`.

## Tools (`tools/`)

| Script | Use |
| :--- | :--- |
| `blender_export_viewnext.py` | Blender camera move + context cameras → scene JSON. `--context CAM@FRAME[=IMAGE]`, `--all-contexts`, `--camera`, `--path-only [--level]`. |
| `blender_import_moge.py` | MoGe output → Blender camera, photo and mesh, ready to animate. |
| `blender_import_da3.py` | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) run (`predictions.npz`) → one posed camera per photo, colored points and `MoveCamera`. Run DA3 with its own repo. |
| `blender_key_cameras.py` | Select cameras, then the camera to animate last: keys it through them (pose, lens, shift), logs each run. |
| `blender_plot_cam_path.py` | Draws the active camera's path as a red curve, one point per frame. |
| `preflight_scene.py` | Warn-only check of a scene JSON: fast turns, speed, uncovered frames, zoom rate, roll, framing. |

```
blender shot.blend --background --python tools/blender_export_viewnext.py -- --out //scene.json --context Cam_A@1 --context Cam_B@1
python tools/preflight_scene.py scene.json
```

Each script's docstring has the details.

## Tips

- **Size:** up to 1344×768. Photos are cover-resized and centre-cropped to the canvas; keep Blender's render aspect
  the same as width × height so the framing matches.
- **Photos:** the video model was trained with 1–4 context photos. Pick ones near the path; more isn't better.
- **Moves:** about 1–2° of turn per frame (upstream's guideline). Fast focal-length changes followed poorly in
  tests (see limitations).
- **Long moves:** set `frames` to cover the whole move, or split it into clips with `chunk_index`. Unchained clips
  are each generated from the photos alone and don't join smoothly. To chain them, render clip 0, then connect the
  previous clip's decoded frames to `previous_frame` for each next clip: clips then overlap by one frame, the
  previous clip's last frame becomes one more context at its exact camera, and `skip_frames` / `used_frames` give
  the new frames to keep (`Image From Batch`: batch_index, length). Render the clips in order.
- **Many photos:** export with `--all-contexts` and set `contexts_per_clip` (3 with chaining): each clip uses the
  photos that best share its views. The scale is the whole scene's, so it can differ from a hand-picked set.

## Known limitations

- Video mode only; image NVS mode isn't ported.
- Zoom: a zoom changing up to about 7% per frame was followed roughly; bursts of up to 29% per frame were not.
- Not verified: numeric parity with upstream, text-encoder equivalence (upstream uses the Ref2VA encoder), the
  6-step adapter.

## Credits

- **ViewNeXt** ([code](https://github.com/phai-lab/ViewNext), Apache-2.0; [weights](https://huggingface.co/Journey9ni/ViewNeXt);
  [demo](https://huggingface.co/spaces/Journey9ni/ViewNeXt); arXiv 2612.06207). `viewnext_upstream/` is vendored from
  commit `15568e71`, unmodified apart from imports; their `LICENSE` and `NOTICE` (crediting
  [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)) are kept here.
- **MiniMax H3** by [MiniMax](https://huggingface.co/MiniMaxAI), and ComfyUI's native H3, driven with no core changes.
- **MoGe** (Microsoft), **Depth Anything 3** (ByteDance Seed; only its output files are read), **ComfyUI**.
- Ported with **Claude Code** (Anthropic).

## License

Apache-2.0, as the vendored upstream code. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The ViewNeXt and MiniMax H3
weights have their own licenses.
