# Development notes: porting ViewNeXt to ComfyUI

This log records the port decisions, the evidence behind them, and what has and hasn't been verified. See
[README.md](README.md) for usage.

**Upstream, pinned:** [phai-lab/ViewNext](https://github.com/phai-lab/ViewNext) `15568e71b1a188d24212b555874e6ac6c6a45182`
(Apache-2.0). Weights: [Journey9ni/ViewNeXt](https://huggingface.co/Journey9ni/ViewNeXt). Base: `MiniMaxAI/MiniMax-H3`
FL2VA.

## 1. Approach

**Decision:** port onto ComfyUI's own `MiniMaxH3Model` (`comfy/ldm/minimax/model.py`), driven through ModelPatcher,
a `DIFFUSION_MODEL` wrapper and per-block `patches_replace`. ComfyUI core is not edited.

**Rejected:** wrapping upstream's DiffSynth pipeline in a node. It would load a second copy of H3 that ComfyUI's model
management can't see, at about 62 GB in bf16 plus a 66 GB text encoder.

## 2. The adapter (read from the safetensors header, not the model card)

Both files hold 700 fp32 tensors plus an `nvs_config` JSON in the metadata.

| | `viewnext.safetensors` | `viewnext-6step.safetensors` |
| :--- | :--- | :--- |
| Size | 1.57 GB | 3.96 GB |
| LoRA tensors | 400 (200 modules: `qkv_proj`, `out_proj`, `fc1`, `fc2` × 50 blocks) | 400 |
| LoRA rank | 64 | 192 (`pdmd_student`: base 64 + student 128) |
| Camera-branch tensors | 300 (6 per block) | 300 |
| Camera branch | `parallel_prope_attention`, 8 heads × 128, `rope_dim` 64, rank 128 | same |

- **Scale:** `lora_alpha = rank`, so the LoRA scale is 1.0.
- **Not a speed LoRA:** the 6-step file is a whole, separately distilled adapter.
- **Settings that change the forward pass:**

  | Key | Value |
  | :--- | :--- |
  | `context_mode` | `clean` (context timestep exactly 1.0) |
  | `video_context_time` | `keyframe`: context `i` on single-frame slot `5i`, targets from slot `5M` |
  | `camera_normalization` | `depth` (factor 2.0, geomean over contexts), reference view 0 |
  | `frame_queries` | 2×2 registers per frame, `native_branch` false |
  | `condition_projection` | false |

**Decision:** `viewnext_adapter.check_config` enforces these values (`REQUIRED`). It also refuses any option the
released files don't set but whose presence would change the forward (`ABSENT`: `base_lora`, `group_rays`,
`camera_adaln`, `camera_tokens`, `phase_readout`, `latent_camera_frame`, `prope_logit`, `video_camera_dropout`).
Unknown adapters fail loudly; they are never half-applied.

**Decision:** load from `models/model_patches`, not `models/loras`. The file is a model patch: `LoraLoader` would
apply only the LoRA half, with wrong `qkv` rows and no camera branches, and fail silently. The node uses only
`folder_paths.get_filename_list("model_patches")` and `get_full_path_or_raise("model_patches", ...)`, so every
`model_patches` folder from `extra_model_paths.yaml` works. It registers no folder of its own: no `viewnext` folder is
read. (`"viewnext"` in `viewnext_forward.py` is a `transformer_options` key, not a path.) A file in a subfolder shows
up with the subfolder in its name (`<subfolder>/viewnext.safetensors`). The yaml is read at startup (restart after
editing it); new files in a known folder appear without a restart.

## 3. Weights mapping

- **LoRA:** ComfyUI loads `lora_A/B.default.weight` natively, via `comfy.sd.load_lora_for_models`. Only `qkv_proj.lora_B`
  needs work.
- **qkv row order:** the release stores fused `qkv` rows as `[head, qkv, dim]`, and ComfyUI's `qkv_proj` expects
  `[qkv, head, dim]`.
  - `qkv_to_bands`: `x.reshape(heads, 3, 128, ...).transpose(0, 1)`.
  - This was derived from layout evidence (upstream's DiT and the h3-explorations repo's H3 LoRA notes), **not
    numerically verified**. A wrong order should wreck camera control, and renders show good camera control.
- **Camera branches:** built from vendored `CameraBranch` and loaded with `load_state_dict(strict=True)`. They are
  bf16 in eval mode, moved to the model's device once and kept there (about 190 MB).

## 4. Forward

The stock `MiniMaxH3Model._forward` can't be reused, for five reasons:

1. `PackedLayout` puts targets at the timeline origin, but ViewNeXt puts them at slot `5M`, after `M` keyframe-slot
   contexts.
2. It requires an audio segment; ViewNeXt has none.
3. Clean condition rows get `max(t, 0.999)`; ViewNeXt uses exactly 1.0.
4. Register rows need their own positions, timesteps and cameras, and their outputs are dropped.
5. Blocks receive no per-row camera inputs.

**Decision:** `viewnext_forward.nvs_forward` runs inside a `WrappersMP.DIFFUSION_MODEL` wrapper and rebuilds the
forward from ComfyUI's own submodules:

- **Inputs:**
  - text refine, placed at the text rows;
  - `video_patch_proj` over [contexts | target latent];
  - register rows via `lane_start_rows`.
- **Timesteps:** `_time_embedding` over the unique row timesteps, with mod segments as run-lengths of
  `inverse*3 + tag`.
- **Blocks:** `_run_blocks`, with a `patches_replace["dit"][("double_block", i)]` per block. Each patch overrides
  `attention` with `block.attn(h) + branch(h, inputs)`. That adds the branch output on visual rows, **before**
  `gate_msa`, which is where upstream adds it. The patch chains any patch already installed.
- **Output:** `final_layer` modulated over the contiguous target rows, then `video_out` and unpatchify. It returns
  `[-video, zeros_like(audio)]`, the same sign as ComfyUI's H3 `_forward`, with zero audio velocity. It raises if
  `final_layer.pdd_steps != 1`.

**Decision:** the sampler's latent is the target clip only (a stock `_empty_av_latent`). Contexts travel as clean
latents in `transformer_options["viewnext"]`. That is equivalent in `clean` mode, because the loss covers targets
only.

**Decision:** upstream's varlen flash-attention helpers are replaced with looped SDPA per `cu_seqlens` segment
(`viewnext_upstream/dit_ops.py`). This is exact and slower, and it only runs in the camera branch.

## 5. Layout and cameras: vendored verbatim, verified exactly

`viewnext_upstream/` holds upstream files with only their imports changed: `cameras.py`, `prope.py`,
`camera_branch.py`, `frame_query_tokens.py`, `scene.py` and `near_depth.py`. Two more are extracts from larger files:

- `dit_ops.py`: patchify, RoPE and SDPA helpers.
- `video_layout.py`: the FL2VA subset of the packed-sequence builder, `build_video_packed`, the trajectory helpers and
  `interpolate_trajectory`.

**Settled by reading upstream:**

- `condition_projection: false` adds no condition.
- Registers apply to 4-frame target latents only and come after the native rows. Each takes its source row's
  timestep, and native rows of 4-frame latents are dropped from the branch.
- `time_dims` is 0.

**Parity test:** `tests/check_layout_parity.py` runs upstream's `model_fn_minimax_h3_nvs` with a recording fake DiT,
and compares it with this port's `prepare_geometry` and `row_timesteps`.

- **Scenes:** 1 and 2 contexts, 39 frames, landscape and portrait.
- **Result:** PASS on all 15 checks per scene:
  - total and native rows, positions, token tags;
  - text, visual and register rows, register sources;
  - branch index, query, key/value, output, segments and RoPE frequencies.

  All match with max |diff| = 0, except row timesteps at 4.8e-9.

```
python -I tests/check_layout_parity.py --upstream <ViewNext checkout> --comfy <ComfyUI folder>
```

## 6. Scene node decisions

- **Chunking:** a path longer than `frames` (the input, called `chunk_frames` until 2026-12-05) is split into clips, each generated from the contexts alone, as in
  upstream `generate_video`. A short clip is padded to 17n + 5 by repeating the last camera.
- **`used_frames` output** (added last, so the earlier outputs keep their positions): the count of real poses, so
  the held frames can be trimmed after decoding with core `Image From Batch`. Offline test on a 49-frame path:

  | `frames` | Clip | Generated | Used |
  | :--- | :--- | :--- | :--- |
  | 56 | 0 | 56 | 49 |
  | 39 | 0 | 39 | 39 |
  | 39 | 1 | 39 | 10 |
  | 22 | 2 | 22 | 5 |

- **K rescale:** a context's K is in pixels of the image it was exported with (`size`, else the image file's size).
  A resized photo connected to `context_images` gets K rescaled to it.
  - **The bug it fixes:** a 1920×1080 K (fx 1280) paired with a 1344×768 photo told the model 55° instead of 74°,
    while the targets kept 74°.
  - **Test:** photos at 336×192, 672×384 and 1344×768 against a 672×384 export all give canvas fx 1306.67.
  - A changed aspect ratio is stretched, with a warning.
- **`near_depth` toggle:** `use_json_near_depth`, default on, uses the JSON's value. Off uses the manual input for
  every context. A path file without a value falls back to manual, with a warning. A full scene without values is
  estimated (upstream's `near_depth.estimate`).
- **Path mode** (`"mode": "path"`): one connected photo becomes the context at the identity pose. Its K is centred
  and computed from `fov_x` at the photo's size. Targets use the same K.
- **Canvas:** cover resize and centre crop (upstream `canvas_image` / `canvas_K`). H3's cap is 1344×768.
- **Chained clips (`previous_frame`, 2026-12-06, branch `chunk-chaining`):** not in upstream, which generates every
  clip from the photos alone. With `previous_frame` connected, clips overlap by one frame (`chained_chunks`: each
  starts on the previous clip's last trajectory frame; clip 0 is the same as unchained). That last decoded frame is
  added as the final context with the trajectory camera of that frame (K via `canvas_K` to the frame's size) and
  `near_depth` = the geometric mean of the other contexts, so the shared scale is unchanged. New output
  `skip_frames` (1 when chained) and `used_frames` then count only new frames. The scene id includes a checksum of
  the frame, so a new frame refreshes the cached geometry. Tested with stubs on `bike_03` (243 frames, clips of
  56): 5 clips (0-55, 55-110, 110-165, 165-220, 220-242; 56 + 55 + 55 + 55 + 22 new frames = 243), the added
  context's pose and K equal the clip's first camera exactly, near_depths [31.96, 50.88] gain 40.33. Not yet
  rendered: whether the model holds the join, and how errors build over clips, is unknown.
- **Photos per clip (`contexts_per_clip`, 2026-12-06/07, same branch):** `pick_contexts` scores every context on
  a 3 x 3 grid of points per trajectory frame of the clip (the centres of a 3 x 3 split of the image, each one near
  depth deep) with preflight's coverage test: the point must fall inside the photo (5% margin) and be seen from
  directions under 30 deg apart; score 1 - angle/30. Greedy by the gain in the summed per-point best score; it stops
  early when no photo adds anything. The chained frame comes on top. Every picked context gets the geometric mean
  near depth of ALL contexts, so every clip has the same unit (41.87 on `bike_01` with 51 photos, against 31.38 for
  the hand-picked 4: the same path moves about 25% less in model units).
  - First version tested only the centre point. Render `bike_01` all 51 photos (00025, 49 min) vs centre-picked 3
    (00026, 8.4 min): 00026 had visible pops at joins. The clearest: a broad-leaf plant left of the bench leg is a
    low blurred clump in clip 2 (frames 162-165, photos 8863/8866/8830) and turns into the real plant at frame 166
    (clip 3: 8848/8846/8715); 00025 shows the real plant throughout. Clip 2 also has a hedge top right (146-155)
    that 00025 lacks, and mean brightness steps 4.6 at 110->111 (00025: 1.7). The plant sat at the frame's edge,
    which the centre test never scored.
  - 3 x 3 grid picks (stub run): clip 0 8679/8685/8726, clip 1 8687/8828/8739, clip 2 8832/8800/8836 (was
    8863/8866/8830), clip 3 unchanged, clip 4 8717/8715. Not yet rendered.

## 7. `near_depth`: what it is

Upstream (`near_depth.py`): the **median** depth of the scene a context camera sees. Translations are divided by
2 × the geomean over contexts. Rotation is never scaled.

**Incident:** the first warehouse test used 3.0, the nearest floor at the bottom edge, when the room's median is
several times that. The 3 m dolly travelled most of the way into the room. Pans were unaffected.

## 8. Blender exporter (`tools/blender_export_viewnext.py`)

**Conventions:**

- **Poses:** `"convention": "opengl"`. A Blender camera's `matrix_world` is already OpenGL-style, so it is passed as
  is with scale removed, in metres via `unit_settings.scale_length`.
- **Pixel centres:** at u + 0.5 (upstream `cameras.py` / `prope.py`), so an unshifted camera has cx = W/2.
- **K:**
  - fx = lens / sensor × view, where view is W for horizontal fit, else aspect × H;
  - AUTO fit picks horizontal or vertical but keeps `sensor_width`;
  - cx = W/2 − shift_x × view, cy = H/2 + shift_y × view / aspect.
- **Frame rate:** resampled to 24 fps with subframe `frame_set`.
- **Zoom (2026-12-06):** an animated lens writes `trajectory_K` as one 3x3 per frame (`--path-only`:
  `trajectory_fov_x`, degrees per frame, centred lens at the photo's size). The node already stacked one K per
  camera into the scene, so only `_trajectory` changed: per-key K is interpolated linearly between keyframes, and
  a single 3x3 still works as before. Tested on a 35 to 70 mm zoom over 49 frames: fx 933 to 1867 px at 960x512 in
  both modes, the path mode's 735 to 1470 px at the photo's 756 px width, sparse keys interpolated, and a wrong
  count refused.
  - **Observed (user render, 2026-12-06):** bedroom DA3 scene, the same 4 contexts, a 243-frame move zooming
    fx 378 to 1680 px at 756 px wide (about 90 to 25 deg horizontal): the basic zoom is followed, but the framing is
    not a perfect match with Blender's OpenGL playblast of the same camera. One render, judged by eye; not compared
    against the same move with a fixed lens.
  - **Observed (user render, 2026-12-06):** Mip-NeRF 360 bicycle via DA3, `bike_02`, 4 contexts chosen to cover
    the whole path (preflight: no coverage, turn or speed warnings; turn 0.5-0.7 deg/frame), zoom x4.4 in bursts of
    up to 29% focal change per frame: did not work well. The bedroom zoom that followed changed at most about 7%
    per frame. Fast focal changes look like the limit, but the threshold is unknown.
- **`near_depth`:** the median z-depth of a 96×54 ray grid (`scene.ray_cast`), needing at least 50 hits.

**Tests, headless Blender 5.1, synthetic scenes:**

- **Projection:** marker points projected with the exported pose and K land within 0.008 px of Blender's
  `world_to_camera_view`. This covered 29 projections, with lens shift on, 50% resolution, and a 90° pan at 30 fps.
- **Scale:** `near_depth` comes out at 7.000 against a wall 7 m away.
- **Frames:** 49 written at 24 fps.
- **Round trip:** the node's loader reads the file back with the right forward vectors and canvas K.

**Path mode (`--path-only`):** poses are relative to frame 0 (inverse of P0 × Pi), plus `fov_x` and the start
view's median depth.

- **`--level`:** the reference is a level camera at frame 0's position and heading (world +Z up), so frame 0 keeps its
  pitch and roll relative to the horizon.
- **Why level changes the result:** the model only sees poses relative to the context, so the option has to change
  where the context camera sits, not just relabel axes.
- **Test,** with the camera 5 m up, tilted 30° down, moving 4 m level while panning 45° right:
  - Default: frame 0 is the identity, and every frame matches Blender's relative pose to 1e-6.
  - Level: frame 0 looks 30° down, the travel has zero vertical component, and the end is 4 m straight ahead.

## 9. MoGe bridge

- **Core MoGe:** `Run MoGe Inference` returns `intrinsics` normalized (fx/W, fy/H, centre 0.5, 0.5; pixel centres at
  u + 0.5, as in ViewNeXt), plus metric `depth`, `mask` and `points` in the OpenCV camera frame.
- **Core mesh conversion:** `Convert MoGe Point Map to Mesh` writes glTF axes (x, −y, −z). Blender's glTF importer
  makes that (x, z_cv, −y_cv), so the photo camera sits at the origin with rotation (90°, 0, 0), looking down +Y.
- **`ViewNeXtSaveMoGeCamera`:** writes the photo, the GLB (core `mesh_item_to_glb_bytes`) and `camera.json`.
  `near_depth` is the median of MoGe's valid depth, which is how the HF Space gets its scale.
- **`blender_import_moge.py`:** creates `PhotoCamera` with lens = 18 / tan(fov_x / 2) (36 mm sensor, horizontal fit),
  shift from K, keyed at frame 1, and the photo as its background. The exporter's default context is that photo.
- **Test,** on synthetic MoGe geometry (640×360, 60°, sloped depth):
  - `fov_x` 60.000, and `near_depth` 5.2499 equals the true median.
  - After import, sample points sit exactly on mesh vertices.
  - They project to within 0.0001 px of their source pixels.
  - The exported K matches to 1e-5, and the ray-cast `near_depth` is 5.2500.
- **Trap found:** Blender's default cube surrounds the camera and caught the depth rays, giving `near_depth` 1.0. The
  import script now warns when other meshes are present.

## 9b. Depth Anything 3 bridge (`tools/blender_import_da3.py`)

- **What DA3 writes:** `scene.glb` (trimesh) has no glTF cameras. Node `geometry_0` is the point cloud (POINTS,
  `COLOR_0` RGBA8), and `geometry_1..N` are per-view pyramids (LINES, 5 unique vertices; the apex is the camera
  centre). `predictions.npz` holds `images` (N, H, W, 3), `depths`, `conf`, `extrinsics` (N, 3, 4) and `intrinsics`
  (N, 3, 3), for the H×W DA3 processed (756×504 in the test).
- **Conventions, checked on data:** extrinsics are world-to-camera, OpenCV axes. The GLB vertices are
  `hf_alignment @ world` (4×4, in the GLB scene extras): every pyramid apex equals `hf_alignment @ C_i`, with
  C = −Rᵀt. So a camera's Blender matrix is `Yup→Zup @ hf_alignment @ inv(E_i) @ diag(1, −1, −1, 1)`. Without a GLB,
  `diag(1, −1, −1) @ E_0` stands in (first camera at the origin, upright).
- **Lens:** horizontal fit, lens = fx / W × 36 mm, shift from cx and cy. DA3's fy differs from fx by up to 1.1%, and a
  Blender camera can't hold both, so fy is dropped. The images are saved at DA3's own size, so K needs no rescaling.
- **`near_depth`:** the median of each view's DA3 depth, stored on the camera as `viewnext_near_depth`. A point cloud
  has no faces, so the exporter's ray casts miss. The exporter now falls back to that property, and
  `viewnext_photo` supplies the image when `--context` gives none. In path mode the fallback is the mover's property,
  which is right only if the move starts where the importer put it; the exporter prints a note saying so.
  The property is in the importer's units, so the exporter multiplies it by the camera's world scale (fixed
  2026-12-06): the bike scene sat under an empty scaled x10, and the unscaled property made every move 10x too
  large for its depth. Non-uniform scale prints a warning and uses the mean.
- **Preflight (`tools/preflight_scene.py`, 2026-12-06):** warn only. Coverage test: the point at the geomean
  near_depth straight ahead of each frame must project inside a context photo (5% border), seen from directions at
  most 30° apart. Run on existing exports: the 5-context bike move flags turn > 2°/frame at frames 120-171,
  speed 1.7x the median at 127-159 and coverage at 140-149, matching the user's jitter at Blender 123-169; adding
  `_DSC8865` (6 contexts) clears the coverage flag. Upstream's bicycle example gives no warnings. The coverage and
  speed thresholds are heuristics, not checked against renders beyond these.
- **Points:** bare vertices draw nothing in Blender. Geometry nodes Mesh to Points, plus a material that emits the
  imported `Color` attribute with a black base, so scene light adds nothing. The view transform is set to Standard,
  because AgX visibly washed out the colors in a test render.
- **Camera names:** the npz stores no input names, but view i is the i-th file of the run's `images/` folder, sorted.
  Checked on pixels: each npz image matches exactly one original resized to 756×504 (mean error 0.9/255, next best
  14.9 or more), in sorted order. The cameras are named `DA3_NN_<file stem>`, with `@`, `=` and spaces replaced
  because the exporter parses `CAM@FRAME=IMAGE`. They fall back to `DA3_NN` when the folder is missing or the count
  differs.
- **Context count:** the upstream README says "Training used 1–7 context photos for image mode and 1–4 for video
  mode". Its bicycle example (`fetch_mipnerf360.py`) uses 3 contexts at capture offsets −6, 0 and +6, with the path
  interpolated from context 1 to context 0. The port allows any count, but the exporter (`--all-contexts` included)
  and the node log a warning above 4. Tested: `--all-contexts` on the DA3 scene gives 22 unique photos; with
  `--camera DA3_05_IMG_0865` it gives 21, because the mover and `MoveCamera`'s duplicate photo are skipped; and
  combining it with `--context` is refused.
- **Observed (user render, bedroom DA3 scene, same Blender move):**
  - All 22 contexts: the animation was off and did not follow the Blender camera.
  - 4 contexts chosen near the path (IMG_0901, 0914, 0860, 0867): the animation was aligned with Blender.
  - Not a scale effect: the geomean `near_depth` is 1.47 for all 22 and 1.50 for the 4, so the path moves nearly the
    same in both. The likely cause is the context count, far outside video training (1–4), and the video starting at
    keyframe slot 110 instead of 20.
- **Trap found:** the glTF importer creates objects in a different order than `geometry_1..N`, so naming pyramids by
  import order mismatched them. They are now named from the number in `geometry_N`.
- **Test,** on a real DA3 run (22 photos of a bedroom, 756×504, 1M points), Blender 5.1:
  - Every camera sits on its pyramid apex (max 7e-6).
  - 50 random depth pixels per view, unprojected with DA3's K and pose and projected through the Blender camera,
    land within 0.0007 px in u. v is off by up to 2.8 px: the dropped fy.
  - `view_03.png` equals the npz image exactly, and the stored `near_depth` equals the npz median.
  - Export of `DA3_00_IMG_0855` and `DA3_07_IMG_0870`: K (fx, cx, cy) equals DA3's to 1e-4, `near_depth` equals the medians, and the
    relative pose 0→7 equals DA3's to 1e-6.
  - A Cycles render from the first camera lines up with DA3's image for that view (bed, shelf, window wall), with matching
    colors under Standard.

## 10. Test renders (pi speed LoRA, so not the native recipe)

All used FL2VA int8 pruned, `viewnext.safetensors`, 1344×768, seed 42, no CFG, and one context photo (a warehouse,
1376×768, K guessed at 60°, `near_depth` 3.0, which was wrong; see section 7).

| Run | Frames | Sampling | Time | Observed |
| :--- | :--- | :--- | :--- | :--- |
| Dolly 3 m + 12° right | 39 | pi 4-step LoRA 1.0, lcm, 6 manual sigmas | 155 s cold / 47 s sampling | Turn measured from the far-window shift: about 250 px against 253 predicted. Travel looks too long (near_depth too small). |
| Pan 90° right | 39 | same | 60 s warm | Clean pan, ends square on to the right wall; the room stays consistent past the photo's edge. |
| Pan 360° | 124 | pi LoRA 0.5, euler, 15 steps, shift 12 | 687 s (about 42 s/step) | Steady about 2.9°/frame, and the last frame nearly matches frame 0 (loop closure). |

## 11. Not verified / open

- **Numeric parity:** block-0 and full-forward comparison with upstream. Upstream needs about 75 GiB at 768², so run
  it small (256² or 384²) on a box that fits.
- **Native recipe:** `viewnext.safetensors` alone, 50 steps, euler, shift 12, cfg 1.
- **Space comparison:** the same photo and path in the official Space. This uploads the photo, so ask first.
- **Text encoder:** upstream encodes the caption with the Ref2VA text encoder. ComfyUI's `CLIPTextEncode`
  (`minimax`) equivalence is assumed, not checked.
- **Sigma schedule:** ComfyUI's H3 schedule at shift 12 against upstream `FlowMatchScheduler("MiniMax-H3")`.
- **Base model:** int8 pruned FL2VA against upstream's bf16, so some drift is expected and unmeasured.
- **Untested in a real render:** the 6-step adapter, multiple photos, path mode, the MoGe bridge on real MoGe output,
  and the K-rescale and toggle changes.
- **Cheap ablations still to run:** branches off with the LoRA on, the LoRA off with branches on, and the `qkv`
  permutation flipped. Camera control should collapse in each case.
- **Full-resolution context photos (2026-12-07; render 00031 at 960×640, contexts_per_clip 14, 394 s: much sharper than the same settings on the 504×336 views, by eye):** DA3 scenes use DA3's own 504×336
  views (`viewnext_views/view_NN.png`), which the node upscales to the canvas (about 1.9× at 960×640). The originals
  are 1237×822 (`<da3 session>/images/`, same sorted order as the views). DA3 resized each axis (mean difference to
  the view 2.3-3.4 levels for a per-axis resize, 4.8-7.8 for a uniform resize + crop). `bike_01_..._allctx_fullres_01`
  points at the originals with focal = fx × width scale on both axes (the originals have square pixels; DA3's own
  fy/fx is 0.986-0.999, noise, not the resize's 1.003) and the centre scaled per axis. Poses and near depths are
  unchanged; canvas K differs from the 504×336 version by about 3 px (0.3%), the resize's aspect change.
- **Not ported:** image NVS mode (up to 21 views) and multi-photo pose estimation inside ComfyUI
  (the Space uses MapAnything; `blender_import_da3.py` brings DA3 poses in through Blender instead). DA3 runs come
  from the DA3 repo's own code, not ComfyUI's built-in DA3 support, which covers only a few DA3 models.

## Files

| File | Role |
| :--- | :--- |
| `viewnext_nodes.py` | The three nodes |
| `viewnext_adapter.py` | Config check, LoRA split with the `qkv` permutation, branch build |
| `viewnext_forward.py` | Geometry preparation, NVS forward, wrapper |
| `viewnext_upstream/` | Vendored upstream math (Apache-2.0) |
| `tests/check_layout_parity.py` | Layout and camera parity against upstream |
| `tools/blender_export_viewnext.py` | Blender camera → scene JSON (full, `--path-only`, `--level`) |
| `tools/blender_import_moge.py` | MoGe photo set → Blender scene with the matching camera |
| `tools/blender_import_da3.py` | DA3 run (npz + GLB) → Blender cameras, photos and colored points |
| `tools/blender_plot_cam_path.py` | Active camera's per-frame path as a red curve object |
| `tools/preflight_scene.py` | Warn-only checks of a scene JSON (turn, speed, coverage, zoom, roll, framing), log next to it |
| `tools/blender_key_cameras.py` | Keys the active camera through the other selected cameras (pose, field of view, shift) |
