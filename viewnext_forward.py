"""ViewNeXt's video NVS forward on ComfyUI's own MiniMaxH3Model.

Mirrors upstream ``model_fn_minimax_h3_nvs`` + ``MiniMaxH3DiT.forward`` (phai-lab/ViewNext @ 15568e71) for the one
configuration the released adapters use (single clip, ``prope-branch`` camera encoding with one frame slot, clean
contexts on keyframe slots, 2x2 registers on every frame of each 4-frame target latent from block 0, native rows of
4-frame latents off the camera branch), but runs ComfyUI's modules: ``video_patch_proj``, the time embedding (curve
table on pruned checkpoints), ``_run_blocks`` (prefetch/offload, block-replace patches) and ``final_layer``.

Layout (upstream ``build_video_packed`` + ``extend_packed``, alignment pad dropped since ComfyUI attends one sequence):
``[text | M context latents @ slots 5i | L target latents from slot 5M | register rows]``. No audio rows: the AV
latent's audio half is carried by the sampler but never read, and its velocity is zero.

The camera branch enters through ``patches_replace["dit"][("double_block", i)]``: the block runs with an attention
callable that returns ``attn(h) + camera_branch_i(h)``, i.e. the branch output is added before ``gate_msa`` exactly as
upstream adds it.
"""
import torch

import comfy.ldm.minimax.model as h3

from .viewnext_upstream.camera_branch import camera_branch_inputs
from .viewnext_upstream.cameras import reduce_near_depths
from .viewnext_upstream.frame_query_tokens import (ALL_FRAMES, append_query_cameras, drop_native_rows,
                                                   extend_packed, lane_start_rows)
from .viewnext_upstream.prope import PropeConfig, camera_prope_inputs, ray_view_matrices
from .viewnext_upstream.video_layout import (NVS_CLEAN_TIMESTEP, NVS_DOWNSAMPLE, build_video_packed,
                                             frame_query_matrices, latent_cameras, video_latent_count)

WRAPPER_KEY = "viewnext_nvs"
OPTIONS_KEY = "viewnext"
REFERENCE_VIEW = 0   # inference/model.py generate_video


class _Layout:
    """What ``MiniMaxH3Model._run_blocks`` reads from a layout: the RoPE positions (and it hands it to block patches)."""

    def __init__(self, position_ids):
        self.position_ids = position_ids


def _runs(index):
    """Contiguous runs of equal values: ``[(start, stop, value)]`` (ComfyUI's mod segments)."""
    values = index.tolist()
    runs, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            runs.append((start, i, int(values[start])))
            start = i
    return runs


def prepare_geometry(scene, config, text_len, latent_t, latent_h, latent_w, device):
    """Everything that does not depend on the noise level: the extended packing, register sources and the camera
    branch inputs (upstream ``generate`` + ``model_fn_minimax_h3_nvs``, the ``late`` path with ``start`` 0)."""
    count = scene["num_context"]
    num_frames = scene["num_frames"]
    if video_latent_count(num_frames) != latent_t:
        raise ValueError(f"The latent holds {latent_t} target latents; the scene's {num_frames} frames need "
                         f"{video_latent_count(num_frames)}")
    height, width = latent_h * NVS_DOWNSAMPLE, latent_w * NVS_DOWNSAMPLE
    c2w = torch.as_tensor(scene["c2w"], dtype=torch.float32)
    K = torch.as_tensor(scene["K"], dtype=torch.float32)
    prope = PropeConfig.from_dict(config["prope"])
    normalization = config["camera_normalization"]
    depth_factor = float(config["camera_depth_factor"])
    near = reduce_near_depths(scene["near_depths"], config["camera_depth_reduce"])

    tokens = (latent_h // 2) * (latent_w // 2)
    packed = build_video_packed(count, latent_t, latent_h, latent_w, text_len, torch.device("cpu"),
                                config["video_context_time"])
    latent_c2w, latent_k = latent_cameras(c2w, K, count, num_frames, "first")
    matrices = ray_view_matrices(latent_c2w, latent_k, height, width, token_size=2 * NVS_DOWNSAMPLE,
                                 reference_view=REFERENCE_VIEW, config=prope, normalization=normalization,
                                 num_context=count, near_depth=near, depth_factor=depth_factor)
    queries = config["frame_queries"]
    grid = int(queries["registers"])
    query_matrices = frame_query_matrices(c2w, K, count, num_frames, height, width, REFERENCE_VIEW, prope,
                                          pool=1, normalization=normalization, near_depth=near,
                                          depth_factor=depth_factor, grid=grid)
    extended, query_pos = extend_packed(packed, tokens, latent_h, latent_w, 1, ALL_FRAMES, 0., registers=grid)

    camera_prope = camera_prope_inputs(matrices, tokens, packed["img_pos"])
    late_prope = append_query_cameras(camera_prope, query_matrices, query_pos, 1)
    if queries.get("native_branch", True) is False:
        late_prope = drop_native_rows(late_prope, list(packed["four_frame_latents"]), tokens)
    used = int(extended["frame_query_used"])
    total = int(extended["cu_seqlens"][1])          # native + register rows, without the alignment pad
    branch = camera_branch_inputs(late_prope, late_prope["index"], extended["img_position_ids"],
                                  torch.tensor([0, total], dtype=torch.int32), config["camera_branch"]["rope_dim"],
                                  device)
    img_pos = packed["img_pos"]
    source = extended["frame_query_sources"]
    return dict(
        count=count, tokens=tokens, used=used, total=total, text_len=text_len,
        img_pos=img_pos.to(device), text_pos=packed["text_pos"].to(device),
        context_rows=img_pos[:count * tokens].to(device), target_rows=img_pos[count * tokens:],
        query_pos=query_pos.to(device), source=source.to(device),
        query_source_row=(source if source.ndim == 1 else source[:, 0]).to(device),
        position_ids=extended["img_position_ids"][0, :total].clone(),
        token_tags=extended["token_tags"][:total].clamp(min=0).clone(),
        branch=branch, signature=(text_len, latent_t, latent_h, latent_w))


def row_timesteps(g, scene_t):
    """``(unique_t, inverse)`` over the extended sequence: H3's t = 1 - sigma on text and targets, the clean timestep
    on context rows, and every register row its latent's (upstream ``model_fn_minimax_h3_nvs``, ``late`` path)."""
    row_t = torch.full((g["total"],), scene_t, dtype=torch.float64)
    row_t[g["context_rows"].cpu()] = NVS_CLEAN_TIMESTEP
    row_t[g["query_pos"].cpu()] = row_t[g["query_source_row"].cpu()]
    return torch.unique(row_t, sorted=True, return_inverse=True)


def nvs_forward(model, x, timestep, context, transformer_options, state):
    """One velocity evaluation. ``model`` is ComfyUI's ``MiniMaxH3Model``; returns ``[video, audio]`` like its
    ``_forward`` (negated H3 output, zero audio velocity)."""
    scene, config, branches = state["scene"], state["config"], state["branches"]
    video_x, audio_x = x[0], x[1]
    if video_x.shape[0] != 1:
        raise ValueError("ViewNeXt runs batch size 1")
    device = video_x.device
    dtype = context.dtype
    latent_t, latent_h, latent_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
    if latent_h % 2 or latent_w % 2:
        raise ValueError("ViewNeXt needs an even latent grid (multiples of 32 px)")
    text = context[0]
    if text.shape[-1] != model.hidden_size:
        text = model.token_refiner(model.condition_proj(text), transformer_options=transformer_options)
    text_len = text.shape[0]

    geometry = state.get("geometry")
    if geometry is None or geometry["signature"] != (text_len, latent_t, latent_h, latent_w) \
            or geometry["branch"]["index"].device != device:
        geometry = state["geometry"] = prepare_geometry(scene, config, text_len, latent_t, latent_h, latent_w, device)
    g = geometry

    sigma = (timestep.flatten()[0] / 1000.0).float().clamp(min=0.0)
    scene_t = float(1.0 - sigma)
    unique_t, inverse = row_timesteps(g, scene_t)
    mod_segments = _runs(inverse * 3 + g["token_tags"])

    # embed: text, then context + target latent rows through video_patch_proj, then the registers' cell means
    contexts = scene["context_latents"].to(device=device, dtype=torch.float32)
    latents = torch.cat((contexts, video_x.to(torch.float32)), dim=2)
    rows = h3.patchify_video(latents, model.patch_size)
    h = torch.zeros(g["total"], model.hidden_size, dtype=dtype, device=device)
    h[g["text_pos"]] = text.to(dtype)
    h[g["img_pos"]] = model.video_patch_proj(rows).to(dtype)
    h[g["query_pos"]] = lane_start_rows(h, g["source"]).to(dtype)

    t_emb = model._time_embedding(unique_t.tolist(), device, dtype)

    branch_inputs = g["branch"]
    to = dict(transformer_options)
    patches_replace = dict(to.get("patches_replace", {}))
    dit_patches = dict(patches_replace.get("dit", {}))
    for i, block in enumerate(model.blocks):
        dit_patches[("double_block", i)] = _branch_patch(block, branches[i], branch_inputs,
                                                         dit_patches.get(("double_block", i)))
    patches_replace["dit"] = dit_patches
    to["patches_replace"] = patches_replace

    h = model._run_blocks(h, t_emb, mod_segments, _Layout(g["position_ids"]), to)

    if model.final_layer.pdd_steps != 1:
        raise ValueError("ViewNeXt runs on a single-head (non-PDD) H3 checkpoint")
    target = g["target_rows"]
    a, b = int(target[0]), int(target[-1]) + 1
    if b - a != target.numel():
        raise ValueError("Target rows must be contiguous")
    shift, scale = model.final_layer.adaln_proj(t_emb)
    t_index = int((unique_t == scene_t).nonzero()[0])
    v = model.final_layer.video_out(model.final_layer._modulate(h, shift, scale, (a, b, t_index)))
    video_out = h3.unpatchify_video(v, latent_t, latent_h // 2, latent_w // 2, model.latents_dim, model.patch_size)
    return [-video_out.to(video_x.dtype), torch.zeros_like(audio_x)]


def _branch_patch(block, branch, inputs, previous):
    """A ``double_block`` replace patch that runs the block with ``attn(h) + camera_branch(h)``."""
    def patch(args, extra):
        def attention(h, rope_freqs=None, transformer_options=None):
            out = block.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options or {})
            return out + branch(h, inputs).to(out.dtype)
        args = dict(args, attention=attention)
        if previous is not None:
            return previous(args, extra)
        return extra["original_block"](args)
    return patch
