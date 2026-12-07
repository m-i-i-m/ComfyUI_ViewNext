"""Read a released ViewNeXt adapter (``viewnext.safetensors`` / ``viewnext-6step.safetensors``) for ComfyUI's H3.

The file holds PEFT LoRA tensors on ``blocks.N.{attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2}`` (``lora_alpha`` =
rank, scale 1.0), ``blocks.N.camera_branch.*`` and an ``nvs_config`` JSON in its metadata. Upstream's
``load_adapter`` (``diffsynth/nvs/checkpoint.py``) reads every option from that JSON; this port supports exactly the
options the released adapters set and refuses any other value instead of silently ignoring it.

qkv rows: upstream's DiT views the fused ``qkv_proj`` output per head (``[heads, 3, head_dim]``, the release
layout); ComfyUI's splits it in bands (``[3, heads, head_dim]``) and its checkpoints are stored that way. The LoRA's
``qkv_proj.lora_B`` rows are therefore permuted ``[head, qkv, dim] -> [qkv, head, dim]`` (the conversion measured on
the weights in ComfyUI-h3-explorations CHANGELOG 0.142.1). ``fc1`` (gate|up halves) needs no change.
"""
import json

import torch
from safetensors import safe_open

from .viewnext_upstream.camera_branch import CameraBranch

FORMAT = "latentnvs-minimax-h3-framecrafter-v1"
LORA_TARGETS = ["qkv_proj", "out_proj", "fc1", "fc2"]
HEAD_DIM = 128

# The released adapters' nvs_config values this port implements (anything else is refused).
REQUIRED = {
    "format": FORMAT,
    "backbone_class": "MiniMaxH3DiT",
    "lora_targets": LORA_TARGETS,
    "context_mode": "clean",
    "conditioning_mode": "nvs",
    "condition_projection": False,
    "camera_encoding": "prope-branch",
    "task": "video",
    "video_format": "posed-context-video-fl2va-v1",
    "video_context_time": "keyframe",
}
# Options whose presence changes the forward; the released adapters have none of them.
ABSENT = ("base_lora", "group_rays", "camera_adaln", "camera_tokens", "phase_readout", "latent_camera_frame",
          "prope_logit", "video_camera_dropout")
SUPPORTED_NORMALIZATIONS = ("depth",)


def load(path, hidden_size, num_blocks, num_heads):
    """``(config, lora_sd, branch_states)`` from one read of the file: the config is checked before any tensor is
    read."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "nvs_config" not in metadata:
            raise ValueError(f"{path}: no nvs_config metadata; not a ViewNeXt adapter")
        config = json.loads(metadata["nvs_config"])
        check_config(config, hidden_size)
        lora, branches = split_state({key: handle.get_tensor(key) for key in handle.keys()}, num_blocks, num_heads)
    return config, lora, branches


def check_config(config, hidden_size):
    problems = [f"{key}={config.get(key)!r} (need {value!r})" for key, value in REQUIRED.items()
                if config.get(key) != value]
    if config.get("hidden_size") != hidden_size:
        problems.append(f"hidden_size={config.get('hidden_size')} (the loaded H3 has {hidden_size})")
    problems += [f"{key} is set" for key in ABSENT if config.get(key)]
    if config.get("camera_normalization") not in SUPPORTED_NORMALIZATIONS:
        problems.append(f"camera_normalization={config.get('camera_normalization')!r}")
    branch = config.get("camera_branch") or {}
    if branch.get("kind") != "parallel_prope_attention" or any(
            branch.get(key, default) != default for key, default in
            (("order", 1), ("frame_slots", 1), ("key_phases", "slot"), ("time_dims", 0))):
        problems.append(f"camera_branch={branch}")
    if branch.get("rope_dim") != branch.get("head_dim", 0) // 2:
        problems.append("camera_branch rope_dim must be head_dim / 2")
    queries = config.get("frame_queries") or {}
    if (queries.get("pool") != 1 or not queries.get("registers") or queries.get("native_branch", True) is not False
            or any(queries.get(key) for key in ("start", "end", "embed", "branch_only", "attention_only", "camera",
                                                "sparse", "native_frame0", "native_checker", "time_offset",
                                                "sigma_min"))
            or queries.get("scope", "four") != "four" or queries.get("content", "latent") != "latent"
            or tuple(queries.get("frames", (0, 1, 2, 3))) != (0, 1, 2, 3) or queries.get("native_frame") is not None):
        problems.append(f"frame_queries={queries}")
    prope = config.get("prope") or {}
    if prope.get("relative") != "ray":
        problems.append(f"prope.relative={prope.get('relative')!r}")
    if problems:
        raise ValueError("Unsupported ViewNeXt adapter options: " + "; ".join(problems))


def qkv_to_bands(x, heads):
    """Rows [head, qkv, dim] -> [qkv, head, dim]."""
    rest = x.shape[1:]
    return x.reshape(heads, 3, HEAD_DIM, *rest).transpose(0, 1).reshape(3 * heads * HEAD_DIM, *rest)


def split_state(state, num_blocks, num_heads):
    """``(lora_sd, branch_states)``: the LoRA in ComfyUI's band layout, and one camera-branch state dict per block."""
    lora, branches = {}, [dict() for _ in range(num_blocks)]
    for key, value in state.items():
        if ".camera_branch." in key:
            block, rest = key.split(".camera_branch.")
            branches[int(block.split(".")[1])][rest] = value
        elif ".lora_A." in key or ".lora_B." in key:
            if key.endswith("attn.qkv_proj.lora_B.default.weight"):
                value = qkv_to_bands(value, num_heads)
            lora[key] = value
        else:
            raise ValueError(f"Unexpected adapter tensor {key}")
    if any(not b for b in branches):
        raise ValueError("The adapter does not hold a camera branch for every block")
    blocks_with_lora = {int(k.split(".")[1]) for k in lora}
    if blocks_with_lora != set(range(num_blocks)):
        raise ValueError("The adapter's LoRA does not cover every block")
    return lora, branches


def build_branches(config, branch_states, hidden_size, eps, dtype):
    spec = config["camera_branch"]
    out = []
    for index, state in enumerate(branch_states):
        branch = CameraBranch(hidden_size, spec["heads"], spec["head_dim"], spec["rope_dim"], eps, seed=index,
                              rank=spec.get("rank", 0), device="meta", dtype=torch.float32)
        branch.load_state_dict({k: v.float() for k, v in state.items()}, strict=True, assign=True)   # no init pass
        out.append(branch.to(dtype).eval().requires_grad_(False))
    return out
