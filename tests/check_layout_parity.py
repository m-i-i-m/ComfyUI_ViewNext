"""Parity of the port's packing, per-row timesteps, register rows and camera-branch inputs against upstream ViewNeXt.

Upstream reference: ``model_fn_minimax_h3_nvs`` of a checkout of phai-lab/ViewNext (pass its folder), run with a
recording stand-in for the DiT that keeps every input the real DiT would get and stops. The port's side is
``viewnext_forward.prepare_geometry`` + ``row_timesteps``, the functions the sampler calls. No weights are needed.

    python check_layout_parity.py --upstream <ViewNext checkout> --comfy <ComfyUI folder>

Scenes: 1 and 2 contexts, 22 and 39 frames, square and wide canvases, an orbit with translation (depth units).
Prints MEASURED max abs differences; exits 1 on any mismatch beyond float32 round-off.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch

PACK = Path(__file__).resolve().parents[1]


class Stop(Exception):
    pass


def load_pack(comfy):
    sys.path.insert(0, str(comfy))
    spec = importlib.util.spec_from_file_location("ComfyUI_ViewNext", PACK / "__init__.py",
                                                  submodule_search_locations=[str(PACK)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["ComfyUI_ViewNext"] = module
    spec.loader.exec_module(module)
    import ComfyUI_ViewNext.viewnext_forward as forward
    return forward


def orbit(count, radius=3.0, height=0.4, degrees=1.5, offset=0.0):
    """OpenCV c2w poses on a circle looking at the origin."""
    poses = []
    for i in range(count):
        a = math.radians(offset + i * degrees)
        eye = torch.tensor([radius * math.sin(a), -height, -radius * math.cos(a)])
        forward = -eye / eye.norm()
        right = torch.linalg.cross(torch.tensor([0., 1., 0.]), forward)
        right = right / right.norm()
        down = torch.linalg.cross(forward, right)
        pose = torch.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, down, forward, eye
        poses.append(pose)
    return torch.stack(poses)


def config():
    return {
        "camera_normalization": "depth", "camera_depth_factor": 2.0, "camera_depth_reduce": "geomean",
        "video_context_time": "keyframe",
        "prope": {"translation": "scale", "camera_scale": 0.25, "intrinsics": "calibrated", "focal_limit": 4.0,
                  "focal_floor": 0.3, "max_translation": 8.0, "relative": "ray"},
        "camera_branch": {"kind": "parallel_prope_attention", "heads": 8, "head_dim": 128, "rope_dim": 64,
                          "rope_axes": "hw", "rows": "visual", "out_init": "zero", "rank": 128},
        "frame_queries": {"pool": 1, "version": 1, "registers": 2, "native_branch": False},
    }


def upstream_inputs(count, frames, height, width, text_len, c2w, K, near, sigma):
    from diffsynth.nvs.prope import PropeConfig
    from diffsynth.nvs.video import build_video_packed, frame_query_matrices, latent_cameras
    from diffsynth.pipelines.minimax_h3_nvs import camera_geometry, model_fn_minimax_h3_nvs
    cfg = config()
    prope = PropeConfig.from_dict(cfg["prope"])
    latent_c2w, latent_k = latent_cameras(c2w, K, count, frames, "first")
    _, matrices = camera_geometry(latent_c2w, latent_k, height, width, 0, "prope-branch", prope, "depth", count,
                                  near, 2.0)
    latent_t = 5 * ((frames - 5) // 17) + 2
    h, w = height // 16, width // 16
    packed = build_video_packed(count, latent_t, h, w, text_len, "cpu", False, "keyframe")
    packed = dict(packed, frame_query_matrices=frame_query_matrices(
        c2w, K, count, frames, height, width, 0, prope, pool=1, normalization="depth", near_depth=near,
        depth_factor=2.0, grid=2, latent_camera_frame="first", singles=False))
    branch = type("Branch", (), dict(rope_dim=64, order=1, frame_slots=1, time_dims=0))()
    block = type("Block", (), dict(camera_branch=branch, attn=object()))()
    captured = {}

    class DiT:
        blocks = [block]
        frame_query_pool, frame_query_grid, frame_query_native_branch, frame_query_start = 1, 2, False, 0

        def __call__(self, **kwargs):
            captured.update(kwargs)
            raise Stop

    latents = torch.randn(1, 24, count + latent_t, h, w)
    try:
        model_fn_minimax_h3_nvs(DiT(), latents, torch.tensor(sigma * 1000.0), torch.randn(text_len, 5120),
                                packed, None, num_context=count, prope_matrices=matrices)
    except Stop:
        pass
    return captured, latent_t, h, w


def diff(a, b):
    a, b = torch.as_tensor(a).double().cpu(), torch.as_tensor(b).double().cpu()
    if a.shape != b.shape:
        return float("inf")
    return float((a - b).abs().max()) if a.numel() else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--comfy", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.upstream)))
    forward = load_pack(args.comfy)
    failures = 0
    for count, frames, height, width in ((1, 22, 256, 256), (2, 39, 256, 384), (1, 39, 384, 256)):
        text_len, sigma, near = 37, 0.63, [2.7, 3.4][:count]
        c2w = torch.cat((orbit(count, degrees=20.0, offset=-10.0), orbit(frames, degrees=1.5)))
        c2w[count:, :3, 3] *= torch.linspace(1.0, 0.8, frames)[:, None]   # dolly in: translation, not only rotation
        K = torch.tensor([[width * 0.9, 0., width / 2], [0., width * 0.9, height / 2], [0., 0., 1.]]).expand(
            count + frames, 3, 3).clone()
        from diffsynth.nvs.cameras import reduce_near_depths
        unit = reduce_near_depths(near, "geomean")
        up, latent_t, h, w = upstream_inputs(count, frames, height, width, text_len, c2w, K, unit, sigma)
        late = up["late_queries"]
        scene = {"num_context": count, "num_frames": frames, "c2w": c2w.numpy(), "K": K.numpy(), "near_depths": near}
        g = forward.prepare_geometry(scene, config(), text_len, latent_t, h, w, torch.device("cpu"))
        unique_t, inverse = forward.row_timesteps(g, 1.0 - sigma)
        total = g["total"]
        up_t = up["unique_timesteps"][late["inverse_indices"]][:total]
        cb_up, cb = late["camera_branch"], g["branch"]
        checks = {
            "total rows": abs(total - int(late["cu_seqlens"][1])),
            "native rows used": abs(g["used"] - int(late["used"])),
            "positions": diff(g["position_ids"], late["img_position_ids"][0, :total]),
            "token tags": diff(g["token_tags"], late["token_tags"][:total].clamp(min=0)),
            "row timesteps": diff(unique_t[inverse], up_t),
            "native visual rows": diff(g["img_pos"], up["img_pos_info"]["position_ids"][:g["img_pos"].numel()]),
            "text rows": diff(g["text_pos"], up["text_pos_info"]["position_ids"]),
            "register rows": diff(g["query_pos"], late["query"]),
            "register sources": diff(g["source"], late["source"]),
            "branch index": diff(cb["index"], cb_up["index"]),
            "branch query": diff(cb["query"], cb_up["query"]),
            "branch key_value": diff(cb["key_value"], cb_up["key_value"]),
            "branch output": diff(cb["output"], cb_up["output"]),
            # upstream's bounds carry the alignment pad as an empty last segment; the port has no pad rows
            "branch segments": diff(cb["cu_seqlens"], torch.unique_consecutive(cb_up["cu_seqlens"])),
            "branch rope freqs": diff(cb["freqs"], cb_up["freqs"]),
        }
        print(f"scene: {count} context(s), {frames} frames, {width}x{height}: {total} rows "
              f"({g['used']} native + {total - g['used']} registers), {len(unique_t)} distinct timesteps")
        for name, value in checks.items():
            bad = not value <= 1e-5
            failures += bad
            print(f"  {'FAIL' if bad else 'ok  '} {name:20s} max |diff| = {value:.3g}")
    print("PASS" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
