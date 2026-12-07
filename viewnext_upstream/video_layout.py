"""Video NVS packing and camera helpers, extracted from upstream ViewNeXt.

Copied from phai-lab/ViewNext @ 15568e71 (Apache-2.0, see ../LICENSE and ../NOTICE):

- ``FL2VAPackedBuilder``: the fl2va subset of ``MiniMaxH3Unit_PackedSequenceBuilder``
  (``diffsynth/pipelines/minimax_h3_audio_video.py``), methods verbatim.
- everything else: ``diffsynth/nvs/video.py``, functions verbatim. ``build_video_packed`` keeps only the path ViewNeXt's
  released adapters use (no camera tokens or frame tokens) and raises on the others.
"""
import numpy as np
import torch

from .prope import ray_view_matrices

NVS_DOWNSAMPLE = 16
NVS_LATENT_CHANNELS = 24
VIDEO_CLIP_FRAMES = 17
VIDEO_LATENTS_PER_CLIP = 5
VIDEO_FORMAT = "posed-context-video-fl2va-v1"
VIDEO_CONTEXT_TIMES = ("first", "keyframe")
NVS_CLEAN_TIMESTEP = 1.0


class FL2VAPackedBuilder:
    _INTERP = 32
    _T_GROUP = 5
    _FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
    _FRAME_RESCALE = 5.0 / 3.0
    _SEQ_ALIGN = 64

    @staticmethod
    def _to_device(packed: dict, device) -> dict:
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in packed.items()}

    def _aligned_seq_len(self, used: int) -> int:
        return ((used + self._SEQ_ALIGN - 1) // self._SEQ_ALIGN) * self._SEQ_ALIGN

    def _axis_from_sqrt_area(self, dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
        ratio = dim / sqrt_area
        left = (1.0 - ratio) * 0.5
        right = left + ratio
        grid = np.linspace(left, right, dim // patch, endpoint=False) * self._INTERP
        return torch.from_numpy(grid).to(torch.float64)

    def _video_t_grid(self, n: int, origin: float) -> torch.Tensor:
        spans = torch.tensor([self._FRAME_RESCALE * self._FRAME_PER_TOKEN[k % self._T_GROUP] for k in range(n)],
                             dtype=torch.float64)
        return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])

    def _temporal_position_span(self, temporal_length: int) -> float:
        spans = np.ones(int(temporal_length), dtype=np.float64) * self._FRAME_RESCALE
        for token_index in range(self._T_GROUP):
            spans[token_index::self._T_GROUP] *= self._FRAME_PER_TOKEN[token_index]
        return float(spans.sum())

    def _frame_grid(self, latent_h: int, latent_w: int, sqrt_area):
        h_grid = self._axis_from_sqrt_area(latent_h, 2, sqrt_area)
        w_grid = self._axis_from_sqrt_area(latent_w, 2, sqrt_area)
        hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
        return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), w_grid

    def _video_grid(self, latent_t: int, frame: torch.Tensor, origin: float) -> torch.Tensor:
        video_g = torch.empty(latent_t, frame.shape[0], 3, dtype=torch.float64)
        video_g[:, :, 0] = self._video_t_grid(latent_t, origin)[:, None]
        video_g[:, :, 1:] = frame[None]
        return video_g.reshape(-1, 3)

    def _audio_w_axis(self, w_grid: torch.Tensor, audio_t: int, audio_rows: int) -> torch.Tensor:
        return torch.cat([torch.full((audio_t,), float(w_grid[0]), dtype=torch.float64),
                          torch.full((audio_rows - audio_t,), float(w_grid[-1]), dtype=torch.float64)])

    def _build_packed_fl2va(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframe_indices, audio_channel=2):
        """fl2va layout: [text | cond | audio | video | pad]."""
        frame_rows = (latent_h // 2) * (latent_w // 2)
        video_rows = latent_t * frame_rows
        audio_rows = audio_t * audio_channel
        num_keyframes = len(keyframe_indices)
        cond_rows = num_keyframes * frame_rows
        used = text_len + cond_rows + audio_rows + video_rows
        seq_len = self._aligned_seq_len(used)

        text_sl = slice(0, text_len)
        cond_sl = slice(text_len, text_len + cond_rows)
        audio_sl = slice(cond_sl.stop, cond_sl.stop + audio_rows)
        video_sl = slice(audio_sl.stop, audio_sl.stop + video_rows)

        img_pos = torch.cat([torch.arange(cond_sl.start, cond_sl.stop), torch.arange(video_sl.start, video_sl.stop)])
        audio_pos = torch.arange(audio_sl.start, audio_sl.stop)

        g = torch.zeros(seq_len, 3, dtype=torch.float64)
        g[text_sl, 0] = torch.arange(text_len, dtype=torch.float64)

        sqrt_area = np.sqrt(latent_h * latent_w)
        frame, w_grid = self._frame_grid(latent_h, latent_w, sqrt_area)

        temporal_span = self._temporal_position_span(latent_t)
        for i, idx in enumerate(keyframe_indices):
            sl = slice(i * frame_rows, (i + 1) * frame_rows)
            if idx == 0:
                cond_t = float(text_len)
            else:  # idx == -1
                cond_t = float(text_len) + temporal_span - self._FRAME_RESCALE
            cond_g = torch.empty(frame_rows, 3, dtype=torch.float64)
            cond_g[:, 0] = cond_t
            cond_g[:, 1:] = frame
            g[cond_sl.start + sl.start: cond_sl.start + sl.stop] = cond_g

        g[video_sl] = self._video_grid(latent_t, frame, float(text_len))
        g[audio_sl, 0] = (float(text_len) + torch.arange(audio_t, dtype=torch.float64)).repeat(audio_channel)
        g[audio_sl, 2] = self._audio_w_axis(w_grid, audio_t, audio_rows)

        token_tags = torch.full((seq_len,), -1, dtype=torch.long)
        token_tags[text_sl] = 1
        token_tags[audio_sl] = 2
        token_tags[img_pos] = 0

        return {
            "img_pos": img_pos, "audio_pos": audio_pos, "text_pos": torch.arange(0, text_len),
            "img_position_ids": g[None], "token_tags": token_tags,
            "cu_seqlens": torch.tensor([0, used, seq_len], dtype=torch.int32), "seq_len": seq_len,
        }


def video_latent_count(num_frames):
    """Latents of a ``17n + 5`` frame clip; other lengths are rejected rather than padded."""
    num_frames = int(num_frames)
    clips, rest = divmod(num_frames - 5, VIDEO_CLIP_FRAMES)
    if num_frames < 5 or rest:
        raise ValueError("H3 video clips need 17n + 5 frames (5, 22, 39, 56, 73, ...)")
    return VIDEO_LATENTS_PER_CLIP * clips + 2


def latent_frame_groups(num_frames):
    """The (first, last) clip frame covered by every target latent, in latent order."""
    groups = []
    for index in range(video_latent_count(num_frames)):
        clip, slot = divmod(index, VIDEO_LATENTS_PER_CLIP)
        start = VIDEO_CLIP_FRAMES * clip
        groups.append((start, start) if slot == 0 else (start + 4 * slot - 3, start + 4 * slot))
    return groups


def latent_camera_frames(num_frames, which="first"):
    if which not in ("first", "last"):
        raise ValueError("A latent's camera is its group's first or last frame")
    return [first if which == "first" else last for first, last in latent_frame_groups(num_frames)]


def latent_slot_frames(num_frames, slots):
    if type(slots) is not int or slots < 1:
        raise ValueError("Frame slots must be a positive integer")
    return [[first + slot * (last - first + 1) // slots for slot in range(slots)]
            for first, last in latent_frame_groups(num_frames)]


def latent_slot_cameras(c2w, intrinsics, num_context, num_frames, slots):
    c2w, intrinsics = torch.as_tensor(c2w), torch.as_tensor(intrinsics)
    if len(c2w) != num_context + num_frames or len(intrinsics) != len(c2w):
        raise ValueError("Cameras must describe M context frames followed by every target frame")
    index = torch.tensor([[view] * slots for view in range(num_context)]
                         + [[num_context + frame for frame in frames]
                            for frames in latent_slot_frames(num_frames, slots)])
    return c2w[index], intrinsics[index]


def frame_slot_cameras(c2w, intrinsics, num_context, num_frames, slots):
    if slots == 1:
        return {}
    slot_c2w, slot_intrinsics = latent_slot_cameras(c2w, intrinsics, num_context, num_frames, slots)
    return dict(slot_c2w=slot_c2w, slot_intrinsics=slot_intrinsics)


def four_frame_views(num_context, num_frames):
    return [num_context + t for t, (first, last) in enumerate(latent_frame_groups(num_frames)) if last > first]


def register_single_views(num_context, num_frames):
    four = set(four_frame_views(num_context, num_frames))
    return [view for view in range(num_context + video_latent_count(num_frames)) if view not in four]


def latent_cameras(c2w, intrinsics, num_context, num_frames, which="first"):
    c2w, intrinsics = torch.as_tensor(c2w), torch.as_tensor(intrinsics)
    if len(c2w) != num_context + num_frames or len(intrinsics) != len(c2w):
        raise ValueError("Cameras must describe M context frames followed by every target frame")
    index = torch.tensor([*range(num_context), *(num_context + f for f in latent_camera_frames(num_frames, which))])
    return c2w[index], intrinsics[index]


def frame_query_matrices(c2w, intrinsics, num_context, num_frames, height, width, reference_view, prope, *, pool,
                         normalization, near_depth, depth_factor, grid=0, latent_camera_frame="first",
                         singles=False):
    latent_c2w, latent_k = latent_cameras(c2w, intrinsics, num_context, num_frames, latent_camera_frame)
    slot_c2w, slot_k = latent_slot_cameras(c2w, intrinsics, num_context, num_frames, 4)
    matrices = ray_view_matrices(latent_c2w, latent_k, height, width, token_size=2 * NVS_DOWNSAMPLE * pool,
                                 grid=(grid, grid) if grid else None,
                                 reference_view=reference_view, config=prope, slot_c2w=slot_c2w,
                                 slot_intrinsics=slot_k, normalization=normalization, num_context=num_context,
                                 near_depth=near_depth, depth_factor=depth_factor)   # [V, cells, 4, 2, 4, 4]
    four = four_frame_views(num_context, num_frames)
    out = matrices[four].permute(0, 2, 1, 3, 4, 5).flatten(0, 1)
    if singles:
        out = torch.cat((out, matrices[register_single_views(num_context, num_frames)][:, :, 0]))
    return out.contiguous()


def _quaternion(rotation):
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def _rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, t):
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


def interpolate_trajectory(key_c2w, key_frames, num_frames):
    """A ``[num_frames, 4, 4]`` camera path through ``key_c2w`` placed at clip frames ``key_frames``."""
    poses = np.asarray(key_c2w, dtype=np.float64)
    keys = np.asarray(key_frames, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) != len(keys) or not len(keys):
        raise ValueError("Need one 4x4 camera-to-world pose per key frame")
    if np.any(np.diff(keys) <= 0):
        raise ValueError("Key frames must be strictly increasing")
    quaternions = [_quaternion(pose[:3, :3]) for pose in poses]
    out = np.tile(np.eye(4), (num_frames, 1, 1))
    for frame in range(num_frames):
        if len(keys) == 1 or frame <= keys[0]:
            i, t = 0, 0.
        elif frame >= keys[-1]:
            i, t = len(keys) - 2, 1.
        else:
            i = int(np.searchsorted(keys, frame, side="right")) - 1
            t = (frame - keys[i]) / (keys[i + 1] - keys[i])
        j = min(i + 1, len(keys) - 1)
        out[frame, :3, :3] = _rotation(_slerp(quaternions[i], quaternions[j], t))
        out[frame, :3, 3] = (1 - t) * poses[i, :3, 3] + t * poses[j, :3, 3]
    return out


def build_video_packed(num_context, latent_t, latent_h, latent_w, text_len, device, context_time="first"):
    """Native FL2VA packing with every context as a keyframe anchor; no audio rows (upstream ``build_video_packed``
    without camera or frame tokens)."""
    if num_context < 1 or latent_t < 1 or type(text_len) is not int or text_len < 1:
        raise ValueError("Need context frames, target latents and text tokens")
    if min(latent_h, latent_w) < 1 or latent_h % 2 or latent_w % 2:
        raise ValueError("Need an even latent spatial grid")
    if context_time not in VIDEO_CONTEXT_TIMES:
        raise ValueError(f"context_time must be one of {VIDEO_CONTEXT_TIMES}")
    builder = FL2VAPackedBuilder()
    packed = builder._build_packed_fl2va(text_len, latent_t, latent_h, latent_w, 0, [0] * num_context)
    rows = (latent_h // 2) * (latent_w // 2)
    if context_time == "keyframe":
        stride = VIDEO_LATENTS_PER_CLIP
        grid = builder._video_t_grid(stride * num_context + latent_t, float(text_len))
        times = torch.cat((grid[:stride * num_context:stride], grid[stride * num_context:]))
        packed["img_position_ids"][0, packed["img_pos"], 0] = times.repeat_interleave(rows)
    frames = torch.tensor([1] * num_context + [builder._FRAME_PER_TOKEN[k % builder._T_GROUP] for k in range(latent_t)],
                          dtype=torch.float64)
    width = max(builder._FRAME_PER_TOKEN)
    steps = torch.minimum(torch.arange(width, dtype=torch.float64), frames[:, None] - 1) * builder._FRAME_RESCALE
    start = packed["img_position_ids"][0, packed["img_pos"], 0].view(num_context + latent_t, rows)
    frame_times = (start[:, :, None] + steps[:, None]).reshape(-1, width)
    packed["max_seqlen"] = int(packed["cu_seqlens"][1])
    packed["four_frame_latents"] = tuple(num_context + index for index in range(latent_t)
                                         if index % VIDEO_LATENTS_PER_CLIP)
    packed["img_frame_times"] = frame_times
    return builder._to_device(packed, device)
