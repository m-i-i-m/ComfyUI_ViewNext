"""Pure tensor helpers the vendored ViewNeXt modules import from upstream ``diffsynth/models/minimax_h3_dit.py``.

Copied from phai-lab/ViewNext @ 15568e71 (Apache-2.0, see ../LICENSE and ../NOTICE). ``patchify_video``,
``_rotate_half`` and ``_apply_rope`` are verbatim. The two varlen attentions keep upstream's semantics (full attention
inside each ``cu_seqlens`` segment, ``softmax_scale``) but always take upstream's looped torch path; the flash /
cuDNN fast paths and their global switches are not carried over.
"""
import torch

_PATCH_T, _PATCH_H, _PATCH_W = 1, 2, 2


def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    # [1,24,T,H,W] -> [T*(H/2)*(W/2), 96]
    b, c, ft, fh, fw = (int(x) for x in latent.shape)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = latent.reshape(b, c, t, _PATCH_T, h, _PATCH_H, w, _PATCH_W)
    packed = torch.einsum("nctrhpwq->nthwcrpq", packed)
    return packed.reshape(b * t * h * w, c * _PATCH_T * _PATCH_H * _PATCH_W).contiguous()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    rot_dim = freqs.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    cos = torch.cos(freqs).to(x.dtype).unsqueeze(1)
    sin = torch.sin(freqs).to(x.dtype).unsqueeze(1)
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


def _segment(x, start, stop):
    return x[start:stop].transpose(0, 1).unsqueeze(0)


def _sdpa_varlen_attention(q, k, v, cu_seqlens, softmax_scale, max_seqlen=None):
    """Full attention within each segment of ``cu_seqlens``; q/k/v are [total_tokens, heads, head_dim]."""
    out = q.new_zeros(q.shape[0], q.shape[1], v.shape[-1])
    bounds = cu_seqlens.tolist()
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop > start:
            seg = torch.nn.functional.scaled_dot_product_attention(
                _segment(q, start, stop), _segment(k, start, stop), _segment(v, start, stop), scale=softmax_scale)
            out[start:stop] = seg.squeeze(0).transpose(0, 1)
    return out


def _sdpa_varlen_attention_qk(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, max_seqlen_q=None,
                              max_seqlen_k=None):
    """Query segment ``i`` attends to key/value segment ``i``."""
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Query and key segments must come in pairs")
    out = q.new_zeros(q.shape[0], q.shape[1], v.shape[-1])
    bq, bk = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for (start, stop), (key_start, key_stop) in zip(zip(bq[:-1], bq[1:]), zip(bk[:-1], bk[1:])):
        if stop == start:
            continue
        if key_stop == key_start:
            raise ValueError("Every query segment needs keys")
        seg = torch.nn.functional.scaled_dot_product_attention(
            _segment(q, start, stop), _segment(k, key_start, key_stop), _segment(v, key_start, key_stop),
            scale=softmax_scale)
        out[start:stop] = seg.squeeze(0).transpose(0, 1)
    return out
