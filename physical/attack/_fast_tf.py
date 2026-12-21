"""Cached, grouped reimplementation of ART's ``transform_wb``.

ART recomputes, for every transform and every optimisation step, things that
depend only on the transform's *parameters*: the 3x3 perspective matrix (built
on the CPU with cv2, then copied to the GPU) and the Gaussian blur kernel (a
freshly constructed ``nn.Conv2d`` moved to the GPU).  With 100 transforms and
hundreds of steps per image that dominates runtime.

This module precomputes all of it once per attack and then applies the pipeline
in groups, which is what makes the attack tractable.  It is a faithful port, not
a redesign: it is meant to match ART's own ``transform_wb`` output.

The pipeline, mirroring art/attacks/evasion/graphite/utils.py::transform_wb:
    clamp -> (optional blur, composited through the mask) -> perspective warp
    -> gamma -> resize to net_size -> clamp -> rescale to [clip_min, clip_max]
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from art.attacks.evasion.graphite.utils import _get_perspective_transform, dist2pixels
from kornia.enhance import adjust_gamma
from kornia.geometry.transform import resize, warp_perspective


def _blur_weight(blur: int, channels: int, dtype, device):
    """ART's blur kernel, built exactly as transform_wb builds it."""
    import cv2

    kernel = np.zeros((blur * 2 - 1, blur * 2 - 1))
    kernel[blur - 1, blur - 1] = 1
    kernel = cv2.GaussianBlur(kernel, (blur, blur), 0).astype(float)
    kernel = kernel[blur // 2 : blur // 2 + blur, blur // 2 : blur // 2 + blur]
    kernel = kernel[np.newaxis, :, :]
    kernel = np.repeat(kernel[np.newaxis, :, :, :], channels, axis=0)
    return torch.from_numpy(kernel).to(device=device, dtype=dtype)


class FastTransforms:
    """Precomputed transform bank for one (image size, net size, xform list)."""

    def __init__(self, xforms, net_size, height, width, channels, device, dtype,
                 clip_min=0.0, clip_max=1.0, pts=None):
        self.net_size = net_size
        self.clip_min, self.clip_max = clip_min, clip_max
        self.device, self.dtype = device, dtype

        self.blurs, self.gammas, mats, dsizes = [], [], [], []
        for angle, dist, gamma, blur, crop_percent, crop_off_x, crop_off_y, obj_width, focal in xforms:
            d_px = dist2pixels(dist, height, obj_width)
            f_px = dist2pixels(focal, height, obj_width)
            mat, crop_x, crop_y = _get_perspective_transform(
                angle, width, height, f_px, d_px, crop_percent, crop_off_x, crop_off_y, pts
            )
            mats.append(torch.from_numpy(mat).float())
            dsizes.append((int(crop_y), int(crop_x)))
            self.blurs.append(int(blur))
            self.gammas.append(float(gamma))

        self.mats = torch.stack(mats).to(device)
        self.dsizes = dsizes
        self.gamma_t = torch.tensor(self.gammas, device=device, dtype=dtype)

        # Distinct blur kernels, built once.
        self.blur_w = {
            b: _blur_weight(b, channels, dtype, device) for b in sorted(set(self.blurs)) if b != 0
        }
        self.channels = channels

        # Group transform indices by warp output size so each group is one call.
        self.groups: dict[tuple[int, int], list[int]] = {}
        for i, ds in enumerate(dsizes):
            self.groups.setdefault(ds, []).append(i)

    def _bases(self, x, x_adv, mask):
        """The pre-warp composites. Only one per distinct blur, not one per xform."""
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
        sel = mask > 0.5
        out = {0: torch.where(sel, x_adv, x)}
        for b, w in self.blur_w.items():
            pert = torch.where(sel, x_adv, torch.zeros_like(x_adv))
            out[b] = torch.where(sel, F.conv2d(pert, w, groups=self.channels, padding=b // 2), x)
        return {k: torch.clamp(v, 0.0, 1.0) for k, v in out.items()}

    def apply(self, x, x_adv, mask, idx=None):
        """Transformed batch for transform indices ``idx`` (default: all), in order."""
        idx = list(range(len(self.blurs))) if idx is None else list(idx)
        bases = self._bases(x, x_adv, mask)
        pos = {j: k for k, j in enumerate(idx)}
        pieces: list[tuple[int, torch.Tensor]] = []
        for ds, members in self.groups.items():
            sel = [i for i in members if i in pos]
            if not sel:
                continue
            batch = torch.cat([bases[self.blurs[i]] for i in sel], dim=0)
            warped = warp_perspective(batch, self.mats[sel], ds,
                                      align_corners=True, padding_mode="border")
            warped = adjust_gamma(warped, self.gamma_t[sel])
            warped = resize(warped, (self.net_size[1], self.net_size[0]), align_corners=False)
            warped = torch.clamp(warped, 0.0, 1.0) * (self.clip_max - self.clip_min) + self.clip_min
            for k, i in enumerate(sel):
                pieces.append((pos[i], warped[k : k + 1]))
        pieces.sort(key=lambda t: t[0])
        return torch.cat([t for _, t in pieces], dim=0)
