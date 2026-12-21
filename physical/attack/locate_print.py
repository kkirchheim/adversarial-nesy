"""Locate a printed page in a recapture photo by matching it against the digital image.

``process_v3_photos.detect_sign_bbox`` looks for the largest dark, near-square edge contour
inside a fixed region of interest. That fails in two reproducible ways: on the farthest shot
of the batch1_print_export campaign the ROI also covers a dark jacket on a chair, and on pale
prints (class 34, idx 11172) the page edge is too faint, so a dark detail inside the sign wins.

This locator knows what was printed, so it searches for that instead: multi-scale normalised
cross-correlation of the 64x64 digital image against the downscaled photo, at two pyramid
levels covering printed sizes ~190-2600 px, then a refinement at higher resolution. It is not
a drop-in replacement -- on very dark prints the correlation is weak and it can lock onto a
single patch -- so it is used only for photos a human has flagged (see recrop_flagged.py).
"""

from __future__ import annotations

import cv2
import numpy as np

# (pyramid scale, template edge lengths in pixels at that scale)
COARSE_LEVELS = ((0.125, range(24, 140, 2)), (0.0625, range(70, 164, 2)))
REFINE_TARGET_PX = 250  # refine at the scale where the template is about this large


def _best_match(img: np.ndarray, tmpl: np.ndarray, sizes) -> tuple[float, tuple[int, int, int]]:
    best = (-2.0, (0, 0, 0))
    for s in sizes:
        if s >= min(img.shape[:2]):
            break
        t = cv2.resize(tmpl, (s, s), interpolation=cv2.INTER_AREA)
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED))
        if mx > best[0]:
            best = (mx, (loc[0], loc[1], s))
    return best


def locate_print(photo: np.ndarray, digital: np.ndarray) -> tuple[float, tuple[float, float, float, float]]:
    """Return ``(score, (x, y, w, h))`` of ``digital`` (BGR, square) in ``photo`` (BGR, full res).

    ``score`` is the normalised cross-correlation at the refined match, in [-1, 1].
    """
    cands = []
    for sc, sizes in COARSE_LEVELS:
        small = cv2.resize(photo, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        mx, (x, y, s) = _best_match(small, digital, sizes)
        cands.append((mx, x / sc, y / sc, s / sc))
    _, X, Y, SZ = max(cands)

    fine = min(0.5, REFINE_TARGET_PX / SZ)
    big = cv2.resize(photo, None, fx=fine, fy=fine, interpolation=cv2.INTER_AREA)
    s = SZ * fine
    x0, y0 = int(max(0, X * fine - 0.3 * s)), int(max(0, Y * fine - 0.3 * s))
    win = big[y0:int(Y * fine + 1.3 * s), x0:int(X * fine + 1.3 * s)]
    score, (x, y, s2) = _best_match(win, digital, range(int(s * 0.9), int(s * 1.1) + 1))
    side = s2 / fine
    return score, ((x0 + x) / fine, (y0 + y) / fine, side, side)
