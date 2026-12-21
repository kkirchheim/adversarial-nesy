#!/usr/bin/env python3
"""Recover each batch-1 crop's box in its raw photo and write ``<campaign>/crop_boxes.csv``.

Run after ``recrop_flagged.py`` (see ``physical/README.md``). The crop stages saved the native-resolution crop
only as a JPEG (``*_full.jpg``) and never recorded where it came from. This finds the box
again so the crop can be re-cut losslessly from the raw photo (``physical/build_dataset.py``
writes it as PNG).

The box is located by least-squares matching of the ``_full.jpg`` (whose size is the box size)
against the raw photo, then **proven**: the 64x64 model input is regenerated from the raw
photo at that box exactly as ``crop_and_save`` made it (``cv2.INTER_AREA``) and must equal the
existing PNG pixel for pixel. A box that does not reproduce its PNG within +-3 px is an error.

Run: ``python -m physical.attack.record_crop_boxes`` from ``code/`` (needs only cv2 + numpy).
"""

from __future__ import annotations

import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import paths

RESULTS = paths.physical_results()
V3, B1 = paths.v3_photos(), paths.batch1_photos()
CROP_SIZE = 64
COARSE = 0.125
WINDOW = 24   # full-resolution search margin around the coarse hit
JITTER = 3    # exhaustive +-px check if the least-squares position does not reproduce
CANDIDATES = 5  # coarse peaks tried per match score


def _reproduces(raw: np.ndarray, x: int, y: int, w: int, h: int, png: np.ndarray) -> bool:
    if x < 0 or y < 0:
        return False
    crop = raw[y:y + h, x:x + w]
    if crop.shape[:2] != (h, w):
        return False
    return np.array_equal(cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA), png)


def find_box(job: tuple[str, str, str]) -> tuple[str, int, int, int, int]:
    raw_path, full_path, png_path = job
    cv2.setNumThreads(1)
    raw = cv2.imread(raw_path)
    full = cv2.imread(full_path)
    png = cv2.imread(png_path)
    h, w = full.shape[:2]

    small = cv2.resize(raw, None, fx=COARSE, fy=COARSE, interpolation=cv2.INTER_AREA)
    t = cv2.resize(full, (max(1, round(w * COARSE)), max(1, round(h * COARSE))), interpolation=cv2.INTER_AREA)
    tried = []
    for cx, cy in _coarse_candidates(small, t):
        x0, y0 = max(0, cx - WINDOW), max(0, cy - WINDOW)
        win = raw[y0:cy + h + WINDOW, x0:cx + w + WINDOW]
        if win.shape[0] < h or win.shape[1] < w:
            continue
        _, _, loc, _ = cv2.minMaxLoc(cv2.matchTemplate(win, full, cv2.TM_SQDIFF))
        x, y = x0 + loc[0], y0 + loc[1]
        tried.append((x, y))
        for dx, dy in [(0, 0)] + [(a, b) for a in range(-JITTER, JITTER + 1) for b in range(-JITTER, JITTER + 1)]:
            if _reproduces(raw, x + dx, y + dy, w, h, png):
                return Path(raw_path).name, x + dx, y + dy, w, h
    raise RuntimeError(f"{png_path}: no box within +-{JITTER}px of {tried} reproduces the 64x64 PNG")


def _coarse_candidates(small: np.ndarray, t: np.ndarray):
    """Full-resolution positions of the best coarse hits: dark, low-texture crops match many
    dark regions under plain least squares, so a normalised score's peaks are tried too."""
    seen = []
    for method, best_is_min in ((cv2.TM_SQDIFF, True), (cv2.TM_CCOEFF_NORMED, False)):
        res = cv2.matchTemplate(small, t, method)
        for _ in range(CANDIDATES):
            mn, mx, lmin, lmax = cv2.minMaxLoc(res)
            lx, ly = lmin if best_is_min else lmax
            pos = (int(lx / COARSE), int(ly / COARSE))
            if all(abs(pos[0] - a) > WINDOW or abs(pos[1] - b) > WINDOW for a, b in seen):
                seen.append(pos)
                yield pos
            # suppress this peak and its neighbourhood
            r = max(2, min(t.shape[:2]) // 2)
            res[max(0, ly - r):ly + r + 1, max(0, lx - r):lx + r + 1] = np.inf if best_is_min else -np.inf


def main() -> None:
    for campaign in (V3, B1):
        rows = list(csv.DictReader(open(campaign / "labels_grouped.csv")))
        jobs = []
        for r in rows:
            png = campaign / r["image_path"]
            jobs.append((str(paths.raw_photos(campaign) / r["orig_photo"]), str(png.with_name(png.stem + "_full.jpg")), str(png)))
        with Pool(4) as pool:
            boxes = pool.map(find_box, jobs, chunksize=4)
        out = campaign / "crop_boxes.csv"
        with open(out, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["orig_photo", "x", "y", "w", "h"])
            wr.writerows(boxes)
        print(f"{len(boxes)} boxes, all reproducing their 64x64 PNG exactly -> {out.relative_to(RESULTS)}")


if __name__ == "__main__":
    main()
