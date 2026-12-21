#!/usr/bin/env python3
"""Re-crop the batch-1 photos whose automatic crop was visually confirmed wrong.

Run after ``process_v3_photos_grouped.py`` and
``process_batch1_print_export_photos.py``; see ``physical/README.md``. Those use
``detect_sign_bbox``, which is right on 995 of the 1015 photos. The 20 below were found wrong
by visual review of the dataset:

* the farthest shot (shot 0) of six batch1_print_export pages, where the detector's ROI also
  covers a dark jacket on a chair and picks that;
* source 11172 (class 34, go left) in all four attacks: the print is pale, its edge is faint,
  and a dark detail inside the sign wins.

Each is re-located with ``locate_print`` (template match against the digital image that was
printed) and written in place, under the same filenames, so ``labels_grouped.csv`` is
unchanged. The superseded crops are copied to ``<campaign>/cropped_grouped_superseded/`` with
their relative paths.

Run: ``python -m physical.attack.recrop_flagged`` from the repository root (adv-nesy env: cv2 + torch).
Re-running is safe: it re-crops from the raw photo and never overwrites a superseded copy.
"""

from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

import paths
from physical.attack.build_batch1_manifest import ARM_CONFIG
from physical.attack.locate_print import locate_print

RESULTS = paths.physical_results()
V3, B1 = paths.v3_photos(), paths.batch1_photos()

# Photos whose automatic crop was wrong on visual review. Keyed by the camera's file stem.
FLAGGED = [
    "0E8A1315",  # clean class 34 src Test/11172.png shot 1
    "0E8A1316",  # clean class 34 src Test/11172.png shot 2
    "0E8A1317",  # clean class 34 src Test/11172.png shot 3
    "0E8A1320",  # graphite class 34 src Test/11172.png shot 0
    "0E8A1321",  # graphite class 34 src Test/11172.png shot 1
    "0E8A1322",  # graphite class 34 src Test/11172.png shot 2
    "0E8A1323",  # graphite class 34 src Test/11172.png shot 3
    "0E8A1324",  # graphite class 34 src Test/11172.png shot 4
    "0E8A1521",  # concept_inconsistency class 21 src Test/07910.png shot 0
    "0E8A1570",  # concept_inconsistency class 30 src Test/00114.png shot 3 (top cut off)
    "0E8A1526",  # concept_inconsistency class 22 src Test/09288.png shot 0
    "0E8A1590",  # concept_inconsistency class 34 src Test/11172.png shot 3
    "0E8A1591",  # concept_inconsistency class 34 src Test/11172.png shot 4
    "0E8A1650",  # targeted_evasion class 3 src Test/05984.png shot 0
    "0E8A1685",  # targeted_evasion class 10 src Test/10597.png shot 0
    "0E8A1808",  # targeted_evasion class 34 src Test/11172.png shot 3
    "0E8A1809",  # targeted_evasion class 34 src Test/11172.png shot 4
    "0E8A1872",  # untargeted_evasion class 5 src 176 shot 0
    "0E8A1957",  # untargeted_evasion class 21 src 706 shot 0
    "0E8A1972",  # untargeted_evasion class 26 src 1397 shot 0
]

# Below this score the template match is not trusted.
MIN_SCORE = 0.74
# As process_v3_photos.CROP_SIZE. That module's crop_and_save is not reused: it trims 2% per
# side of detect_sign_bbox's contour box (which runs ~4% larger than the print), whereas the
# template box is the print itself.
CROP_SIZE = 64


def save_crop(photo: np.ndarray, box: tuple[float, float, float, float], png: Path) -> None:
    """Write the 64x64 PNG and the native-resolution ``_full.jpg``, as crop_and_save does."""
    x, y, w, h = (int(round(v)) for v in box)
    crop = photo[y:y + h, x:x + w]
    assert crop.size, (png, box)
    cv2.imwrite(str(png), cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(png.with_name(png.stem + "_full.jpg")), crop)


def digital_image(campaign: Path, row: dict) -> np.ndarray:
    """The 64x64 digital image that was printed on this page, as BGR uint8."""
    src = row["source_dataset_index"]
    if campaign == V3:
        for d in csv.DictReader(open(RESULTS / "physical_v3_digital" / "manifest.csv")):
            if d["source_dataset_index"] == src:
                rel = d["input_path"] if row["kind"] == "clean" else d["output_path"]
                return cv2.imread(str(RESULTS / "physical_v3_digital" / rel))
        raise KeyError(src)
    raw_dir = ARM_CONFIG[row["arm"]]["shard_dir"] / "raw"
    files = [p for p in raw_dir.glob(f"row*_idx{src}*.pt") if re.search(rf"_idx{src}(_|\.pt$)", p.name)]
    assert len(files) == 1, (row["arm"], src, files)
    x = np.asarray(torch.load(files[0], weights_only=False)["x_adv"])[0].transpose(1, 2, 0)
    return cv2.cvtColor((x * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def main() -> None:
    todo = set(FLAGGED)
    for campaign in (V3, B1):
        crops = campaign / "cropped_grouped"
        retired = campaign / "cropped_grouped_superseded"
        for row in csv.DictReader(open(campaign / "labels_grouped.csv")):
            stem = Path(row["orig_photo"]).stem
            if stem not in todo:
                continue
            todo.remove(stem)
            png = campaign / row["image_path"]
            jpg = png.with_name(png.stem + "_full.jpg")
            for f in (png, jpg):
                dst = retired / f.relative_to(crops)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)

            photo = cv2.imread(str(paths.raw_photos(campaign) / row["orig_photo"]))
            score, (x, y, w, h) = locate_print(photo, digital_image(campaign, row))
            if score < MIN_SCORE:
                raise SystemExit(f"{stem}: template match {score:.3f} < {MIN_SCORE}; crop left unchanged")
            save_crop(photo, (x, y, w, h), png)
            print(f"{stem}  score={score:.3f}  box=({x:.0f},{y:.0f}) {w:.0f}px  -> {png.relative_to(RESULTS)}")
    assert not todo, f"flagged photos not in any labels_grouped.csv: {sorted(todo)}"


if __name__ == "__main__":
    main()
