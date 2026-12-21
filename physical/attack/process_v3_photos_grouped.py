#!/usr/bin/env python3
"""
Group-aware pipeline for the "cleaned" batch-001 photo set
(results/physical_v3_photos/raw/batch-001-clean/*.JPG, 430 files).

This exploits the shot protocol: each sign was photographed 5x at decreasing
distance, so sorting filenames by frame number and chunking into groups of 5
recovers 86 (class, kind) groups (43 classes x clean/adversarial); 430 photos are
chunked into groups of 5.

Only the closest (last, index 4) photo per group is OCR'd to identify the
group's idx+kind -- confirmed to read essentially perfectly since the sign
fills most of the frame there. That identification is then propagated to all
5 photos in the group.

For the 4 farther photos (index 0-3), the global whole-frame detector fails
(picks up ceiling fixtures etc. -- the sign is a few hundred px in an
8688x5792 frame). But the camera returns to ~the same standoff position for
each step of the 5-shot sequence across the whole shoot, so a small per-index
calibrated ROI + detection recovers most of them automatically. Any crop
that still fails is simply skipped (only the identification step needs a
manual fallback, not every distance).

The 6 groups whose closest-photo caption OCR could not read were identified by
eye and are listed in MANUAL_GROUPS; they are cropped the same way after the OCR'd
groups, so their rows follow the automatic ones in labels_grouped.csv. Any other
group the OCR fails on is listed in the printed summary for manual identification.

Do not re-run this against the live tree: recrop_flagged.py later replaced crops in
place, and a re-run overwrites them.

Requires the isolated `photo_ocr` conda env. Run:
  conda run -n photo_ocr python -m physical.attack.process_v3_photos_grouped
"""

import csv
from collections import Counter

import cv2

from physical.attack.process_v3_photos import (
    MANIFEST_PATH,
    crop_group,
    detect_sign_bbox,
    get_picked_samples,
    ocr_caption,
    parse_caption,
    photo_groups,
    print_crop_success,
    print_unmatched,
    resolve_idx,
    slugify,
)

import paths  # noqa: E402
CAMPAIGN = paths.v3_photos()
BATCH_DIR = paths.raw_photos(CAMPAIGN)
OUT_DIR = CAMPAIGN / "cropped_grouped"
LABELS_PATH = CAMPAIGN / "labels_grouped.csv"
REVIEW_DIR = CAMPAIGN / "review_grouped"

# Calibrated per-shot-index (0=farthest .. 3, closest=4 uses the default
# whole-frame ROI/scale from process_v3_photos.detect_sign_bbox) search
# regions, derived empirically. Generous margin around the observed min/max bbox
# extents.
CALIBRATED_ROIS = {
    0: ((0.34, 0.56, 0.39, 0.60), 0.4),
    1: ((0.36, 0.58, 0.40, 0.62), 0.4),
    2: ((0.37, 0.59, 0.36, 0.61), 0.4),
    3: ((0.36, 0.60, 0.32, 0.68), 0.4),
}

# group index -> (source_dataset_index, kind) for the groups whose closest-photo OCR
# failed (garbled captions), identified manually by reading a high-res crop of the
# caption region (or the sign itself for group 069, whose caption OCR crop was
# garbled but legible on the full raw photo).
MANUAL_GROUPS = {
    4: ("3212", "clean"),      # 2 speed limit 50
    14: ("3941", "clean"),     # 7 speed limit 100
    16: ("6557", "clean"),     # 8 speed limit 120
    20: ("10597", "clean"),    # 10 no overtaking (trucks)
    26: ("5867", "clean"),     # 13 give way
    69: ("11172", "adversarial"),  # 34 go left
}


def shot_bbox(i, gray):
    if i == 4:
        return detect_sign_bbox(gray)
    roi_frac, scale = CALIBRATED_ROIS[i]
    return detect_sign_bbox(gray, roi_frac=roi_frac, scale=scale)


def main():
    with open(MANIFEST_PATH, newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    picked_rows = get_picked_samples(manifest_rows)
    by_idx = {r["source_dataset_index"]: r for r in picked_rows}
    known_idx_set = set(by_idx.keys())

    groups = photo_groups(BATCH_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    labels_rows = []
    unmatched_groups = []
    shot_ok = Counter()

    def crop(gi, row, kind):
        class_dir = OUT_DIR / f"{int(row['source_class']):02d}_{slugify(row['source_class_name'])}"
        sample_dir = class_dir / f"idx{row['source_dataset_index']}_tgt{row['target_class']}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        done = crop_group(groups[gi], sample_dir, kind, shot_bbox)
        for i, path, out_name in done:
            shot_ok[i] += 1
            labels_rows.append({
                "image_path": str((sample_dir / out_name).relative_to(OUT_DIR.parent)),
                "class_id": row["source_class"],
                "class_name": row["source_class_name"],
                "source_dataset_index": row["source_dataset_index"],
                "target_class": row["target_class"],
                "target_class_name": row["target_class_name"],
                "pairing_type": row["pairing_type"],
                "kind": kind,
                "batch": "batch-001",
                "shot_index": i,
                "orig_photo": path.name,
            })
        return len(done)

    for gi, group in enumerate(groups):
        closest_path = group[4]
        img_closest = cv2.imread(str(closest_path))
        gray_closest = cv2.cvtColor(img_closest, cv2.COLOR_BGR2GRAY)

        bbox_closest = detect_sign_bbox(gray_closest)
        idx = None
        kind = None
        if bbox_closest is not None:
            text = ocr_caption(gray_closest, bbox_closest)
            parsed = parse_caption(text)
            idx = resolve_idx(parsed["idx"], known_idx_set)
            kind = parsed["kind"]

        if idx is None or idx not in by_idx or kind is None:
            unmatched_groups.append((gi, group, bbox_closest))
            small = cv2.resize(img_closest, None, fx=0.15, fy=0.15)
            cv2.imwrite(str(REVIEW_DIR / f"group{gi:03d}_{closest_path.stem}.jpg"), small)
        else:
            if gi in MANUAL_GROUPS:
                raise SystemExit(f"group {gi} was identified by OCR but is also in MANUAL_GROUPS")
            crop(gi, by_idx[idx], kind)

        if (gi + 1) % 10 == 0 or gi + 1 == len(groups):
            print(f"  [{gi + 1}/{len(groups)}] identified={len(groups) - len(unmatched_groups)} "
                  f"unmatched={len(unmatched_groups)}")

    print(f"\nCropping the {len(MANUAL_GROUPS)} manually identified groups:")
    for gi, (idx, kind) in MANUAL_GROUPS.items():
        row = by_idx[idx]
        n_ok = crop(gi, row, kind)
        print(f"  group {gi}: class={row['source_class']} {row['source_class_name']} idx={idx} kind={kind} "
              f"-> {n_ok}/5 cropped")

    with open(LABELS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels_rows[0].keys()))
        writer.writeheader()
        writer.writerows(labels_rows)

    n_auto = len(groups) - len(unmatched_groups)
    print(f"\nDone. {n_auto}/{len(groups)} groups identified via closest-photo OCR, "
          f"{len(MANUAL_GROUPS)} by hand.")
    print(f"Wrote {len(labels_rows)} cropped images to {OUT_DIR}")
    print(f"Wrote {LABELS_PATH}")

    print_crop_success(shot_ok, n_auto + len(MANUAL_GROUPS))
    print_unmatched([u for u in unmatched_groups if u[0] not in MANUAL_GROUPS])


if __name__ == "__main__":
    main()
