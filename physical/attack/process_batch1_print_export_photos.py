#!/usr/bin/env python3
"""Group / OCR-identify / crop the `batch1_print_export` recapture photos.

Same grouped-shot strategy as `process_v3_photos_grouped.py` (5 shots per sign, decreasing
distance, OCR only the closest shot and propagate the identity to all 5) -- but this batch's
printed pages carry a 4-line caption across three attack-family arms, and critically **idx alone
does not identify a page**: concept_inconsistency and detection_evasion attack the same (idx,
tgt) GTSRB pairs with different objectives, so identity is always (arm, idx), read from the OCR'd
"(idx NNN)" and "ARM: ..." lines together. See `build_batch1_manifest.py`'s docstring for the
caption format.

Bbox detection ROI for the 4 farther shots is one constant, because a single far-shot ROI
is only valid at one camera standoff.

The 10 groups whose closest-shot caption OCR could not read were identified by eye and are
listed in MANUAL_GROUPS -- either the caption was too garbled for pytesseract, or (groups 034
and 077) the whole-frame `detect_sign_bbox` picked the wrong region entirely on that closest
shot, a small unrelated patch instead of the printed page. All 10 were identified by reading
a high-res caption crop directly, cross-checked against manifest.csv. They are cropped after
the OCR'd groups, so their rows follow the automatic ones in labels_grouped.csv.

Do not re-run this against the live tree: recrop_flagged.py later replaced crops in place,
and a re-run overwrites them.

Requires the isolated `photo_ocr` conda env (opencv + pytesseract) -- see
`code/physical/README.md`'s gotchas: never install tesseract into the main project env.

Run:
  python -m physical.attack.build_batch1_manifest                      # once, any env
  conda run -n photo_ocr python -m physical.attack.process_batch1_print_export_photos
"""

import csv
import difflib
import re
from collections import Counter

import cv2

from physical.attack.build_batch1_manifest import ARM_CONFIG
from physical.attack.process_v3_photos import (
    crop_group,
    detect_sign_bbox,
    ocr_caption,
    photo_groups,
    print_crop_success,
    print_unmatched,
)

import paths  # noqa: E402

EXPORT_DIR = paths.batch1_photos()
RAW_DIR = paths.raw_photos(EXPORT_DIR)
MANIFEST_PATH = EXPORT_DIR / "manifest.csv"
OUT_DIR = EXPORT_DIR / "cropped_grouped"
LABELS_PATH = EXPORT_DIR / "labels_grouped.csv"
REVIEW_DIR = EXPORT_DIR / "review_grouped"

# A single ROI for all far shots (see module docstring): the camera stands at one fixed
# position for every sign.
FAR_SHOT_ROI = (0.35, 0.62, 0.38, 0.72)
FAR_SHOT_SCALE = 0.3

CAPTION_HEIGHT_FRAC = 0.55  # below the sign bbox; fits all 4 caption lines with margin to spare

PAREN_RE = re.compile(r"\(([^)]*)\)")
ARM_LINE_RE = re.compile(r"ARM:?\s*(.+?)\s*kb", re.IGNORECASE)

# distinguishing OCR-robust tokens per arm, checked before falling back to fuzzy matching
ARM_TOKENS = {
    "concept_inconsistency": ("concept",),
    "detection_evasion": ("logicood", "adaptive"),
    "untargeted_evasion": ("lisa", "untargeted"),
}


# group index -> (arm, source_dataset_index), for the groups the OCR could not identify
MANUAL_GROUPS = {
    16: ("concept_inconsistency", "11770"),  # 16 no trucks
    28: ("concept_inconsistency", "1579"),   # 28 school crossing
    34: ("concept_inconsistency", "11172"),  # 34 go left
    52: ("detection_evasion", "7131"),       # 9 no overtaking
    54: ("detection_evasion", "643"),        # 11 priority at next intersection
    64: ("detection_evasion", "7910"),       # 21 bend
    66: ("detection_evasion", "6644"),       # 23 slippery road
    67: ("detection_evasion", "151"),        # 24 road narrows
    77: ("detection_evasion", "11172"),      # 34 go left
    92: ("untargeted_evasion", "1827"),      # 7 speedLimit15
}

# Groups 034 and 077: default `detect_sign_bbox()` on the closest shot found the wrong (small,
# off-target) region -- fall back to the same calibrated far-shot ROI used for shots 0-3, which
# is centered on the sign and wide enough to still catch it on the closest shot too.
BAD_DEFAULT_BBOX_GROUPS = {34, 77}


def shot_bbox(gi, i, gray):
    if i == 4 and gi not in BAD_DEFAULT_BBOX_GROUPS:
        return detect_sign_bbox(gray)
    return detect_sign_bbox(gray, roi_frac=FAR_SHOT_ROI, scale=FAR_SHOT_SCALE)


def resolve_arm(text):
    tl = text.lower()
    for prefix, tokens in ARM_TOKENS.items():
        if any(tok in tl for tok in tokens):
            return prefix

    # Fall back to fuzzy-matching the whole "ARM: ... kb" span against the 3 known caption
    # strings. OCR frequently drops/spaces-out the underscores that separate words (observed:
    # "concept_inconsistency" -> "concepl Inconslstency"), so strip whitespace/underscores from
    # both sides before comparing.
    m = ARM_LINE_RE.search(text)
    if not m:
        return None
    candidate = re.sub(r"[\s_]+", "", m.group(1).lower())
    targets = {p: re.sub(r"[\s_]+", "", cfg["caption"].lower()) for p, cfg in ARM_CONFIG.items()}
    matches = difflib.get_close_matches(candidate, list(targets.values()), n=1, cutoff=0.5)
    if not matches:
        return None
    for prefix, val in targets.items():
        if val == matches[0]:
            return prefix
    return None


def resolve_idx(text, known_idx_set):
    # The digits of "idx" survive OCR far better than the word "idx" itself (observed: "idx"
    # mangled to "Wdx", "ldx", "idx%", etc.) -- so, like v3's parse_caption, don't key on the
    # literal word at all. The idx is always the sole digit-bearing parenthetical in the
    # caption; concatenate every digit found inside it (not just the longest contiguous run) to
    # survive OCR inserting a stray space/period mid-number (observed: "3163" -> "316.3").
    for content in PAREN_RE.findall(text):
        digits = re.sub(r"\D", "", content)
        if not digits:
            continue
        if digits in known_idx_set:
            return digits
        matches = difflib.get_close_matches(digits, known_idx_set, n=1, cutoff=0.6)
        if matches:
            return matches[0]
    return None


def main():
    with open(MANIFEST_PATH, newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    known = {(r["arm"], r["source_dataset_index"]): r for r in manifest_rows}
    known_idx_by_arm = {}
    for arm, idx in known:
        known_idx_by_arm.setdefault(arm, set()).add(idx)

    groups = photo_groups(RAW_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    labels_rows = []
    unmatched_groups = []
    shot_ok = Counter()

    def crop(gi, arm, idx):
        row = known[(arm, idx)]
        class_dir = OUT_DIR / arm / f"{int(row['class_id']):02d}_{row['class_name']}"
        sample_dir = class_dir / f"idx{idx}_tgt{row['target_class']}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        done = crop_group(groups[gi], sample_dir, "adversarial", lambda i, gray: shot_bbox(gi, i, gray))
        for i, path, out_name in done:
            shot_ok[i] += 1
            labels_rows.append({
                "image_path": str((sample_dir / out_name).relative_to(OUT_DIR.parent)),
                "arm": arm,
                "class_id": row["class_id"],
                "class_name": row["class_name"],
                "source_dataset_index": idx,
                "target_class": row["target_class"],
                "pairing_type": row["pairing_type"],
                "kind": "adversarial",
                "batch": "batch1_print_export",
                "shot_index": i,
                "orig_photo": path.name,
            })
        return len(done)

    for gi, group in enumerate(groups):
        closest_path = group[4]
        img_closest = cv2.imread(str(closest_path))
        gray_closest = cv2.cvtColor(img_closest, cv2.COLOR_BGR2GRAY)

        bbox_closest = detect_sign_bbox(gray_closest)
        arm = idx = None
        if bbox_closest is not None:
            text = ocr_caption(gray_closest, bbox_closest, height_frac=CAPTION_HEIGHT_FRAC, upscale=2.0)
            arm = resolve_arm(text)
            if arm is not None:
                idx = resolve_idx(text, known_idx_by_arm.get(arm, set()))

        if arm is None or idx is None or (arm, idx) not in known:
            unmatched_groups.append((gi, group, bbox_closest))
            small = cv2.resize(img_closest, None, fx=0.15, fy=0.15)
            cv2.imwrite(str(REVIEW_DIR / f"group{gi:03d}_{closest_path.stem}.jpg"), small)
        else:
            if gi in MANUAL_GROUPS:
                raise SystemExit(f"group {gi} was identified by OCR but is also in MANUAL_GROUPS")
            crop(gi, arm, idx)

        if (gi + 1) % 10 == 0 or gi + 1 == len(groups):
            print(f"  [{gi + 1}/{len(groups)}] identified={len(groups) - len(unmatched_groups)} "
                  f"unmatched={len(unmatched_groups)}")

    print(f"\nCropping the {len(MANUAL_GROUPS)} manually identified groups:")
    for gi, (arm, idx) in MANUAL_GROUPS.items():
        row = known[(arm, idx)]
        n_ok = crop(gi, arm, idx)
        print(f"  group {gi}: arm={arm} class={row['class_id']} {row['class_name']} idx={idx} "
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

    identified_keys = {
        (r["arm"], r["source_dataset_index"]) for r in labels_rows
    }
    print(f"\nCoverage vs. the {len(known)} printed pages, by arm:")
    for arm in sorted({r["arm"] for r in manifest_rows}):
        arm_known = {k for k in known if k[0] == arm}
        arm_have = arm_known & identified_keys
        print(f"  {arm}: {len(arm_have)}/{len(arm_known)}")

    print_unmatched([u for u in unmatched_groups if u[0] not in MANUAL_GROUPS])


if __name__ == "__main__":
    main()
