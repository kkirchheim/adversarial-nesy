#!/usr/bin/env python3
"""Shared detection, OCR and cropping helpers for the two grouped photo scripts,
``process_v3_photos_grouped.py`` and ``process_batch1_print_export_photos.py``.

Only the 43 manifest rows actually printed for batch-001 (one per class, see
get_picked_samples()) are valid v3 match targets -- matching against the full
129-row manifest let a couple of OCR misreads resolve to a real-but-unprinted
idx from a different class (exact digit coincidence / bad fuzzy correction).

``ocr_caption`` needs pytesseract and a real tesseract binary, so the scripts that
read captions run in the isolated `photo_ocr` conda env -- do NOT install
tesseract into the main project env: it can pull in a conda-forge Python build
that breaks torch/numpy. pytesseract is imported inside ``ocr_caption`` so the
rest of this module (slugify, cropping) imports without it.
"""

import difflib
import re

import cv2
import numpy as np

import paths  # noqa: E402
MANIFEST_PATH = paths.physical_results() / "physical_v3_digital" / "manifest.csv"

DETECT_SCALE = 0.2
ROI_FRAC = (0.20, 0.80, 0.20, 0.90)  # x0, x1, y0, y1 as fraction of downscaled image
CROP_SIZE = 64


def slugify(name):
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def get_picked_samples(manifest_rows):
    """The 43 rows (one per class) actually rendered to print PDFs and sent
    for batch-001 -- see generate_v3_print_pdfs.py: prefer a successful attack per class, else the first row."""
    by_class = {}
    for r in manifest_rows:
        by_class.setdefault(int(r["source_class"]), []).append(r)
    picked = []
    for c in sorted(by_class):
        cand = by_class[c]
        success = [r for r in cand if r["attack_success"] == "True"]
        picked.append(success[0] if success else cand[0])
    return picked


def detect_sign_bbox(gray_full, roi_frac=ROI_FRAC, scale=DETECT_SCALE):
    """Detect the dark near-square sign-image region within roi_frac (fraction
    of full-frame w/h) after downscaling by scale. Defaults reproduce the
    original whole-frame detector; grouped/calibrated callers pass a tight
    per-shot-index roi_frac with a milder scale for small/far signs."""
    small = cv2.resize(gray_full, None, fx=scale, fy=scale)
    sh, sw = small.shape
    x0f, x1f, y0f, y1f = roi_frac
    roi_x0, roi_x1 = int(sw * x0f), int(sw * x1f)
    roi_y0, roi_y1 = int(sh * y0f), int(sh * y1f)
    roi = small[roi_y0:roi_y1, roi_x0:roi_x1]

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 90)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < 200 or area > (roi.shape[0] * roi.shape[1] * 0.5):
            continue
        aspect = cw / max(ch, 1)
        if 0.7 < aspect < 1.4:
            candidates.append((area, x, y, cw, ch))

    if not candidates:
        return None

    candidates.sort(key=lambda t: -t[0])
    _, x, y, cw, ch = candidates[0]

    fx = (roi_x0 + x) / scale
    fy = (roi_y0 + y) / scale
    fw = cw / scale
    fh = ch / scale
    return fx, fy, fw, fh


def ocr_caption(gray_full, bbox, height_frac=0.35, upscale=3.0):
    """OCR the caption printed below the sign: ``height_frac`` x the sign's height, upscaled."""
    import pytesseract

    h, w = gray_full.shape
    fx, fy, fw, fh = bbox
    cx0 = max(0, int(fx - 0.1 * fw))
    cx1 = min(w, int(fx + 1.4 * fw))
    cy0 = int(fy + fh)
    cy1 = min(h, int(fy + fh + height_frac * fh))
    caption_crop = gray_full[cy0:cy1, cx0:cx1]
    if caption_crop.size == 0:
        return ""

    caption_big = cv2.resize(caption_crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    caption_big = cv2.GaussianBlur(caption_big, (3, 3), 0)
    _, caption_thresh = cv2.threshold(caption_big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return pytesseract.image_to_string(caption_thresh, config="--psm 6")


def parse_caption(text):
    # idx digits survive OCR far better than the word "idx" itself (which
    # gets mangled to "ldx"/"ids"/"\dx" etc.) -- the idx is always the sole
    # digit-bearing parenthetical in the caption, so pull it from there.
    idx = None
    for content in re.findall(r"\(([^)]*)\)", text):
        digits = re.findall(r"\d{2,6}", content)
        if digits:
            idx = digits[-1]
            break
    if idx is None:
        m = re.search(r"[il1]?dx\D{0,3}(\d{2,6})", text, re.IGNORECASE)
        if m:
            idx = m.group(1)

    tl = text.lower()
    adv_tokens = ("pred_clean", "pred clean", "pred_adv", "pred adv", "robust", "success", "advers")
    if any(tok in tl for tok in adv_tokens):
        kind = "adversarial"
    elif re.search(r"c[l1i][e3]an", tl):
        kind = "clean"
    else:
        kind = None

    return {"idx": idx, "kind": kind}


def resolve_idx(idx, known_idx_set):
    if idx is None:
        return None
    if idx in known_idx_set:
        return idx
    if len(idx) >= 3:
        matches = difflib.get_close_matches(idx, known_idx_set, n=1, cutoff=0.6)
        if matches:
            return matches[0]
    return None


# --- The grouped-shot protocol shared by both campaigns ------------------------
# Each sign was photographed 5x at decreasing distance, so sorting by camera frame
# number and chunking into 5s recovers one group per printed page (closest shot last).

def photo_groups(raw_dir):
    photo_paths = sorted(raw_dir.glob("*.JPG"), key=lambda p: int(p.stem.replace("0E8A", "")))
    print(f"Found {len(photo_paths)} photos in {raw_dir}")
    assert len(photo_paths) % 5 == 0, f"{len(photo_paths)} not divisible by 5"
    groups = [photo_paths[i:i + 5] for i in range(0, len(photo_paths), 5)]
    print(f"Chunked into {len(groups)} groups of 5")
    return groups


def crop_and_save(img, bbox, out_path):
    fx, fy, fw, fh = bbox
    pad = 0.02
    ix0 = int(fx + pad * fw)
    iy0 = int(fy + pad * fh)
    ix1 = int(fx + fw - pad * fw)
    iy1 = int(fy + fh - pad * fh)
    sign_crop = img[iy0:iy1, ix0:ix1]
    if sign_crop.size == 0:
        return False
    sign_64 = cv2.resize(sign_crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), sign_64)
    cv2.imwrite(str(out_path.with_name(out_path.stem + "_full.jpg")), sign_crop)
    return True


def crop_group(group, sample_dir, prefix, bbox_for_shot):
    """Crop each shot of a group to ``sample_dir/<prefix>_<stem>.png`` (+ ``_full.jpg``).

    ``bbox_for_shot(shot_index, gray)`` locates the sign. Returns ``(shot_index, path,
    png_name)`` for every shot that was cropped; a shot whose sign is not found is skipped.
    """
    done = []
    for i, path in enumerate(group):
        img = cv2.imread(str(path))
        bbox = bbox_for_shot(i, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if bbox is None:
            continue
        out_name = f"{prefix}_{path.stem}.png"
        if crop_and_save(img, bbox, sample_dir / out_name):
            done.append((i, path, out_name))
    return done


def print_crop_success(shot_ok, n_groups):
    print("\nCrop success by shot index (0=farthest, 4=closest):")
    for i in range(5):
        print(f"  index {i}: {shot_ok[i]}/{n_groups} cropped ok")


def print_unmatched(unmatched_groups):
    """List the groups whose closest-shot OCR failed and that no MANUAL_GROUPS entry covers."""
    if unmatched_groups:
        print(f"\n{len(unmatched_groups)} groups need manual identification (closest-photo OCR failed):")
        for gi, group, bbox in unmatched_groups:
            flag = "no bbox" if bbox is None else "bbox found, OCR/parse failed"
            print(f"  group {gi:03d}: closest photo {group[4].name} ({flag}) "
                  f"-> review_grouped/group{gi:03d}_{group[4].stem}.jpg  "
                  f"[other frames: {', '.join(p.stem for p in group)}]")
    else:
        print("\nAll groups identified.")
