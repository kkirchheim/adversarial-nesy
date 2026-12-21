#!/usr/bin/env python3
"""Assemble the photographs into one standalone dataset directory.

The dataset holds 43 GTSRB signs shot
clean and under three attacks (GRAPHITE, Targeted Evasion, Concept Inconsistency),
plus 31 LISA signs under Untargeted Evasion, five shots per print. The photos
come from two print runs with different manifests
(``physical_v3_photos/`` and ``batch1_print_export/``). This writes them into one
tree with one metadata table:

    physical_dataset/
        metadata.csv
        photos/<benchmark>/<attack>/<class_id>/<source>_s<shot>.png     native-resolution crop
        photos_64/<benchmark>/<attack>/<class_id>/<source>_s<shot>.png  64x64 model input

The native-resolution crop is cut losslessly from the raw camera photo at the box recorded in
``<campaign>/crop_boxes.csv`` (``physical/attack/record_crop_boxes.py``), not copied from the
pipeline's ``*_full.jpg``, which is a re-encoded JPEG. The 64x64 file is the pipeline's PNG,
byte for byte -- the exact model input -- and is asserted to equal the native crop resized
with ``cv2.INTER_AREA``.

``metadata.csv`` columns
------------------------
file, file_64        paths relative to the dataset root
benchmark            GTSRB | LISA
source_id            GTSRB: the ``Path`` in the Kaggle release's Test.csv (``Test/00809.png``).
                     LISA: row index into the concatenated ``images_{0,1,2}.tensor`` of the
                     ``lisa-batches`` release, before any class filter or split. That release
                     carries no filenames, so a row index is the only identifier it offers.
class_id, class_name, shape, color
                     ground truth of the source sign. LISA defines no colours.
attack               clean | graphite | targeted_evasion | concept_inconsistency | untargeted_evasion
print_id             one printed page; its five shots share it
shot_index           0 = farthest ... 4 = closest. Ordinal only, no distance was measured.
raw_photo_id         the camera's file stem for the uncropped photo
target_class, target_class_name, target_shape, target_color, pairing_type
                     only for the two targeted attacks (graphite, targeted_evasion).
                     pairing_type: same_attribute (target has the source's shape and colour),
                     same_shape_diff_color, different_attribute (target's shape differs).
pinned_class         concept_inconsistency only: the label the attack holds fixed -- the model's
                     clean prediction, which is the true class on 42 of the 43 signs
clean_violation      untargeted_evasion only: which auxiliary head already contradicted the
                     knowledge base on the clean image -- shape_only | colour_only | both
attacked_model       the white-box model every attack was optimised against
digital_success, digital_robust
                     the digital attack's own success predicate and its success rate over the
                     EOT transform bank, per print (blank for clean)

Run: ``python -m physical.build_dataset [--overwrite]`` from ``code/`` (needs torch, for the
LISA identifier check, and cv2).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import struct
from collections import Counter
from multiprocessing import Pool
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import Compose, Resize, ToTensor

import paths
from physical.dataset import LISA_IGNORE_AT_SELECTION, lisa_raw_indices

RESULTS = paths.physical_results()
V3, B1 = paths.v3_photos(), paths.batch1_photos()
GTSRB_DIR = paths.GTSRB_ROOT / "GTSRB"
LISA_DIR = paths.LISA_ROOT / "lisa-batches"

ATTACKED_MODEL = "resnet-18-64 (GTSRB)"
SHOTS = 5
TARGETED = {"graphite", "targeted_evasion"}
# batch1_print_export's arm names -> the canonical attack names
ARM_TO_ATTACK = {
    "detection_evasion": "targeted_evasion",
    "concept_inconsistency": "concept_inconsistency",
    "untargeted_evasion": "untargeted_evasion",
}

# GTSRB.shape_to_name spells id 4 "inv-triange"; the release uses the correct spelling.
GTSRB_SHAPES = {0: "triangle", 1: "circle", 2: "square", 3: "octagon", 4: "inv-triangle"}
GTSRB_COLORS = {0: "red", 1: "blue", 2: "yellow", 3: "white"}


@dataclass
class Row:
    file: str
    file_64: str
    benchmark: str
    source_id: str
    class_id: int
    class_name: str
    shape: str
    color: str
    attack: str
    print_id: str
    shot_index: int
    raw_photo_id: str
    target_class: str
    target_class_name: str
    target_shape: str
    target_color: str
    pairing_type: str
    pinned_class: str
    clean_violation: str
    attacked_model: str
    digital_success: str
    digital_robust: str


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


# --- lossless metadata stripping ---------------------------------------------

PNG_KEEP = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"sRGB", b"cHRM", b"sBIT"}


def strip_png(b: bytes) -> bytes:
    """Drop text, time, EXIF and other ancillary chunks; keep image-defining ones."""
    assert b[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    out, i = bytearray(b[:8]), 8
    while i < len(b):
        length = struct.unpack(">I", b[i:i + 4])[0]
        if b[i + 4:i + 8] in PNG_KEEP:
            out += b[i:i + 12 + length]
        i += 12 + length
    return bytes(out)


# --- source identifiers -------------------------------------------------------

def verify_lisa(src_to_raw: dict[int, int]) -> None:
    """Every LISA source must reproduce the exact tensor the attack was run on.

    Two links: the raw row equals the dataset-class image at the manifest index, and
    that image through select_lisa_evasion_samples.py's transform equals the tensor
    it saved for the attack runner.
    """
    from lisa.dataset import LISA
    from pytorch_ood.utils import ToRGB

    bundle = torch.load(RESULTS / "lisa_evasion_images.pt")
    size = bundle["image_size"]
    trans = Compose([ToRGB(), ToTensor(), Resize((size, size), antialias=True)])
    ds = LISA(train=True, transform=trans, ignore_labels=LISA_IGNORE_AT_SELECTION)
    images = torch.cat([torch.load(LISA_DIR / f"images_{k}.tensor") for k in range(3)])
    for src, raw in src_to_raw.items():
        assert torch.equal(images[raw], ds.images[src]), f"LISA {src}: raw row {raw} is not the dataset image"
        assert torch.equal(ds[src][0], bundle["images"][src]), f"LISA {src}: not the attacked tensor"


def ci_pinned_classes() -> dict[int, int]:
    """source index -> the label Concept Inconsistency pinned (its clean prediction).

    Read from the attack's shard CSVs, where ``target_class`` is that pinned label (see
    graphite_concept_inconsistency.py); asserted equal to ``pred_clean_label``.
    """
    out = {}
    for f in sorted((RESULTS / "concept_inconsistency" / "formproduct_lam1p0").glob("results_shard*.csv")):
        for r in read_csv(f):
            assert r["target_class"] == r["pred_clean_label"], r["source_dataset_index"]
            out[int(r["source_dataset_index"])] = int(r["target_class"])
    return out


# --- rows ----------------------------------------------------------------------

def build_rows() -> list[tuple[Row, Path, Path, tuple[int, int, int, int]]]:
    test_csv = read_csv(GTSRB_DIR / "Test.csv")
    gtsrb_names = [line.strip().replace("'", "") for line in open(paths.GTSRB_LABELS)]
    meta = {int(r["ClassId"]): r for r in read_csv(GTSRB_DIR / "Meta.csv")}
    g_shape = {c: GTSRB_SHAPES[int(r["ShapeId"])] for c, r in meta.items()}
    g_color = {c: GTSRB_COLORS[int(r["ColorId"])] for c, r in meta.items()}

    import json
    lisa_meta = json.load(open(LISA_DIR / "meta.js"))
    from lisa.dataset import LISA
    lisa_shape = {c: LISA.shape_to_name[s] for c, s in LISA.class_to_shape.items()}
    lisa_labels = torch.load(LISA_DIR / "labels.tensor").tolist()
    train_raw = lisa_raw_indices()
    lisa_manifest = {int(r["source_dataset_index"]): r for r in read_csv(RESULTS / "lisa_evasion_manifest.csv")}

    # digital outcome per print
    v3_digital = {}
    for r in read_csv(RESULTS / "physical_v3_digital" / "manifest.csv"):
        k = int(r["source_dataset_index"])
        assert k not in v3_digital, f"duplicate v3 digital row {k}"
        v3_digital[k] = r
    b1_manifest = {(r["arm"], int(r["source_dataset_index"])): r for r in read_csv(B1 / "manifest.csv")}
    ci_pinned = ci_pinned_classes()
    boxes = {}
    for campaign in (V3, B1):
        for r in read_csv(campaign / "crop_boxes.csv"):
            boxes[r["orig_photo"]] = (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))

    photos: list[tuple[str, dict, Path]] = []
    for r in read_csv(V3 / "labels_grouped.csv"):
        photos.append(("clean" if r["kind"] == "clean" else "graphite", r, V3))
    for r in read_csv(B1 / "labels_grouped.csv"):
        assert r["kind"] == "adversarial"
        photos.append((ARM_TO_ATTACK[r["arm"]], r, B1))

    lisa_src_to_raw: dict[int, int] = {}
    gtsrb_target: dict[int, int] = {}
    out: list[tuple[Row, Path, Path, tuple[int, int, int, int]]] = []
    for attack, r, root in photos:
        src = int(r["source_dataset_index"])
        cls = int(r["class_id"])
        shot = int(r["shot_index"])
        png = root / r["image_path"]
        raw_photo = paths.raw_photos(root) / r["orig_photo"]
        assert png.is_file() and raw_photo.is_file(), png

        tgt = dict.fromkeys(["target_class", "target_class_name", "target_shape", "target_color", "pairing_type"], "")
        violation = ""
        pinned = str(ci_pinned[src]) if attack == "concept_inconsistency" else ""
        if attack == "untargeted_evasion":
            bench = "LISA"
            raw = train_raw[src]
            assert lisa_labels[raw] == cls, f"LISA {src}: raw row {raw} has label {lisa_labels[raw]}, photo says {cls}"
            lisa_src_to_raw[src] = raw
            source_id, stem = str(raw), f"{raw:05d}"
            name, shape, color = lisa_meta["classes"][cls], lisa_shape[cls], ""
            violation = lisa_manifest[src]["violation_kind"]
            assert violation == r["pairing_type"], (src, violation, r["pairing_type"])
        else:
            bench = "GTSRB"
            row = test_csv[src]
            assert int(row["ClassId"]) == cls, f"GTSRB Test.csv row {src} is class {row['ClassId']}, photo says {cls}"
            source_id, stem = row["Path"], Path(row["Path"]).stem
            name, shape, color = gtsrb_names[cls], g_shape[cls], g_color[cls]
            t = int(r["target_class"])
            assert gtsrb_target.setdefault(src, t) == t, f"source {src}: target differs across attacks"
            if attack in TARGETED:
                tgt = dict(target_class=str(t), target_class_name=gtsrb_names[t], target_shape=g_shape[t],
                           target_color=g_color[t], pairing_type=r["pairing_type"])

        if attack == "clean":
            success = robust = ""
        elif attack == "graphite":
            d = v3_digital[src]
            assert int(d["target_class"]) == int(r["target_class"])
            success = str(int(d["attack_success"] == "True"))
            robust = d["robust_success_rate"]
        else:
            d = b1_manifest[(r["arm"], src)]
            success, robust = str(int(d["success"])), d["robust"]

        rel = Path(bench.lower()) / attack / f"{cls:02d}" / f"{stem}_s{shot}"
        out.append((Row(
            file=str(Path("photos") / rel.with_suffix(".png")),
            file_64=str(Path("photos_64") / rel.with_suffix(".png")),
            benchmark=bench, source_id=source_id, class_id=cls, class_name=name, shape=shape, color=color,
            attack=attack, print_id=f"{bench.lower()}-{attack}-{stem}", shot_index=shot,
            raw_photo_id=Path(r["orig_photo"]).stem, pinned_class=pinned, clean_violation=violation, attacked_model=ATTACKED_MODEL,
            digital_success=success, digital_robust=robust, **tgt), png, raw_photo, boxes[r["orig_photo"]]))

    verify_lisa(lisa_src_to_raw)
    return out


def check(rows: list[Row]) -> None:
    assert len({r.file for r in rows}) == len(rows), "duplicate output path"
    assert len({r.raw_photo_id for r in rows}) == len(rows), "a raw photo is used twice"
    shots = Counter(r.print_id for r in rows)
    assert set(shots.values()) == {SHOTS}, {k: v for k, v in shots.items() if v != SHOTS}
    for p in shots:
        assert sorted(r.shot_index for r in rows if r.print_id == p) == list(range(SHOTS)), p


def write_photo(job: tuple[Path, Row, Path, Path, tuple[int, int, int, int]]) -> int:
    """Write one photo's two files; return how many needed metadata stripped."""
    dest, row, png, raw_photo, (x, y, w, h) = job
    cv2.setNumThreads(1)
    crop = cv2.imread(str(raw_photo))[y:y + h, x:x + w]
    model_input = cv2.imread(str(png))
    assert np.array_equal(cv2.resize(crop, model_input.shape[1::-1], interpolation=cv2.INTER_AREA), model_input), \
        f"{png}: native crop at {(x, y, w, h)} does not reproduce the 64x64 input"
    ok, enc = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert ok, png
    stripped = 0
    for b, rel in ((enc.tobytes(), row.file), (png.read_bytes(), row.file_64)):
        clean = strip_png(b)
        stripped += clean != b
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(clean)
    return stripped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dataset directory")
    args = ap.parse_args()

    dest = paths.physical_dataset()
    if dest.exists():
        if not args.overwrite:
            raise SystemExit(f"{dest} exists; pass --overwrite to rebuild it")
        shutil.rmtree(dest)

    pairs = build_rows()
    rows = [p[0] for p in pairs]
    check(rows)

    with Pool(4) as pool:
        stripped = sum(pool.map(write_photo, [(dest, *p) for p in pairs], chunksize=4))

    rows.sort(key=lambda r: (r.benchmark, r.attack, r.class_id, r.source_id, r.shot_index))
    with open(dest / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Row)])
        w.writeheader()
        w.writerows(vars(r) for r in rows)

    print(f"{len(rows)} photos -> {dest}  ({stripped} files had metadata stripped)")
    for (bench, attack), n in sorted(Counter((r.benchmark, r.attack) for r in rows).items()):
        print(f"  {bench:5s} {attack:22s} {n:4d} photos, {n // SHOTS} prints")


if __name__ == "__main__":
    main()
