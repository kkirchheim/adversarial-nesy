#!/usr/bin/env python3
"""Assemble the digital counterpart of the photo dataset.

The photo dataset (``physical/build_dataset.py``) holds what the camera saw; this holds what
was sent to the printer -- the same signs, before printing -- so the print-and-recapture
effect can be measured without the attack pipeline's internal files:

    digital_dataset/
        metadata.csv
        images/<benchmark>/<attack>/<class_id>/<source>.png   8-bit RGB, 64x64
        arrays/<benchmark>/<attack>/<class_id>/<source>.npy   float32 (3, 64, 64), values in [0, 1]

``arrays/`` are the exact tensors the attacks produced. The adversarial ones are not on the
8-bit grid, so their PNG is a rounded copy for viewing, and evaluating the PNG instead of the
array changes the model input. GRAPHITE's PNGs (and the clean GTSRB PNGs) are an exception:
they are the generator's own ``output.png`` / ``input.png``, byte for byte, which is what
eval_v3_photos.py reads.

Contents: the 43 printed GTSRB signs, clean and under GRAPHITE, Targeted Evasion and
Concept Inconsistency, and the 31 photographed LISA signs, clean and under Untargeted
Evasion -- 234 images. LISA's clean signs were never printed, so their ``print_id`` is empty.

``metadata.csv`` has the photo dataset's columns minus the photo-only ones (``file_64``,
``shot_index``, ``raw_photo_id``), plus ``file_array``. Every value is taken from the photo
dataset's metadata for the same print, so the two tables cannot disagree; the clean LISA rows
take the sign columns of their Untargeted Evasion print.

Run (after ``physical.build_dataset``): ``python -m physical.build_digital_dataset
[--overwrite]`` from ``code/``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import paths
from physical.build_dataset import strip_png
from physical.dataset import source_index_maps

RESULTS = paths.physical_results()
V3_DIGITAL = RESULTS / "physical_v3_digital"
ARM_RAW = {
    "targeted_evasion": RESULTS / "logicood_adaptive" / "adaptive" / "raw",
    "concept_inconsistency": RESULTS / "concept_inconsistency" / "formproduct_lam1p0" / "raw",
    "untargeted_evasion": RESULTS / "lisa_untargeted_evasion" / "evasion" / "raw",
}
PHOTO_ONLY = ("file", "file_64", "shot_index", "raw_photo_id")
FIELDS = ["file", "file_array"]  # the rest follow the photo metadata's order


def _raw_tensors(raw_dir: Path) -> dict[int, dict]:
    out = {}
    for f in sorted(glob.glob(str(raw_dir / "*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        out[int(d["source_dataset_index"])] = d
    return out


def _array(d: dict, key: str) -> np.ndarray:
    return np.asarray(d[key], dtype=np.float32).reshape(3, 64, 64)


def _png_from_array(x: np.ndarray) -> bytes:
    import io
    img = Image.fromarray(np.clip(np.rint(x * 255), 0, 255).astype(np.uint8).transpose(1, 2, 0), "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dataset directory")
    args = ap.parse_args()

    dest = paths.digital_dataset()
    if dest.exists():
        if not args.overwrite:
            raise SystemExit(f"{dest} exists; pass --overwrite to rebuild it")
        shutil.rmtree(dest)

    with open(paths.physical_dataset() / "metadata.csv", newline="") as f:
        photo_rows = list(csv.DictReader(f))
    meta_cols = [c for c in photo_rows[0] if c not in PHOTO_ONLY]

    # One row per print (the five shots carry identical print metadata; asserted).
    prints: dict[str, dict] = {}
    for r in photo_rows:
        m = {c: r[c] for c in meta_cols}
        assert prints.setdefault(r["print_id"], m) == m, r["print_id"]

    gtsrb_idx, lisa_idx = source_index_maps()
    v3_raw = _raw_tensors(V3_DIGITAL / "raw")
    v3_man = {int(r["source_dataset_index"]): r for r in csv.DictReader(open(V3_DIGITAL / "manifest.csv"))}
    arm_raw = {a: _raw_tensors(d) for a, d in ARM_RAW.items()}

    entries: list[tuple[dict, bytes, np.ndarray]] = []
    for m in prints.values():
        attack, bench = m["attack"], m["benchmark"]
        if bench == "GTSRB":
            src = gtsrb_idx[m["source_id"]]
            if attack == "clean":
                png = (V3_DIGITAL / v3_man[src]["input_path"]).read_bytes()
                arr = _array(v3_raw[src], "x_source")
            elif attack == "graphite":
                png = (V3_DIGITAL / v3_man[src]["output_path"]).read_bytes()
                arr = _array(v3_raw[src], "x_adv")
            else:
                arr = _array(arm_raw[attack][src], "x_adv")
                # Every arm attacked the same clean source as v3 (asserted below).
                assert np.array_equal(_array(arm_raw[attack][src], "x_source"), _array(v3_raw[src], "x_source"))
                png = _png_from_array(arr)
            entries.append((m, png, arr))
        else:
            src = lisa_idx[int(m["source_id"])]
            d = arm_raw["untargeted_evasion"][src]
            arr = _array(d, "x_adv")
            entries.append((m, _png_from_array(arr), arr))
            # The clean LISA sign: never printed, so no print_id; sign columns only.
            clean = {c: "" for c in meta_cols}
            for c in ("benchmark", "source_id", "class_id", "class_name", "shape", "color", "attacked_model"):
                clean[c] = m[c]
            clean["attack"] = "clean"
            x = _array(d, "x_source")
            entries.append((clean, _png_from_array(x), x))

    rows = []
    for m, png, arr in entries:
        stem = Path(m["source_id"]).stem if m["benchmark"] == "GTSRB" else f"{int(m['source_id']):05d}"
        rel = Path(m["benchmark"].lower()) / m["attack"] / f"{int(m['class_id']):02d}" / stem
        row = {"file": str(Path("images") / rel.with_suffix(".png")),
               "file_array": str(Path("arrays") / rel.with_suffix(".npy")), **m}
        for sub, payload in ((row["file"], strip_png(png)), (row["file_array"], None)):
            (dest / sub).parent.mkdir(parents=True, exist_ok=True)
            if payload is None:
                np.save(dest / sub, arr)
            else:
                (dest / sub).write_bytes(payload)
        rows.append(row)

    assert len({r["file"] for r in rows}) == len(rows), "duplicate output path"
    rows.sort(key=lambda r: (r["benchmark"], r["attack"], int(r["class_id"]), r["source_id"]))
    with open(dest / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + meta_cols)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    print(f"{len(rows)} images -> {dest}")
    for (bench, attack), n in sorted(Counter((r["benchmark"], r["attack"]) for r in rows).items()):
        print(f"  {bench:5s} {attack:22s} {n:4d}")


if __name__ == "__main__":
    main()
