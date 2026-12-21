#!/usr/bin/env python3
"""Rebuild the clean LISA images of the digital dataset from the LISA download.

The released dataset does not redistribute LISA images in their original form: its
``digital.parquet`` holds the 31 LISA signs only under Untargeted Evasion. Their clean
counterparts are fully determined by the LISA tensor release (``lisa.LISA``, downloaded on
first use) and the row each sign came from (``source_id``), so this script recreates them --
the PNG and the exact float32 array -- as ``digital_lisa_clean.parquet`` beside it, which
``physical/dataset.py`` reads with the rest. The arrays are bit-identical to the ones the
evaluation was run on.

    python -m physical.restore_lisa_clean
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import torch
from pytorch_ood.utils import ToRGB
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.transforms.functional import to_pil_image

import paths
from lisa.dataset import LISA
from physical.build_dataset import strip_png
from physical.build_digital_dataset import _png_from_array
from physical.pack_dataset import write_table

# The transform the LISA signs were selected and attacked with
# (physical/attack/select_lisa_evasion_samples.py, IMAGE_SIZE = 64).
TRANSFORM = Compose([ToRGB(), ToTensor(), Resize((64, 64), antialias=True)])
# The clean rows carry only the sign's own columns, copied from its attacked row.
SIGN_COLUMNS = ("benchmark", "source_id", "class_id", "class_name", "shape", "color", "attacked_model")
N_SIGNS = 31


def main() -> None:
    root = paths.signs_dataset()
    table = pq.read_table(root / "digital.parquet")
    meta_cols = [c for c in table.column_names if c not in ("image", "array")]
    attacked = [r for r in table.select(meta_cols).to_pylist()
                if r["benchmark"] == "LISA" and r["attack"] == "untargeted_evasion"]
    if len(attacked) != N_SIGNS:
        raise SystemExit(f"[restore_lisa_clean] expected {N_SIGNS} attacked LISA rows, found {len(attacked)}")

    LISA(train=True, download=True)
    images = torch.cat([torch.load(Path(paths.LISA_ROOT) / LISA.base_folder / f) for f in LISA.images_list], 0)

    rows, pngs, names, arrays = [], [], [], []
    for a in sorted(attacked, key=lambda r: (r["class_id"], r["source_id"])):
        x = TRANSFORM(to_pil_image(images[int(a["source_id"])])).numpy()
        row = {c: "" for c in meta_cols}
        row.update({c: str(a[c]) for c in SIGN_COLUMNS}, attack="clean")
        rows.append(row)
        pngs.append(strip_png(_png_from_array(x)))
        names.append(f"images/lisa/clean/{int(a['class_id']):02d}/{int(a['source_id']):05d}.png")
        arrays.append(x)
    out = root / "digital_lisa_clean.parquet"
    write_table(out, rows, meta_cols, {"image": (pngs, names)}, arrays)
    print(f"[restore_lisa_clean] {len(rows)} clean LISA images -> {out}")


if __name__ == "__main__":
    main()
