"""Download GTSRB into ``data/benchmarks/GTSRB/`` in the layout of the Kaggle release.

The source is the Hugging Face Hub copy of that release, ``bazyl/GTSRB``: its CSVs are the
Kaggle files, and its Parquet files hold the Kaggle PNGs byte for byte, in the row order of
``Train.csv`` and ``Test.csv``. The images are written back under the ``Path`` the CSVs give,
which is what :class:`gtsrb.GTSRB` reads. Pinned to one revision so the files cannot change.

    python -m gtsrb.download
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import paths

REVISION = "a8093a9c7757b59d64702f892002542e8f3a1fb0"
BASE = f"https://huggingface.co/datasets/bazyl/GTSRB/resolve/{REVISION}/"
PARQUET = {
    "Train": "data/train-00000-of-00001-dc762c064c221993.parquet",
    "Test": "data/test-00000-of-00001-747a54d4a6461a97.parquet",
}


def _fetch(name: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"[gtsrb.download] {name}", flush=True)
        tmp = dest.with_name(dest.name + ".part")
        with urllib.request.urlopen(BASE + name) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dest)
    return dest


def main() -> None:
    root = paths.GTSRB_ROOT / "GTSRB"
    cache = paths.DATA / "downloads" / "gtsrb"
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    for csv in ("Meta.csv", "Train.csv", "Test.csv"):
        shutil.copyfile(_fetch(csv, cache / csv), root / csv)
    for split, name in PARQUET.items():
        rows = pd.read_csv(root / f"{split}.csv")
        table = pq.read_table(_fetch(name, cache / Path(name).name), columns=["ClassId", "Path"])
        if table.num_rows != len(rows) or table.column("ClassId").to_pylist() != rows["ClassId"].tolist():
            raise SystemExit(f"[gtsrb.download] {split}: the Parquet rows do not match {split}.csv")
        images = table.column("Path").combine_chunks().field("bytes").to_pylist()
        for rel, png in zip(rows["Path"], images):
            out = root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(png)
        print(f"[gtsrb.download] {split}: {len(images)} images -> {root / split}", flush=True)


if __name__ == "__main__":
    main()
