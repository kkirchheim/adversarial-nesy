#!/usr/bin/env python3
"""Pack the photo and digital datasets into the released Parquet files.

``physical/build_dataset.py`` and ``physical/build_digital_dataset.py`` write folder
datasets (``paths.physical_dataset()``, ``paths.digital_dataset()``). The release is two
Parquet files with the images embedded, in ``paths.signs_dataset()``:

    physical.parquet   one row per photo: ``image`` (native-resolution crop, PNG),
                       ``image_64`` (the 64x64 model input, PNG) and the metadata
    digital.parquet    one row per digital image: ``image`` (8-bit PNG), ``array`` (the
                       exact float32 (3, 64, 64) tensor the attack produced) and the metadata

The images are stored byte for byte, so the evaluation sees the same inputs. The schema
carries the Hugging Face ``datasets`` feature types, so ``load_dataset`` returns ``Image``
and ``Array3D`` columns. The 31 clean LISA images are left out: they are LISA's images,
and ``physical.restore_lisa_clean`` rebuilds them from the LISA download.

Run (after the two build scripts): ``python -m physical.pack_dataset``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import paths

INT_COLUMNS = ("class_id", "shot_index", "target_class", "pinned_class")
BOOL_COLUMNS = ("digital_success",)
FLOAT_COLUMNS = ("digital_robust",)
ROW_GROUP = 100  # the Hub's recommendation for image rows
ARRAY_SHAPE = (3, 64, 64)


def _column_type(name: str) -> pa.DataType:
    if name in INT_COLUMNS:
        return pa.int32()
    if name in BOOL_COLUMNS:
        return pa.bool_()
    if name in FLOAT_COLUMNS:
        return pa.float64()
    return pa.string()


def _value(name: str, v: str):
    if v == "":
        return None
    if name in INT_COLUMNS:
        return int(v)
    if name in BOOL_COLUMNS:
        return {"1": True, "0": False}[v]
    if name in FLOAT_COLUMNS:
        return float(v)
    return v


def _hf_feature(t: pa.DataType) -> dict:
    return {"dtype": {pa.int32(): "int32", pa.bool_(): "bool", pa.float64(): "float64", pa.string(): "string"}[t],
            "_type": "Value"}


def _images(blobs: list[bytes], names: list[str]) -> pa.StructArray:
    return pa.StructArray.from_arrays([pa.array(blobs, pa.binary()), pa.array(names, pa.string())],
                                      names=["bytes", "path"])


def _arrays(xs: list[np.ndarray]) -> pa.Array:
    flat = pa.array(np.stack(xs).astype(np.float32, copy=False).ravel(), pa.float32())
    c, h, w = ARRAY_SHAPE
    rows = pa.ListArray.from_arrays(pa.array(np.arange(0, len(flat) + 1, w, dtype=np.int32)), flat)
    planes = pa.ListArray.from_arrays(pa.array(np.arange(0, len(rows) + 1, h, dtype=np.int32)), rows)
    return pa.ListArray.from_arrays(pa.array(np.arange(0, len(planes) + 1, c, dtype=np.int32)), planes)


def write_table(path: Path, rows: list[dict], meta_cols: list[str],
                images: dict[str, tuple[list[bytes], list[str]]],
                arrays: list[np.ndarray] | None = None) -> None:
    """Write `rows` (string-valued metadata, as in the build scripts' CSVs) with image columns."""
    fields, columns, features = [], [], {}
    for name, (blobs, names) in images.items():
        fields.append(pa.field(name, pa.struct([("bytes", pa.binary()), ("path", pa.string())])))
        columns.append(_images(blobs, names))
        features[name] = {"_type": "Image"}
    if arrays is not None:
        # Without the extension tag `datasets` reads the column as nested lists, not Array3D.
        fields.append(pa.field("array", pa.list_(pa.list_(pa.list_(pa.float32()))), metadata={
            "ARROW:extension:name": "datasets.features.features.Array3DExtensionType",
            "ARROW:extension:metadata": json.dumps([list(ARRAY_SHAPE), "float32"])}))
        columns.append(_arrays(arrays))
        features["array"] = {"shape": list(ARRAY_SHAPE), "dtype": "float32", "_type": "Array3D"}
    for c in meta_cols:
        t = _column_type(c)
        fields.append(pa.field(c, t))
        columns.append(pa.array([_value(c, r[c]) for r in rows], t))
        features[c] = _hf_feature(t)
    schema = pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": features}})})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(columns, schema=schema), path, row_group_size=ROW_GROUP)


def _read_csv(root: Path) -> tuple[list[str], list[dict]]:
    with open(root / "metadata.csv", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def digital_meta_columns(fields: list[str]) -> list[str]:
    return [c for c in fields if c not in ("file", "file_array")]


def main() -> None:
    out = paths.signs_dataset()

    root = paths.physical_dataset()
    fields, rows = _read_csv(root)
    write_table(out / "physical.parquet", rows, [c for c in fields if c not in ("file", "file_64")], {
        "image": ([(root / r["file"]).read_bytes() for r in rows], [r["file"] for r in rows]),
        "image_64": ([(root / r["file_64"]).read_bytes() for r in rows], [r["file_64"] for r in rows]),
    })
    print(f"  {len(rows)} photos -> {out / 'physical.parquet'}")

    root = paths.digital_dataset()
    fields, rows = _read_csv(root)
    rows = [r for r in rows if not (r["benchmark"] == "LISA" and r["attack"] == "clean")]
    write_table(out / "digital.parquet", rows, digital_meta_columns(fields),
                {"image": ([(root / r["file"]).read_bytes() for r in rows], [r["file"] for r in rows])},
                [np.load(root / r["file_array"]) for r in rows])
    print(f"  {len(rows)} digital images -> {out / 'digital.parquet'}")


if __name__ == "__main__":
    main()
