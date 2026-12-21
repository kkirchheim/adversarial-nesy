"""Read the released photo dataset: the photographs and their digital counterparts.

Both are Parquet files in ``paths.signs_dataset()`` (``physical.parquet``,
``digital.parquet``, and ``digital_lisa_clean.parquet`` once
``physical.restore_lisa_clean`` has rebuilt the clean LISA signs), written by
``physical/pack_dataset.py``. They are all the physical evaluation reads its images from,
and the images are handed over as the stored PNG bytes. The metadata speaks the public vocabulary -- attack names,
original-dataset identifiers -- so this module also translates back to the two internal keys
the evaluation joins on:

* ``arm``: the attack name used in every ``out/tables/physical_*.csv``
  (``targeted_evasion`` is ``detection_evasion`` there).
* ``source_index``: the index the attack pipeline keyed each sign by, which is what the
  digital tensors, shard CSVs and manifests under ``physical_results()`` use. For GTSRB that is
  the row of ``Test.csv``; for LISA it is the position in
  ``LISA(train=True, ignore_labels=LISA_IGNORE_AT_SELECTION)``, which the dataset does not
  carry (its ``source_id`` is the raw row of the LISA tensor release).

Photos come back in camera order (``raw_photo_id``), the order they were taken in; digital
images in ``source_index`` order.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

import paths

ATTACKS = ("clean", "graphite", "targeted_evasion", "concept_inconsistency", "untargeted_evasion")
ATTACK_TO_ARM = {
    "clean": "clean",
    "graphite": "graphite",
    "targeted_evasion": "detection_evasion",
    "concept_inconsistency": "concept_inconsistency",
    "untargeted_evasion": "untargeted_evasion",
}

# The LISA near-OOD filter that select_lisa_evasion_samples.py applied when it drew the
# untargeted-evasion arm. The selection-time list is pinned here
# because the arm's indices must map to the same images.
LISA_IGNORE_AT_SELECTION = (0, 24, 25, 29, 36, 39)
LISA_TEST_PERCENT = 0.16


@dataclass(frozen=True)
class Photo:
    """One photographed crop and the metadata the evaluation uses."""

    png: bytes = field(repr=False)  # the 64x64 model input
    name: str                 # its path in the folder build, a stable identifier
    attack: str               # dataset vocabulary: see ATTACKS
    arm: str                  # table vocabulary: see ATTACK_TO_ARM
    benchmark: str            # GTSRB | LISA
    class_id: int
    class_name: str
    source_index: int         # the attack pipeline's key for the source sign
    target_class: int | None  # graphite and targeted_evasion only
    pairing_type: str         # graphite and targeted_evasion only, else ""
    pinned_class: int | None  # concept_inconsistency only: the label it holds fixed
    clean_violation: str      # untargeted_evasion only, else ""
    shot_index: int           # 0 = farthest ... 4 = closest
    print_id: str
    raw_photo_id: str


def lisa_raw_indices() -> list[int]:
    """Raw row of the LISA tensor release for each position of the selection-time split.

    Mirrors ``LISA.__init__`` + ``LISA._train_test_split`` on the labels alone.
    """
    import torch

    labels = torch.load(paths.LISA_ROOT / "lisa-batches" / "labels.tensor").tolist()
    raw = [i for i, lab in enumerate(labels) if lab not in LISA_IGNORE_AT_SELECTION]
    by_class: dict[int, list[int]] = {}
    for pos, r in enumerate(raw):
        by_class.setdefault(int(labels[r]), []).append(pos)
    train: list[int] = []
    for arr in by_class.values():  # insertion order, as in the dataset class
        train += arr[int(len(arr) * LISA_TEST_PERCENT):]
    return [raw[p] for p in train]


@dataclass(frozen=True)
class DigitalImage:
    """One digital image -- a sign before printing -- and its metadata."""

    png: bytes = field(repr=False)  # 8-bit PNG
    name: str                 # its path in the folder build, a stable identifier
    pixels: np.ndarray = field(repr=False, compare=False)  # the exact float32 (3, 64, 64) attack output
    attack: str
    arm: str
    benchmark: str
    class_id: int
    class_name: str
    source_index: int
    target_class: int | None
    pairing_type: str
    pinned_class: int | None
    clean_violation: str
    print_id: str             # "" for the clean LISA signs, which were never printed

    def array(self):
        """The exact tensor, as ``torch.float32`` of shape (3, 64, 64)."""
        import torch
        return torch.from_numpy(self.pixels.copy())


def _str(v: str | None) -> str:
    return "" if v is None else v


def _read(path: Path, columns: list[str] | None = None) -> tuple[list[dict], np.ndarray | None]:
    """The rows of one Parquet file, and its ``array`` column as one float32 block."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns)
    pixels = None
    if "array" in table.column_names:
        flat = table.column("array").combine_chunks().flatten().flatten().flatten()
        pixels = flat.to_numpy().astype(np.float32, copy=False).reshape(-1, 3, 64, 64)
        table = table.drop_columns(["array"])
    return table.to_pylist(), pixels


def _source_index(r: dict) -> int:
    gtsrb, lisa = source_index_maps()
    return gtsrb[r["source_id"]] if r["benchmark"] == "GTSRB" else lisa[int(r["source_id"])]


@cache
def source_index_maps() -> tuple[dict[str, int], dict[int, int]]:
    with open(paths.GTSRB_ROOT / "GTSRB" / "Test.csv", newline="") as f:
        gtsrb = {r["Path"]: i for i, r in enumerate(csv.DictReader(f))}
    lisa = {raw: pos for pos, raw in enumerate(lisa_raw_indices())}
    return gtsrb, lisa


@cache
def _all_photos(root: Path) -> tuple[Photo, ...]:
    import pyarrow.parquet as pq

    path = root / "physical.parquet"
    # The native-resolution `image` column is most of the file and not a model input.
    columns = [c for c in pq.read_schema(path).names if c != "image"]
    out = []
    for r in _read(path, columns)[0]:
        out.append(Photo(
            png=r["image_64"]["bytes"], name=r["image_64"]["path"], attack=r["attack"],
            arm=ATTACK_TO_ARM[r["attack"]], benchmark=r["benchmark"],
            class_id=r["class_id"], class_name=r["class_name"],
            source_index=_source_index(r), target_class=r["target_class"],
            pairing_type=_str(r["pairing_type"]), pinned_class=r["pinned_class"],
            clean_violation=_str(r["clean_violation"]),
            shot_index=r["shot_index"], print_id=r["print_id"],
            raw_photo_id=r["raw_photo_id"]))
    out.sort(key=lambda p: p.raw_photo_id)
    return tuple(out)


def load_photos(attack: str) -> list[Photo]:
    """All photos of one attack (dataset vocabulary), in camera order."""
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r}; expected one of {ATTACKS}")
    root = paths.signs_dataset()
    photos = [p for p in _all_photos(root) if p.attack == attack]
    if not photos:
        raise RuntimeError(f"no {attack} photos in {root}")
    return photos


@cache
def _all_digital(root: Path) -> tuple[DigitalImage, ...]:
    out = []
    for name in ("digital.parquet", "digital_lisa_clean.parquet"):
        if not (root / name).exists():
            continue
        rows, pixels = _read(root / name)
        for r, x in zip(rows, pixels, strict=True):
            out.append(DigitalImage(
                png=r["image"]["bytes"], name=r["image"]["path"], pixels=x, attack=r["attack"],
                arm=ATTACK_TO_ARM[r["attack"]], benchmark=r["benchmark"],
                class_id=r["class_id"], class_name=r["class_name"],
                source_index=_source_index(r), target_class=r["target_class"],
                pairing_type=_str(r["pairing_type"]), pinned_class=r["pinned_class"],
                clean_violation=_str(r["clean_violation"]), print_id=_str(r["print_id"])))
    out.sort(key=lambda d: (d.benchmark, d.attack, d.source_index))
    return tuple(out)


def load_digital(attack: str, benchmark: str) -> list[DigitalImage]:
    """All digital images of one attack on one benchmark, in ``source_index`` order.

    ``benchmark`` is required because ``clean`` exists for both GTSRB and LISA.
    """
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r}; expected one of {ATTACKS}")
    root = paths.signs_dataset()
    out = [d for d in _all_digital(root) if d.attack == attack and d.benchmark == benchmark]
    if not out and (attack, benchmark) == ("clean", "LISA"):
        raise RuntimeError(f"no clean LISA images in {root}: they are not redistributed; "
                           "rebuild them with `python -m physical.restore_lisa_clean`")
    if not out:
        raise RuntimeError(f"no {benchmark} {attack} images in {root}")
    return out


def load_matched_digital(printed_idx: set[int]) -> tuple[list[DigitalImage], list[DigitalImage]]:
    """(clean, GRAPHITE) digital GTSRB counterparts of exactly the printed signs.

    Matched by ``source_index`` so the digital and physical columns describe the same
    43 signs -- comparing a different digital sample against the printed one would
    confound the print/recapture effect with a change of sample. The two lists are
    aligned: entry i of each is the same sign.
    """
    clean = load_digital("clean", "GTSRB")
    adv = load_digital("graphite", "GTSRB")
    for name, imgs in (("clean", clean), ("graphite", adv)):
        have = {d.source_index for d in imgs}
        if have != printed_idx:
            raise RuntimeError(f"digital {name} signs differ from the printed ones: "
                               f"missing {sorted(printed_idx - have)}, extra {sorted(have - printed_idx)}")
    assert [d.source_index for d in clean] == [d.source_index for d in adv]
    return clean, adv
