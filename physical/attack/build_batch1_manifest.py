#!/usr/bin/env python3
"""Build a durable print manifest for the `batch1_print_export` recapture campaign.

`batch1_print_export/flat_pdfs/*.pdf` are the 125 A3 pages actually printed across three
attack-family arms. `ARM_CONFIG` below holds the `raw`->digital-source mapping and the per-arm success/robust
column names. The filenames alone
enumerate the printed set, but a durable CSV -- rather than re-parsing filenames in every
downstream script -- is the single source of truth for what is on each page, the same role
`physical_v3_manifest.csv` plays for the v3 pipeline.

Each printed page's caption reads:

    src:  0 speed limit 20 (idx 809)
    tgt: 11 priority at next intersection  |  different_attribute
    ARM: concept_inconsistency/formproduct_lam1p0  kb=0  evaded=1
    ADVERSARIAL  pred_clean=0 pred_adv=0 success=1 robust=0.64

`idx` alone does not identify a page: concept_inconsistency and detection_evasion attack the same
(idx, tgt) GTSRB pairs with different objectives, so every row here is keyed on (arm, idx), and
the OCR/grouping script downstream must resolve both from the photograph.

Run: python -m physical.attack.build_batch1_manifest   (no ML deps -- plain csv/glob/re, any env is fine)
"""

import csv
import glob
import re
from pathlib import Path

import paths  # noqa: E402

RESULTS = paths.physical_results()
EXPORT_DIR = paths.batch1_photos()
FLAT_PDFS = EXPORT_DIR / "flat_pdfs"
OUT_PATH = EXPORT_DIR / "manifest.csv"

FILENAME_RE = re.compile(
    r"^(?P<prefix>concept_inconsistency|detection_evasion|untargeted_evasion)_"
    r"(?P<class_id>\d+)_(?P<slug>.+)_idx(?P<idx>\d+)_tgt(?P<tgt>-?\d+)\.pdf$"
)

# prefix -> (caption's "ARM:" line text, results_shard dir, success col, robust col)
# detection_evasion is the "logicood_adaptive/adaptive" results layout. The other
# reader of the same arm layout is physical/eval/eval_batch1_photos.py::_predicates --
# keep the two in step.
ARM_CONFIG = {
    "concept_inconsistency": {
        "caption": "concept_inconsistency/formproduct_lam1p0",
        "shard_dir": RESULTS / "concept_inconsistency" / "formproduct_lam1p0",
        "success_col": "ci_success",
        "robust_col": "robust_ci",
    },
    "detection_evasion": {
        "caption": "logicood_adaptive/adaptive",
        "shard_dir": RESULTS / "logicood_adaptive" / "adaptive",
        "success_col": "evaded",
        "robust_col": "robust_evaded",
    },
    "untargeted_evasion": {
        "caption": "lisa_untargeted_evasion/evasion",
        "shard_dir": RESULTS / "lisa_untargeted_evasion" / "evasion",
        "success_col": "evaded",
        "robust_col": "robust_consistent",
    },
}

OUT_FIELDS = [
    "arm", "class_id", "class_name", "source_dataset_index", "target_class", "pairing_type",
    "pred_clean_label", "pred_adv_label", "success", "robust", "kb", "pdf_path",
]
# Caption's "evaded=" field is always the arm's own
# success_col value under a shared generic label, NOT literally the raw `evaded` CSV column --
# for concept_inconsistency specifically, `evaded` (idx 809: 0) and `ci_success` (idx 809: 1,
# what the caption actually prints as "evaded=1") disagree. So `success` above already *is* what
# the caption calls "evaded"; a separate "evaded" column would just be a confusing duplicate (or,
# read from the raw column, actively wrong for concept_inconsistency) -- omitted on purpose.


def load_shard_rows(shard_dir: Path) -> dict[str, dict]:
    rows = {}
    for f in sorted(glob.glob(str(shard_dir / "results_shard*.csv"))):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                rows[row["source_dataset_index"]] = row
    return rows


def main():
    pdf_paths = sorted(FLAT_PDFS.glob("*.pdf"))
    print(f"Found {len(pdf_paths)} printed pages in {FLAT_PDFS}")

    shard_cache = {prefix: load_shard_rows(cfg["shard_dir"]) for prefix, cfg in ARM_CONFIG.items()}

    out_rows = []
    unparsed = []
    unjoined = []

    for pdf_path in pdf_paths:
        m = FILENAME_RE.match(pdf_path.name)
        if not m:
            unparsed.append(pdf_path.name)
            continue

        prefix = m.group("prefix")
        idx = m.group("idx")
        cfg = ARM_CONFIG[prefix]
        shard_row = shard_cache[prefix].get(idx)
        if shard_row is None:
            unjoined.append(pdf_path.name)
            continue

        out_rows.append({
            "arm": prefix,
            "class_id": m.group("class_id"),
            "class_name": m.group("slug"),
            "source_dataset_index": idx,
            "target_class": m.group("tgt"),
            "pairing_type": shard_row["pairing_type"],
            "pred_clean_label": shard_row["pred_clean_label"],
            "pred_adv_label": shard_row["pred_adv_label"],
            "success": shard_row[cfg["success_col"]],
            "robust": shard_row[cfg["robust_col"]],
            "kb": shard_row["kb_consistent"],
            "pdf_path": str(pdf_path.relative_to(EXPORT_DIR)),
        })

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows to {OUT_PATH}")
    by_arm = {}
    for r in out_rows:
        by_arm[r["arm"]] = by_arm.get(r["arm"], 0) + 1
    for arm, n in sorted(by_arm.items()):
        print(f"  {arm}: {n}")

    if unparsed:
        print(f"\n{len(unparsed)} filenames did not match the expected pattern:")
        for name in unparsed:
            print(f"  {name}")
    if unjoined:
        print(f"\n{len(unjoined)} pages had no matching results_shard row (idx not found):")
        for name in unjoined:
            print(f"  {name}")


if __name__ == "__main__":
    main()
