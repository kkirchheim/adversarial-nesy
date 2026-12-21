#!/usr/bin/env python3
"""Render viewable/printable examples from an existing Logic-OOD attack run.

``run_logicood_attack.py`` saves only tensors (``x_source``, ``x_adv``, trace);
unlike ``generate_v3_adversarials.py`` it never writes PNGs.  So an arm that has
been fully computed still has no artifact you can look at, print, or hand to a
reader.  This script closes that gap **without recomputing anything**: it reads
the ``.pt`` files an arm already produced and writes

    <out>/images/{class_id}_{slug}/idx{N}_tgt{T}/input.png
    <out>/images/{class_id}_{slug}/idx{N}_tgt{T}/output.png
    <out>/manifest.csv
    <out>/comparisons/{class_id}_{slug}/idx{N}_tgt{T}.png   (unless --no-comparisons)

The manifest deliberately carries the *vanilla* fieldnames
(``generate_v3_adversarials.py``) so downstream tooling -- notably
``generate_v3_print_pdfs.py`` -- reads it unchanged, plus the KB columns the
label-only arm has no analogue for.

Joins are on ``source_dataset_index``, never ``manifest_row``: the latter is a
within-shard counter (``run_logicood_attack.py`` enumerates after the shard
slice) and collides across shards.

Besides the ``logicood_adaptive/{adaptive,baseline}``
arms, it exports any arm:

- ``--arm-dir`` takes a path relative to ``results/`` and takes precedence over
  ``--arm`` (which resolves to ``logicood_adaptive/<arm>``).
- ``--manifest``/``--source-class-col``/``--source-name-col``/``--pairing-col``
  let a non-v3 source manifest (e.g. LISA's, with ``lisa_class``/
  ``lisa_class_name`` and no ``pairing_type``) join without being reshaped into
  the GTSRB v3 schema.
- ``--success-field``/``--robust-field`` pick which raw CSV column is *the*
  success predicate for this arm (default ``evaded``/``robust_evaded``) --
  Concept Inconsistency's true predicate is ``ci_success``/``robust_ci``; its
  ``evaded``/``robust_evaded`` columns are inherited from the shared writer and
  are NOT what "evaded" means for that attack. The selected values are written
  into the manifest's ``evaded``/``robust_evaded`` output columns (so
  downstream tooling keeps working unchanged), the raw originals are preserved
  in ``evaded_raw``/``robust_evaded_raw``, and which column was actually used
  is recorded in ``success_field_used``/``robust_field_used`` so a reader can't
  repeat the mistake.
- ``--compare-dir``/``--compare-label`` generalise the "vanilla" slot of the
  3-panel comparison sheet to any prior export (e.g. a control arm standing in
  for "vanilla" when no true label-only baseline exists over that source set).
"""

from __future__ import annotations

import argparse
import csv
import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import paths  # noqa: E402
from physical.attack.process_v3_photos import slugify

RESULTS = paths.physical_results()
V3_MANIFEST = RESULTS / "physical_v3_manifest.csv"
VANILLA_DIR = RESULTS / "physical_v3_digital"
LOGICOOD_DIR = RESULTS / "physical_v3_logicood"
PROTECTED_DIRS = (VANILLA_DIR, LOGICOOD_DIR)

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# Vanilla fieldnames first, so a reader of either manifest sees the same columns
# in the same order; the KB columns follow.
FIELDNAMES = [
    "input_path", "output_path",
    "source_dataset_index", "source_class", "source_class_name",
    "target_class", "target_class_name", "pairing_type",
    "pred_clean", "pred_adv", "attack_success", "robust_success_rate",
    "min_tr", "step_size", "mask_mode", "elapsed_seconds", "shard",
    # --- Logic-OOD specific: no label-only analogue ---
    "arm", "kb_consistent", "evaded", "robust_evaded",
    "pred_clean_color", "pred_clean_shape",
    "pred_adv_color", "pred_adv_shape", "target_color", "target_shape",
    "transform_robustness", "mask_px", "clean_flagged",
    # --- provenance for a non-default --success-field/--robust-field ---
    "success_field_used", "robust_field_used", "evaded_raw", "robust_evaded_raw",
]


def as_hwc(x) -> np.ndarray:
    """Squeeze a saved tensor/array to float HWC in [0, 1]."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 3 and a.shape[0] == 3:
        a = np.transpose(a, (1, 2, 0))
    return np.clip(a, 0.0, 1.0)


def save_png(x, path: Path) -> None:
    Image.fromarray((as_hwc(x) * 255).round().astype(np.uint8)).save(path)


def truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


@dataclass(frozen=True)
class Pair:
    """One (source image, target class) attack, keyed the only safe way."""
    index: int
    target: int


def pair_key(r: dict, target_col: str, index_only: bool) -> Pair:
    """A row's join key; ``index_only`` (--join-index-only) puts a 0 placeholder for the target."""
    return Pair(int(r["source_dataset_index"]), 0 if index_only else int(r[target_col]))


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_arm_rows(arm_dir: Path, target_col: str = "target_class",
                   index_only: bool = False) -> dict[Pair, dict]:
    files = sorted(glob.glob(str(arm_dir / "results_shard*.csv")))
    if not files:
        raise SystemExit(f"no results_shard*.csv under {arm_dir}")
    rows: dict[Pair, dict] = {}
    for p in files:
        for r in load_csv(Path(p)):
            key = pair_key(r, target_col, index_only)
            if key in rows:
                raise SystemExit(f"duplicate pair {key} across shards -- refusing to guess "
                                  f"(index_only={index_only}: does this arm have more than "
                                  f"one row per source_dataset_index?)")
            rows[key] = r
    return rows


def panel(img: np.ndarray, scale: int) -> Image.Image:
    im = Image.fromarray((img * 255).round().astype(np.uint8))
    return im.resize((im.width * scale, im.height * scale), Image.NEAREST)


def comparison(clean, vanilla_adv, ours_adv, captions, compare_label, scale=5) -> Image.Image:
    """Three panels side by side: clean | comparison arm | this arm."""
    tiles = [panel(clean, scale), panel(vanilla_adv, scale), panel(ours_adv, scale)]
    pad, top, bottom = 10, 26, 46
    w = sum(t.width for t in tiles) + pad * (len(tiles) + 1)
    h = top + tiles[0].height + bottom
    sheet = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(FONT_PATH, 11)
        head = ImageFont.truetype(FONT_PATH, 12)
    except OSError:                     # font package absent -- degrade, don't fail
        font = head = ImageFont.load_default()

    x = pad
    titles = ["clean", compare_label, "this arm"]
    for tile, title, cap in zip(tiles, titles, captions):
        draw.text((x, 6), title, fill="black", font=head)
        sheet.paste(tile, (x, top))
        y = top + tile.height + 4
        for line in cap:
            draw.text((x, y), line, fill="black", font=font)
            y += 14
        x += tile.width + pad
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="adaptive",
                    help="subdirectory of results/logicood_adaptive/ to export "
                         "(ignored if --arm-dir is given)")
    ap.add_argument("--arm-dir", default=None,
                    help="path relative to results/ holding results_shard*.csv + raw/ "
                         "-- overrides --arm, lets any arm (not just logicood_adaptive/*) export")
    ap.add_argument("--manifest", default=None,
                    help="path relative to results/ to join against "
                         "(default physical_v3_manifest.csv)")
    ap.add_argument("--source-class-col", default="source_class",
                    help="column in --manifest giving the numeric source class")
    ap.add_argument("--source-name-col", default="source_class_name",
                    help="column in --manifest giving the source class name")
    ap.add_argument("--pairing-col", default="pairing_type",
                    help="column in --manifest to write into the output's pairing_type "
                         "(e.g. violation_kind for the LISA manifest, which has no pairing_type)")
    ap.add_argument("--target-col", default="target_class",
                    help="column in the arm's results CSV to join on as the target class "
                         "(e.g. manifest_target for Concept Inconsistency, whose own "
                         "target_class is the pinned clean prediction -- 'stay this label, break "
                         "the attributes' -- not the v3 manifest's random target)")
    ap.add_argument("--join-index-only", action="store_true",
                    help="join purely on source_dataset_index, ignoring --target-col -- for "
                         "an untargeted arm whose results CSV target_class is a sentinel "
                         "(e.g. -1 for the untargeted-evasion arm, which has no per-row "
                         "target). Requires one row per source_dataset_index on both sides. "
                         "The reported target_class is still read from the manifest.")
    ap.add_argument("--success-field", default="evaded",
                    help="column in the arm's results CSV that is this attack's success "
                         "predicate -- written into the output manifest's evaded column")
    ap.add_argument("--robust-field", default="robust_evaded",
                    help="column in the arm's results CSV that is this attack's held-out "
                         "success predicate -- written into robust_evaded")
    ap.add_argument("--raw-pattern", default="*_idx{idx}_tgt{tgt}.pt",
                    help="glob pattern for the raw .pt blob under <arm-dir>/raw/, with "
                         "{idx} and {tgt} placeholders (e.g. '*_idx{idx}_pin{tgt}.pt' for "
                         "Concept Inconsistency, or '*_idx{idx}.pt' for an arm with no "
                         "per-target file suffix, like the untargeted-evasion arms)")
    ap.add_argument("--raw-target-col", default=None,
                    help="column in the arm's results CSV supplying {tgt} in --raw-pattern "
                         "(default: same value as --target-col / the join key)")
    ap.add_argument("--compare-dir", default=None,
                    help="path relative to results/ holding a manifest.csv to use as the "
                         "middle comparison panel (default physical_v3_digital, the vanilla set)")
    ap.add_argument("--compare-label", default="GRAPHITE (label-only)",
                    help="title of the middle comparison panel")
    ap.add_argument("--out-name", default="physical_v3_logicood",
                    help="output directory name under results/")
    ap.add_argument("--no-comparisons", action="store_true",
                    help="skip the 3-panel clean/comparison/ours sheets")
    args = ap.parse_args()

    arm_dir = RESULTS / args.arm_dir if args.arm_dir else RESULTS / "logicood_adaptive" / args.arm
    manifest_path = RESULTS / args.manifest if args.manifest else V3_MANIFEST
    compare_dir = RESULTS / args.compare_dir if args.compare_dir else VANILLA_DIR
    out_dir = RESULTS / args.out_name
    if any(out_dir.resolve() == p.resolve() for p in PROTECTED_DIRS):
        raise SystemExit("refusing to write into a printed/existing set "
                          f"({', '.join(str(p) for p in PROTECTED_DIRS)})")

    manifest = {pair_key(r, "target_class", args.join_index_only): r for r in load_csv(manifest_path)}
    arm_rows = load_arm_rows(arm_dir, args.target_col, index_only=args.join_index_only)

    vanilla = {}
    if not args.no_comparisons:
        for r in load_csv(compare_dir / "manifest.csv"):
            vanilla[pair_key(r, "target_class", args.join_index_only)] = r

    missing = set(manifest) - set(arm_rows)
    extra = set(arm_rows) - set(manifest)
    print(f"arm_dir={arm_dir}  manifest={manifest_path.name}  pairs={len(arm_rows)}  "
          f"manifest_rows={len(manifest)}  missing={len(missing)}  extra={len(extra)}")
    if missing:
        print(f"  WARNING: {len(missing)} manifest pairs absent from this arm")

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    records = []
    # Always the fully-qualified results/ path, never the bare --arm shorthand --
    # a printed sheet has no code nearby to resolve "adaptive" back to
    # logicood_adaptive/adaptive once it's separated from this repo.
    arm_label = args.arm_dir or f"logicood_adaptive/{args.arm}"

    for n, key in enumerate(sorted(arm_rows, key=lambda k: (k.index, k.target)), start=1):
        row, man = arm_rows[key], manifest.get(key)
        if man is None:
            print(f"  skip idx{key.index}_tgt{key.target}: not in the v3 manifest")
            continue

        raw_tgt = row[args.raw_target_col] if args.raw_target_col else key.target
        pattern = args.raw_pattern.format(idx=key.index, tgt=raw_tgt)
        blobs = sorted(glob.glob(str(arm_dir / "raw" / pattern)))
        if len(blobs) != 1:
            raise SystemExit(f"expected exactly one raw blob for {key} (pattern {pattern!r}), "
                              f"found {len(blobs)}")
        d = torch.load(blobs[0], map_location="cpu", weights_only=False)

        src_class = int(man[args.source_class_col])
        src_class_name = man[args.source_name_col]
        # The manifest's own target_class, not the join key -- under --join-index-only the
        # key's target is a placeholder (0), and even without it (e.g. Concept Inconsistency's
        # --target-col manifest_target) the manifest is the authoritative display value.
        out_target = int(man["target_class"])
        rel = (Path("images") / f"{src_class:02d}_{slugify(src_class_name)}"
               / f"idx{key.index}_tgt{out_target}")
        (out_dir / rel).mkdir(parents=True, exist_ok=True)
        save_png(d["x_source"], out_dir / rel / "input.png")
        save_png(d["x_adv"], out_dir / rel / "output.png")

        records.append({
            "input_path": str(rel / "input.png"),
            "output_path": str(rel / "output.png"),
            "source_dataset_index": key.index,
            "source_class": src_class,
            "source_class_name": src_class_name,
            "target_class": out_target,
            "target_class_name": man["target_class_name"],
            "pairing_type": man.get(args.pairing_col, ""),
            "pred_clean": row["pred_clean_label"],
            "pred_adv": row["pred_adv_label"],
            # This arm's own success/robustness predicate (args.success_field /
            # args.robust_field), not the raw targeted_success/robust_label columns --
            # those are meaningless sentinels (constant -1) for an untargeted arm, and
            # for Concept Inconsistency they measure "hit the random label", not
            # ci_success. Same value the "evaded"/"robust_evaded" fields below carry;
            # duplicated under the vanilla fieldnames so a printed caption that reads
            # "success=" isn't looking at a different, wrong predicate than "evaded=".
            "attack_success": row[args.success_field],
            "robust_success_rate": row[args.robust_field],
            "min_tr": 0.80, "step_size": 0.0314, "mask_mode": "full",
            "elapsed_seconds": row["elapsed_s"], "shard": "",
            "arm": arm_label,
            "kb_consistent": row["kb_consistent"],
            "evaded": row[args.success_field],
            "robust_evaded": row[args.robust_field],
            "success_field_used": args.success_field,
            "robust_field_used": args.robust_field,
            "evaded_raw": row.get("evaded", ""),
            "robust_evaded_raw": row.get("robust_evaded", ""),
            "pred_clean_color": row["pred_clean_color"],
            "pred_clean_shape": row["pred_clean_shape"],
            "pred_adv_color": row["pred_adv_color"],
            "pred_adv_shape": row["pred_adv_shape"],
            "target_color": row["target_color"],
            "target_shape": row["target_shape"],
            "transform_robustness": row["transform_robustness"],
            "mask_px": row["mask_px"],
            "clean_flagged": row["clean_flagged"],
        })

        if not args.no_comparisons and key in vanilla:
            v = vanilla[key]
            sheet = comparison(
                as_hwc(d["x_source"]),
                np.asarray(Image.open(compare_dir / v["output_path"]).convert("RGB"),
                           dtype=np.float32) / 255.0,
                as_hwc(d["x_adv"]),
                [
                    [f"src {src_class} {src_class_name[:22]}",
                     f"tgt {out_target} {man['target_class_name'][:22]}",
                     man.get(args.pairing_col, "")],
                    [f"pred {v['pred_adv']}  hit={v['attack_success']}",
                     f"robust {float(v['robust_success_rate']):.2f}",
                     f"evaded={v.get('evaded', 'n/a')}"],
                    [f"pred {row['pred_adv_label']}  hit={truthy(row[args.success_field])}",
                     f"robust {float(row[args.robust_field]):.2f}",
                     f"kb={truthy(row['kb_consistent'])}  EVADED={truthy(row[args.success_field])}"],
                ],
                args.compare_label,
            )
            cmp_dir = out_dir / "comparisons" / rel.parent.name
            cmp_dir.mkdir(parents=True, exist_ok=True)
            sheet.save(cmp_dir / f"idx{key.index}_tgt{out_target}.png")

        if n % 25 == 0 or n == len(arm_rows):
            print(f"  [{n}/{len(arm_rows)}] exported")

    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(records)

    ev = sum(truthy(r["evaded"]) for r in records)
    ts = sum(truthy(r["attack_success"]) for r in records)
    kb = sum(truthy(r["kb_consistent"]) for r in records)
    n = len(records)
    print(f"\nwrote {2 * n} PNGs + manifest.csv under {out_dir}")
    print(f"  targeted {ts}/{n} = {ts / n:.3f} | kb {kb}/{n} = {kb / n:.3f} | "
          f"evaded {ev}/{n} = {ev / n:.3f}")


if __name__ == "__main__":
    main()
