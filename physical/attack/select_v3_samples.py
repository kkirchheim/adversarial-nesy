#!/usr/bin/env python3
"""
Pre-registered sampling for the v3 physical-attack digital adversarial set.

The design aims for full per-class coverage: 3 distinct source images per GTSRB
class (43 x 3 = 129 total), each with a fully uniform-random target class.

Uniqueness: within a class, the 3 dataset indices are sampled without
replacement (rng.sample), so no duplicate source image within a class.
Since GTSRB classes partition the dataset, this also guarantees no
duplicate source image anywhere in the manifest.

pairing_type is recorded as derived metadata only (not a sampling control):
  - same_attribute:        target shares source's (shape, color)
  - same_shape_diff_color: target shares source's shape, different color
  - different_attribute:   target differs in shape

Output: a manifest CSV written once with a fixed seed, BEFORE any attack is
run -- pre-registration.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import paths  # noqa: E402

from gtsrb import GTSRB

SEED = 20260910  # fixed for reproducibility; do not change post-hoc
N_PER_CLASS = 3
NUM_CLASSES = 43


def pairing_type(source_stratum, target_stratum):
    if source_stratum == target_stratum:
        return "same_attribute"
    if source_stratum[0] == target_stratum[0]:
        return "same_shape_diff_color"
    return "different_attribute"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-class", type=int, default=N_PER_CLASS)
    parser.add_argument("--out", type=str,
                         default=str(paths.physical_results() / "physical_v3_manifest.csv"))
    args = parser.parse_args()

    rng = random.Random(SEED)

    dataset = GTSRB(train=False)
    class_to_shape = dataset.class_to_shape
    class_to_color = dataset.class_to_color
    stratum_of = {c: (class_to_shape[c], class_to_color[c]) for c in range(NUM_CLASSES)}

    class_to_indices = defaultdict(list)
    for idx, label in enumerate(dataset.labels):
        class_to_indices[int(label)].append(idx)

    rows = []
    for source_class in range(NUM_CLASSES):
        available = class_to_indices[source_class]
        assert len(available) >= args.n_per_class, (
            f"class {source_class} has only {len(available)} images, "
            f"need {args.n_per_class}"
        )
        chosen_indices = rng.sample(available, args.n_per_class)
        source_stratum = stratum_of[source_class]

        for dataset_index in chosen_indices:
            other_classes = [c for c in range(NUM_CLASSES) if c != source_class]
            target_class = rng.choice(other_classes)
            target_stratum = stratum_of[target_class]

            rows.append({
                "source_dataset_index": dataset_index,
                "source_class": source_class,
                "source_class_name": dataset.class_to_name[source_class],
                "source_shape": source_stratum[0],
                "source_color": source_stratum[1],
                "target_class": target_class,
                "target_class_name": dataset.class_to_name[target_class],
                "target_shape": target_stratum[0],
                "target_color": target_stratum[1],
                "pairing_type": pairing_type(source_stratum, target_stratum),
            })

    rng.shuffle(rows)  # de-correlate class order from generation/shard order

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_unique_sources = len({r["source_dataset_index"] for r in rows})
    print(f"Wrote {len(rows)} source/target pairs to {out_path}")
    print(f"Unique source images: {n_unique_sources} (expected {NUM_CLASSES * args.n_per_class})")
    for pt in ("same_attribute", "same_shape_diff_color", "different_attribute"):
        n = sum(1 for r in rows if r["pairing_type"] == pt)
        print(f"  {pt}: {n}")


if __name__ == "__main__":
    main()
