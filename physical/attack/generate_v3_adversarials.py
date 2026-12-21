#!/usr/bin/env python3
"""
Generate digital GRAPHITE adversarials for the v3 manifest
(results/physical_v3_manifest.csv, 129 pairs = 3 random source images per
GTSRB class x uniform-random target), using the winning config from the
graphite_hpo_v2.py multi-image, robustness-aware sweep:

    min_tr=0.8, step_size=0.0314, mask_mode=full

Designed to be run as one of several parallel shards, each pinned to its
own GPU via CUDA_VISIBLE_DEVICES (set by the launching shell, not this
script -- inside a shard process, "cuda" always means the single GPU
that shard was given).

Besides the raw/*.pt tensors, this
script also writes viewable PNG input/output images into a
class-name-keyed directory tree, since the intent is to eventually print
and re-photograph these:

Output (results/physical_v3_digital/):
  images/{class_id}_{class_slug}/idx{N}_tgt{T}/input.png
  images/{class_id}_{class_slug}/idx{N}_tgt{T}/output.png
  raw/idx{N}_src{S}_tgt{T}.pt          -- full-precision tensors + metadata
  manifest_shard{i}.csv                 -- one row per pair this shard processed
"""

import argparse
import csv
import re
import time

import numpy as np
import torch
from art.attacks.evasion import GRAPHITEWhiteboxPyTorch
from PIL import Image
from pytorch_ood.utils import ToRGB
from torchvision.transforms import Compose, Resize, ToTensor

import paths  # noqa: E402

from gtsrb import GTSRB
from physical.attack.GRAPHITE_whitebox_attack_single_image import (
    IMAGE_SIZE, build_classifier, load_model, make_mask,
)
# The winning config of graphite_hpo_v2.py's multi-image robustness sweep.
from physical.attack.graphite_hpo_v2 import (
    FIXED, MASK_MODE, MASK_SIZE, MIN_TR, STEP_SIZE, graphite_ctor_kwargs,
    held_out_robust_success,
)

MANIFEST_PATH = paths.physical_results() / "physical_v3_manifest.csv"
OUT_DIR = paths.physical_results() / "physical_v3_digital"

SEED = 0


def slugify(name):
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def load_manifest():
    with open(MANIFEST_PATH, newline="") as f:
        return list(csv.DictReader(f))


def save_png(x, path):
    img = np.transpose(np.clip(x, 0, 1), (1, 2, 0))
    Image.fromarray((img * 255).round().astype(np.uint8)).save(path)


def run_one(classifier, model, device, test_data, row, mask, shard_idx):
    dataset_index = int(row["source_dataset_index"])
    source_class = int(row["source_class"])
    target_class = int(row["target_class"])

    x_source, _ = test_data[dataset_index]
    if not isinstance(x_source, torch.Tensor):
        x_source = ToTensor()(x_source)
    x_source_np = x_source.unsqueeze(0).numpy().astype(np.float32)

    clean_scores = classifier.predict(x_source_np)[0]
    pred_clean = int(np.argmax(clean_scores))

    attack = GRAPHITEWhiteboxPyTorch(**graphite_ctor_kwargs(
        classifier=classifier, net_size=(IMAGE_SIZE, IMAGE_SIZE),
        min_tr=MIN_TR, step_size=STEP_SIZE,
    ))

    y_target = np.array([target_class], dtype=np.int64)
    start = time.time()
    x_adv = attack.generate(
        x=x_source_np, y=y_target, mask=mask,
        obj_width=FIXED["obj_width"], focal=FIXED["focal"],
    ).astype(np.float32)
    elapsed = time.time() - start

    adv_scores = classifier.predict(x_adv)[0]
    pred_adv = int(np.argmax(adv_scores))
    attack_success = pred_adv == target_class

    robust_rate = held_out_robust_success(model, x_adv, target_class, device)

    class_dir = OUT_DIR / "images" / f"{source_class:02d}_{slugify(row['source_class_name'])}"
    sample_dir = class_dir / f"idx{dataset_index}_tgt{target_class}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    input_path = sample_dir / "input.png"
    output_path = sample_dir / "output.png"
    save_png(x_source_np[0], input_path)
    save_png(x_adv[0], output_path)

    run_id = f"idx{dataset_index}_src{source_class}_tgt{target_class}"
    torch.save(
        {
            "x_source": x_source_np, "x_adv": x_adv,
            "pred_clean": pred_clean, "pred_adv": pred_adv,
            "attack_success": attack_success, "robust_success_rate": robust_rate,
            "min_tr": MIN_TR, "step_size": STEP_SIZE, "mask_mode": MASK_MODE,
            "source_dataset_index": dataset_index, "target_class": target_class,
            "elapsed_seconds": elapsed, "manifest_row": row,
        },
        OUT_DIR / "raw" / f"{run_id}.pt",
    )

    return dict(
        input_path=str(input_path.relative_to(OUT_DIR)),
        output_path=str(output_path.relative_to(OUT_DIR)),
        source_dataset_index=dataset_index,
        source_class=source_class, source_class_name=row["source_class_name"],
        target_class=target_class, target_class_name=row["target_class_name"],
        pairing_type=row["pairing_type"],
        pred_clean=pred_clean, pred_adv=pred_adv,
        attack_success=attack_success, robust_success_rate=round(robust_rate, 4),
        min_tr=MIN_TR, step_size=STEP_SIZE, mask_mode=MASK_MODE,
        elapsed_seconds=round(elapsed, 2), shard=shard_idx,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "raw").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[shard {args.shard}/{args.num_shards}] Device: {device}", flush=True)
    print(f"[shard {args.shard}] Config: min_tr={MIN_TR} step_size={STEP_SIZE} mask_mode={MASK_MODE}", flush=True)

    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    test_data = GTSRB(train=False, transforms=trans)

    model = load_model(device)
    classifier = build_classifier(model, device)
    mask = make_mask(MASK_MODE, MASK_SIZE)

    all_rows = load_manifest()
    rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard]
    total = len(rows)
    print(f"[shard {args.shard}] Planned runs: {total} (of {len(all_rows)} total)", flush=True)

    summary_path = OUT_DIR / f"manifest_shard{args.shard}.csv"
    fieldnames = [
        "input_path", "output_path",
        "source_dataset_index", "source_class", "source_class_name",
        "target_class", "target_class_name", "pairing_type",
        "pred_clean", "pred_adv", "attack_success", "robust_success_rate",
        "min_tr", "step_size", "mask_mode", "elapsed_seconds", "shard",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    for i, row in enumerate(rows, start=1):
        print(
            f"[shard {args.shard}] [{i}/{total}] idx={row['source_dataset_index']} "
            f"{row['source_class_name']} -> {row['target_class_name']} "
            f"({row['pairing_type']})", flush=True,
        )
        out_row = run_one(classifier, model, device, test_data, row, mask, args.shard)
        print(
            f"[shard {args.shard}]   -> pred_clean={out_row['pred_clean']} pred_adv={out_row['pred_adv']} "
            f"attack_success={out_row['attack_success']} "
            f"robust_rate={out_row['robust_success_rate']} "
            f"({out_row['elapsed_seconds']:.1f}s)", flush=True,
        )
        with open(summary_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(out_row)

    print(f"[shard {args.shard}] Done. Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
