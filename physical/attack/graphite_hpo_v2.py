#!/usr/bin/env python3
"""
GRAPHITE hyperparameter search with held-out robustness.

Two design points, chosen to avoid overfitting a config to one sign and to
avoid a selection metric that barely discriminates:
  1. Sweep several real photographed source images, so a winning config is not
     overfit to one sign's geometry/printability.
  2. Select on a held-out robustness metric rather than a single point
     evaluation (pred_adv == target on the raw, untransformed x_adv): with
     num_xforms=100 already used *during* optimization, nearly every config
     "succeeds" on the point check, so it barely discriminates.

This script:
  - Sweeps over the 5 available real photographed source images (spanning 4
    distinct shapes: Stop x2, Give way, No overtaking (trucks), Priority at
    next intersection -- all share the same GTSRB "color" bucket, no color
    diversity is available in the current physical photo set).
  - For each (image, config) evaluates a HELD-OUT robustness metric: after
    attack.generate() finishes, resample K fresh random rotation/gamma/
    blur/crop-offset perturbations (independent of whatever GRAPHITE's
    internal EOT used during optimization) and report the fraction that
    still classify as the target class. This is a much more faithful proxy
    for physical (print + recapture) robustness than a single point check.

Output:
  <physical results>/graphite_hpo_v2/{timestamp}/summary.csv   -- one row per (image, config)
  <physical results>/graphite_hpo_v2/{timestamp}/raw/*.pt       -- x_adv + full metadata per run
"""

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from art.attacks.evasion import GRAPHITEWhiteboxPyTorch
from PIL import Image
from pytorch_ood.utils import ToRGB
from torchvision.transforms import Compose, Resize, ToTensor

import paths  # noqa: E402

from physical.attack.GRAPHITE_whitebox_attack_single_image import (
    IMAGE_SIZE, build_classifier, load_model, make_mask,
)
from physical.attack.graphite_logicood import held_out_views

TARGET_CLASS = 2  # speed limit 50

# 5 distinct real photographed signs.
IMAGES = [
    paths.PHYSICAL_DATA / "images" / "0E8A0939_small.JPG",  # Stop (shape 3)
    paths.PHYSICAL_DATA / "images" / "0E8A0942.JPG",         # Give way (shape 4)
    paths.PHYSICAL_DATA / "images" / "0E8A0943.JPG",         # No overtaking trucks (shape 1)
    paths.PHYSICAL_DATA / "images" / "0E8A0944.JPG",         # Priority at next intersection (shape 0)
    paths.PHYSICAL_DATA / "images" / "0E8A0946.JPG",         # Stop, second instance (shape 3)
]

# 2 min_tr x 3 step_size x 2 mask modes = 12 configs per image, no seed sweep
# (GRAPHITE's internal EOT + the held-out resampling already capture stochastic
# variance).
MIN_TRS = [0.70, 0.80]
STEP_SIZES = [0.00785, 0.0157, 0.0314]
MASK_MODES = ["full", "center-square"]
MASK_SIZE = 24
SEED = 0

FIXED = dict(
    num_xforms=100,
    steps=50,
    first_steps=500,
    patch_removal_size=4.0,
    patch_removal_interval=2.0,
    num_patches_to_remove=4,
    rand_start_epsilon_range=(-0.03137254901960784, 0.03137254901960784),
    rotation_range=(-30.0, 30.0),
    dist_range=(0.0, 0.0),
    gamma_range=(1.0, 2.0),
    crop_percent_range=(-0.03125, 0.03125),
    off_x_range=(-0.03125, 0.03125),
    off_y_range=(-0.03125, 0.03125),
    blur_kernels=[0, 3],
    obj_width=30.0,
    focal=3.0,
    batch_size=64,
)

# This sweep's winner (with MASK_SIZE above), the config every later GRAPHITE run uses.
MIN_TR, STEP_SIZE, MASK_MODE = 0.80, 0.0314, "full"

N_ROBUST_SAMPLES = 50


def graphite_ctor_kwargs(**overrides):
    """``FIXED`` as GRAPHITE constructor kwargs (it also holds ``generate()``'s
    ``obj_width``/``focal``), with ``overrides`` applied."""
    return {k: v for k, v in FIXED.items() if k not in ("obj_width", "focal")} | overrides


def load_source_image(path, trans):
    pil_image = Image.open(path)
    x = trans(pil_image).unsqueeze(0)
    return x.numpy().astype(np.float32)


@torch.no_grad()
def held_out_robust_success(model, x_adv_np, target_class, device, n_samples=N_ROBUST_SAMPLES, seed=1234):
    """
    Independent robustness check: resample fresh random rotation/gamma/blur/
    crop-offset perturbations (same ranges as FIXED, but NOT the ones used
    inside GRAPHITE's own EOT loop) and report fraction still == target.
    Approximates rotation+crop+offset as a single affine warp (perspective/
    distance variation is disabled anyway: dist_range=(0,0) in this setup).
    """
    logits = model(held_out_views(x_adv_np, device, n_samples=n_samples, seed=seed))
    preds = logits.argmax(dim=1)
    return (preds == target_class).float().mean().item()


def run_one(classifier, model, device, trans, image_path, min_tr, step_size, mask_mode, out_dir):
    x_source_np = load_source_image(image_path, trans)
    mask = make_mask(mask_mode, MASK_SIZE)

    clean_scores = classifier.predict(x_source_np)[0]
    pred_clean = int(np.argmax(clean_scores))

    attack = GRAPHITEWhiteboxPyTorch(**graphite_ctor_kwargs(
        classifier=classifier, net_size=(IMAGE_SIZE, IMAGE_SIZE),
        min_tr=min_tr, step_size=step_size,
    ))

    y_target = np.array([TARGET_CLASS], dtype=np.int64)
    start = time.time()
    x_adv = attack.generate(
        x=x_source_np, y=y_target, mask=mask,
        obj_width=FIXED["obj_width"], focal=FIXED["focal"],
    ).astype(np.float32)
    elapsed = time.time() - start

    adv_scores = classifier.predict(x_adv)[0]
    pred_adv = int(np.argmax(adv_scores))
    point_success = pred_adv == TARGET_CLASS

    robust_rate = held_out_robust_success(model, x_adv, TARGET_CLASS, device)

    run_id = f"{image_path.stem}__mintr{min_tr}__step{step_size}__{mask_mode}"
    torch.save(
        {
            "x_source": x_source_np, "x_adv": x_adv,
            "pred_clean": pred_clean, "pred_adv": pred_adv,
            "point_success": point_success, "robust_success_rate": robust_rate,
            "min_tr": min_tr, "step_size": step_size, "mask_mode": mask_mode,
            "image": str(image_path), "elapsed_seconds": elapsed,
        },
        out_dir / "raw" / f"{run_id}.pt",
    )

    return dict(
        image=image_path.name, pred_clean=pred_clean, min_tr=min_tr,
        step_size=step_size, mask_mode=mask_mode, pred_adv=pred_adv,
        point_success=point_success, robust_success_rate=round(robust_rate, 4),
        elapsed_seconds=round(elapsed, 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else paths.physical_results() / "graphite_hpo_v2" / timestamp
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print(f"Output dir: {out_dir}", flush=True)

    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    model = load_model(device)
    classifier = build_classifier(model, device)

    configs = list(itertools.product(MIN_TRS, STEP_SIZES, MASK_MODES))
    total = len(IMAGES) * len(configs)
    print(f"Planned runs: {total} ({len(IMAGES)} images x {len(configs)} configs)", flush=True)

    summary_path = out_dir / "summary.csv"
    fieldnames = [
        "image", "pred_clean", "min_tr", "step_size", "mask_mode",
        "pred_adv", "point_success", "robust_success_rate", "elapsed_seconds",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    run_idx = 0
    for image_path in IMAGES:
        for min_tr, step_size, mask_mode in configs:
            run_idx += 1
            print(
                f"[{run_idx}/{total}] {image_path.name} min_tr={min_tr} "
                f"step_size={step_size} mask={mask_mode}", flush=True,
            )
            row = run_one(classifier, model, device, trans, image_path, min_tr, step_size, mask_mode, out_dir)
            print(f"  -> point_success={row['point_success']} robust_rate={row['robust_success_rate']} "
                  f"({row['elapsed_seconds']:.1f}s)", flush=True)
            with open(summary_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)

    print(f"\nDone. Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
