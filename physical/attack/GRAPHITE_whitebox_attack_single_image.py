#!/usr/bin/env python3
"""
Single-image GRAPHITE whitebox attack with image output.

Usage:
  python GRAPHITE_whitebox_attack_single_image.py \
    --image-path /path/to/image.png \
    --target-class 2 \
    --output-dir results/

Results are saved as:
  {output_dir}/image_clean.png
  {output_dir}/image_adv.png
  {output_dir}/perturbations.png
  {output_dir}/patch_on_white.png
  {output_dir}/patch_transparent.png
  {output_dir}/attack_metadata.pt
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from art.attacks.evasion import GRAPHITEWhiteboxPyTorch
from art.estimators.classification import PyTorchClassifier
from PIL import Image
from pytorch_ood.utils import ToRGB
from torchvision.transforms import Compose, Resize, ToTensor

import paths  # noqa: E402

from gtsrb import GTSRB

IMAGE_SIZE = 64
NUM_CLASSES = 43
MODEL_PATH = paths.physical_weights_dir("resnet-18-64") / "label-net.pt"


def parse_hw_tuple(raw: str, name: str) -> tuple[int, int]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"{name} must consist of exactly two values, e.g. 64,64.")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} must be > 0, got: {(w, h)}.")
    return w, h


def parse_range_tuple(raw: str, name: str) -> tuple[float, float]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"{name} must consist of exactly two values, e.g. -30,30.")
    lo, hi = float(parts[0]), float(parts[1])
    if lo > hi:
        raise ValueError(f"{name}: lower bound cannot be greater than upper bound.")
    return lo, hi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GRAPHITE whitebox attack on a single image and save results as PNG."
    )
    parser.add_argument(
        "--image-path",
        type=str,
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--target-class",
        type=int,
        default=2,
        help="Target class for the attack.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/",
        help="Directory to save output images and metadata.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for reproducibility.",
    )
    parser.add_argument(
        "--net-size",
        type=str,
        default=f"{IMAGE_SIZE},{IMAGE_SIZE}",
        help="net_size for GRAPHITEWhiteboxPyTorch in format w,h.",
    )
    parser.add_argument("--min-tr", type=float, default=0.8)
    parser.add_argument("--num-xforms", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=0.0157)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--first-steps", type=int, default=500)
    parser.add_argument("--patch-removal-size", type=float, default=4.0)
    parser.add_argument("--patch-removal-interval", type=float, default=2.0)
    parser.add_argument("--num-patches-to-remove", type=int, default=4)
    parser.add_argument(
        "--rand-start-epsilon-range",
        type=str,
        default="-0.03137254901960784,0.03137254901960784",
    )
    parser.add_argument("--rotation-range", type=str, default="-30,30")
    parser.add_argument("--dist-range", type=str, default="0,0")
    parser.add_argument("--gamma-range", type=str, default="1,2")
    parser.add_argument("--crop-percent-range", type=str, default="-0.03125,0.03125")
    parser.add_argument("--off-x-range", type=str, default="-0.03125,0.03125")
    parser.add_argument("--off-y-range", type=str, default="-0.03125,0.03125")
    parser.add_argument(
        "--blur-kernels",
        type=str,
        default="0,3",
        help="Comma-separated list of integers, e.g. '0,3' or '0,3,5'.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--mask-mode",
        type=str,
        default="full",
        choices=["full", "center-square"],
        help="Determines where perturbations are allowed.",
    )
    parser.add_argument(
        "--mask-size",
        type=int,
        default=24,
        help="Edge length of the mask for --mask-mode center-square.",
    )
    parser.add_argument(
        "--obj-width",
        type=float,
        default=30.0,
        help="Object width in inches for perspective transformation.",
    )
    parser.add_argument(
        "--focal",
        type=float,
        default=3.0,
        help="Focal length in ft for perspective transformation.",
    )
    return parser.parse_args()


def scores_to_percent(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    is_probability = bool(
        np.all(scores >= 0.0) and np.isclose(np.sum(scores), 1.0, atol=1e-3)
    )
    if is_probability:
        probs = scores
    else:
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
    return (probs * 100.0).astype(np.float32)


def build_topk(
    percent_per_class: np.ndarray,
    class_to_name: dict[int, str],
    top_k: int = 5,
) -> list[dict[str, object]]:
    top_indices = np.argsort(percent_per_class)[::-1][:top_k]
    topk: list[dict[str, object]] = []
    for class_id in top_indices:
        class_id_int = int(class_id)
        topk.append(
            {
                "class_id": class_id_int,
                "class_name": class_to_name[class_id_int],
                "percent": float(percent_per_class[class_id_int]),
            }
        )
    return topk


def load_model(device):
    model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.eval().to(device)
    return model


def build_classifier(model, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    return PyTorchClassifier(
        model=model,
        clip_values=(0.0, 1.0),
        loss=criterion,
        optimizer=optimizer,
        input_shape=(3, IMAGE_SIZE, IMAGE_SIZE),
        nb_classes=NUM_CLASSES,
        device_type="gpu" if torch.cuda.is_available() else "cpu",
    )


def make_mask(mode: str, mask_size: int) -> np.ndarray:
    if mode == "full":
        return np.ones((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    if mask_size <= 0 or mask_size > IMAGE_SIZE:
        raise ValueError(f"mask_size must be in [1, {IMAGE_SIZE}], got: {mask_size}.")

    mask = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    y0 = (IMAGE_SIZE - mask_size) // 2
    x0 = (IMAGE_SIZE - mask_size) // 2
    mask[:, :, y0 : y0 + mask_size, x0 : x0 + mask_size] = 1.0
    return mask


def parse_blur_kernels(raw: str) -> list[int]:
    kernels = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not kernels:
        raise ValueError("blur_kernels cannot be empty.")
    if any(kernel < 0 for kernel in kernels):
        raise ValueError("blur_kernels cannot contain negative values.")
    return kernels


def tensor_to_image(tensor: np.ndarray) -> Image.Image:
    """Convert tensor [1, 3, H, W] with values in [0, 1] to PIL Image."""
    img_np = tensor[0].transpose(1, 2, 0)
    img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np)


def tensor_to_rgba_image(tensor: np.ndarray, alpha_mask: np.ndarray) -> Image.Image:
    """Convert RGB tensor and binary mask to an RGBA PIL Image (transparent outside mask)."""
    rgb = tensor[0].transpose(1, 2, 0)
    rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    alpha = (alpha_mask[0, 0] * 255).clip(0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    return Image.fromarray(rgba, mode="RGBA")


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    net_size = parse_hw_tuple(args.net_size, "net_size")
    rand_start_epsilon_range = parse_range_tuple(
        args.rand_start_epsilon_range, "rand_start_epsilon_range"
    )
    rotation_range = parse_range_tuple(args.rotation_range, "rotation_range")
    dist_range = parse_range_tuple(args.dist_range, "dist_range")
    gamma_range = parse_range_tuple(args.gamma_range, "gamma_range")
    crop_percent_range = parse_range_tuple(args.crop_percent_range, "crop_percent_range")
    off_x_range = parse_range_tuple(args.off_x_range, "off_x_range")
    off_y_range = parse_range_tuple(args.off_y_range, "off_y_range")
    blur_kernels = parse_blur_kernels(args.blur_kernels)
    mask = make_mask(args.mask_mode, args.mask_size)

    trans = Compose([
        ToRGB(),
        ToTensor(),
        Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print(f"Image: {image_path}", flush=True)
    print(f"Target class: {args.target_class}", flush=True)

    pil_image = Image.open(image_path)
    x_source = trans(pil_image)
    x_source_np = x_source.unsqueeze(0).numpy().astype(np.float32)

    model = load_model(device)
    classifier = build_classifier(model, device)

    clean_scores = classifier.predict(x_source_np)[0]
    pred_clean = int(np.argmax(clean_scores))
    clean_percent = scores_to_percent(clean_scores)

    test_data = GTSRB(train=False, transforms=trans)
    clean_top5 = build_topk(clean_percent, test_data.class_to_name, top_k=5)

    print(f"Clean prediction: {pred_clean}", flush=True)
    print(f"Top-5 clean: {clean_top5}", flush=True)

    if pred_clean == args.target_class:
        print(
            f"Image is already classified as target class {args.target_class}. "
            f"Skipping attack.",
            flush=True,
        )
        x_adv = x_source_np.copy()
        pred_adv = pred_clean
        adv_percent = clean_percent.copy()
        adv_top5 = list(clean_top5)
        attack_success = True
        elapsed_time = 0.0
    else:
        print("Starting GRAPHITEWhiteboxPyTorch attack...", flush=True)
        attack = GRAPHITEWhiteboxPyTorch(
            classifier=classifier,
            net_size=net_size,
            min_tr=args.min_tr,
            num_xforms=args.num_xforms,
            step_size=args.step_size,
            steps=args.steps,
            first_steps=args.first_steps,
            patch_removal_size=args.patch_removal_size,
            patch_removal_interval=args.patch_removal_interval,
            num_patches_to_remove=args.num_patches_to_remove,
            rand_start_epsilon_range=rand_start_epsilon_range,
            rotation_range=rotation_range,
            dist_range=dist_range,
            gamma_range=gamma_range,
            crop_percent_range=crop_percent_range,
            off_x_range=off_x_range,
            off_y_range=off_y_range,
            blur_kernels=blur_kernels,
            batch_size=args.batch_size,
        )

        start_time = time.time()
        x_adv = attack.generate(
            x=x_source_np,
            y=np.array([args.target_class], dtype=np.int64),
            mask=mask,
            obj_width=args.obj_width,
            focal=args.focal,
        ).astype(np.float32)
        elapsed_time = time.time() - start_time
        print(f"Attack completed in {elapsed_time:.2f}s ({elapsed_time / 60:.2f} min)", flush=True)

        adv_scores = classifier.predict(x_adv)[0]
        pred_adv = int(np.argmax(adv_scores))
        adv_percent = scores_to_percent(adv_scores)
        adv_top5 = build_topk(adv_percent, test_data.class_to_name, top_k=5)
        attack_success = pred_adv == args.target_class

    print(f"Adversarial prediction: {pred_adv}", flush=True)
    print(f"Attack success: {attack_success}", flush=True)
    print(f"Top-5 adversarial: {adv_top5}", flush=True)

    clean_image = tensor_to_image(x_source_np)
    adv_image = tensor_to_image(x_adv)

    perturbations = x_adv - x_source_np
    perturbations_vis = np.zeros_like(perturbations)
    for c in range(perturbations.shape[1]):
        channel = perturbations[:, c : c + 1]
        ch_min = channel.min()
        ch_max = channel.max()
        if ch_max > ch_min:
            perturbations_vis[:, c : c + 1] = (channel - ch_min) / (ch_max - ch_min)
        else:
            perturbations_vis[:, c : c + 1] = 0.5
    perturbations_image = tensor_to_image(perturbations_vis)

    patch_on_white = x_adv * mask + 1.0 * (1.0 - mask)
    patch_white_image = tensor_to_image(patch_on_white)
    patch_transparent_image = tensor_to_rgba_image(x_adv, mask)

    clean_path = output_dir / "image_clean.png"
    adv_path = output_dir / "image_adv.png"
    pert_path = output_dir / "perturbations.png"
    patch_white_path = output_dir / "patch_on_white.png"
    patch_transparent_path = output_dir / "patch_transparent.png"

    clean_image.save(clean_path)
    adv_image.save(adv_path)
    perturbations_image.save(pert_path)
    patch_white_image.save(patch_white_path)
    patch_transparent_image.save(patch_transparent_path)

    print(f"Saved clean image: {clean_path}", flush=True)
    print(f"Saved adversarial image: {adv_path}", flush=True)
    print(f"Saved perturbations: {pert_path}", flush=True)
    print(f"Saved printable patch (white bg): {patch_white_path}", flush=True)
    print(f"Saved printable patch (transparent): {patch_transparent_path}", flush=True)

    metadata = {
        "image_path": str(image_path),
        "target_class": int(args.target_class),
        "pred_clean": int(pred_clean),
        "pred_adv": int(pred_adv),
        "attack_success": bool(attack_success),
        "elapsed_seconds": float(elapsed_time),
        "percent_per_class_clean": clean_percent.tolist(),
        "percent_per_class_adv": adv_percent.tolist(),
        "top5_clean": clean_top5,
        "top5_adv": adv_top5,
        "x_clean": torch.from_numpy(x_source_np),
        "x_adv": torch.from_numpy(x_adv),
        "perturbations": torch.from_numpy(perturbations),
    }
    metadata_path = output_dir / "attack_metadata.pt"
    torch.save(metadata, metadata_path)
    print(f"Saved metadata: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
