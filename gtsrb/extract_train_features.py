"""
Extract and cache label-head logits + penultimate features over the full
training partition of the 32x32 backbones, for the Mahalanobis fit
(pytorch_ood.detector.Mahalanobis.fit_features), which needs the actual
training population, not the held-out [35000,4209] val split everything
else in this pipeline calibrates against.

Covers both benchmarks: a ``lisa-`` arch reads LISA(train=True), every other
arch the untouched GTSRB training partition (39209 images, no split).
physical/eval/extract_train_features.py reuses ``extract`` for the 64x64 nets.

This script only produces the training-side half of the fit. Eval-time
features come from the attack scripts (attack_standard.py does not cache raw
perturbed images, so they require running the attack).

Idempotent: skips any arch whose output file already exists, so re-running
after adding an arch to this list is cheap.

Output: data/features/<benchmark>/<regime>/<backbone>/train.pt
    {"logits": [N, C], "features": [N, D], "labels": [N]}

Usage:
    conda run -n adv-nesy python -m gtsrb.extract_train_features
"""
import os

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor
from pytorch_ood.utils import ToRGB

import paths
from gtsrb import GTSRB
from models import load_head
from lisa import LISA
from utils import extract_features

# Without a Mahalanobis calibration MLN-OOD silently falls back to the ensemble
# formula, so every backbone with eval-time features needs one.
ARCHS = ["wideresnet", "wideresnet-adv", "resnet-18", "resnet-18-adv",
         "lisa-wideresnet", "lisa-wideresnet-adv"]
IMAGE_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def extract(label_net, data, device):
    """Label logits, pre-logit features and labels of ``label_net`` over ``data``."""
    loader = DataLoader(data, batch_size=256, shuffle=False)
    all_logits, all_features, all_labels = [], [], []
    for x, y in loader:
        x = x.to(device)
        all_logits.append(label_net(x).cpu())
        all_features.append(extract_features(label_net, x).cpu())
        all_labels.append(y[:, 0])

    return {
        "logits": torch.cat(all_logits),
        "features": torch.cat(all_features),
        "labels": torch.cat(all_labels),
    }


def main():
    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    for arch in ARCHS:
        out_path = paths.train_features_path(arch)
        if os.path.exists(out_path):
            print(f"[extract_train_features] {arch}: {out_path} already exists, skipping")
            continue
        if arch.startswith("lisa-"):
            print(f"[extract_train_features] {arch}: running full LISA(train=True)...")
            data = LISA(train=True, download=True, transform=trans)
        else:
            print(f"[extract_train_features] {arch}: running full GTSRB(train=True) (39209 images)...")
            data = GTSRB(train=True, transforms=trans)
        label_net = load_head(paths.WEIGHTS / paths.model_subdir(arch) / "label-net.safetensors", DEVICE)
        d = extract(label_net, data, DEVICE)
        acc = (d["logits"].argmax(1) == d["labels"]).float().mean().item()
        print(f"  n={len(d['labels'])}  label_acc={acc:.4f}  "
              f"features={tuple(d['features'].shape)}  classes={d['labels'].unique().numel()}")
        torch.save(d, out_path)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
