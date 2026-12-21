"""
Extract and cache label-head logits + penultimate features over the full,
untouched GTSRB training partition (39209 images, no split) for the two
64x64 physical-attack backbones. Feeds Mahalanobis's per-class-Gaussian fit
(pytorch_ood.detector.Mahalanobis.fit_features), which -- unlike everything
else in this backbone family (MLN, calibrated on the held-out
[35000, 4209] val split) -- needs the actual training population, matching
the original method's own convention (Lee et al. 2018).

Label head only (43-dim logits, 128-dim pre-logit features), not shape/color
-- Mahalanobis is a single-classifier method.

Output: data/features/physical/<backbone>/train.pt
    {"logits": [39209, 43], "features": [39209, 128], "labels": [39209]}

The loop is gtsrb/extract_train_features.py's ``extract``.

Usage:
    conda run -n adv-nesy python -m physical.eval.extract_train_features
"""
import torch
from torchvision.transforms import Compose, Resize, ToTensor
from pytorch_ood.utils import ToRGB

import paths
from physical.eval import common as C
from gtsrb import GTSRB
from gtsrb.extract_train_features import extract


def main():
    trans = Compose([ToRGB(), ToTensor(), Resize((C.IMAGE_SIZE, C.IMAGE_SIZE), antialias=True)])
    for arch in C.ARCHS:
        print(f"[extract_train_features] {arch}: running full GTSRB(train=True) (39209 images)...")
        label_net, _, _ = C.models(arch)
        d = extract(label_net, GTSRB(train=True, transforms=trans), C.DEVICE)
        acc = (d["logits"].argmax(1) == d["labels"]).float().mean().item()
        print(f"  n={len(d['labels'])}  label_acc={acc:.4f}  "
              f"features={tuple(d['features'].shape)}  classes={d['labels'].unique().numel()}")
        out_path = paths.physical_features_dir(arch) / "train.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(d, out_path)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
