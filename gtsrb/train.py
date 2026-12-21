#!/usr/bin/env python3
"""
Training script for the GTSRB label / colour / shape sub-models.

Trains one head per invocation with a correctly sized classifier layer. Note that
``torchvision``'s ``wide_resnet50_2(num_classes)`` binds ``num_classes`` positionally to
``pretrained``, which leaves the 1000-way ImageNet ``fc`` in place; ``make_model`` replaces
it explicitly.

The recipe is: the transforms, the
``random_split([35000, 4209], seed 123)``, the optimiser/scheduler, batch size, and -- crucially --
**no normalization**; the models see raw [0, 1] tensors, which is what the GRAPHITE pipeline
assumes.

Usage:
    python -m gtsrb.train --arch wrn40-2 --submodel label --out-name gtsrb/standard/wideresnet/label-net.safetensors
    python -m gtsrb.train --arch resnet-18 --submodel shape --img-size 64 --out-name physical/resnet-18/shape-net.safetensors
"""

import argparse
import warnings

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from torchvision import transforms as T
from torchvision.models import wide_resnet50_2
from torchvision.models.resnet import resnet18
from tqdm import tqdm

import paths
from gtsrb import GTSRB
from models import save_head
from wrn40 import make_wrn40_2
from pytorch_ood.utils import ToRGB, fix_random_seed
from utils import seed_worker

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The column of each head in the ``[label, color, shape]`` target array produced
# by ``gtsrb.GTSRB``; head sizes are ``GTSRB.head_classes``.
SUBMODEL_INDEX = {"label": 0, "color": 1, "shape": 2}

# ``random_split`` sizes and generator seed.
SPLIT = [35000, 4209]
SPLIT_SEED = 123


def make_model(arch, num_classes):
    """Build the backbone with a correctly sized head.

    The ``fc`` replacement matters: without it a ``wide_resnet50_2`` head keeps the
    1000-way ImageNet output.
    """
    if arch == "wrn40-2":
        # Genuine WideResNet-40-2, ImageNet-32 init, normalization folded in so the
        # module's input contract stays raw [0, 1]. See wrn40.py.
        return make_wrn40_2(num_classes)
    if arch == "resnet-18":
        model = resnet18(pretrained=True)
    elif arch == "wideresnet":
        model = wide_resnet50_2(pretrained=True)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# --- Adversarial training -------------------------------------------------------------
# L_inf PGD eps=8/255, alpha=2/255, 7 steps, random start, clamp [0,1], and a mixed
# loss 0.2*CE(clean) + 0.8*CE(adv) over 50 epochs. Do not tune: the released
# adversarially trained checkpoints use exactly this recipe.
AT_EPS = 8 / 255
AT_ALPHA = 2 / 255
AT_STEPS = 7
AT_MIX_NATURAL = 0.2


def pgd_linf(model, x, y, eps=AT_EPS, alpha=AT_ALPHA, steps=AT_STEPS, clamp=(0, 1)):
    """L_inf PGD with random start. Needs gradients -- never call under no_grad()."""
    criterion = nn.CrossEntropyLoss()
    x_nat = x.detach()
    x_adv = (x_nat + torch.empty_like(x_nat).uniform_(-eps, eps)).clamp(*clamp)

    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = criterion(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * torch.sign(grad.detach())
        x_adv = torch.max(torch.min(x_adv, x_nat + eps), x_nat - eps).clamp(*clamp)

    return x_adv.detach()


def get_transforms(img_size):
    train_trans = T.Compose([
        ToRGB(),
        T.Resize((img_size, img_size), antialias=True),
        T.RandomRotation(15),
        T.RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.9, 1.1), shear=5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        T.ToTensor(),
    ])
    test_trans = T.Compose([
        ToRGB(),
        T.Resize((img_size, img_size), antialias=True),
        T.ToTensor(),
    ])
    return train_trans, test_trans


def get_data_loaders(train_trans, test_trans, batch_size=64, num_workers=2):
    data = GTSRB(train=True, transforms=train_trans)
    train_subset, _val_subset = random_split(
        data, SPLIT, generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    test_data = GTSRB(train=False, transforms=test_trans)

    # num_workers is a throughput knob only -- at 32 px this job is dataloader-bound.
    # It does not change the recipe: shuffling is driven by the global seed, and
    # worker_init_fn seeds each worker deterministically.
    kw = dict(num_workers=num_workers, worker_init_fn=seed_worker,
              multiprocessing_context="spawn", persistent_workers=num_workers > 0,
              prefetch_factor=4 if num_workers > 0 else None, pin_memory=True)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, **kw)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, **kw)
    return train_loader, test_loader


def add_wd_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".bias") or "bn" in n.lower() or "norm" in n.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def evaluate(model, loader, att_index):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, y in loader:
            labels = y[:, att_index].to(DEVICE)
            preds = model(inputs.to(DEVICE)).argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return correct / total


def train(args):
    # Checked up front: discovering the collision after an hour of training is useless.
    save_path = paths.WEIGHTS / args.out_name
    if save_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing checkpoint: {save_path}")

    att_index = SUBMODEL_INDEX[args.submodel]
    num_classes = GTSRB.head_classes[args.submodel]

    train_trans, test_trans = get_transforms(args.img_size)
    train_loader, test_loader = get_data_loaders(
        train_trans, test_trans, batch_size=args.batch_size, num_workers=args.num_workers,
    )

    model = make_model(args.arch, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(add_wd_groups(model, wd=5e-4), lr=0.01, momentum=0.9, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for inputs, y in bar:
            labels = y[:, att_index].to(DEVICE)
            inputs = inputs.to(DEVICE)

            if args.adversarial:
                x_adv = pgd_linf(model, inputs, labels)
                optimizer.zero_grad()
                loss = (AT_MIX_NATURAL * criterion(model(inputs), labels)
                        + (1.0 - AT_MIX_NATURAL) * criterion(model(x_adv), labels))
            else:
                optimizer.zero_grad()
                loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

            running_loss = 0.8 * running_loss + 0.2 * loss.item()
            bar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step()

        test_acc = evaluate(model, test_loader, att_index)
        print(f"  Epoch {epoch}: Test accuracy = {test_acc:.4%}", flush=True)

    save_path = paths.WEIGHTS / args.out_name
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_head(model, save_path)
    print(f"Saved model to {save_path}", flush=True)

    final_acc = evaluate(model, test_loader, att_index)
    print(f"Final test accuracy: {final_acc:.4%}", flush=True)
    return final_acc


def parse_args():
    parser = argparse.ArgumentParser(description="Train GTSRB traffic sign sub-models")
    parser.add_argument("--arch", choices=["resnet-18", "wideresnet", "wrn40-2"], required=True)
    parser.add_argument("--submodel", choices=["label", "color", "shape"], required=True)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--adversarial", action="store_true",
        help="PGD adversarial training (eps 8/255, 7 steps); the released networks use --epochs 50",
    )
    parser.add_argument(
        "--out-name", required=True,
        help="Path under data/weights/ to write, e.g. physical/wideresnet/label-net.safetensors",
    )
    return parser.parse_args()


if __name__ == "__main__":
    fix_random_seed(123)
    args = parse_args()
    print(f"Training GTSRB {args.submodel} model with {args.arch} @ {args.img_size}px")
    print(f"  Classes: {GTSRB.head_classes[args.submodel]}")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch_size}  Workers: {args.num_workers}")
    print(f"  Adversarial: {args.adversarial}")
    print(f"  Device: {DEVICE}")
    print(f"  Output: {paths.WEIGHTS / args.out_name}")
    train(args)
