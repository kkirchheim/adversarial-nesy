#!/usr/bin/env python3
"""
Training script for LISA traffic sign classifiers (label and shape sub-models).

Usage:
    python -m lisa.train --arch wrn40-2 --submodel label
    python -m lisa.train --arch wrn40-2 --submodel shape --adversarial --epochs 50
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# The backbone, transforms, weight-decay groups, adversarial-training PGD and
# evaluation are GTSRB's, op for op. The training loop below is not shared: its
# adversarial branch runs the adversarial forward pass before the clean one, the
# reverse of gtsrb.train, which changes the BatchNorm running statistics.
from gtsrb.train import (AT_ALPHA, AT_EPS, AT_STEPS, DEVICE, add_wd_groups, evaluate,
                         get_transforms, make_model, pgd_linf)
from lisa import LISA
from models import save_head
from pytorch_ood.utils import fix_random_seed
from utils import seed_worker

import paths

# Column of each head in the ``[label, shape]`` target array; sizes are LISA.head_classes.
SUBMODEL_INDEX = {"label": 0, "shape": 1}
IMG_SIZE = 32  # every backbone takes 32x32 input


def get_data_loaders(train_trans, test_trans, batch_size=64, num_workers=2):
    # Anchored to the repo via paths.DATA, not to the working directory.
    train_data = LISA(train=True, download=True, transform=train_trans)
    test_data = LISA(train=False, download=True, transform=test_trans)

    # Split training data into train/val (90/10); the val part is unused, but the
    # split decides which 90% train.
    n_train = int(len(train_data) * 0.9)
    n_val = len(train_data) - n_train
    train_subset, _val_subset = random_split(
        train_data, [n_train, n_val],
        generator=torch.Generator().manual_seed(123),
    )

    kw = dict(num_workers=num_workers, worker_init_fn=seed_worker,
              multiprocessing_context="spawn", persistent_workers=num_workers > 0,
              prefetch_factor=4 if num_workers > 0 else None, pin_memory=True)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, **kw)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, **kw)
    return train_loader, test_loader


# --arch names the model class; the checkpoint directory is named for the backbone the
# eval code knows. `wideresnet` here builds wide_resnet50_2 -- so it must not land in
# `wideresnet/` (the WRN-40-2 directory).
_BACKBONE_DIR = {"wrn40-2": "wideresnet", "resnet-18": "resnet-18", "wideresnet": "wrn50"}


def _arch_dir(args):
    return paths.weights_dir("lisa", _BACKBONE_DIR[args.arch] + ("-adv" if args.adversarial else ""))


def train(args):
    _dir = _arch_dir(args)
    _p = _dir / (args.out_name or f"{args.submodel}-net.safetensors")
    if _p.exists():
        raise FileExistsError(f"refusing to overwrite an existing checkpoint: {_p}")

    att_index = SUBMODEL_INDEX[args.submodel]
    num_classes = LISA.head_classes[args.submodel]

    train_trans, test_trans = get_transforms(IMG_SIZE)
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
                x_adv = pgd_linf(model, inputs, labels, eps=AT_EPS, alpha=AT_ALPHA, steps=AT_STEPS)
                optimizer.zero_grad()
                loss_adv = criterion(model(x_adv), labels)
                loss_nat = criterion(model(inputs), labels)
                loss = 0.2 * loss_nat + 0.8 * loss_adv
            else:
                optimizer.zero_grad()
                loss = criterion(model(inputs), labels)

            loss.backward()
            optimizer.step()

            running_loss = 0.8 * running_loss + 0.2 * loss.item()
            bar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step()

        test_acc = evaluate(model, test_loader, att_index)
        print(f"  Epoch {epoch}: Test accuracy = {test_acc:.2%}")

    arch_dir = str(_arch_dir(args))
    os.makedirs(arch_dir, exist_ok=True)
    save_path = os.path.join(arch_dir, args.out_name or f"{args.submodel}-net.safetensors")
    if os.path.exists(save_path):
        raise FileExistsError(f"refusing to overwrite an existing checkpoint: {save_path}")

    save_head(model, Path(save_path))

    print(f"Saved model to {save_path}")

    final_acc = evaluate(model, test_loader, att_index)
    print(f"Final test accuracy: {final_acc:.2%}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train LISA traffic sign sub-models")
    parser.add_argument("--arch", choices=["resnet-18", "wideresnet", "wrn40-2"], required=True)
    parser.add_argument("--submodel", choices=["label", "shape"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--adversarial", action="store_true", help="Use PGD adversarial training")
    parser.add_argument("--out-name", default=None,
                        help="Filename inside the arch dir; defaults to {submodel}-net.safetensors")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    fix_random_seed(123)
    args = parse_args()
    print(f"Training LISA {args.submodel} model with {args.arch}")
    print(f"  Classes: {LISA.head_classes[args.submodel]}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Adversarial: {args.adversarial}")
    print(f"  Device: {DEVICE}")
    train(args)
