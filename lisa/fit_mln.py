"""Fit the Markov-logic rule weights for a LISA backbone.

This module is the executable record of how ``TrafficSignMLN.WEIGHTS`` was produced.

Procedure:

1. ``LISA(train=True)``, 90/10 ``random_split`` with ``manual_seed(123)`` -- the same
   split ``lisa/train.py`` uses, so this is the backbone's own held-out validation data.
2. Argmax (label, shape) pairs from that backbone's own label-net and shape-net. The
   weights are a max-likelihood fit to *one backbone's error statistics* and are
   therefore not transferable between backbones -- see ``TrafficSignMLN.WEIGHTS``.
3. ``MLN(get_lisa_constraints(), [range(47), range(8)])``, full-batch LBFGS,
   ``lr=0.05``, 1 epoch, ``max_iter=20``.
4. Print at 17 significant figures, which is the form pasted into ``mln.py``.

Usage::

    # gate: must reproduce the stored weights before you trust a new fit
    conda run -n adv-nesy python -m lisa.fit_mln wideresnet --check
    # produce new weights after a shape-head retrain
    conda run -n adv-nesy python -m lisa.fit_mln wideresnet wideresnet-adv

``--check`` refits and compares against the stored entry instead of emitting a new one.
Exact equality is not expected: the pipeline reproduces its own rule weights only to
~4 significant figures, so the gate is a relative tolerance.
"""
import argparse
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.optim import LBFGS
from torchvision.transforms import Compose, Resize, ToTensor
from pytorch_ood.utils import ToRGB

import paths
from models import load_head
from lisa import LISA
from mln import MLN, get_lisa_constraints, TrafficSignMLN

IMG_SIZE = 32
LR = 0.05
EPOCHS = 1
MAX_ITER = 20
SEED = 123


def _val_split(target_index: int, trans):
    """The backbone's own held-out 10%, addressed to one target channel."""
    data = LISA(train=True, download=True, transform=trans,
                target_transform=lambda y: torch.tensor(y[target_index]))
    n_train = int(len(data) * 0.9)
    _, val = random_split(data, [n_train, len(data) - n_train],
                          generator=torch.Generator().manual_seed(SEED))
    return val


@torch.no_grad()
def _argmax(model, loader, device):
    out = []
    for x, _ in loader:
        out.append(model(x.to(device)).argmax(dim=1).cpu())
    return torch.cat(out)


def fit(arch: str, device: str = "cuda", batch_size: int = 256):
    trans = Compose([ToRGB(), ToTensor(), Resize((IMG_SIZE, IMG_SIZE), antialias=True)])
    wdir = paths.weights_dir("lisa", arch)
    label_net = load_head(wdir / "label-net.safetensors", device)
    shape_net = load_head(wdir / "shape-net.safetensors", device)

    # Channel 0 is the label, channel 1 the shape -- LISA's __getitem__ returns
    # np.array([label, shape]); it has no colour head.
    lab = _argmax(label_net, DataLoader(_val_split(0, trans), batch_size=batch_size), device)
    shp = _argmax(shape_net, DataLoader(_val_split(1, trans), batch_size=batch_size), device)
    data = torch.stack([lab, shp], dim=-1)

    mln = MLN(constraints=get_lisa_constraints(), domain=[range(47), range(8)])
    mln.to(device)
    mln.train()
    loader = DataLoader(TensorDataset(data), batch_size=len(data), shuffle=True,
                        collate_fn=lambda b: torch.stack([y[0] for y in b]))
    opt = LBFGS(mln.parameters(), lr=LR, max_iter=MAX_ITER)
    for _ in range(EPOCHS):
        for x in loader:
            x = x.to(device)

            def closure():
                opt.zero_grad()
                loss = (-torch.log(mln.prob(x))).mean()
                loss.backward()
                return loss

            opt.step(closure)

    return mln.w.detach().cpu(), data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arch", nargs="+", help="backbone key, e.g. wideresnet wideresnet-adv")
    ap.add_argument("--check", action="store_true",
                    help="compare against the stored WEIGHTS entry instead of emitting")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    failed = False
    for arch in args.arch:
        w, data = fit(arch, device=args.device)
        n_viol = int((data[:, 1] != torch.tensor(
            [LISA.class_to_shape[int(c)] for c in data[:, 0]])).sum())
        print(f"\n=== lisa-{arch} ===")
        print(f"  n_val={len(data)}  KB violations in the fit data: {n_viol}")

        if args.check:
            stored = TrafficSignMLN.WEIGHTS.get(arch, {}).get("lisa")
            if stored is None:
                print(f"  [FAIL] no stored WEIGHTS[{arch!r}]['lisa'] to check against")
                failed = True
                continue
            s = torch.tensor(stored, dtype=w.dtype)
            rel = ((w - s).abs() / s.abs().clamp_min(1e-12))
            ok = bool((rel <= args.rtol).all())
            print(f"  max |rel. diff| vs stored: {rel.max():.3e}  (rtol={args.rtol:g})")
            print(f"  {'PASS' if ok else 'FAIL'} — reproduction gate")
            failed |= not ok
        else:
            print(f'  "{arch}": {{ "lisa": [')
            for v in w.tolist():
                print(f"                {v:.17g},")
            print("            ] }")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
