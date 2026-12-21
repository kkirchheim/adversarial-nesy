"""Kernel density (KD; Feinman et al., "Detecting Adversarial Samples from Artifacts").

Scores every ID and OOD attack cell the detection relation covers, for every backbone with
stored features (GTSRB WRN-40-2 and ResNet-18, LISA WRN-40-2; standard and adversarially trained), with the targets and
metric code of eval/metrics_detection.py, and writes long-format rows to
``out/tables/supplementary/kd.csv``.

    KD(x) = mean_{i in train, y_i = c(x)} exp(-||z(x) - z_i||^2 / sigma^2)

with c(x) the predicted class and z the label network's penultimate features.
The outlier score is -log KD. sigma is chosen without adversarial data: it maximizes the
class-conditional held-out log-likelihood on clean GTSRB training data, holding out 10% of
each class's tracks (a frame-level split leaves near-duplicates of every held-out frame in
the bank and drives the optimum towards zero). LISA has no track ids and reuses the GTSRB
multiple of the median pairwise distance. The kernel bank is the Mahalanobis fit population.

Usage:  python -m supplementary.kd [--sigma-scale 1.0]
"""
from __future__ import annotations

import argparse
import functools
import math

import pandas as pd
import torch
from pytorch_ood.metrics import OODMetrics

import paths
from eval_core import detectors, profiles

GRID = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4, 1.0]
ARCHS = [(profiles.GTSRB_PROFILE, "wideresnet"), (profiles.GTSRB_PROFILE, "wideresnet-adv"),
         (profiles.GTSRB_PROFILE, "resnet-18"), (profiles.GTSRB_PROFILE, "resnet-18-adv"),
         (profiles.LISA_PROFILE, "lisa-wideresnet"), (profiles.LISA_PROFILE, "lisa-wideresnet-adv")]


def log_kd(z: torch.Tensor, cls: torch.Tensor, bank: dict[int, torch.Tensor], sigma: float,
           chunk: int = 2048) -> torch.Tensor:
    """log mean_i exp(-||z - z_i||^2 / sigma^2) over the bank of class cls[j]."""
    out = torch.empty(len(z), dtype=torch.float64)
    for c in cls.unique().tolist():
        idx = (cls == c).nonzero().squeeze(1)
        b = bank[c]
        for s in idx.split(chunk):
            d2 = torch.cdist(z[s].double(), b.double()).pow(2)
            out[s] = torch.logsumexp(-d2 / sigma**2, dim=1) - math.log(len(b))
    return out


def track_split(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GTSRB training indices: hold out 10% of each class's tracks (seed 0)."""
    t = pd.read_csv(paths.GTSRB_ROOT / "GTSRB" / "Train.csv")
    assert len(t) == n, (len(t), n)
    key = t.Path.str.extract(r"(\d+)_(\d+)_\d+\.png").agg("_".join, axis=1)
    g = torch.Generator().manual_seed(0)
    val_tracks: set[str] = set()
    for _, grp in t.groupby("ClassId"):
        tracks = sorted(key[grp.index].unique())
        k = max(1, round(0.1 * len(tracks)))
        val_tracks |= {tracks[i] for i in torch.randperm(len(tracks), generator=g)[:k].tolist()}
    is_val = torch.tensor(key.isin(val_tracks).values)
    return (~is_val).nonzero().squeeze(1), is_val.nonzero().squeeze(1)


def bandwidth_factor(z: torch.Tensor, y: torch.Tensor) -> float:
    """sigma / median pairwise distance, maximizing the held-out log-likelihood on a
    track-grouped split of GTSRB training features (z must be in Train.csv order)."""
    scale = torch.cdist(z[:500], z[-2000:]).median().item()
    tr, va = track_split(len(z))
    bank_tr = {c: z[tr][y[tr] == c] for c in y.unique().tolist()}
    best = None
    for f in GRID:
        sigma = f * scale
        ll = log_kd(z[va], y[va], bank_tr, sigma).mean().item() - z.shape[1] * math.log(sigma)
        if best is None or ll > best[1]:
            best = (f, ll)
    assert best[0] not in (GRID[0], GRID[-1]), f"optimum at grid edge: {best}"
    return best[0]


def fit_features(z: torch.Tensor, y: torch.Tensor, factor: float, sigma_scale: float = 1.0):
    """Kernel bank (all training features, by class) and sigma = factor x median distance."""
    scale = torch.cdist(z[:500], z[-2000:]).median().item()
    sigma = factor * scale * sigma_scale
    return {c: z[y == c] for c in y.unique().tolist()}, sigma


def _train(arch: str) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.load(paths.train_features_path(arch), map_location="cpu", weights_only=False)
    return d["features"].float(), d["labels"].long()


@functools.cache
def factor_for(arch: str) -> float:
    """The bandwidth factor, from the GTSRB backbone of the same name (LISA has no
    track ids)."""
    return bandwidth_factor(*_train(arch.replace("lisa-", "")))


@functools.cache
def bank_for(arch: str, sigma_scale: float = 1.0):
    """(bank, sigma) for one backbone: the bandwidth factor from `factor_for`, the scale
    and the bank from the backbone's own training features. Cached."""
    return fit_features(*_train(arch), factor_for(arch), sigma_scale)


def score(z: torch.Tensor, logits: dict, bank, sigma) -> torch.Tensor:
    return (-log_kd(z.float(), logits["Label"].argmax(1), bank, sigma)).float()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sigma-scale", type=float, default=1.0)
    args = ap.parse_args(argv)
    rows = []
    for profile, arch in ARCHS:
        if arch not in profile.archs:
            print("skip", arch)
            continue
        bank, sigma = bank_for(arch, args.sigma_scale)
        print(f"  {arch}: sigma={sigma:.3f} = {factor_for(arch)} x median x {args.sigma_scale}",
              flush=True)
        gt = profile.ground_truth["Label"]
        base = dict(benchmark=profile.benchmark, arch=arch, sigma=sigma, sigma_scale=args.sigma_scale)
        for spec in profile.all_specs(arch):                      # ID
            path = profile.logits_path(arch, spec)
            data = profiles.load_logits(path, quiet=True)
            if data is None:
                continue
            fdata = profiles.load_features(path)
            for eps in profiles.epsilons(data):
                feats = profiles.features_at(fdata, eps)
                if feats is None:
                    continue
                lg = profiles.head_logits(profile, data, eps)
                target = torch.where(lg["Label"].argmax(1) == gt, 1, -1)
                m = OODMetrics()
                m.update(score(feats, lg, bank, sigma), target)
                for k, v in detectors.named_metrics(m).items():
                    rows.append(base | dict(eval_type="id", attack=spec.attack, norm=spec.norm,
                                            pin=spec.pin, loss_form=spec.loss_form, lam=spec.lam,
                                            epsilon=eps, ood_dataset="", metric=k, value=v))
        # OOD: attacked OOD inputs + clean ID errors vs clean-correct ID
        cpath = profile.logits_path(arch, profile.clean_spec)
        cdata = profiles.load_logits(cpath, quiet=True)
        if cdata is None:
            continue
        idl = profiles.head_logits(profile, cdata, 0.0)
        ids = score(profiles.features_at(profiles.load_features(cpath), 0.0), idl, bank, sigma)
        idt = torch.where(idl["Label"].argmax(1) == gt, 1, -1)
        for spec in profile.all_specs(arch):
            for ds in profile.ood_datasets:
                path = profile.logits_path(arch, spec, dataset=ds)
                data = profiles.load_logits(path, quiet=True)
                if data is None:
                    continue
                fdata = profiles.load_features(path)
                for eps in profiles.epsilons(data):
                    feats = profiles.features_at(fdata, eps)
                    if feats is None:
                        continue
                    s = score(feats, profiles.head_logits(profile, data, eps), bank, sigma)
                    m = OODMetrics()
                    m.update(s, -torch.ones_like(s))
                    m.update(ids, idt)
                    for k, v in detectors.named_metrics(m).items():
                        rows.append(base | dict(eval_type="ood", attack=spec.attack, norm=spec.norm,
                                                pin=spec.pin, loss_form=spec.loss_form, lam=spec.lam,
                                                epsilon=eps, ood_dataset=ds, metric=k, value=v))
        print(f"{arch}: {len(rows)} rows so far", flush=True)
    suffix = "" if args.sigma_scale == 1.0 else f"_sigma{args.sigma_scale:g}"
    out = paths.supplementary_dir() / f"kd{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
