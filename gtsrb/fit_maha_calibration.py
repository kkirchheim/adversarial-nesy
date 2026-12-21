"""
Fit the lognorm calibration for the Mahalanobis distance on a 32x32
backbone (GTSRB or LISA), for MLN-OOD. This script is the record of how the
GTSRB and LISA entries of eval_core.calibration.LOGNORM_PARAMS were produced.
It reproduces the WideResNet and LISA entries exactly; the two ResNet-18 refits
differ from the stored values by about 1e-12 (floating-point noise in the fit),
so the comparison below prints DIFFERS for them.

Procedure: fit pytorch_ood's Mahalanobis on the full cached training
population (extract_train_features.py's output; all 39209 images for GTSRB). Then
score a held-out slice of that same population with the fitted detector and
fit scipy.stats.lognorm to those distances. Two slices were used, per backbone
(CALIBRATION_SLICE):

    val         the 4209-image validation split of training,
                random_split([35000, 4209], seed 123) -- WideResNet
    stratified  a stratified 10% slice, StratifiedShuffleSplit(test_size=0.1,
                random_state=123) -- ResNet-18 and the LISA backbones

Both are held-out slices of the same distribution; the choice changes the
fitted values slightly, not the family or the fit quality.

Each fit is printed next to the stored entry, so a run doubles as a check.

Usage:
    conda run -n adv-nesy python -m gtsrb.fit_maha_calibration [arch ...]
"""
import os
import sys

import torch
from scipy.stats import lognorm, kstest
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import random_split
from pytorch_ood.detector import Mahalanobis

import paths
from eval_core.calibration import LOGNORM_PARAMS

CALIBRATION_SLICE = {
    "wideresnet": "val",
    "wideresnet-adv": "val",
    "resnet-18": "stratified",
    "resnet-18-adv": "stratified",
    "lisa-wideresnet": "stratified",
    "lisa-wideresnet-adv": "stratified",
}
VAL_SPLIT = [35000, 4209]  # as in gtsrb/train.py
SEED = 123


def calibration_indices(features: torch.Tensor, labels: torch.Tensor, kind: str) -> list[int]:
    if kind == "val":
        _, val = random_split(range(len(labels)), VAL_SPLIT,
                              generator=torch.Generator().manual_seed(SEED))
        return list(val.indices)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    _, idx = next(splitter.split(features, labels))
    return list(idx)


def fit_one(arch: str):
    path = paths.train_features_path(arch)
    if not os.path.exists(path):
        print(f"  [skip] {path} missing -- run extract_train_features.py first")
        return None

    d = torch.load(path, map_location="cpu", weights_only=False)
    features, labels = d["features"], d["labels"]

    m = Mahalanobis(encoder=None)
    m.fit_features(features, labels)

    kind = CALIBRATION_SLICE.get(arch, "stratified")
    cal_idx = calibration_indices(features, labels, kind)
    cal_dist = m.predict_features(features[cal_idx]).numpy()

    params = lognorm.fit(cal_dist)
    ks = kstest(cal_dist, "lognorm", args=params)

    print(f"  {arch}: slice={kind}  n_cal={len(cal_idx)}  lognorm params={params}  "
          f"KS stat={ks.statistic:.4f}  KS p={ks.pvalue:.4f}")
    return params, ks


def main():
    archs = sys.argv[1:] or list(CALIBRATION_SLICE)
    results = {}
    for arch in archs:
        out = fit_one(arch)
        if out is not None:
            results[arch] = out

    if not results:
        print("[fit_maha_calibration] nothing fit -- nothing to report")
        return

    print("\n--- paste into eval_core/calibration.py's LOGNORM_PARAMS dict ---")
    for arch, (params, ks) in results.items():
        note = f"KS p={ks.pvalue:.4f}" if ks.pvalue >= 0.05 else \
               f"KS p={ks.pvalue:.4f} (fails formally, inspect before trusting)"
        floats = tuple(float(p) for p in params)
        print(f'    "{arch}": {floats!r},  # {note}')

    print("\n--- compared with the stored entries ---")
    for arch, (params, _) in results.items():
        stored = LOGNORM_PARAMS.get(arch)
        floats = tuple(float(p) for p in params)
        status = "no stored entry" if stored is None else \
                 "identical" if floats == tuple(stored) else "DIFFERS"
        print(f"  {arch}: {status}")


if __name__ == "__main__":
    main()
