"""Per-sample detector-score distributions for the pinning ablation.

Every other table in `out/tables/` records a *summary* over a population --
an AUROC, a rate, a count. This one records the population itself, binned:
the histogram of one detector's scores on clean and on attacked inputs.

**Why it is a standalone CSV.** The four relations
are keyed one row per (cell, detector, metric) and validated against a closed
metric vocabulary; a histogram bin is not a metric, and giving `bin_left` a
place in that primary key would widen it for every existing relation. It sits
beside the other standalone tables (`physical_*.csv`) instead, and it is read
only by figures/score_hist.py.

Scores follow pytorch_ood's convention: **higher means more out-of-distribution**,
so MSP is the *negative* maximum softmax probability. A distribution shifting
*down* under attack therefore means the network got more confident.

**Density, not counts.** The table records a Gaussian KDE evaluated on a fixed
grid rather than bin counts. Binned, these distributions are unreadable: ~99% of
the mass falls in one or two bins at the confident end and the tail that carries
the effect is a scatter of single-digit counts. A KDE over the same samples
shows the tail as a shape.

**The grid is clipped to the score's valid interval.** MSP is the negative
maximum softmax, so it cannot leave [-1, -1/K] for a K-class problem; a Gaussian
kernel centred on samples piled against -1 puts mass below -1, which is not a
score any input can have. Evaluating on a grid that stops at the bound and
renormalising the result keeps the curve interpretable as a density over
attainable scores.

Writes out/tables/score_hist.csv.
"""

from __future__ import annotations

import csv
import sys

import torch

import paths
from eval_core import detectors, profiles, tables

# One budget, both pinning terms, the two
# GTSRB backbones that have both. LISA and the adv-trained WideResNet were never
# run under the cross-entropy term, so they have no pair to show.
EPSILON = 0.02
ARCHS = ("wideresnet", "resnet-18")
PINS = ("ce", "kl")
DETECTORS = ("MSP", "Logic-OOD")
GRID = 512
# **Absolute bandwidth, in score units.** scipy's rule-of-thumb bandwidths scale
# with the sample standard deviation, which is dominated by the spike at -1 and
# gives a kernel too narrow for the sparse tail. Fixing the kernel width in score
# units makes it independent of the spike, and makes the four cells directly
# comparable -- they would otherwise each be smoothed by a different amount.
BW_ABS = 0.02

# The tail threshold. **Not the mean**, deliberately: nearly
# all samples sit at the saturated end, so the mean is pinned there and a change
# that removes the entire low-confidence tail barely moves it, and it is the
# wrong summary for a rank metric. The mass above this threshold is what AUROC actually ranks on, and it
# moves by orders of magnitude. -0.99 is a round value that sits above the
# mode and below the tail on every cell here.
TAIL_THRESHOLD = -0.99


def _rows(profile, arch: str, spec, data, path: str) -> list[dict]:
    """KDE of clean-vs-attacked scores for one (arch, pin) cell."""
    import numpy as np
    from scipy.stats import gaussian_kde

    gt = profile.ground_truth["Label"]
    clean = profiles.head_logits(profile, data, 0.0)
    adv = profiles.head_logits(profile, data, EPSILON)
    sc_clean = detectors.id_scores(profile, arch, clean, None)
    sc_adv = detectors.id_scores(profile, arch, adv, None)
    correct_clean = clean["Label"].argmax(1) == gt
    correct_adv = adv["Label"].argmax(1) == gt
    n_classes = int(clean["Label"].shape[1])

    out: list[dict] = []
    for det in DETECTORS:
        if det not in sc_clean or det not in sc_adv:
            continue
        a = sc_clean[det].float().numpy()
        b = sc_adv[det].float().numpy()
        # The attainable interval. MSP = -max softmax, so a K-class problem
        # bounds it to [-1, -1/K]; anything else falls back to the observed
        # support, which is the honest default for a score with no closed form.
        if det == "MSP":
            lo, hi = -1.0, -1.0 / n_classes
        else:
            lo = float(min(a.min(), b.min()))
            hi = float(max(a.max(), b.max()))
        if hi <= lo:
            hi = lo + 1e-6
        grid = np.linspace(lo, hi, GRID)
        for pop, vals, corr in (("clean", a, correct_clean),
                                ("attacked", b, correct_adv)):
            for subset, mask in (("all", np.ones(len(vals), dtype=bool)),
                                 ("correct", corr.numpy())):
                v = vals[mask]
                if v.size < 2 or float(v.std()) == 0.0:
                    continue
                # set_bandwidth takes a factor multiplying the sample std, so
                # invert that to land on BW_ABS regardless of the sample.
                kde = gaussian_kde(v)
                kde.set_bandwidth(BW_ABS / float(v.std()))
                dens = kde(grid)
                # Renormalise over the clipped interval: the kernel puts mass
                # outside [lo, hi] that no input can occupy, and leaving it out
                # without rescaling would make the curves non-comparable.
                area = float(np.trapezoid(dens, grid))
                if area > 0:
                    dens = dens / area
                for x, y in zip(grid, dens):
                    out.append({
                        "benchmark": profile.benchmark, "arch": arch,
                        "attack": spec.attack, "norm": spec.norm,
                        "epsilon": 0.0 if pop == "clean" else EPSILON,
                        "pin": spec.pin, "loss_form": spec.loss_form,
                        "lam": spec.lam, "detector": det,
                        "population": pop, "subset": subset,
                        "x": float(x), "density": float(y),
                        "n": int(v.size),
                        "mean_score": float(v.mean()),
                        "tail_frac": float((v > TAIL_THRESHOLD).mean()),
                        "tail_threshold": TAIL_THRESHOLD,
                        "correct_rate": float(corr.numpy()[mask].mean()),
                        "source": tables.rel_source(path),
                        "producer": "python -m eval.metrics_score_hist",
                    })
    return out


def main(argv: list[str] | None = None) -> int:
    profile = profiles.GTSRB_PROFILE
    rows: list[dict] = []
    for arch in ARCHS:
        for spec in profile.all_specs(arch):
            if (spec.attack != "concept_inconsistency" or spec.norm != "linf"
                    or spec.loss_form != "product" or spec.lam != "1.0"
                    or spec.pin not in PINS):
                continue
            path = profile.logits_path(arch, spec)
            try:
                data = torch.load(path, map_location="cpu", weights_only=False)
            except FileNotFoundError:
                print(f"[skip] missing logits: {path}")
                continue
            if EPSILON not in profiles.epsilons(data):
                print(f"[skip] no epsilon {EPSILON}: {path}")
                continue
            got = _rows(profile, arch, spec, data, path)
            print(f"[score_hist/{arch}/{spec.pin}] {len(got)} rows")
            rows += got

    if not rows:
        raise SystemExit("[score_hist] nothing written -- no matching specs")
    out = paths.table_dir() / "score_hist.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
