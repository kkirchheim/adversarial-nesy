"""The detector scoring layer: one place where a detector is defined.

Seven detectors, scored identically for GTSRB and LISA. The head count is the
only real difference and it is carried by the profile, so nothing here forks
on the benchmark.

**MLN-OOD is MLN x calibrated Mahalanobis and nothing else.** There is no
fallback formula: if the Mahalanobis term cannot be computed, the row is
**absent**, so one label never names two different detectors.

**One detection task, both eval types.** The task is error detection: negatives
are correctly classified in-distribution inputs, positives are everything else
-- the model's own errors and OOD inputs alike. `id_metrics` and `ood_metrics`
both follow it.
"""

from __future__ import annotations

import os
import sys

import torch
from pytorch_ood.detector import EnergyBased, GEN, Mahalanobis, MaxSoftmax
from pytorch_ood.metrics import OODMetrics

import paths
from eval_core import profiles
from eval_core.calibration import LOGNORM_PARAMS
from eval_core.profiles import Profile

# pytorch_ood metric name -> our canonical metric name.
METRIC_NAMES: dict[str, str] = {
    "AUROC": "auroc",
    "AUTC": "autc",
    "AUPR-IN": "aupr_in",
    "AUPR-OUT": "aupr_out",
    "FPR95TPR": "fpr95tpr",
}

_MAHALANOBIS: dict[str, Mahalanobis | None] = {}

# The features tree ships separately from the logits. Without it the
# Mahalanobis and MLN-OOD rows are simply absent from every table -- the same
# contract as a single missing cell -- so say it once, loudly, rather than let a
# logits-only run look complete.
if not paths.FEATURES.exists():
    print(f"WARNING: {paths.FEATURES} not found -- Mahalanobis and MLN-OOD will be "
          f"missing from every table. Download the features archive to reproduce them.",
          file=sys.stderr)


def mahalanobis(arch: str) -> Mahalanobis | None:
    if arch in _MAHALANOBIS:
        return _MAHALANOBIS[arch]
    path = str(paths.train_features_path(arch))
    if not os.path.exists(path):
        if paths.FEATURES.exists():
            print(f"WARNING: no training features at {path}; no Mahalanobis/MLN-OOD for {arch}",
                  file=sys.stderr)
        _MAHALANOBIS[arch] = None
        return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = Mahalanobis(encoder=None)
    m.fit_features(d["features"], d["labels"])
    _MAHALANOBIS[arch] = m
    return m


def calibrate(arch: str, distances: torch.Tensor) -> torch.Tensor | None:
    """Mahalanobis distance through its lognorm survival function."""
    from scipy.stats import lognorm
    p = LOGNORM_PARAMS.get(arch)
    if p is None:
        return None
    return -torch.tensor(lognorm.sf(distances.numpy(), *p))


def ensemble(profile: Profile, logits: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean MSP across the heads -- /3 for GTSRB, /2 for LISA.

    `profile.ensemble_order` is load-bearing and is NOT the head order.
    float32 addition is not associative, so summing (label, shape, color)
    instead of (label, color, shape) shifts the result by ~1e-6. The order is
    pinned so results stay comparable across runs.
    """
    scores = [MaxSoftmax.score(logits[h]) for h in profile.ensemble_order]
    total = scores[0]
    for s in scores[1:]:
        total = total + s
    return total / len(scores)


def named_metrics(m: OODMetrics) -> dict[str, float]:
    """pytorch_ood's computed metrics under our canonical names."""
    return {METRIC_NAMES[k]: float(v) for k, v in m.compute().items() if k in METRIC_NAMES}


def _mln_prob(profile: Profile, arch: str, logits: dict[str, torch.Tensor]) -> torch.Tensor:
    """MLN.prob of the predicted concept tuple -- MLN-OOD's first factor."""
    from mln import TrafficSignMLN
    kw = {} if profile.mln_dataset is None else {"dataset": profile.mln_dataset}
    net = TrafficSignMLN(backbone=profile.mln_backbone(arch), **kw)
    # Prediction tuple order is (label, color, shape) for GTSRB and
    # (label, shape) for LISA -- the MLN's own argument order, not the
    # profile's head order.
    order = ("Label", "Color", "Shape") if "Color" in profile.heads else ("Label", "Shape")
    preds = torch.stack([logits[h].max(dim=1).indices for h in order], dim=-1)
    return net.prob(preds)


@torch.no_grad()
def id_scores(profile: Profile, arch: str, logits: dict[str, torch.Tensor],
              features: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Detector -> score vector, for error detection on in-distribution data."""
    label = logits["Label"]
    out: dict[str, torch.Tensor] = {
        "Logic-OOD": profile.logic_ood.predict_logits(profiles.lower_heads(logits)),
        "EBO": EnergyBased.score(label),
        "GEN": GEN.score(label),
        "MSP": MaxSoftmax.score(label),
        "Ensemble": ensemble(profile, logits),
    }
    m = mahalanobis(arch) if features is not None else None
    if m is not None:
        dist = m.predict_features(features)
        # MLN-OOD = MLN.prob(predictions) x calibrated Mahalanobis; absent
        # without a calibration (see the module docstring).
        calibrated = calibrate(arch, dist)
        if calibrated is not None:
            out["MLN-OOD"] = _mln_prob(profile, arch, logits) * calibrated
        out["Mahalanobis"] = dist
    return out


def id_metrics(profile: Profile, arch: str, logits: dict[str, torch.Tensor],
               features: torch.Tensor | None) -> dict[str, dict[str, float]]:
    """Detector -> {canonical metric: value}.

    Target convention (pytorch_ood): correctly classified = 1, misclassified
    = -1. So this measures whether a detector separates the model's errors
    from its successes.
    """
    correct = logits["Label"].max(dim=1).indices == profile.ground_truth["Label"]
    target = torch.where(correct, 1, -1)
    return {name: named_metrics(OODMetrics().update(scores, target))
            for name, scores in id_scores(profile, arch, logits, features).items()}


def ood_metrics(profile: Profile, arch: str,
                ood_logits: dict[str, torch.Tensor], ood_features: torch.Tensor | None,
                id_logits: dict[str, torch.Tensor], id_features: torch.Tensor | None,
                id_correct: torch.Tensor,
                ) -> dict[str, dict[str, float]]:
    """Error detection with OOD folded into the positive class.

    Negatives (target 1) are the clean in-distribution samples the model gets
    RIGHT. Positives (target -1) are every attacked OOD sample **plus** the
    clean in-distribution samples the model gets WRONG -- the same convention
    as id_metrics, extended over the pooled population.

    Putting the whole clean ID split in the negative class would measure
    ID-vs-OOD, not error detection: a detector would be scored as correct for
    confidently accepting an input the classifier got wrong. The task evaluated
    here is that "positives are misclassified samples (OOD samples are treated
    as misclassified) and negatives are correctly classified samples", the same
    as `id_metrics` and the physical pipeline
    (physical/eval/common.py::correct_vs_misclassified_rows, with the OOD_LABEL
    convention of physical/eval/eval_batch1_photos.py, does the same fold).

    The choice matters in proportion to the model's clean error rate, and not
    uniformly across detectors, so it can change detector rankings.
    """
    ood = id_scores(profile, arch, ood_logits, ood_features)
    idd = id_scores(profile, arch, id_logits, id_features)
    id_target = torch.where(id_correct, 1, -1)
    out = {}
    for name in ood.keys() & idd.keys():
        m = OODMetrics()
        m.update(ood[name], -torch.ones_like(ood[name]))
        m.update(idd[name], id_target)
        out[name] = named_metrics(m)
    return out


# --------------------------------------------------------------------------- #
# Operating-point metrics: what a detector does at a fixed false-alarm budget.
#
# Definition:
#
#   population  the CLEAN-CORRECT subset -- samples the model classifies
#               correctly at epsilon 0. A false alarm is only meaningful for an
#               input the model got right.
#   threshold   the 95th percentile of that subset's own epsilon-0 scores, i.e.
#               a 5% false-positive rate on clean correct inputs.
#
# Both are fixed at epsilon 0 and held across the grid; re-deriving either per
# epsilon would measure the threshold moving, not the attack.
# --------------------------------------------------------------------------- #
def operating_point(profile: Profile, arch: str, clean_logits: dict[str, torch.Tensor],
                    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(clean-correct mask, per-detector threshold) from the epsilon-0 slice."""
    correct = clean_logits["Label"].max(dim=1).indices == profile.ground_truth["Label"]
    scores = id_scores(profile, arch, clean_logits, None)
    thr = {k: torch.quantile(v[correct].float(), 0.95) for k, v in scores.items()}
    return correct, thr


def operating_metrics(profile: Profile, arch: str, logits: dict[str, torch.Tensor],
                      correct: torch.Tensor, thr: dict[str, torch.Tensor],
                      ) -> dict[str, dict[str, float]]:
    """flag_rate and mean_score per detector, on the clean-correct subset."""
    out: dict[str, dict[str, float]] = {}
    for name, sc in id_scores(profile, arch, logits, None).items():
        if name not in thr:
            continue
        sub = sc[correct]
        out[name] = {
            "flag_rate": float((sub > thr[name]).float().mean()),
            "mean_score": float(sub.float().mean()),
        }
    return out


def n_samples(logits: dict[str, torch.Tensor]) -> int:
    return int(logits["Label"].shape[0])
