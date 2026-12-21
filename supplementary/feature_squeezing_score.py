"""Score every detector on the recorded rerun (GTSRB WRN-40-2, ID errors).

For each attack: the pipeline's detectors (eval_core.detectors.id_scores: MSP, EBO, GEN,
Ensemble, Logic-OOD, Mahalanobis, MLN-OOD), Feature Squeezing (recorded by supplementary.feature_squeezing_record) and KD
(supplementary.kd: K.bank_for / K.score). AUROC via sklearn, positives = misclassified.
Also reports the stored-run AUROC from out/tables for comparison (rerun vs stored run).

Writes out/tables/supplementary/feature_squeezing.csv. The input directory holds the
*_logits.pt / *_features.pt / *_feature_squeezing.pt files that
supplementary.feature_squeezing_record wrote (the images are not needed).

Usage:  python -m supplementary.feature_squeezing_score <dir>
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import paths
from eval_core import detectors, profiles
from supplementary import kd as K

P = profiles.GTSRB_PROFILE
ARCH = "wideresnet"
GT = P.ground_truth["Label"]
ATTACK = {"PGD": "pgd", "TargetedEvasion": "targeted_evasion",
          "UntargetedEvasion": "untargeted_evasion", "ConceptInconsistency": "concept_inconsistency"}


def rerun_files(src: str) -> list[str]:
    """The rerun's *_logits.pt files, one per attack, in a fixed order."""
    return sorted(glob.glob(f"{src}/*_logits.pt"))


def rerun_cells(src: str, eps_filter=None):
    """Yield (attack, eps, wrong, scores) for every recorded (attack, epsilon) cell.

    `scores` holds every detector of the comparison, in a fixed key order:
    eval_core's id_scores, then Feature Squeezing, then KD. `eps_filter`, if given, is
    the set of epsilons (rounded to 4 places) to score; the rest are skipped unscored.
    """
    bank, sigma = K.bank_for(ARCH)
    for lp in rerun_files(src):
        stem = lp[: -len("_logits.pt")]
        attack = ATTACK[os.path.basename(stem).split("_")[0]]
        data = torch.load(lp, map_location="cpu", weights_only=False)
        feats = torch.load(stem + "_features.pt", map_location="cpu", weights_only=False)
        fs = torch.load(stem + "_feature_squeezing.pt", map_location="cpu", weights_only=False)
        for eps in data:
            if eps_filter is not None and round(eps, 4) not in eps_filter:
                continue
            lg = profiles.head_logits(P, data, eps)
            ft = profiles.stack(feats, eps, "label")
            wrong = lg["Label"].argmax(1) != GT
            sc = {k: v.detach() for k, v in detectors.id_scores(P, ARCH, lg, ft).items()}
            sc["Feature Squeezing"] = fs[eps]
            sc["KD"] = K.score(ft, lg, bank, sigma)
            yield attack, eps, wrong, sc


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0]
    out_csv = paths.supplementary_dir() / "feature_squeezing.csv"
    table = pd.read_csv(paths.TABLES / "detection" / "id" / "GTSRB" / f"{ARCH}.csv")
    table = table[(table.metric == "auroc") & (table.norm == "linf")]

    rows = []
    for attack, eps, wrong, sc in rerun_cells(src):
        if wrong.all() or (~wrong).all():
            continue
        ref = table[table.attack == attack]
        if attack == "concept_inconsistency":
            ref = ref[(ref.pin == "kl") & (ref.loss_form == "product")]
        for det, s in sc.items():
            old = ref[(ref.epsilon.round(4) == round(eps, 4)) & (ref.detector == det)].value
            rows.append(dict(attack=attack, epsilon=eps, detector=det, n=len(wrong),
                             error_rate=float(wrong.float().mean()),
                             auroc=roc_auc_score(wrong.numpy(), s.double().numpy()),
                             auroc_stored_run=float(old.iloc[0]) if len(old) else float("nan")))

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("wrote", out_csv, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
