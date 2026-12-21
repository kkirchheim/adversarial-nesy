"""Controlled vocabularies for the metrics tables.

Every value written into a partition file must be in one of these sets. The
point is not tidiness: a closed vocabulary makes variant spellings of the
attack axis and of metric names unrepresentable, and keeps display strings out
of the data layer entirely (they live in ``figures/``, keyed by the canonical
name). Attack keys are canonical; no alternative spellings are accepted.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- #
# Attacks -- the canonical keys.
# The norm is NOT part of the name: `L2PGD` is (pgd, l2) and `PGD` is
# (pgd, linf). Folding the norm into the attack string risks L-inf and L2 runs
# silently reading one feature file.
# --------------------------------------------------------------------------- #
# One vocabulary runs from the attack script through this column to the on-disk
# logits directory:
#
#   targeted_evasion        attack_evasion.py
#   untargeted_evasion      attack_evasion.py --objective mln-evasion
#   concept_inconsistency   attack_concept_inconsistency.py
#   targeted_evasion_nomln  attack_evasion.py --detector none
#
# No alternative spellings are accepted: tables.py validates against `ATTACKS`
# directly.
#
# FGSM (both norms), L2CW, the semantic PGD and the multi-model `joint` PGD are
# excluded. They are left out of the
# vocabulary rather than merely unused, so a script that tries to write one
# fails instead of quietly reviving a dropped attack.
ATTACKS: Final[frozenset[str]] = frozenset({
    "clean",
    "pgd",
    "autoattack",
    "targeted_evasion_nomln",
    "targeted_evasion",
    "untargeted_evasion",
    "concept_inconsistency",
})

# --------------------------------------------------------------------------- #
# Metrics, partitioned by the relation that may carry them. A metric belongs to
# exactly one relation -- that partition IS the relation split, so a metric
# appearing in two would mean the split is wrong.
# --------------------------------------------------------------------------- #
DETECTION_METRICS: Final[frozenset[str]] = frozenset({
    "auroc", "autc", "aupr_in", "aupr_out", "fpr95tpr",
    "flag_rate", "mean_score", "detection_rate", "hard_tpr", "hard_fpr",
    "flag_agreement",
})

ACCURACY_METRICS: Final[frozenset[str]] = frozenset({"accuracy"})

BEHAVIOUR_METRICS: Final[frozenset[str]] = frozenset({
    "prediction_kept", "kb_consistent_rate", "class_preservation_rate",
    "success_rate", "targeted_success_rate", "transform_robustness", "mask_px",
    "flagged_given_success", "mln_plausible_fraction", "mln_consistent_level",
    "label_changed_fraction", "distinct_classes", "class_entropy_bits",
    # The accept/reject x correct/incorrect cross-tab behind the bar figures.
    # Four joint rates over the full split, plus the two conditional rates the
    # black overlay curve draws -- kept separate because one is conditioned on
    # the errors and the other on the correct predictions, and a single
    # "detection rate" name would hide which.
    "kb_accept_correct", "kb_accept_incorrect",
    "kb_reject_correct", "kb_reject_incorrect",
    "kb_reject_rate_given_incorrect", "kb_reject_rate_given_correct",
    # The false-alarm rate proper: KB rejections among inputs the model got
    # right ON THE CLEAN PASS. Distinct from kb_reject_rate_given_correct,
    # which conditions on correctness at the CURRENT epsilon -- a population
    # that shrinks as the attack bites, so the two diverge under attack.
    "kb_reject_rate_clean_correct",
})

# The confusion relation is a fact table over (true_class, pred_class) cells.
# Only non-zero cells are written: a 43x43 matrix over ~12,600 samples is mostly
# zeros, and storing them would multiply the table by an order of magnitude to
# say nothing.
CONFUSION_METRICS: Final[frozenset[str]] = frozenset({"count"})

METRICS_BY_RELATION: Final[dict[str, frozenset[str]]] = {
    "detection": DETECTION_METRICS,
    "accuracy": ACCURACY_METRICS,
    "behaviour": BEHAVIOUR_METRICS,
    "confusion": CONFUSION_METRICS,
}

# `Entropy` is absent on purpose: it is not evaluated, and keeping it
# in the vocabulary would invite reviving it.
DETECTORS: Final[frozenset[str]] = frozenset({
    "Logic-OOD", "MLN-OOD", "Mahalanobis", "EBO", "MSP", "GEN", "Ensemble",
})

HEADS: Final[frozenset[str]] = frozenset({"Label", "Shape", "Color"})

# arch -> benchmark. `benchmark` is derivable, and is kept as a column and a
# partition level anyway because it is a filter axis people use constantly.
ARCH_BENCHMARK: Final[dict[str, str]] = {
    "resnet-18": "GTSRB",
    "resnet-18-adv": "GTSRB",
    "wideresnet": "GTSRB",
    "wideresnet-adv": "GTSRB",
    "lisa-resnet-18": "LISA",
    "lisa-resnet-18-adv": "LISA",
    "lisa-wideresnet": "LISA",
    "lisa-wideresnet-adv": "LISA",
    # The physical 64x64 nets are GTSRB-trained.
    "resnet-18-64": "GTSRB",
    "wrn40-64": "GTSRB",
}


def benchmark_of(arch: str) -> str:
    try:
        return ARCH_BENCHMARK[arch]
    except KeyError:
        raise ValueError(f"unknown arch {arch!r}; add it to ARCH_BENCHMARK") from None
