#!/usr/bin/env python3
"""
False-alarm attack on the symbolic interface (availability attack on reasoning).

The two adaptive attacks (TargetedEvasion, UntargetedEvasion) are *integrity* attacks: they make a
wrong class prediction look knowledge-base-consistent, so the reasoning layer
accepts an error.  This script implements the mirror image, an *availability*
attack: keep the class prediction correct, but corrupt the auxiliary concept
heads so the knowledge base rejects a correctly classified in-distribution input.

Let ``y0 = argmax_c p_y(c | x)`` on the clean input.  The objective is

    L_FA(x') = CE(f_y(x'), y0)  +  lambda * S~_MLN(x')

    S~_MLN(x') = sum_i w_i [ 1 - p_y(c_i|x') + p_y(c_i|x') * prod_j p_j(a_j(c_i)|x') ]

minimised by PGD.  Note the sign: the evasion attack in
``attack_evasion.py`` *maximises* S~ (it wants MLN acceptance);
here S~ is *minimised* while the CE term pins the class at y0.

Because the CE term holds p_y(y0) near 1 and every rule other than y0's is
auto-satisfied (its label-match term is false), S~ collapses to
``const + w * prod_j p_j(a_j(y0)|x')``.  Three simplifications follow, all
implemented here so the collapse can be tested rather than assumed:

  full     L = CE(f_y, y0) + lambda * soft_mln_term(x')          (the exact S~)
  product  L = CE(f_y, y0) + lambda * prod_j p_j(a_j(y0)|x')
  log      L = CE(f_y, y0) + lambda * sum_j log p_j(a_j(y0)|x')
  attr     L = CE(f_y, y0) + lambda * CE(f_j(x'), a_j')          (one wrong attribute)

``full`` reuses ``soft_mln_term`` from ``attack_evasion`` verbatim
(imported read-only) so the two attacks cannot drift apart in their surrogate.

Known gradient pathologies, stated up front because they drive the lambda
choice: ``product`` is bounded in [0,1] and its gradient vanishes as the
product goes to 0, so it stalls once it is winning; ``log`` is unbounded below
and can swamp the CE term, so it can win the reasoning check by destroying the
class prediction -- which is why class-preservation is always reported
separately from the false-alarm rate.

Evaluation (``eval/metrics_*``) re-scores x' through the *real* hard detectors.
The soft terms are only ever the attacker's gradient signal.

Threat model: ``--norm {linf,l2}``.  ``linf`` (default) uses the grid
``[0, 0.005, 0.01, 0.02, 0.03, 0.04]``.
``l2`` uses ``[0, 0.5, 1.0, 1.5]`` (``EPS_L2`` in ``figures/style.py``)
and shares the l2 geometry of ``attack_evasion.py`` through ``attack_common.pgd``
-- per-sample l2-normalised gradient step, l2-ball projection, uniform
random start inside the ball -- so the two attacks stay comparable.  It appends
an ``_l2`` token to the run name; the l_inf run name must stay byte-identical
because cached .pt files are keyed on it.

Usage
-----
    python -m attack_concept_inconsistency attack resnet-18 GTSRB --loss-form full --lam 1.0
    python -m attack_concept_inconsistency attack resnet-18 GTSRB --loss-form product --norm l2

Writes logits via ``paths.logits_dir(arch, ATTACK_NAME[, 'lisa-'])``, i.e. under ``data/logits/``.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

import attack_common as sem
from attack_evasion import soft_mln_term  # read-only reuse
from mln import TrafficSignMLN

ATTACK_NAME = "ConceptInconsistency"
LOSS_FORMS = ("full", "product", "log", "attr")
NORMS = ("linf", "l2")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AttackConfig:
    """Everything that distinguishes one false-alarm run from another."""

    loss_form: str
    lam: float
    steps: int = 40
    alpha: Optional[float] = None
    random_start: bool = True
    norm: str = "linf"
    # How the class prediction is held in place while the tuple is broken.
    #
    #   ce  CE(f_y(x'), y0). It does not merely preserve
    #       the argmax, it *maximises* p_y(y0), and it does so for every sample.
    #       Correctly classified inputs are already near the ceiling, so the
    #       slack is all in the misclassified ones, which get dragged up to 1.0.
    #       This collapses the correct/misclassified confidence gap that MSP,
    #       entropy and Energy rank on.
    #   kl  KL(p_clean || p_adv) on the label head -- pins the whole predictive
    #       distribution rather than pushing mass onto its mode, so confidence
    #       structure is preserved.
    pin: str = "ce"

    def epsilons(self) -> List[float]:
        return sem.EPS_L2 if self.norm == "l2" else sem.EPS_LINF

    def run_name(self) -> str:
        name = (
            f"form{self.loss_form}_"
            f"lam{sem.format_param_token(self.lam)}_"
            f"steps{self.steps}_"
            f"alpha{sem.format_param_token(self.alpha)}_"
            f"rstart{sem.format_param_token(self.random_start)}"
        )
        # Always stamped, including the default pin/norm, so a file's name says
        # how it was produced.
        name += f"_pin{self.pin}_{self.norm}"
        return name


# --------------------------------------------------------------------------- #
# Attack
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _easiest_wrong_attribute(
    probs: Tensor, expected: Tensor
) -> Tuple[Tensor, Tensor]:
    """Runner-up attribute index and its margin below the KB-expected one.

    ``probs`` [B, A], ``expected`` [B]. Returns (target [B], margin [B]) where
    margin = p(expected) - max_{a != expected} p(a). A small margin means the
    head is cheap to flip, which is what the ``attr`` form picks on.
    """
    masked = probs.clone()
    masked[torch.arange(masked.size(0), device=masked.device), expected] = -1.0
    target = masked.argmax(dim=1)
    p_exp = probs[torch.arange(probs.size(0), device=probs.device), expected]
    p_best_other = masked.max(dim=1).values
    return target, p_exp - p_best_other


def concept_inconsistency_pgd(
    label_model: torch.nn.Module,
    shape_model: torch.nn.Module,
    color_model: Optional[torch.nn.Module],
    class_to_shape_idx: Tensor,
    class_to_color_idx: Optional[Tensor],
    inputs: Tensor,
    epsilons: Sequence[float],
    cfg: AttackConfig,
    mln_weights: Optional[Tensor] = None,
    device: str = "cuda",
) -> List[Tensor]:
    """PGD (l_inf or l2, per ``cfg.norm``) preserving the class, breaking the tuple.

    The PGD geometry is ``attack_common.pgd``, the same driver as
    ``attack_evasion.py``'s, so the two attacks stay budget-comparable.
    """
    use_color = color_model is not None and class_to_color_idx is not None
    inputs = inputs.to(device)

    with torch.no_grad():
        clean_label_logits = label_model(inputs)
        y0 = clean_label_logits.argmax(dim=1)
        clean_label_probs = clean_label_logits.softmax(dim=1)
        exp_shape = class_to_shape_idx[y0]
        exp_color = class_to_color_idx[y0] if use_color else None

        # `attr` picks, per sample, the single auxiliary head that is cheapest to
        # flip (smallest margin between the KB-expected attribute and its runner-up).
        attr_shape_target = attr_color_target = attr_use_shape = None
        if cfg.loss_form == "attr":
            shape_probs0 = shape_model(inputs).softmax(dim=1)
            attr_shape_target, shape_margin = _easiest_wrong_attribute(shape_probs0, exp_shape)
            if use_color:
                color_probs0 = color_model(inputs).softmax(dim=1)
                attr_color_target, color_margin = _easiest_wrong_attribute(
                    color_probs0, exp_color
                )
                attr_use_shape = shape_margin <= color_margin
            else:
                attr_use_shape = torch.ones_like(shape_margin, dtype=torch.bool)

    def loss_fn(x_adv: Tensor) -> Tensor:
        label_logits = label_model(x_adv)
        shape_logits = shape_model(x_adv)
        color_logits = color_model(x_adv) if use_color else None

        # Pinning term: hold the class prediction at its clean value.
        if cfg.pin == "kl":
            # KL(p_clean || p_adv), summed over classes and averaged over the
            # batch. Penalises *any* movement of the label distribution,
            # including the confidence inflation the CE term causes.
            loss = F.kl_div(
                F.log_softmax(label_logits, dim=1),
                clean_label_probs,
                reduction="batchmean",
            )
        else:
            loss = F.cross_entropy(label_logits, y0)

        if cfg.loss_form == "attr":
            ce_shape = F.cross_entropy(shape_logits, attr_shape_target, reduction="none")
            if use_color:
                ce_color = F.cross_entropy(
                    color_logits, attr_color_target, reduction="none"
                )
                ce_attr = torch.where(attr_use_shape, ce_shape, ce_color)
            else:
                ce_attr = ce_shape
            return loss + cfg.lam * ce_attr.mean()

        idx = torch.arange(x_adv.size(0), device=x_adv.device)
        shape_probs = shape_logits.softmax(dim=1)
        color_probs = color_logits.softmax(dim=1) if use_color else None

        if cfg.loss_form == "full":
            label_probs = label_logits.softmax(dim=1)
            s_tilde = soft_mln_term(
                label_probs,
                shape_probs,
                mln_weights,
                class_to_shape_idx,
                color_probs=color_probs,
                color_idx=class_to_color_idx if use_color else None,
            )
            return loss + cfg.lam * s_tilde.mean()
        if cfg.loss_form == "product":
            prod = shape_probs[idx, exp_shape]
            if use_color:
                prod = prod * color_probs[idx, exp_color]
            return loss + cfg.lam * prod.mean()
        if cfg.loss_form == "log":
            # clamp: log p is unbounded below and a single saturated
            # sample would otherwise dominate the batch mean.
            log_p = shape_probs[idx, exp_shape].clamp_min(1e-12).log()
            if use_color:
                log_p = log_p + color_probs[idx, exp_color].clamp_min(1e-12).log()
            return loss + cfg.lam * log_p.mean()
        raise ValueError(f"Unknown loss form: {cfg.loss_form!r}")

    return sem.pgd(inputs, epsilons, loss_fn, steps=cfg.steps, alpha=cfg.alpha,
                   random_start=cfg.random_start, norm=cfg.norm)


def run_attack(args: argparse.Namespace) -> None:
    sem.init_run()

    cfg = AttackConfig(
        loss_form=args.loss_form,
        lam=args.lam,
        steps=args.steps,
        alpha=args.alpha,
        random_start=not args.no_random_start,
        norm=args.norm,
        pin=args.pin,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Attack: {ATTACK_NAME} ({cfg.run_name()})")
    print(
        f"Arch={args.arch} dataset={args.dataset} id_dataset={args.id_dataset} "
        f"norm={cfg.norm} epsilons={cfg.epsilons()}"
    )

    heads, trans, out_dir = sem.load_models(args.id_dataset, args.arch, ATTACK_NAME)
    test_data, class_to_shape, class_to_color = sem.load_dataset(
        args.id_dataset, args.dataset, trans
    )
    loader = sem.make_loader(test_data, args.batch_size, device)
    for m in heads.values():
        m.to(device).eval()

    num_label_classes = sem.BENCHMARKS[args.id_dataset].head_classes["label"]
    class_to_shape_idx = sem.kb_index(class_to_shape, num_label_classes, device)
    class_to_color_idx = sem.kb_index(class_to_color, num_label_classes, device)

    mln_weights = None
    if cfg.loss_form == "full":
        # Actual backbone, -adv suffix included -- see attack_evasion.py.
        mln = TrafficSignMLN(backbone=args.arch, dataset=args.id_dataset.lower())
        mln_weights = mln.mln.w.to(device=device, dtype=torch.float32)

    def attack_fn(x):
        return concept_inconsistency_pgd(
            label_model=heads["label"],
            shape_model=heads["shape"],
            color_model=heads.get("color"),
            class_to_shape_idx=class_to_shape_idx,
            class_to_color_idx=class_to_color_idx,
            inputs=x,
            epsilons=cfg.epsilons(),
            cfg=cfg,
            mln_weights=mln_weights,
            device=device,
        )

    start = time.time()
    logits, features = sem.record(heads, loader, cfg.epsilons(), attack_fn, device)
    print("attack took", time.strftime("%H:%M:%S", time.gmtime(time.time() - start)))

    sem.save(logits, features,
             os.path.join(out_dir, f"{args.dataset}_label_attacked_logits_{cfg.run_name()}.pt"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("attack", help="generate false-alarm logits")
    a.add_argument(
        "arch",
        choices=["wideresnet", "resnet-18", "resnet-18-adv", "wideresnet-adv"],
        help="Backbone. The -adv variants are the adversarially trained weights in "
        "data/weights/{gtsrb,lisa}/{standard,adv}/<backbone>/, and each has its own trained MLN -- the MLN is resolved for "
        "the backbone as given, and TrafficSignMLN raises if one has not been trained.",
    )
    a.add_argument("dataset", choices=["GTSRB", "LISA"])
    a.add_argument("--id-dataset", choices=["GTSRB", "LISA"], default=None)
    # Defaults: the product form (Pi_j p_j(a_j(y)|x')) and the KL-pinned variant.
    # Pass --pin ce for the CE-pinned comparison.
    a.add_argument("--loss-form", choices=LOSS_FORMS, default="product")
    a.add_argument("--lam", type=float, default=1.0)
    a.add_argument(
        "--pin",
        choices=["ce", "kl"],
        default="kl",
        help="How to hold the class prediction while breaking the tuple. 'kl' (the "
        "default) matches the clean label "
        "distribution; 'ce' maximises the probability of the clean label instead, "
        "which also inflates confidence on inputs the model misclassifies.",
    )
    a.add_argument("--steps", type=int, default=40)
    a.add_argument("--alpha", type=float, default=None)
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument(
        "--norm",
        choices=list(NORMS),
        default="linf",
        help="Threat model. 'linf' uses the [0, 0.005, 0.01, 0.02, 0.03, 0.04] grid; "
        "'l2' uses [0, 0.5, 1.0, 1.5].",
    )
    a.add_argument("--no-random-start", action="store_true")

    args = p.parse_args()
    if args.id_dataset is None:
        args.id_dataset = args.dataset
    return args


if __name__ == "__main__":
    run_attack(parse_args())
