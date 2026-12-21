#!/usr/bin/env python3
"""
Detector-adaptive targeted PGD.

Instead of only causing misclassification (standard PGD), this
explicitly optimizes for a wrong (label, shape, color) triplet that is valid
*by construction* for a chosen target class k:

    L(x'; k) = CE(f_y(x'), k)
             + lambda_s * CE(f_s(x'), s(k))
             + lambda_c * CE(f_c(x'), c(k))
             [ - lambda_mln * soft_mln_term(x') ]   (only with --detector mln)

Because s(k), c(k) are the *correct* shape/color for class k, driving the
three heads toward (k, s(k), c(k)) simultaneously produces a state that is
trivially KB-consistent (Logic-OOD's hard constraint) and, for the near-
uniform-weight GTSRB MLN, also drives MLN-OOD's score to (approximately) its
maximum -- since MLN.energy(x) = exp(sum_j w_j f_j(x)) and only the
constraint for j = predicted label is ever "at risk": all others are
automatically satisfied because their label-match term is false.

The optional --detector mln term adds an *explicit*, genuinely differentiable
surrogate for the MLN-OOD score itself (not a BPDA hard/soft split -- there's
no hard op in the forward path to begin with once probabilities replace
argmax indices):

    Z (partition function) does not depend on x, only on the trained MLN
    weights and the fixed discrete domain, so maximizing mln.prob(x') is
    equivalent to maximizing the linear surrogate

        soft_mln_term(x') = sum_i w_i * f_i_soft(x')

    where f_i_soft(x') = (1 - p_label(cid_i))
                        + p_label(cid_i) * p_color(color_i) * p_shape(shape_i)

    is the expectation of constraint i's boolean indicator under the
    (independent) softmax distributions of the three heads. This is added
    directly to the loss with weight --lambda-mln; it gives explicit gradient
    signal toward MLN acceptance even in early PGD steps / low-epsilon
    regimes where the CE terms alone haven't converged yet.

--objective mln-evasion: the untargeted threat model
----------------------------------------------------
On OOD data the targeted framing above is awkward: there is no ground-truth
class to move away from, so "targeted" is a misnomer, and the CE terms compete
with the MLN term for gradient. ``--objective mln-evasion`` drops the CE terms
and the target class entirely and maximises the surrogate alone:

    maximise  S~(x')  =  sum_i w_i [ (1 - p_y(c_i|x')) + p_y(c_i|x') prod_j p_j(a_j(c_i)|x') ]

which, since sum_i w_i does not depend on x', is exactly

    minimise  L(x')   =  sum_i w_i p_y(c_i|x') [ 1 - prod_j p_j(a_j(c_i)|x') ]

-- for every class, penalise the probability mass on that class in proportion
to how inconsistent its predicted attributes are with the knowledge base. The
optimiser may reduce this by moving mass off an incoherent class *or* by making
that class's attributes coherent; no target class is required. This reuses the
same ``soft_mln_term`` (it is not a second surrogate), and writes to
``paths.logits_dir(arch, 'UntargetedEvasion')``.

Note for this MLN specifically: every constraint is auto-satisfied unless
``label == c_i``, so exactly one rule is ever at risk and ``TrafficSignMLN.prob``
takes only two values (GTSRB: 0.020804 consistent / 0.000129 inconsistent).
"Attack the MLN score" and "attack the Logic-OOD consistency indicator" are
therefore the same objective here, and per-sample attack success is binary.

Evaluation must always use the *real* hard detectors (TrafficSignMLN.prob on
argmax predictions, Logic-OOD's consistent_logits) on the resulting x' --
soft_mln_term is only a gradient proxy for the attacker, never the reported
score.

Supports GTSRB (label/shape/color) and LISA (label/shape, no color).
"""

import argparse
import time

import torch
import torch.nn.functional as F

import attack_common as sem
from mln import TrafficSignMLN

# Load-bearing at import: physical/attack/run_untargeted_evasion_attack.py gets
# these two settings only through importing soft_mln_term from here. main() resets
# benchmark via sem.init_run().
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# --------------------------------------------------------------------------- #
# Soft MLN surrogate
# --------------------------------------------------------------------------- #
def soft_mln_term(label_probs, shape_probs, weights, shape_idx, color_probs=None, color_idx=None):
    """
    weights, shape_idx, (color_idx): tensors of length num_label_classes.
    Returns [B] -- higher means more MLN-plausible (maximize this).
    """
    shape_match = shape_probs[:, shape_idx]  # [B, num_label_classes]
    if color_probs is not None:
        color_match = color_probs[:, color_idx]  # [B, num_label_classes]
        f_soft = (1 - label_probs) + label_probs * color_match * shape_match
    else:
        f_soft = (1 - label_probs) + label_probs * shape_match
    return (f_soft * weights).sum(dim=1)


# --------------------------------------------------------------------------- #
# Target selection
# --------------------------------------------------------------------------- #
@torch.no_grad()
def runnerup_targets(label_logits, clean_pred):
    """Per-sample easiest wrong class: argmax over classes != the clean prediction.

    Uses the model's own clean prediction (not the dataset label); this also
    makes the attack well defined on OOD data, whose dataset labels are dummy placeholders.
    """
    masked = label_logits.clone()
    masked[torch.arange(masked.size(0), device=masked.device), clean_pred] = float("-inf")
    return masked.argmax(dim=1)


# --------------------------------------------------------------------------- #
# Attack
# --------------------------------------------------------------------------- #
def targeted_adaptive_pgd(
    label_model,
    shape_model,
    color_model,
    class_to_shape_idx,
    class_to_color_idx,
    inputs,
    epsilons,
    steps=40,
    alpha=None,
    random_start=True,
    device="cuda",
    lambda_s=1.0,
    lambda_c=1.0,
    detector="none",
    lambda_mln=1.0,
    mln_weights=None,
    norm="linf",
    objective="targeted",
):
    if objective not in ("targeted", "mln-evasion"):
        raise ValueError(f"Unknown objective: {objective!r} (expected 'targeted' or 'mln-evasion')")
    if objective == "mln-evasion" and mln_weights is None:
        raise ValueError("objective='mln-evasion' requires mln_weights.")

    use_color = color_model is not None and class_to_color_idx is not None

    inputs = inputs.to(device)

    if objective == "mln-evasion":
        # No target class exists in this threat model -- the objective is a pure
        # function of x', so the clean forward pass and runner-up selection are
        # simply not needed.
        target_classes = shape_targets = color_targets = None
    else:
        with torch.no_grad():
            clean_label_logits = label_model(inputs)
            clean_pred = clean_label_logits.argmax(dim=1)
        target_classes = runnerup_targets(clean_label_logits, clean_pred)
        shape_targets = class_to_shape_idx[target_classes]
        color_targets = class_to_color_idx[target_classes] if use_color else None

    def loss_fn(x_adv):
        label_logits = label_model(x_adv)
        shape_logits = shape_model(x_adv)

        if objective == "mln-evasion":
            # Untargeted MLN evasion: no target class and no CE terms at all.
            # Maximising the soft MLN score
            #     S~(x') = sum_i w_i [ (1 - p_y(c_i)) + p_y(c_i) prod_j p_j(a_j(c_i)) ]
            # is exactly minimising the expected inconsistency
            #     L(x')  = sum_i w_i p_y(c_i) [ 1 - prod_j p_j(a_j(c_i)) ],
            # because S~ = sum_i w_i - L and sum_i w_i does not depend on x'.
            # PGD descends the loss, so we return -S~.
            color_logits = color_model(x_adv) if use_color else None
            mln_term = soft_mln_term(
                label_logits.softmax(dim=1),
                shape_logits.softmax(dim=1),
                mln_weights,
                class_to_shape_idx,
                color_probs=color_logits.softmax(dim=1) if use_color else None,
                color_idx=class_to_color_idx if use_color else None,
            )
            # lambda_mln only rescales the gradient here; both the sign step (linf)
            # and the normalised step (l2) discard its magnitude, so it is a no-op
            # for this objective. Kept so the run name stays self-describing.
            return -lambda_mln * mln_term.mean()

        loss = F.cross_entropy(label_logits, target_classes) + lambda_s * F.cross_entropy(
            shape_logits, shape_targets
        )

        if use_color:
            color_logits = color_model(x_adv)
            loss = loss + lambda_c * F.cross_entropy(color_logits, color_targets)

        if detector == "mln":
            label_probs = label_logits.softmax(dim=1)
            shape_probs = shape_logits.softmax(dim=1)
            color_probs = color_logits.softmax(dim=1) if use_color else None
            mln_term = soft_mln_term(
                label_probs,
                shape_probs,
                mln_weights,
                class_to_shape_idx,
                color_probs=color_probs,
                color_idx=class_to_color_idx if use_color else None,
            )
            loss = loss - lambda_mln * mln_term.mean()
        return loss

    return sem.pgd(inputs, epsilons, loss_fn, steps=steps, alpha=alpha,
                   random_start=random_start, norm=norm)


def build_attack_run_name(args):
    if getattr(args, "objective", "targeted") == "mln-evasion":
        # The evasion objective has no CE terms and no target class, so ls/lc are
        # not part of this run's identity -- lambda_mln is. The trailing
        # objective token makes the objective recoverable from the file name
        # even if a file is moved out of its UntargetedEvasion logits directory.
        name = (
            f"steps{args.steps}_"
            f"alpha{sem.format_param_token(args.alpha)}_"
            f"lmln{sem.format_param_token(args.lambda_mln)}_"
            f"rstart{sem.format_param_token(not args.no_random_start)}_"
            f"objmlnevasion"
        )
    else:
        name = (
            f"steps{args.steps}_"
            f"alpha{sem.format_param_token(args.alpha)}_"
            f"ls{sem.format_param_token(args.lambda_s)}_"
            f"lc{sem.format_param_token(args.lambda_c)}_"
            f"rstart{sem.format_param_token(not args.no_random_start)}"
        )
    # The norm token is appended ONLY for l2: every cached l_inf file and every
    # eval script depends on the l_inf run name staying byte-identical.
    if getattr(args, "norm", "linf") == "l2":
        name += "_l2"
    return name


def parse_args():
    parser = argparse.ArgumentParser(description="Detector-adaptive targeted PGD.")
    parser.add_argument(
        "arch",
        choices=["wideresnet", "resnet-18", "resnet-18-adv", "wideresnet-adv"],
    )
    parser.add_argument(
        "dataset",
        choices=["GTSRB", "LISA", "Textures", "Places365", "NINCO", "iNaturalist"],
        help="Dataset to evaluate/attack. OOD sets are attacked toward the clean model's own "
        "top prediction (there is no ground-truth ID label to move away from).",
    )
    parser.add_argument(
        "--id-dataset",
        choices=["GTSRB", "LISA"],
        default=None,
        help="Which ID dataset's models/constraints to use. Defaults to `dataset` when dataset "
        "is GTSRB/LISA, else defaults to GTSRB.",
    )
    parser.add_argument(
        "--objective",
        choices=["targeted", "mln-evasion"],
        default="targeted",
        help="Attacker objective. 'targeted' is the detector-adaptive attack "
        "(CE toward a runner-up class k and its correct attributes, optionally minus the "
        "soft MLN term). 'mln-evasion' drops the CE terms and the target class entirely and "
        "maximises the soft MLN score alone -- i.e. minimises expected KB inconsistency. "
        "It writes to the UntargetedEvasion logits directory (see paths.logits_dir) and ignores --detector/--lambda-s/"
        "--lambda-c.",
    )
    # Default: the detector-adaptive attack (--detector mln, TargetedEvasion).
    # Pass --detector none for the detector-blind variant.
    parser.add_argument("--detector", choices=["none", "mln"], default="mln")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--lambda-s", type=float, default=1.0)
    parser.add_argument("--lambda-c", type=float, default=1.0)
    parser.add_argument("--lambda-mln", type=float, default=1.0)
    parser.add_argument(
        "--norm",
        choices=["linf", "l2"],
        default="linf",
        help="Threat model. 'linf' is the default and its file names are "
        "unchanged; 'l2' appends an _l2 token to the run name.",
    )
    parser.add_argument("--no-random-start", action="store_true")
    args = parser.parse_args()
    if args.id_dataset is None:
        args.id_dataset = args.dataset if args.dataset in ("GTSRB", "LISA") else "GTSRB"
    return args


def main():
    sem.init_run()

    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    # `attack_name` IS the output directory under data/logits/{arch}/, so these
    # strings must match eval_core/profiles.py's AttackSpec folders.
    if args.objective == "mln-evasion":
        print(f"Attack: UntargetedEvasion (lambda_mln={args.lambda_mln}; --detector ignored)")
        attack_name = "UntargetedEvasion"
    else:
        print(f"Attack: TargetedEvasion (detector={args.detector})")
        attack_name = (
            "TargetedEvasionNoMLN" if args.detector == "none" else "TargetedEvasion"
        )
    print(f"Arch={args.arch} dataset={args.dataset} id_dataset={args.id_dataset} norm={args.norm}")

    heads, trans, out_dir = sem.load_models(args.id_dataset, args.arch, attack_name)
    test_data, class_to_shape, class_to_color = sem.load_dataset(
        args.id_dataset, args.dataset, trans
    )
    test_loader = sem.make_loader(test_data, args.batch_size, device)

    for head_model in heads.values():
        head_model.to(device).eval()

    num_label_classes = sem.BENCHMARKS[args.id_dataset].head_classes["label"]
    class_to_shape_idx = sem.kb_index(class_to_shape, num_label_classes, device)
    class_to_color_idx = sem.kb_index(class_to_color, num_label_classes, device)

    mln_weights = None
    if args.detector == "mln" or args.objective == "mln-evasion":
        # The MLN is resolved for the *actual* backbone, -adv suffix included.
        # Stripping the suffix would silently hand the attacker the non-robust
        # model's rule weights; TrafficSignMLN raises if a backbone has no MLN.
        mln = TrafficSignMLN(backbone=args.arch, dataset=args.id_dataset.lower())
        mln_weights = mln.mln.w.to(device=device, dtype=torch.float32)

    epsilons = sem.EPS_L2 if args.norm == "l2" else sem.EPS_LINF

    def attack_fn(x):
        return targeted_adaptive_pgd(
            label_model=heads["label"],
            shape_model=heads["shape"],
            color_model=heads.get("color"),
            class_to_shape_idx=class_to_shape_idx,
            class_to_color_idx=class_to_color_idx,
            inputs=x,
            epsilons=epsilons,
            steps=args.steps,
            alpha=args.alpha,
            random_start=not args.no_random_start,
            device=device,
            lambda_s=args.lambda_s,
            lambda_c=args.lambda_c,
            detector=args.detector,
            lambda_mln=args.lambda_mln,
            mln_weights=mln_weights,
            norm=args.norm,
            objective=args.objective,
        )

    start = time.time()
    logits, features = sem.record(heads, test_loader, epsilons, attack_fn, device)
    elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start))
    print(f"attack took {elapsed}")

    run_name = build_attack_run_name(args)
    sem.save(logits, features, f"{out_dir}/{args.dataset}_label_attacked_logits_{run_name}.pt")


if __name__ == "__main__":
    main()
