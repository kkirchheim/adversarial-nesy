"""Knowledge-base ablation, number of concepts, and sensitivity to concept-predictor errors.

GTSRB, WRN-40-2, stored logits. Writes ``out/tables/supplementary/kb_ablation.csv``.

Usage:  python -m supplementary.kb_ablation [--arch wideresnet]

Variants (Logic-OOD and MLN-OOD rebuilt for each, same scores/targets as eval_core):
  full          label->(color, shape)               3 heads   (the default detectors)
  shape-only    label->shape                        label+shape heads
  color-only    label->color                        label+color heads
  drop-k        full rules for a random (1-k) of the classes, none for k of them (k = .25/.5/.75, 5 seeds)
MLN weights are refit per variant with the lisa/fit_mln.py recipe (full-batch LBFGS, lr .05,
max_iter 20) on the backbone's own validation predictions (train.py SPLIT, seed 123).
The full variant is also scored with the STORED weights; it must reproduce the tables.

Noise: on clean and PGD eps .02 inputs, flip a fraction p of the shape and/or color
predictions to a random other class (swap the argmax logit with that class's logit, so the
confidence distribution is unchanged); stored weights, full KB; 5 seeds.
"""
from __future__ import annotations

import argparse
import csv

import torch
from sklearn.metrics import roc_auc_score
from torch.optim import LBFGS
from torch.utils.data import DataLoader, random_split

import paths
from models import load_head
from eval_core import detectors, profiles
from mln import MLN, TrafficSignMLN, class_rules

P = profiles.GTSRB_PROFILE
ARCH = "wideresnet"   # set by main(--arch)
GT = P.ground_truth["Label"]
DATA = P._dataset
C2S = torch.tensor([DATA.class_to_shape[c] for c in range(43)])
C2C = torch.tensor([DATA.class_to_color[c] for c in range(43)])
EPS = 0.02
SEEDS = range(5)


# ----------------------------------------------------------------- rules
def make_constraints(rule_classes: set[int], use_color: bool, use_shape: bool):
    """One constraint per class in rule_classes; tuple layout (label, color, shape)."""
    return class_rules({cid: {**({1: int(C2C[cid])} if use_color else {}),
                              **({2: int(C2S[cid])} if use_shape else {})}
                        for cid in rule_classes})


def consistent(pred: dict, rule_classes: set[int], use_color: bool, use_shape: bool) -> torch.Tensor:
    lab = pred["Label"]
    ok = torch.ones_like(lab, dtype=torch.bool)
    if use_color:
        ok &= C2C[lab] == pred["Color"]
    if use_shape:
        ok &= C2S[lab] == pred["Shape"]
    has_rule = torch.tensor([int(c) in rule_classes for c in lab])
    return ok | ~has_rule


# ----------------------------------------------------------------- validation predictions
def val_predictions() -> torch.Tensor:
    from gtsrb import GTSRB
    from gtsrb.train import SPLIT, SPLIT_SEED, get_transforms
    _, test_trans = get_transforms(32)
    data = GTSRB(train=True, transforms=test_trans)
    _, val = random_split(data, SPLIT, generator=torch.Generator().manual_seed(SPLIT_SEED))
    wdir = paths.weights_dir("gtsrb", ARCH)
    nets = {h: load_head(wdir / f"{h}-net.safetensors")
            for h in ("label", "color", "shape")}
    out = {h: [] for h in nets}
    with torch.no_grad():
        for x, _ in DataLoader(val, batch_size=512, num_workers=8):
            for h, n in nets.items():
                out[h].append(n(x).argmax(1))
    t = torch.stack([torch.cat(out["label"]), torch.cat(out["color"]), torch.cat(out["shape"])], 1)
    return t


def fit_mln(constraints, val_tuples: torch.Tensor) -> MLN:
    mln = MLN(constraints=constraints, domain=[range(43), range(4), range(5)])
    opt = LBFGS(mln.parameters(), lr=0.05, max_iter=20)
    def closure():
        opt.zero_grad()
        loss = (-torch.log(mln.prob(val_tuples))).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return mln


# ----------------------------------------------------------------- scoring
def scores(logits, feats, rule_classes, use_color, use_shape, mln):
    heads = ["Label"] + (["Color"] if use_color else []) + (["Shape"] if use_shape else [])
    order = [h for h in P.ensemble_order if h in heads]
    ens = sum(detectors.MaxSoftmax.score(logits[h]) for h in order) / len(order)
    pred = {h: logits[h].argmax(1) for h in ("Label", "Color", "Shape")}
    cons = consistent(pred, rule_classes, use_color, use_shape)
    logic = ens * cons.float()            # rejected -> 0 = max score (eval_core convention)
    out = {"Logic-OOD": logic, "Ensemble": ens}
    if mln is not None and feats is not None:
        m = detectors.mahalanobis(ARCH)
        cal = detectors.calibrate(ARCH, m.predict_features(feats))
        tup = torch.stack([pred["Label"], pred["Color"], pred["Shape"]], 1)
        out["MLN-OOD"] = mln.prob(tup) * cal      # exactly eval_core.detectors.id_scores' MLN-OOD
    return out


def auroc(s, wrong):
    if wrong.all() or (~wrong).all():
        return float("nan")
    return roc_auc_score(wrong.numpy(), s.detach().double().numpy())


def cells():
    """(attack, pin, loss_form, eps) -> (logits, feats) for the ID cells we report."""
    want = {("pgd", "linf"), ("autoattack", "linf"), ("targeted_evasion", "linf"),
            ("untargeted_evasion", "linf")}
    for spec in P.all_specs(ARCH):
        key = (spec.attack, spec.norm)
        is_ci = spec.attack == "concept_inconsistency" and spec.norm == "linf" \
            and spec.pin == "kl" and spec.loss_form == "product"
        if key not in want and not is_ci:
            continue
        path = P.logits_path(ARCH, spec)
        data = profiles.load_logits(path, quiet=True)
        if data is None:
            continue
        fdata = profiles.load_features(path)
        for eps in profiles.epsilons(data):
            yield (spec.attack, eps, profiles.head_logits(P, data, eps),
                   profiles.features_at(fdata, eps))


def main(argv: list[str] | None = None) -> None:
    global ARCH
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="wideresnet")
    ARCH = ap.parse_args(argv).arch
    rows = []
    vt = val_predictions()
    print("val tuples", vt.shape, flush=True)
    allc = set(range(43))
    variants = [("full", allc, True, True, None), ("shape-only", allc, False, True, None),
                ("color-only", allc, True, False, None)]
    g = torch.Generator().manual_seed(0)
    for k in (0.25, 0.5, 0.75):
        for s in SEEDS:
            drop = set(torch.randperm(43, generator=g)[: round(k * 43)].tolist())
            variants.append((f"drop-{k}", allc - drop, True, True, s))
    fitted = {}
    for name, rc, uc, us, seed in variants:
        fitted[(name, seed)] = fit_mln(make_constraints(rc, uc, us), vt)
    stored = TrafficSignMLN(backbone=ARCH, dataset="gtsrb").mln

    # sanity: full KB with stored weights reproduces eval_core's MLN-OOD and Logic-OOD
    data_cells = list(cells())
    for attack, eps, lg, ft in data_cells:
        if attack == "pgd" and eps == EPS:
            mine = scores(lg, ft, allc, True, True, stored)
            ref = detectors.id_scores(P, ARCH, lg, ft)
            wrong = lg["Label"].argmax(1) != GT
            for d in ("Logic-OOD", "MLN-OOD", "Ensemble"):
                print(f"sanity {d}: mine {auroc(mine[d], wrong):.6f} eval_core {auroc(ref[d], wrong):.6f}", flush=True)

    # experiments 1 + 2
    for attack, eps, lg, ft in data_cells:
        wrong = lg["Label"].argmax(1) != GT
        correct = ~wrong
        for name, rc, uc, us, seed in variants:
            sc = scores(lg, ft, rc, uc, us, fitted[(name, seed)])
            pred = {h: lg[h].argmax(1) for h in ("Label", "Color", "Shape")}
            rej = ~consistent(pred, rc, uc, us)
            for det, s in sc.items():
                rows.append(dict(exp="kb", arch=ARCH, attack=attack, epsilon=eps, variant=name,
                                 seed=-1 if seed is None else seed, detector=det,
                                 auroc=auroc(s, wrong),
                                 reject_correct=float(rej[correct].float().mean()) if correct.any() else float("nan"),
                                 reject_wrong=float(rej[wrong].float().mean()) if wrong.any() else float("nan")))
        print("kb", attack, eps, flush=True)

    # experiment 3: noise in the auxiliary predictions
    for attack, eps, lg, ft in data_cells:
        if not (attack == "pgd" and eps in (0.0, EPS)):
            continue
        wrong = lg["Label"].argmax(1) != GT
        correct = ~wrong
        for which in ("shape", "color", "both"):
            for p in (0.0, 0.01, 0.02, 0.05, 0.10):
                for s in SEEDS:
                    gen = torch.Generator().manual_seed(1000 + s)
                    noisy = {h: v.clone() for h, v in lg.items()}
                    for h in (["Shape"] if which == "shape" else ["Color"] if which == "color" else ["Shape", "Color"]):
                        v = noisy[h]; n, c = v.shape
                        flip = torch.rand(n, generator=gen) < p
                        cur = v.argmax(1)
                        new = (cur + torch.randint(1, c, (n,), generator=gen)) % c
                        idx = flip.nonzero().squeeze(1)
                        a, b = v[idx, cur[idx]].clone(), v[idx, new[idx]].clone()
                        v[idx, cur[idx]], v[idx, new[idx]] = b, a
                    sc = scores(noisy, ft, allc, True, True, stored)
                    pred = {h: noisy[h].argmax(1) for h in ("Label", "Color", "Shape")}
                    rej = ~consistent(pred, allc, True, True)
                    for det in ("Logic-OOD", "MLN-OOD"):
                        rows.append(dict(exp="noise", arch=ARCH, attack=attack, epsilon=eps,
                                         variant=f"{which}-{p}", seed=s, detector=det,
                                         auroc=auroc(sc[det], wrong),
                                         reject_correct=float(rej[correct].float().mean()),
                                         reject_wrong=float(rej[wrong].float().mean()) if wrong.any() else float("nan")))
        print("noise", attack, eps, flush=True)

    out = paths.supplementary_dir() / ("kb_ablation.csv" if ARCH == "wideresnet" else f"kb_ablation_{ARCH}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), flush=True)


if __name__ == "__main__":
    main()
