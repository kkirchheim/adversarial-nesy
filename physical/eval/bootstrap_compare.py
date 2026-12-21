"""
Paired bootstrap test for AUROC / FPR95TPR differences between two detectors
on the photographed GRAPHITE signs.

Since both detectors score the exact same images, their metric estimates are
correlated -- we resample images (with replacement) rather than treating the
two estimates as independent, and look at the resulting distribution of the
metric difference (paired bootstrap).

Usage:
    conda run -n adv-nesy python physical/eval/bootstrap_compare.py \
        [--arch resnet-18-64] [--method-a Logic-OOD] [--method-b EBO] \
        [--metric auroc|fpr95] [--n-boot 10000]
"""
import argparse
import sys

import numpy as np
import torch
from pytorch_ood.metrics.functional import fpr_at_tpr
from sklearn.metrics import roc_auc_score

from physical.dataset import load_photos
from physical.eval import common as C


def all_scores(arch):
    # Public: compute_significance.py
    # imports this directly for the GRAPHITE/v3 column.
    #
    # Correct-vs-misclassified, not clean-vs-adversarial; see
    # physical/eval/common.py::correct_vs_misclassified_rows' docstring for why:
    # comparing attacked against original pixels cannot see whether an attack that
    # keeps the label correct while breaking attribute consistency should still be
    # trusted. Scored on the POOLED clean + attacked predictions against their true
    # source labels (attacked-only degenerates to a single class whenever attack
    # success saturates, and a detector's job is to separate trustworthy from
    # untrustworthy predictions across the whole stream it sees).
    attacked_rows = load_photos("graphite")
    clean_rows = load_photos("clean")

    x_atk = C.load_images([r.png for r in attacked_rows])
    x_ori = C.load_images([r.png for r in clean_rows])
    true_labels_atk = torch.tensor([r.class_id for r in attacked_rows])
    true_labels_ori = torch.tensor([r.class_id for r in clean_rows])

    # One concatenated batch: the cached model outputs are keyed by it.
    x_all = torch.cat([x_ori, x_atk])
    ll, sl, cl = C.run_models(x_all, arch)
    ll_feat = C.run_models_features(x_all, arch)["label"]
    targets = C.correctness_targets(ll, torch.cat([true_labels_ori, true_labels_atk]))
    return C.raw_scores(arch, ll, sl, cl, ll_feat, images=x_all), targets


def _auroc(score, y_true):
    return roc_auc_score(y_true, score)


def _fpr95(score, y_true):
    s = torch.as_tensor(score, dtype=torch.float32)
    # y_true is sklearn-style (1 = misclassified = positive); pytorch-ood >= 0.5 marks the
    # positive (OOD) class with labels < 0.
    t = 1 - 2 * torch.as_tensor(y_true, dtype=torch.long)
    return fpr_at_tpr(s, t).item()


METRIC_FNS = {"auroc": _auroc, "fpr95": _fpr95}


def paired_bootstrap(score_a, score_b, targets, metric="auroc", n_boot=10000, seed=0):
    metric_fn = METRIC_FNS[metric]
    rng = np.random.default_rng(seed)
    n = len(targets)
    y_true = (targets.numpy() == -1).astype(int)
    sa, sb = score_a.numpy(), score_b.numpy()

    obs_diff = metric_fn(sa, y_true) - metric_fn(sb, y_true)

    diffs = np.empty(n_boot)
    n_degenerate = 0
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():  # resample missed one class entirely, discard
            diffs[i] = np.nan
            n_degenerate += 1
            continue
        diffs[i] = metric_fn(sa[idx], yt) - metric_fn(sb[idx], yt)

    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p-value via the percentile/sign-flip method
    p_boot = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))

    return obs_diff, lo, hi, p_boot, diffs, n_degenerate


def main(argv=None):
    # ``argv`` is a parameter for the same reason as the other eval steps' main():
    # run.py imports this module and calls main(), where sys.argv holds run.py's
    # stage names. argparse would reject them and raise SystemExit, which is a
    # BaseException and so escapes run.py's `except Exception`, aborting the
    # whole pipeline. Passing None means "use this script's defaults".
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet-18-64", choices=C.ARCHS)
    parser.add_argument("--method-a", default="Logic-OOD", choices=C.METHODS_ORDER)
    parser.add_argument("--method-b", default="EBO", choices=C.METHODS_ORDER)
    parser.add_argument("--metric", default="auroc", choices=list(METRIC_FNS))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args([] if argv is None else argv)

    scores, targets = all_scores(args.arch)
    y_true = (targets.numpy() == -1).astype(int)
    sa, sb = scores[args.method_a].numpy(), scores[args.method_b].numpy()
    metric_fn = METRIC_FNS[args.metric]
    metric_label = "AUROC" if args.metric == "auroc" else "FPR95TPR"

    print(f"[bootstrap_compare] {C.ARCH_NAMES[args.arch]}  N={len(targets)}  metric={metric_label}")
    print(f"  {args.method_a} {metric_label} = {metric_fn(sa, y_true):.4f}")
    print(f"  {args.method_b} {metric_label} = {metric_fn(sb, y_true):.4f}")

    obs_diff, lo, hi, p_boot, diffs, n_degenerate = paired_bootstrap(
        scores[args.method_a], scores[args.method_b], targets,
        metric=args.metric, n_boot=args.n_boot, seed=args.seed,
    )
    print(f"\n  Observed {metric_label} diff ({args.method_a} - {args.method_b}): {obs_diff:+.4f}")
    print(f"  95% paired-bootstrap CI: [{lo:+.4f}, {hi:+.4f}]  (n_boot={len(diffs)}, degenerate resamples discarded={n_degenerate})")
    print(f"  two-sided bootstrap p-value: {p_boot:.4f}")
    if lo > 0 or hi < 0:
        print("  -> CI excludes 0: difference is statistically significant at alpha=0.05")
    else:
        print("  -> CI includes 0: NOT statistically significant at alpha=0.05")


if __name__ == "__main__":
    # Forward the real CLI args: with argv=None, parse_args() would see an empty list
    # and silently ignore every --method-a/--method-b/--arch/--metric flag.
    # run.py calls main([]) directly, so it never takes this path.
    main(sys.argv[1:])
