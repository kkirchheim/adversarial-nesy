"""Paired-bootstrap significance for the columns of the clean-detection table.

For each column of that table -- (benchmark x eval_type x model), 8 in all --
rank the detectors at the printed precision and bootstrap the printed best against
every other detector. ``tools.make_tables`` consumes the output so that bold means
"best *and* significantly ahead of all others" rather than merely "highest printed
value".

This is the digital counterpart of ``physical/eval/compute_significance.py`` and
deliberately mirrors it: both use ``eval_core.significance`` -- one shared
10,000-resample loop per column, tie-averaged AUROC, and the shared marking
rule (bold = the single printed best, significantly ahead of EVERY other detector;
underline = every detector the bootstrap cannot separate from it).

**Why paired.** Both detectors score the *same* samples, so their AUROCs are
correlated; an unpaired test would overstate the variance and under-reject. Each
replicate therefore resamples *sample indices* once and scores both detectors on
that same resample.

**The OOD columns are a mean, not a pooled AUROC.** ``make_tables._clean_auroc``
averages the per-``ood_dataset`` AUROCs, each computed against the shared clean
ID split. The bootstrap reproduces that structure exactly: one resample of the ID
indices per replicate (shared across the five OOD sets, because the ID half
really is common to all five), plus an independent resample of each OOD set.
Averaging five AUROCs and bootstrapping the average is not the same as pooling
the five populations, and pooling would silently reweight toward the larger sets.

Output: ``out/tables/clean_detection_significance.csv``
    benchmark, eval_type, arch, ref, best_group, bold, underline, p_max, n_boot,
    p_values, n
(see ``eval_core.significance.to_row``).

Usage: conda run -n adv-nesy python -m eval.clean_significance
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import paths
from eval_core import detectors, profiles, tables
from eval_core import significance as S
from supplementary import kd as K
from tools.make_tables import CLEAN_ARCH, MAIN_DETECTORS as DETECTORS, _clean_auroc, _clean_frame

SEED = 20260930
CLEAN_EPS = 0.0

def _scores_at(profile, arch, dataset=None):
    """Per-sample detector scores for one population at epsilon 0 of the clean sweep."""
    path = profile.logits_path(arch, profile.clean_spec, dataset)
    data = torch.load(path, map_location="cpu")
    logits = profiles.head_logits(profile, data, CLEAN_EPS)
    feats = profiles.features_at(profiles.load_features(path), CLEAN_EPS)
    scores = {k: v.detach().numpy().astype(np.float64)
              for k, v in detectors.id_scores(profile, arch, logits, feats).items()}
    # The two adversarial-example detectors: KD from the
    # same features, Feature Squeezing from its per-sample file (written by
    # supplementary.feature_squeezing_clean, aligned with this sweep's eps-0 logits).
    if feats is not None:
        bank, sigma = K.bank_for(arch)
        scores["KD"] = K.score(feats, logits, bank, sigma).numpy().astype(np.float64)
    fs = torch.load(paths.fs_clean_path(profile.benchmark, arch, dataset or ""))
    if fs.shape[0] != logits["Label"].shape[0]:
        raise AssertionError(f"{arch} {dataset}: FS has {fs.shape[0]} scores, "
                             f"logits {logits['Label'].shape[0]}")
    scores["Feature Squeezing"] = fs.numpy().astype(np.float64)
    return scores, logits


def _id_population(profile, arch):
    """(scores, positive-mask). Positives are the model's own errors."""
    scores, logits = _scores_at(profile, arch)
    correct = (logits["Label"].argmax(1) == profile.ground_truth["Label"]).numpy()
    return scores, ~correct


def _ood_populations(profile, arch):
    """ID half (shared) plus one entry per OOD set, as (scores, pos-mask) pairs."""
    id_scores, id_pos = _id_population(profile, arch)
    per_set = {}
    for ds in profile.ood_datasets:
        s, _ = _scores_at(profile, arch, ds)
        per_set[ds] = s
    return id_scores, id_pos, per_set


def _id_draw(scores, pos, dets):
    """(point AUROCs, one-resample draw) for an ID column."""
    prep = {d: S.Prepared(scores[d], pos) for d in dets}
    n = pos.shape[0]

    def draw(rng):
        w = S.resample_idx(rng, n)
        return {d: prep[d].auroc(w) for d in dets}
    return {d: prep[d].auroc() for d in dets}, draw


def _ood_draw(id_scores, id_pos, per_set, dets):
    """Mean over OOD sets of AUROC(ID split + set); the ID resample is shared."""
    n_id = id_pos.shape[0]
    prep, n_o = {}, {}
    for ds, o in per_set.items():
        n_o[ds] = o[dets[0]].shape[0]
        pos = np.concatenate([id_pos, np.ones(n_o[ds], dtype=bool)])
        prep[ds] = {d: S.Prepared(np.concatenate([id_scores[d], o[d]]), pos) for d in dets}

    def draw(rng):
        w_id = S.resample_idx(rng, n_id)
        acc = dict.fromkeys(dets, 0.0)
        for ds in per_set:
            w = np.concatenate([w_id, S.resample_idx(rng, n_o[ds])])
            for d in dets:
                acc[d] += prep[ds][d].auroc(w)
        return {d: v / len(per_set) for d, v in acc.items()}
    point = {d: float(np.mean([prep[ds][d].auroc() for ds in per_set])) for d in dets}
    return point, draw


def main(argv=None) -> int:
    rng = np.random.default_rng(SEED)
    table_df = _clean_frame()
    rows = []
    for bench, std, adv in CLEAN_ARCH:
        profile = profiles.PROFILES[bench.lower()]
        for eval_type in ("id", "ood"):
            for arch in (std, adv):
                if eval_type == "id":
                    scores, pos = _id_population(profile, arch)
                    dets = [d for d, _ in DETECTORS if d in scores]
                    point, draw = _id_draw(scores, pos, dets)
                    n = int(pos.shape[0])
                else:
                    id_s, id_pos, per_set = _ood_populations(profile, arch)
                    dets = [d for d, _ in DETECTORS if d in id_s]
                    point, draw = _ood_draw(id_s, id_pos, per_set, dets)
                    n = int(id_pos.shape[0]) + sum(
                        int(next(iter(s.values())).shape[0]) for s in per_set.values())
                # Rank and mark on the values the table PRINTS (percent, 2 decimals), and require
                # this script's statistic to be that same statistic.
                printed = {d: _clean_auroc(table_df, bench, arch, eval_type, d) for d in dets}
                S.check_point(point, printed, f"{bench}/{eval_type}/{arch}")
                m = S.mark_column(printed, 2, draw, rng)
                rows.append({"benchmark": bench, "eval_type": eval_type, "arch": arch,
                             **S.to_row(m), "n": n})
                print(f"  {bench:5s} {eval_type:3s} {arch:22s} ref={m.ref:12s} "
                      f"bold={int(m.bold)} underline={'+'.join(m.underline)} "
                      f"p_max={m.p_max:.4f}", flush=True)

    out = paths.table_dir() / "clean_detection_significance.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {tables.rel_source(str(out))}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
