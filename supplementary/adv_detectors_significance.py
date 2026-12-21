"""Paired-bootstrap marks for the adversarial-detector table (rows: attack x epsilon).

Same rule as the other significance scripts (``eval_core.significance``):
rank the row's detectors at the printed precision (percent, 1 decimal), bootstrap the
printed best against every other detector on shared resamples of the 12,630 test
images, bold it only if it is ahead of all of them, underline every detector it cannot
be separated from.

Scores come from ``supplementary.feature_squeezing_score.rerun_cells``, the loop that
scores the recorded rerun for the printed table, and every point AUROC is asserted against
``out/tables/supplementary/feature_squeezing.csv`` (which the table prints), so the
test and the printed numbers are the same statistic.

Writes out/tables/supplementary/adv_detectors_significance.csv.

Usage:  python -m supplementary.adv_detectors_significance [<rerun dir>]
        (the *_logits.pt / *_features.pt / *_feature_squeezing.pt files of the
         feature_squeezing_record rerun; default ``paths.fs_rerun_dir()``)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import paths
from eval_core import significance as S
from supplementary.feature_squeezing_score import ATTACK, rerun_cells, rerun_files
from tools.supplementary_tables import ADV_DETECTORS, ADV_EPS

SEED = 20261208


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0] if argv else str(paths.fs_rerun_dir())
    if not argv and not os.path.isdir(src):
        # The rerun's per-image outputs are not part of the downloads; keep the
        # tracked marks rather than failing `run.py tables` for everyone else.
        print(f"[adv_detectors_significance] {src} missing; keeping the tracked "
              "adv_detectors_significance.csv")
        return 0
    printed_csv = pd.read_csv(paths.supplementary_dir() / "feature_squeezing.csv")
    printed_csv["epsilon"] = printed_csv["epsilon"].round(4)
    dets = [d for d, _ in ADV_DETECTORS]
    rng = np.random.default_rng(SEED)
    rows = []
    files = rerun_files(src)
    if len(files) != len(ATTACK):
        raise FileNotFoundError(f"{src}: expected {len(ATTACK)} *_logits.pt, got {len(files)}")
    for attack, eps, wrong, sc in rerun_cells(src, eps_filter=ADV_EPS):
        wrong = wrong.numpy()
        prep = {d: S.Prepared(sc[d].double().numpy(), wrong) for d in dets}
        sel = printed_csv[(printed_csv.attack == attack)
                          & (printed_csv.epsilon == round(eps, 4))]
        printed = {d: float(sel[sel.detector == d].auroc.iloc[0]) for d in dets}
        S.check_point({d: p.auroc() for d, p in prep.items()}, printed,
                      f"{attack} eps={eps}")
        n = wrong.shape[0]

        def draw(rng, prep=prep, n=n):
            w = S.resample_idx(rng, n)
            return {d: p.auroc(w) for d, p in prep.items()}
        m = S.mark_column(printed, 1, draw, rng)
        rows.append({"attack": attack, "epsilon": round(eps, 4), **S.to_row(m), "n": n})
        print(f"  {attack:22s} eps={eps:<6g} ref={m.ref:18s} bold={int(m.bold)} "
              f"underline={'+'.join(m.underline)} p_max={m.p_max:.4f}", flush=True)
    out = paths.supplementary_dir() / "adv_detectors_significance.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
