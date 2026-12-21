"""
For each column of the physical-results table (tools/make_tables.py's
COLUMNS), decide the marks with the shared rule of
`eval_core.significance`: rank on the values the table prints (the SAME two CSVs
make_tables.py reads), then one shared 10,000-resample paired bootstrap over
photographs scores every detector on each resample. Bold = the single printed
best, significantly ahead of EVERY other detector; underline = every detector the
bootstrap cannot separate from it (and the best itself when not bold).

Only the "Physical" (Recaptured) condition is implemented, matching
tools.make_tables.COND (asserted below).

Output: out/tables/physical_results_significance.csv
    src, arm, cond, bb, ref, best_group, bold, underline, p_max, n_boot, p_values
(`eval_core.significance.to_row`). `src` is `v3` and `arm` blank for the GRAPHITE column.

Second output: out/tables/physical_pair_significance.csv
    src, arm, cond, bb, a, b, diff, ci_lo, ci_hi, p_value, significant
one row per attack column and NESY_PAIRS entry, diff = AUROC(a) - AUROC(b).

Usage: conda run -n adv-nesy python -m physical.eval.compute_significance
"""
import argparse
import numpy as np
import pandas as pd

import paths
from eval_core import significance as S
from physical.eval import bootstrap_compare as BC
from physical.eval import eval_batch1_photos as B1
from tools.make_tables import ATTACKS, COLUMNS, MAIN_DETECTORS as DETECTORS, B1_ARCH, auroc

# Fixed comparisons, computed whatever the ranking:
# each reasoning detector against the baseline it extends (hard rules over the
# heads vs. the heads' averaged MSP; learned rule weights over features vs. the
# feature-space baseline). Written to physical_pair_significance.csv.
NESY_PAIRS = (("Logic-OOD", "Ensemble"), ("MLN-OOD", "Mahalanobis"))


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    t = paths.table_dir()
    v3 = pd.read_csv(t / "physical_v3_results.csv")
    b1 = pd.read_csv(t / "physical_batch1_detectors.csv")

    assert {cond for _, _, cond, _ in COLUMNS} == {"Physical"}, COLUMNS
    labels = [label for _, _, label in ATTACKS]
    # Score each column once; both outputs below read it.
    scored = {col: (BC.all_scores(B1_ARCH[col[3]]) if col[0] == "v3"
                    else B1.arm_scores(B1_ARCH[col[3]], col[1]))
              for col in COLUMNS}

    rows = []
    rng = np.random.default_rng(0)
    for col, label in zip(COLUMNS, labels):
        src, arm, cond, bb = col
        vals = {key: auroc(v3, b1, col, key) for key, _ in DETECTORS}
        scores, targets = scored[col]
        pos = targets.numpy() == -1
        prep = {k: S.Prepared(scores[k].double().numpy(), pos) for k in vals}
        # The CSV's AUROC and this recomputation must be the same statistic.
        S.check_point({k: p.auroc() for k, p in prep.items()}, vals, f"{col}")
        n = pos.shape[0]

        def draw(rng, prep=prep, n=n):
            w = S.resample_idx(rng, n)
            return {k: p.auroc(w) for k, p in prep.items()}
        m = S.mark_column(vals, 1, draw, rng)
        rows.append({"src": src, "arm": arm or "", "cond": cond, "bb": bb,
                     **S.to_row(m)})
        print(f"[compute_significance] {label}: ref={m.ref} bold={int(m.bold)} "
              f"underline={'+'.join(m.underline)} p_max={m.p_max:.4f}")

    df = pd.DataFrame(rows)
    out = t / "physical_results_significance.csv"
    df.to_csv(out, index=False)
    print(f"[compute_significance] wrote {len(df)} rows to {out}")

    pair_rows = []
    for col, label in zip(COLUMNS, labels):
        src, arm, cond, bb = col
        scores, targets = scored[col]
        for a, b in NESY_PAIRS:
            obs_diff, lo, hi, p, _diffs, _ndeg = BC.paired_bootstrap(
                scores[a], scores[b], targets)
            pair_rows.append({"src": src, "arm": arm or "", "cond": cond,
                              "bb": bb, "a": a, "b": b, "diff": obs_diff,
                              "ci_lo": lo, "ci_hi": hi, "p_value": p,
                              "significant": int(lo > 0 or hi < 0)})
            print(f"[compute_significance] pair {label}: {a} - {b}: "
                  f"diff={100 * obs_diff:+.2f} CI=[{100 * lo:+.2f},{100 * hi:+.2f}] "
                  f"p={p:.4f}")
    pairs = pd.DataFrame(pair_rows)
    out = t / "physical_pair_significance.csv"
    pairs.to_csv(out, index=False)
    print(f"[compute_significance] wrote {len(pairs)} rows to {out}")


if __name__ == "__main__":
    main()
