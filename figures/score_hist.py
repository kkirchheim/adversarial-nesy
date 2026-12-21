"""Score distributions under the CE and KL pinning terms.

An AUROC is a rank summary; this figure draws the populations instead: the MSP
score on clean inputs against the same inputs attacked, at one budget, under
both pinning terms.

Scores are pytorch_ood's convention -- higher is more OOD, so MSP is the
negative maximum softmax. A distribution moving LEFT under attack is the
network becoming more confident. The axis is not flipped.

Drawn as a KDE, not a histogram. Binned, ~99% of the mass lands in one or two
bars at the confident end and the tail that carries the effect is a scatter of
single-digit counts; the density shows it as a shape. The curve is clipped to
the score's attainable interval -- for MSP, [-1, -1/K] on a K-class problem --
and renormalised there, so no part of it sits at a score no input can have.
eval/metrics_score_hist.py does the estimation; this module only draws.

Reads out/tables/score_hist.csv, written by eval/metrics_score_hist.py -- this
module opens no logits file.
Writes out/figures/combined/score-hist-pinning.pdf.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd

import paths
from eval_core import tables
from figures import style

DETECTOR = "MSP"
SUBSET = "all"
CELLS = (("wideresnet", "ce", "WRN-40 (CE)"),
         ("wideresnet", "kl", "WRN-40 (KL)"),
         ("resnet-18", "ce", "ResNet-18 (CE)"),
         ("resnet-18", "kl", "ResNet-18 (KL)"))
# Matplotlib's default categorical pair. These two curves
# are one contrast on their own axes and do not join the detector palette in
# figures/style.py, so they take the standard colours rather than borrowing a
# detector's.
POPS = (("clean", "tab:blue"), ("attacked", "tab:orange"))


def main(argv: list[str] | None = None) -> int:
    style.set_theme()
    df = pd.read_csv(paths.table_dir() / "score_hist.csv")
    df = df[(df["detector"] == DETECTOR) & (df["subset"] == SUBSET)]
    if df.empty:
        raise SystemExit("[score_hist] no rows for "
                         f"detector={DETECTOR} subset={SUBSET}")

    fig, axes = plt.subplots(1, len(CELLS), figsize=(style.FULL_W, 1.85),
                             sharey=True)
    for ax, (arch, pin, title) in zip(axes, CELLS):
        d = df[(df["arch"] == arch) & (df["pin"] == pin)]
        if d.empty:
            raise SystemExit(f"[score_hist] no rows for {arch}/{pin}")
        for pop, color in POPS:
            s_ = d[d["population"] == pop].sort_values("x")
            ax.plot(s_["x"], s_["density"], color=color, lw=style.LW, zorder=3)
            ax.fill_between(s_["x"], 0, s_["density"], color=color,
                            alpha=0.25, linewidth=0, zorder=2)
        ax.set_xlim(float(d["x"].min()), float(d["x"].max()))
        # Log density. A well-fit traffic-sign classifier saturates the softmax
        # on nearly everything, so the mode at -1 is ~4 decades above the tail;
        # on a linear axis the tail -- which is the entire effect -- is a flat
        # line on the axis. The floor is set rather than left to matplotlib so
        # all four panels share it and the curves stay comparable.
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 1e4)
        ax.set_title(title)
        ax.set_xlabel(f"{DETECTOR} score")
        # Tail mass, not the mean shift. The mean is pinned by the ~99% of
        # samples at the saturated end and barely moves even where the whole
        # low-confidence tail is destroyed. The mass above the threshold is what
        # a rank metric ranks on.
        thr = float(d["tail_threshold"].iloc[0])
        tail = {pop: d[d["population"] == pop]["tail_frac"].iloc[0]
                for pop, _ in POPS}
        ax.annotate(
            f"$P(s>{thr:g})$\n"
            f"{tail['clean'] * 100:.2f}\\% $\\rightarrow$ "
            f"{tail['attacked'] * 100:.2f}\\%",
            xy=(0.04, 0.94), xycoords="axes fraction",
            fontsize=6, ha="left", va="top", linespacing=1.3)
    axes[0].set_ylabel("Density")

    handles = [plt.Line2D([0], [0], color=c, lw=style.LW) for _, c in POPS]
    style.place_legend(fig, handles, [p for p, _ in POPS], ncol=len(POPS))
    out = paths.figure_dir("combined") / "score-hist-pinning.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  {tables.rel_source(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
