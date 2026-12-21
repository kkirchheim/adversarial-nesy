"""The hard Logic-OOD reasoning decision on the photographed prints, four attacks.

One AUROC over the pooled correct-vs-misclassified population cannot tell a
**silent failure** (the classifier is wrong and the knowledge base accepts it) from a
**false alarm** (the classifier is right and the knowledge base rejects it). Both read
as a bad ranking. The cross-tab separates them.

Four joint outcomes, the same ones `figures/bars.py` stacks for the digital attacks
and in the same colours:

    correct   & accepted    the KB stays out of the way
    incorrect & accepted    the silent failure -- what the KB is supposed to catch
    correct   & rejected    the false alarm -- what the KB costs
    incorrect & rejected    the KB earns its place

Reads:
    out/tables/physical_hard_outcomes.csv   (written by physical/eval/eval_batch1_photos.py)

Writes:
    out/figures/physical/physical-hard-outcomes.pdf
    out/figures/physical/physical-hard-outcomes-transfer.pdf

Opens no logits file and no photograph. Aggregating over the CSV's distance buckets
is done here: the buckets stay in the table so a distance trend remains checkable.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd

import paths
from figures import style

# Left-to-right stack order, shared with figures/bars.py's bands.
STACK = style.OUTCOMES

# Top-to-bottom on the y axis. Clean first: it is the reference the attacked bars
# are read against, not one of the attacks.
SETS = ("Clean", "GRAPHITE", "Targeted Evasion", "Untargeted Evasion",
        "Concept Inconsistency")

# Display names.
ARCH_NAMES = {"resnet-18-64": "ResNet-18 (white-box)",
              "wrn40-64": "WideResNet-40 (transfer)"}

# The default output draws the white-box ResNet-18 arm only; the two-panel
# version with the transfer arm is a SEPARATE figure.
ARCH_ORDER = ("resnet-18-64",)
TRANSFER_ARCH_ORDER = ("resnet-18-64", "wrn40-64")

# (arch order, output basename). Both read the same CSV and the same composition.
VARIANTS = (
    (ARCH_ORDER, "physical-hard-outcomes.pdf"),
    (TRANSFER_ARCH_ORDER, "physical-hard-outcomes-transfer.pdf"),
)

# One column, one panel per backbone stacked.
# Height is per-panel plus a fixed band for the shared x label and the legend.
PANEL_H = 1.00
BAND_H = 0.45


def _figsize(n_panels: int) -> tuple[float, float]:
    return (style.COL_W, PANEL_H * n_panels + BAND_H)

# Gap between the x label and the legend, in INCHES. bbox_to_anchor is in figure
# fractions, so a fixed fraction shrinks in absolute terms as the figure gets
# shorter, which would make the legend crowd the x label. Anchoring by inches
# keeps the gap stable however many panels a variant draws.
LEGEND_GAP_IN = 0.36
# A share below this would print as an unreadable sliver; those cells are left
# unlabelled rather than drawn with overlapping text.
LABEL_MIN_PCT = 7.0


def _composition(df: pd.DataFrame) -> pd.DataFrame:
    """Percentages per (Arch, Set), summed over the distance buckets."""
    agg = df.pivot_table(index=["Arch", "Set"], columns="category",
                         values="n", aggfunc="sum")
    missing = [c for c, _, _ in STACK if c not in agg.columns]
    if missing:                      # a category absent everywhere is still a column
        for c in missing:
            agg[c] = 0
    pct = agg.div(agg.sum(axis=1), axis=0) * 100.0
    return pct[[c for c, _, _ in STACK]]


def _panel(ax, pct: pd.DataFrame, arch: str, undefined: set[str],
           show_xlabel: bool) -> None:
    ys = range(len(SETS))
    left = [0.0] * len(SETS)
    for key, _, colour in STACK:
        vals = [float(pct.loc[(arch, s), key]) for s in SETS]
        ax.barh(list(ys), vals, left=left, height=0.68, color=colour,
                edgecolor="white", linewidth=0.5, zorder=3)
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= LABEL_MIN_PCT:
                ax.text(l + v / 2.0, y, f"{v:.0f}", ha="center", va="center",
                        fontsize=6, color="white", zorder=4)
        left = [a + b for a, b in zip(left, vals)]

    ax.set_yticks(list(ys))
    # The dagger marks the set with no notion of a correct label at all.
    ax.set_yticklabels([s + (r"$^{\dagger}$" if s in undefined else "")
                        for s in SETS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    if show_xlabel:
        ax.set_xlabel(r"Share of photographs (\%)")
    else:
        # tick_params, not set_xticklabels: the axes share an x axis, so
        # blanking the tick labels on one blanks them on both.
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_title(ARCH_NAMES[arch])
    ax.grid(axis="x", zorder=0)
    ax.grid(axis="y", visible=False)


def main(argv: list[str] | None = None) -> int:
    style.set_theme_bars()
    src = paths.table_dir() / "physical_hard_outcomes.csv"
    df = pd.read_csv(src)

    have = set(df["Set"].unique())
    unknown = have - set(SETS)
    if unknown:
        raise SystemExit(f"{src}: unexpected Set value(s) {sorted(unknown)}")
    missing = set(SETS) - have
    if missing:
        raise SystemExit(f"{src}: no rows for {sorted(missing)}")

    undefined = set(df.loc[df["label_undefined"] == 1, "Set"].unique())
    pct = _composition(df)

    with plt.rc_context({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5}):
        for arch_order, name in VARIANTS:
            have_arch = set(df["Arch"].unique())
            missing_arch = set(arch_order) - have_arch
            if missing_arch:
                raise SystemExit(f"{src}: no rows for {sorted(missing_arch)}")
            figsize = _figsize(len(arch_order))
            # squeeze=False so `axes` is always indexable, whether the variant
            # holds one backbone or several -- plt.subplots returns a bare Axes
            # for 1x1.
            fig, axes = plt.subplots(len(arch_order), 1, figsize=figsize,
                                     sharex=True, squeeze=False)
            axes = axes[:, 0]
            for ax, arch in zip(axes, arch_order):
                _panel(ax, pct, arch, undefined, show_xlabel=(ax is axes[-1]))

            handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STACK]
            labels = [lab for _, lab, _ in STACK]
            fig.legend(handles, labels, ncol=2, loc="lower center",
                       bbox_to_anchor=(0.5, -LEGEND_GAP_IN / figsize[1]),
                       frameon=False, handlelength=1.1, handleheight=0.9,
                       columnspacing=1.2)
            fig.tight_layout()

            out = paths.figure_dir("physical") / name
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            print(f"[physical_outcomes] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
