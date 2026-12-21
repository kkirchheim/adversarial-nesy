"""Error detection under the rejection attack: the CE-vs-KL pinning ablation.

WideResNet-40 on GTSRB under both pinning terms, AUROC (higher better) and the
false-positive rate at 95% true-positive rate (lower better). Both are shown
because they do not say the same thing: a detector can keep a usable AUROC
while its 95%-TPR operating point -- where a deployment would actually be
configured -- becomes unusable.

**It draws the detectors present on BOTH sides, computed at run time.**
A CE-pinned run without cached penultimate features cannot be scored by
Mahalanobis and MLN-OOD, which would leave five detectors there.
`attack_concept_inconsistency.py` saves features unconditionally, so a complete
CE run supports all seven. The intersection is computed rather than hard-coded
so the figure widens on its own when features are present. Whatever the
intersection is, both sides use it, and the module prints it.

**Layout.** One PDF per (pinning term, metric), four panels to a row, plus a
shared legend strip. The label-only detectors collapse to one envelope, as in
figures/id_attacks.py.

**No confidence bands.** The metrics stage computes no bootstrap intervals, so
the FPR95 curves are drawn without them. Adding them means resampling the score
vectors in `metrics_detection`, not a change here.

Writes out/figures/combined/rejection-pinning-{ce,kl}-{auroc,fpr95tpr}.pdf and
rejection-pinning-legend.pdf.
Reads out/tables/detection/id/ only.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt

import paths
from eval_core import tables
from figures import style

@dataclass(frozen=True)
class Cell:
    arch: str
    pin: str
    title: str


# The CE-vs-KL ablation. GTSRB WideResNet-40 only: `wideresnet-adv` and both
# LISA backbones were never run under the cross-entropy term, so they have no
# pair to show.
#
# **ResNet-18 is not drawn, because of the detector set.** The CE run with
# cached features (needed for Mahalanobis and MLN-OOD) exists for `wideresnet`
# only. Since `_shared_detectors` intersects across every cell, including
# ResNet-18 would hold the whole figure at five detectors and drop the two
# feature-space detectors.
PIN_CELLS = (
    Cell("wideresnet", "ce", "WideResNet-40 (CE pinning)"),
    Cell("wideresnet", "kl", "WideResNet-40 (KL pinning)"),
)

YLIM_FPR = (0.0, 1.05)
YTICKS_FPR = [0.0, 0.5, 1.0]


def _shared_detectors(df, cells) -> list[str]:
    """The detectors every cell can draw, in the figure's canonical order.

    An intersection, not a fixed list: a detector missing from one pinning term
    and present in the other would otherwise be drawn for half the columns, and
    a reader would take the gap for a collapse rather than for absent data.
    """
    sets = [set(df[(df["arch"] == c.arch) & (df["pin"] == c.pin)]["detector"])
            for c in cells]
    shared = set.intersection(*sets) if sets else set()
    return [m for m in style.METHODS_ORDER if m in shared]


def plot_cell(df, cell: Cell, metric: str) -> str:
    r"""One (pinning term, metric) panel as its own PDF, for a 4-across row.

    A quarter of the full width. Legend-less: at that width a seven-entry legend
    overflows the panel, so the row shares the strip `plot_legend` writes and
    every panel keeps the same axes box.
    """
    # Height 1.45: at quarter width a taller panel comes out square. Applies to
    # all four, so the row stays even.
    fig, ax = plt.subplots(figsize=(style.FULL_W * 0.245, 1.45))
    d = df[(df["arch"] == cell.arch) & (df["pin"] == cell.pin)
           & (df["metric"] == metric)]
    if metric == "auroc":
        style.draw_panel(ax, d, style.XLABEL_LINF, style.XLIM_LINF, collapse=True)
        ax.set_ylabel(r"AUROC (\%) $\uparrow$")
    else:
        style.draw_panel(ax, d, style.XLABEL_LINF, style.XLIM_LINF,
                         collapse=True, ylim=YLIM_FPR, yticks=YTICKS_FPR,
                         chance=False)
        ax.set_ylabel(r"FPR95 (\%) $\downarrow$")
    ax.set_xlim(*style.XLIM_LINF)
    # Four panels across leaves little width; the shared budget grid would
    # otherwise auto-tick every 0.005 and the labels would collide.
    ax.set_xticks([0.0, 0.02, 0.04])
    out = (paths.figure_dir("combined")
           / f"rejection-pinning-{cell.pin}-{metric}.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return str(out)


def plot_legend(detectors) -> str:
    """The row's shared legend, as a wide strip placed under the four panels."""
    methods = [m for m in style.collapsed_order() if m in detectors]
    handles = style.legend_handles(methods) + [style.band_handle()]
    labels = methods + [style.BAND_LABEL]
    fig = plt.figure(figsize=(style.FULL_W, 0.22))
    fig.legend(handles, labels, loc="center", ncol=len(labels),
               frameon=False, handlelength=1.8, columnspacing=1.2)
    out = paths.figure_dir("combined") / "rejection-pinning-legend.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return str(out)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python -m figures.rejection_pinning").parse_args(argv)
    style.set_theme()
    df = tables.load("detection", "id")
    df = df[(df["attack"] == "concept_inconsistency") & (df["norm"] == "linf")
            & (df["loss_form"] == "product") & (df["lam"] == "1.0")]

    detectors = _shared_detectors(df, PIN_CELLS)
    if len(detectors) < 3:
        raise SystemExit(
            f"[rejection_pinning] only {detectors} are shared across "
            f"{[(c.arch, c.pin) for c in PIN_CELLS]}; refusing to draw")
    df = df[df["detector"].isin(detectors)]

    # One PDF per panel rather than one image, so each can be placed and
    # labelled independently.
    outs = [plot_cell(df, c, m) for c in PIN_CELLS
            for m in ("auroc", "fpr95tpr")]
    outs.append(plot_legend(detectors))
    for o in outs:
        print(f"  {tables.rel_source(o)}")
    print(f"  (detectors: {', '.join(detectors)})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
