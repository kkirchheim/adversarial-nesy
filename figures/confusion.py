"""Confusion matrix for WideResNet-40 under PGD at epsilon 0.02.

Cells are outlined by knowledge-base verdict: green where the KB would accept
the predicted label paired with the true class's shape and colour, red where it
would reject, which shows which confusions the knowledge base can catch.

The diagonal is masked, not plotted: see DIAG_COLOR below.

Both inputs come from tables:
    confusion/id/GTSRB/wideresnet.csv   the counts (non-zero cells only)
    confusion/kb_GTSRB.csv              class names + the static KB verdicts

This module opens no dataset and builds no detector, which is why the class
names have to arrive as data.

Writes out/figures/gtsrb/confusion-wideresnet-002.pdf.
"""

from __future__ import annotations

import argparse
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

import paths
from eval_core import tables
from figures import style

ARCH = "wideresnet"
BENCHMARK = "GTSRB"
ATTACK = "pgd"
NORM = "linf"
EPSILON = 0.02

# Authored at one column width. A square 43x43 matrix at 252 pt
# gives each cell 5.9 pt, which drives the choices below.
FIGSIZE = (style.COL_W, style.COL_W)
# Diverging by knowledge-base verdict. A one-sided ramp would leave the verdict
# only in the 0.25 pt outline, and the reader would have to hold two channels
# apart at 5.9 pt per cell. It is a genuine diverging quantity: magnitude is the confusion count, SIGN is the KB verdict,
# and the neutral point is a cell that never occurs. So the plotted value is
# `count * (+1 if accepted else -1)` under a symmetric norm, which puts white at
# zero in both arms -- an empty cell reads as empty whichever side it is on, and
# a dark cell now says "many errors AND this is what reasoning does with them"
# in one channel. The outlines stay: they are what carries the KB block
# structure across the near-white cells, where the fill says nothing.
#
# ARM_REJECT / ARM_ACCEPT are the two endpoints, ColorBrewer RdBu darks. They
# colour BOTH the fill and the cell outline, which is the point: the verdict is
# one variable, so it gets one vocabulary. Pure red/green is avoided: it is also
# harsh at full area fill.
#
# Red/blue, not red/green: red-green is indistinguishable under protanopia and
# deuteranopia.
# RdBu (Machado et al. 2009 simulation, CIEDE2000 separation) also keeps faint
# cells visible against white and the two arms balanced in lightness, so
# neither looks like it carries more mass than it does.
ARM_REJECT = "#B2182B"       # KB rejects the transition -- reasoning can catch it
ARM_ACCEPT = "#2166AC"       # KB accepts it -- reasoning cannot catch it
# Class names are not drawn: 43 of them, rotated, would be most of the figure's
# footprint. Numeric class indices every TICK_EVERY keep the axes readable as
# coordinates at a fraction of the width.
TICK_EVERY = 5
TICK_SIZE = 5
# No per-cell counts: at 5.9 pt per cell a printed count would be ~3 pt --
# present but unreadable, which is worse than absent.
# The KB outline is 1849 rectangles. At 1.0 pt on a 3.45 in square they merge
# into a wash and the heat underneath disappears.
OUTLINE_LW = 0.25
# The diagonal is censored, for two separate reasons and it
# is worth keeping them apart. (1) Scaling: the diagonal holds the largest
# values, so including it compresses every off-diagonal cell -- real, but not
# the dramatic effect one might assume; few diagonal cells exceed the
# off-diagonal maximum at all. (2) Salience, which is
# the bigger one: the diagonal's median is far above that of a non-zero
# confusion, so it draws as a solid dark stripe that the eye reads first, over
# the off-diagonal block structure. A class predicted as itself is trivially
# KB-consistent, so masking it loses nothing. Masked cells draw in
# DIAG_COLOR so they read as withheld rather than as zero, and vmax comes from
# the off-diagonal only.
DIAG_COLOR = "0.88"


def _set_theme() -> None:
    """The confusion matrix's own base theme.

    A third theme, after style.set_theme() and style.set_theme_bars():
    seaborn's "whitegrid" at font_scale 1.5, font.size 20, and a LaTeX preamble
    without `times`. The figure comes out byte-different under either of the
    others.

    It does NOT reset rcParams first, so every key it leaves unset is inherited
    from whatever ran before it in the process -- under `run.py figures`, that
    is bars.py's style.set_theme_bars() -- and its own keys leak into whatever
    runs after it.
    """
    sb.set_theme(
        context="paper",
        style="whitegrid",
        palette="deep",
        font="sans-serif",
        font_scale=1.5,
        color_codes=True,
        rc=None,
    )
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes",
                       "Nimbus Roman No9 L"],
        "mathtext.fontset": "stix",
        "font.size": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 18,
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}",
    })


def _matrix(df: pd.DataFrame, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    d = style.where(df, arch=ARCH, attack=ATTACK, norm=NORM, epsilon=EPSILON,
                    metric="count")
    if d.empty:
        raise SystemExit("[confusion] no count rows for "
                         f"{ARCH}/{ATTACK}/{NORM}/eps={EPSILON}")
    for r in d.itertuples():
        cm[int(r.true_class), int(r.pred_class)] = int(r.value)
    return cm


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python -m figures.confusion").parse_args(argv)
    _set_theme()

    kb = pd.read_csv(paths.TABLES / "confusion" / f"kb_{BENCHMARK}.csv")
    n_classes = int(kb["true_class"].max()) + 1
    # Not plotted -- the axes carry class indices. Kept as
    # the assertion that the dimension table is the dense, ordered thing the
    # `accept` lookup below assumes; it raises here rather than KeyError there.
    names = (kb.drop_duplicates("true_class").sort_values("true_class")
               ["true_name"].tolist())
    assert len(names) == n_classes, f"{len(names)} names for {n_classes} classes"
    # (true, pred) -> accepted by the KB. Missing pairs cannot happen: the
    # dimension table is dense over the full class square by construction.
    accept = {(int(r.true_class), int(r.pred_class)): bool(r.kb_consistent_pair)
              for r in kb.itertuples()}

    cm = _matrix(tables.load("confusion", "id", BENCHMARK, ARCH), n_classes)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    # vmax over the plotted cells only -- see DIAG_COLOR.
    off = cm.astype(float).copy()
    off[np.diag_indices(n_classes)] = 0.0
    vmax = off.max() or 1.0
    # Symmetric about zero so the two arms are magnitude-comparable: a rejected
    # cell of 200 and an accepted cell of 200 are equally dark, in their own
    # hue. An asymmetric norm would make the arms silently different scales.
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = LinearSegmentedColormap.from_list(
        "kb_verdict", [ARM_REJECT, "#ffffff", ARM_ACCEPT])
    ax.set_xlim(-0.5, n_classes - 0.5)
    ax.set_ylim(n_classes - 0.5, -0.5)   # origin="upper", as imshow had it
    ax.set_aspect("auto")
    ax.set_xlabel("Predicted class", fontsize=7)
    ax.set_ylabel("True class", fontsize=7)

    tick_pos = np.arange(0, n_classes, TICK_EVERY)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([str(t) for t in tick_pos], fontsize=TICK_SIZE)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels([str(t) for t in tick_pos], fontsize=TICK_SIZE)
    ax.tick_params(length=2, pad=1.5)

    # One Rectangle per cell carrying BOTH the fill and the KB outline, instead
    # of an imshow raster under a grid of outline-only rectangles, which
    # mis-registers visibly: imshow embeds a
    # bitmap in the PDF, the outlines are vector, and the two grids round to
    # different device pixels independently. At 5.9 pt per cell the disagreement
    # is a fraction of a cell -- enough that fills read as shifted up and right
    # of their own outline, bleeding into the neighbour. Nothing tunable fixes
    # that; raster and vector simply do not have to agree. Making the fill and
    # the outline the same path makes them agree by construction, at whatever
    # resolution the figure is ever rendered. The patch count is the same 1849
    # rectangles either way.
    for i in range(n_classes):
        for j in range(n_classes):
            ok = accept[(i, j)]
            if i == j:
                face = DIAG_COLOR
            else:
                face = cmap(norm(cm[i, j] if ok else -cm[i, j]))
            edge = ARM_ACCEPT if ok else ARM_REJECT
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0,
                                   facecolor=face, edgecolor=edge,
                                   linewidth=OUTLINE_LW, zorder=5))

    plt.tight_layout()
    ax.grid(False, which="both", axis="both")
    out = paths.figure_dir("gtsrb") / "confusion-wideresnet-002.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  {tables.rel_source(out)}  ({int(cm.sum())} samples, "
          f"{int((cm > 0).sum())} non-zero cells, "
          f"diagonal masked, "
          f"vmax={int(vmax)} vs diagonal max {int(np.diag(cm).max())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
