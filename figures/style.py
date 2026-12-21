"""Figure style and layout shared by the plotting modules in figures/.

The layout constants set every figure's size; changing them moves every
figure. The module only defines style and geometry: it loads no
data and builds no detector.
"""

from __future__ import annotations

import os

# Byte-reproducible PDFs: without this the pdf backend stamps the wall-clock
# time into /CreationDate, so every re-run rewrites every figure (and every
# copy of it) although nothing drawn changed. Matplotlib reads
# the variable at save time; setdefault lets a caller still override it.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib
matplotlib.use("Agg")           # headless, before pyplot

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sb
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# Series identity
# --------------------------------------------------------------------------- #
METHODS_ORDER = ["Logic-OOD", "MLN-OOD", "Ensemble", "MSP", "GEN", "EBO",
                 "Mahalanobis"]

# The detectors that consult the knowledge base. The line style carries this
# distinction (see the styling block below).
NESY = frozenset({"Logic-OOD", "MLN-OOD"})

# Each NeSy detector shares a COLOUR with the neural score it is built on top
# of, so the pair reads as "what reasoning adds" rather than as two unrelated
# series. Colour pairs them; style says which is which.
BASELINE_OF = {"Ensemble": "Logic-OOD", "Mahalanobis": "MLN-OOD"}

_color_keys = [m for m in METHODS_ORDER if m not in BASELINE_OF]
_colors = dict(zip(_color_keys, sb.color_palette("tab10", n_colors=len(_color_keys))))
PALETTE = {m: _colors.get(m) or _colors[BASELINE_OF[m]] for m in METHODS_ORDER}
LINESTYLE = {m: ("--" if m in NESY else "-") for m in METHODS_ORDER}

# --------------------------------------------------------------------------- #
# The label-only envelope.
#
# MSP, GEN and energy all score the label head's logits alone. Drawn as three
# marker-lines they are most of a panel's ink, so
# `draw_panel(..., collapse=True)` replaces them with a min-max band plus a
# line on its upper edge.
#
# **This is safe because the upper edge is almost always MSP**, so the edge
# line is named MSP in the legend. The band adds the spread.
#
# It is NOT applied to Ensemble or Mahalanobis. Those are the neural halves of
# Logic-OOD and MLN-OOD (see BASELINE_OF) and carry the "what reasoning adds"
# comparison.
BAND_MEMBERS = ("MSP", "GEN", "EBO")
BAND_LABEL = "Label-only (MSP/GEN/EBO)"
BAND_COLOR = "#6a6a6a"
BAND_FILL_ALPHA = 0.20

# --------------------------------------------------------------------------- #
# Sizing. Figures are authored at their printed width (one column, or the
# full width), so they are not rescaled and a point here is a point on the page.
# --------------------------------------------------------------------------- #
COL_W = 3.45       # one column, inches
FULL_W = 7.16      # both columns
FIG_1x2 = (COL_W, 1.64)
FIG_2x2 = (COL_W, 2.51)

# --------------------------------------------------------------------------- #
# Stacked figures. Both benchmarks go in ONE image, which avoids a duplicated x
# axis and a second legend; the benchmark becomes a row label.
#
# Five gridspec rows, the middle one an invisible spacer: without it the gap
# between the GTSRB strip and the LISA panel equals the gap inside each
# benchmark block, and the four rows read as one eight-row grid.
STACK_HEIGHT_RATIOS = (4.0, 1.0, 0.55, 4.0, 1.0)
STACK_SPACER_ROW = 2
FIG_STACK = (FULL_W, 2.95)

# Single-block variant of the stack: one (AUROC, strip) pair, no spacer and no
# second block. The ResNet-18 figures use it because only GTSRB has a
# ResNet-18 arm (there is no LISA one).
# Height is not half of 2.95: the legend and the x-axis label cost the same
# whether there are one or two blocks, so only the content halves.
STACK_HEIGHT_RATIOS_1ROW = (4.0, 1.0)
FIG_STACK_1ROW = (FULL_W, 1.95)
LW = 0.9
# Markers mark the sampled budgets; they are not the series. At 1.2 a marker
# stops being distinguishable from the 0.9pt line it sits on, so 1.6 is the
# floor, not a taste call. Every detector figure reads this.
MS = 1.6

# Line style separates a NeSy detector, which consults the knowledge base, from
# a purely neural one, which does not.
#
#   NeSy    dashed, opaque, underneath -- Logic-OOD, MLN-OOD
#   neural  solid, translucent, on top -- all five, one style, colour apart
#
# This also has to solve the coincidence problem. A NeSy detector and its
# neural baseline share a colour, and where they coincide two opaque lines of
# equal width read as one (e.g. Logic-OOD and Ensemble under Targeted Evasion).
#
# Transparency, not a halo: every line has one width, and the neural ones are
# drawn translucent on top. Where a pair coincides the dash pattern shows
# through the solid line, so both are readable; a wide NeSy halo would instead
# dominate every panel by sheer ink.
#
# The rule is derived from the declared NESY set rather than a per-method dict,
# so it cannot name a missing series or miss a pair that newly coincides.
ALPHA_NESY = 1.0
ALPHA_NEURAL = 0.65
Z_NESY = 2
Z_NEURAL = 3

# The accept/reject x correct/incorrect outcome bands, shared by figures/bars.py
# and figures/physical_outcomes.py so the two read alike. Stack order
# (bottom-to-top, or left-to-right) matches the colours.
OUTCOMES = (
    ("accept_correct", r"Correct \& Accepted", "#4878d0"),
    ("accept_incorrect", r"Incorrect \& Accepted", "#ee854a"),
    ("reject_correct", r"Correct \& Rejected", "#6acc65"),
    ("reject_incorrect", r"Incorrect \& Rejected", "#d65f5f"),
)

# Per-head series (the accuracy figures), distinct from the detector palette.
MODEL_COLORS = {"Label": "#1f77b4", "Color": "#ff7f0e", "Shape": "#2ca02c"}
MODEL_MARKERS = {"Label": "o", "Color": "s", "Shape": "^"}
HEAD_ORDER = ["Label", "Color", "Shape"]
LEGEND_GAP_IN = 0.02

# Axis grids. These are PLOTTING decisions -- the x-range a figure shows -- and
# so they live here, not in the tables. The tables record every epsilon that is
# on disk; a figure chooses which to draw.
EPS_LINF = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04]
EPS_L2 = [0.0, 0.5, 1.0, 1.5]
XLABEL_LINF = r"$\lVert \cdot \rVert_{\infty}$"
XLABEL_L2 = r"$\lVert \cdot \rVert_{\ell_2}$"
XLIM_LINF = (0, 0.045)
XLIM_L2 = (0, 1.6)

# AUROC panels are cropped, not rescaled. The floor is 0.25 rather than chance
# (0.5): a chance-level floor would put many AUROC values outside the frame.
# The numbers are in the tables either way. Chance is drawn as a line instead of
# being the axis bound, so "worse than chance" and "off the bottom" are
# distinguishable.
YLIM_AUROC = (0.25, 1.05)
YTICKS_AUROC = [0.25, 0.5, 0.75, 1.0]
# AUROC tick labels are in PERCENT, like the generated tables (out/tex/tables/). The *data* stays in [0,1]:
# only the tick labels are scaled, so nothing downstream of a value changes -- not the
# chance line at 0.5, not the limits, not ood_attacks.py's -log10(1-AUROC) transform.
# Scaling the series instead would mean touching every one of those in lockstep.
# draw_panel derives the labels from the ticks.

# The chance marker: subtle enough not to compete with the series, dark enough
# to survive print. Drawn by draw_panel, which every figure module shares.
CHANCE = 0.5
CHANCE_COLOR = "0.45"
CHANCE_LW = 0.7
CHANCE_LS = ":"

# The consistency strip is a FRACTION, so it gets the full 0-1 range and no
# crop -- unlike the AUROC panels above it, which start at chance. Two ticks:
# the strip is ~0.5in tall and a third label crowds it.
YLIM_CONS = (-0.06, 1.08)
YTICKS_CONS = [0.0, 1.0]
# Percent, to match the AUROC panel above and figures/accuracy.py. The strip's
# own series carry `accuracy`, which is the same quantity accuracy.py plots, so a
# 0-1 strip under a 0-100 panel would put the same number on two scales in one figure.
# Labels only; the data stays a fraction in [0,1].
YTICKLABELS_CONS = [f"{t * 100:g}" for t in YTICKS_CONS]
CONS_LW = 1.1
CONS_MS = 1.4
# The strip carries two rates: what fraction of inputs the knowledge base still
# accepts, and what fraction the label head still gets right.
# Deliberately outside the detector PALETTE, in greys: these are properties of
# the attack, not detector scores, and a palette colour would read as an
# eighth and ninth method.
STRIP_SERIES = (
    ("consistent", "KB-consistent", "black", "-", "o"),
    ("accuracy", "Label accuracy", "0.55", "--", "s"),
)
# "Rate", not "Consistent": an axis named after one of the two series would
# mislabel the other. Both series are named in the shared legend, so the axis
# only has to say what kind of number this is.
#
# One line at 7pt. It is taller than the strip it labels, which is fine: the
# two y-labels are aligned to a common x with `fig.align_ylabels`, so it
# overhangs into the left margin beside the panel's tick labels instead of
# colliding with them. Without that alignment the strip's label sits closer
# in -- its own ticks are one character wide -- and lands on top of the AUROC
# panel's bottom tick label.
STRIP_YLABEL = "Rate (\\%)"
STRIP_YLABEL_SIZE = 7


# rcParams both line-plot and bar themes share.
_BASE_THEME = {
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}",
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "axes.axisbelow": True,
}


def _apply_theme(overrides: dict) -> None:
    """Full reset, then _BASE_THEME, then `overrides`.

    The reset is load-bearing: rcParams are process-global and this is a
    partial update, so without it a figure drawn after another script's theme
    inherits every key this function does not set.
    "backend" is excluded so the Agg selection above survives.
    """
    mpl.rcParams.update({k: v for k, v in mpl.rcParamsDefault.items()
                         if k != "backend"})
    mpl.rcParams.update({**_BASE_THEME, **overrides})


def where(df, *, pin: str = "", loss_form: str = "", lam: str = "", **eq):
    """The rows of a relation whose columns equal the given values.

    `pin`/`loss_form`/`lam` are part of every relation's primary key and
    default to "" (an unparameterised attack). Matching them explicitly is what
    keeps a Concept Inconsistency run from silently joining a PGD panel.
    """
    m = (df["pin"] == pin) & (df["loss_form"] == loss_form) & (df["lam"] == lam)
    for col, val in eq.items():
        m &= df[col] == val
    return df[m]


def set_theme() -> None:
    """The line-plot theme every detector and accuracy figure is drawn under."""
    _apply_theme({
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.labelpad": 1.5,
        "axes.titlepad": 3.0,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "grid.linewidth": 0.4,
    })


def set_theme_bars() -> None:
    """The bar figures' own base theme.

    It is NOT the same as set_theme(): font.size 13 against 8, axes.linewidth
    0.8 against 0.6, grid.linewidth 0.6 against 0.4, and none of the pad
    overrides. `figures/bars.py` then narrows the font sizes per figure with an
    rc_context, but the line widths and pads come from here, so drawing the bar
    row under the line-plot theme changes its appearance.

    The base themes differ, so "the same figure" can look different depending
    on which script drew it; unifying them would move published figures, so the
    difference is recorded here.
    """
    _apply_theme({
        "font.size": 13,
        "axes.labelsize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.6,
    })


def alpha(method: str) -> float:
    """Neural series translucent, NeSy opaque -- the coincidence rule."""
    return ALPHA_NESY if method in NESY else ALPHA_NEURAL


def z_order(method: str) -> int:
    """NeSy underneath, so the thin neural line stays visible on top."""
    return Z_NESY if method in NESY else Z_NEURAL


def collapsed_order() -> list[str]:
    """METHODS_ORDER with the envelope's members removed, order preserved."""
    return [m for m in METHODS_ORDER if m not in BAND_MEMBERS]


def legend_handles(methods: list[str] | None = None) -> list[Line2D]:
    """Handles coloured, dashed and weighted exactly as draw_panel draws them."""
    methods = methods if methods is not None else METHODS_ORDER
    return [
        Line2D([0], [0], color=PALETTE[m], marker="o", linestyle=LINESTYLE[m],
               lw=LW, ms=MS, alpha=alpha(m), label=m)
        for m in methods
    ]


def place_legend(fig, handles, labels, ncol, title=None,
                 pad=0.25, w_pad=0.4, h_pad=0.4):
    """Legend under the axes with no dead space, then lay the figure out.

    The height is measured rather than guessed: draw once, read the real
    extent, reserve exactly that, re-anchor.
    """
    leg = fig.legend(
        handles=handles, labels=labels, loc="upper center", ncol=ncol,
        columnspacing=1.1, handletextpad=0.4, labelspacing=0.3,
        borderpad=0.0, bbox_to_anchor=(0.5, 0.0), title=title,
        bbox_transform=fig.transFigure, frameon=False,
    )
    fig.canvas.draw()
    h_in = leg.get_window_extent().height / fig.dpi
    band = (h_in + LEGEND_GAP_IN) / fig.get_size_inches()[1]
    fig.tight_layout(rect=[0, band, 1, 1], pad=pad, w_pad=w_pad, h_pad=h_pad)
    leg.set_bbox_to_anchor((0.5, band), transform=fig.transFigure)
    return leg


def draw_strip(ax, frames: dict, xlabel, xlim) -> None:
    """The rate strip under one panel: KB-consistency and label accuracy.

    `frames` maps STRIP_SERIES keys to long-format rows with `epsilon` and
    `value`. A **subset** is allowed and is how the OOD figures use this: OOD
    inputs have no ground-truth label, so accuracy is undefined there and that
    key is simply absent. An empty frame still raises -- a strip that stops
    early under a populated panel reads as data, not as a gap.
    """
    drawn = [spec for spec in STRIP_SERIES if spec[0] in frames]
    if not drawn:
        raise ValueError(f"draw_strip: no known series in {sorted(frames)}")
    for key, _label, color, ls, marker in drawn:
        df = frames[key]
        if df.empty:
            raise ValueError(f"draw_strip: empty frame for {key!r}")
        d = df.sort_values("epsilon")
        ax.plot(d["epsilon"], d["value"], color=color, marker=marker,
                linestyle=ls, lw=CONS_LW, ms=CONS_MS, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM_CONS)
    ax.set_yticks(YTICKS_CONS)
    ax.set_yticklabels(YTICKLABELS_CONS)
    ax.set_xlabel(xlabel)


def strip_labels(keys=None) -> list[str]:
    """Display labels for the strip series actually drawn, in STRIP_SERIES order."""
    return [lb for k, lb, *_ in STRIP_SERIES if keys is None or k in keys]


def strip_handles(keys=None) -> list[Line2D]:
    """Legend keys for the strip series, styled as draw_strip draws them."""
    return [Line2D([0], [0], color=c, linestyle=ls, marker=m, lw=CONS_LW,
                   ms=CONS_MS, label=label)
            for k, label, c, ls, m in STRIP_SERIES
            if keys is None or k in keys]




def draw_band(ax, df) -> bool:
    """The label-only envelope: min-max fill plus a line on the upper edge.

    Returns False and draws nothing if fewer than two members are present, so a
    partial table degrades to the ordinary per-method lines rather than to a
    band that silently represents one detector.
    """
    d = df[df["detector"].isin(BAND_MEMBERS)]
    if d["detector"].nunique() < 2:
        return False
    g = d.groupby("epsilon")["value"]
    lo, hi = g.min().sort_index(), g.max().sort_index()
    ax.fill_between(lo.index, lo.values, hi.values, color=BAND_COLOR,
                    alpha=BAND_FILL_ALPHA, linewidth=0, zorder=1)
    ax.plot(hi.index, hi.values, color=BAND_COLOR, linestyle="-", lw=LW,
            marker="o", ms=MS, alpha=ALPHA_NEURAL, zorder=Z_NEURAL)
    return True


def band_handle() -> Line2D:
    """Legend key for the envelope: its upper edge, which is what is compared."""
    return Line2D([0], [0], color=BAND_COLOR, linestyle="-", marker="o",
                  lw=LW, ms=MS, alpha=ALPHA_NEURAL, label=BAND_LABEL)


def draw_panel(ax, df, xlabel, xlim, collapse: bool = False,
               ylim=YLIM_AUROC, yticks=YTICKS_AUROC, chance: bool = True) -> None:
    """Plot every detector in df onto ax. Empty df -> blank axes with a label.

    `df` is long-format rows straight out of a table: columns `detector`,
    `epsilon`, `value`. With `collapse`, BAND_MEMBERS are replaced by one
    envelope (see the note beside BAND_MEMBERS). The y window defaults to the
    AUROC one; a rate such as FPR95 passes its own and `chance=False`, because
    0.5 is chance only for an AUROC.
    """
    if df.empty:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", color="0.6")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        return
    banded = draw_band(ax, df) if collapse else False
    for method in METHODS_ORDER:
        if banded and method in BAND_MEMBERS:
            continue
        d = df[df["detector"] == method].sort_values("epsilon")
        if d.empty:
            continue
        ax.plot(d["epsilon"], d["value"], color=PALETTE[method], marker="o",
                linestyle=LINESTYLE[method], lw=LW, ms=MS,
                alpha=alpha(method), zorder=z_order(method))
    if chance:
        # Under the series (zorder 1 against their 2-3) and above the grid.
        ax.axhline(CHANCE, color=CHANCE_COLOR, lw=CHANCE_LW, ls=CHANCE_LS,
                   zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t * 100:g}" for t in yticks])
    ax.set_xlabel(xlabel)


def plot_stack(blocks, *, xlabel, xlim, out, panel_kw=None, finish_panel=None,
               strip_keys=None, pad=0.25, w_pad=0.4) -> str:
    """The stacked detector figure: per block, a panel row over a rate strip.

    `blocks` is one `(ylabel, titles, frames, strips)` per benchmark: `frames`
    are draw_panel inputs, one per column; `strips` are draw_strip dicts, one
    per column; `titles` is a list of column titles or None. One block drops
    the spacer and the second block rather than drawing them empty -- an
    invisible block still reserves 5/10.55 of the height and the figure would
    read as though a row failed to render.

    Per panel: draw_panel(**panel_kw), the x window again, then
    `finish_panel(ax)` (a module's own y treatment), then the title.
    """
    single = len(blocks) == 1
    ratios = STACK_HEIGHT_RATIOS_1ROW if single else STACK_HEIGHT_RATIOS
    fig, axes = plt.subplots(
        len(ratios), len(blocks[0][2]),
        figsize=FIG_STACK_1ROW if single else FIG_STACK, sharex="col",
        gridspec_kw={"height_ratios": list(ratios)})
    if not single:
        for ax in axes[STACK_SPACER_ROW]:
            ax.set_visible(False)

    # (panel row, strip row) per block
    rows = [(0, 1)] if single else [(0, 1), (3, 4)]
    for (r_panel, r_strip), (ylabel, titles, frames, strips) in zip(rows, blocks):
        last = r_strip == len(ratios) - 1
        for j, df in enumerate(frames):
            ax = axes[r_panel][j]
            draw_panel(ax, df, "", xlim, collapse=True, **(panel_kw or {}))
            ax.set_xlim(*xlim)
            if finish_panel is not None:
                finish_panel(ax)
            if titles:
                ax.set_title(titles[j])
            if j:
                ax.tick_params(labelleft=False)
        axes[r_panel][0].set_ylabel(ylabel)
        for j, fr in enumerate(strips):
            ax = axes[r_strip][j]
            # Only the bottom strip carries the budget; the columns share it.
            draw_strip(ax, fr, xlabel if last else "", xlim)
            if j:
                ax.tick_params(labelleft=False)
        axes[r_strip][0].set_ylabel(STRIP_YLABEL, fontsize=STRIP_YLABEL_SIZE)

    methods = collapsed_order()
    handles = (legend_handles(methods) + [band_handle()]
               + strip_handles(strip_keys))
    labels = methods + [BAND_LABEL] + strip_labels(strip_keys)
    place_legend(fig, handles, labels, ncol=len(labels), pad=pad, w_pad=w_pad)
    fig.align_ylabels([axes[r][0] for pair in rows for r in pair])

    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return str(out)
