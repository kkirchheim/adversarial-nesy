"""The accept/reject x correct/incorrect cross-tab, four attacks in a row.

Each panel stacks the four joint rates -- they sum to 1 by construction, which
is what makes them stackable -- and overlays one conditional rate as a curve.
The curve is a *different quantity* on the rejection panel (rejections among the
correct predictions, i.e. what the knowledge base costs) than on the other three
(rejections among the errors, i.e. what it catches), so it gets its own legend
key and its own tone.

GTSRB and LISA are separate PDFs and only one of them draws the legend.
`legend=False` still reserves the band, so both rows' axes come out the same size.

Writes:
    out/figures/gtsrb/{resnet-18,wideresnet}-bars-row.pdf
    out/figures/lisa/wideresnet-bars-row.pdf

Reads out/tables/behaviour/ only.
"""

from __future__ import annotations

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths
from eval_core import tables
from figures import style

ROW_FIGSIZE = (7.16, 1.48)

# Stack order is bottom-to-top; the behaviour table prefixes the keys `kb_`.
STACK = tuple((f"kb_{key}", label, color)
              for key, label, color in style.OUTCOMES)

LINE = {
    "detection": ("kb_reject_rate_given_incorrect", "Detection rate", "o", "black"),
    "false_alarm": ("kb_reject_rate_given_correct", "False-alarm rate", "s", "#6a6a6a"),
}
LINE_WIDTH = 1.1   # thin enough not to read as a fifth stacked band

# The stacked-outcome axis, in percent. Ticks are given
# explicitly because the axis is only 1.48in tall across four panels: matplotlib's
# automatic locator picks six on that height, which crowds the shared y-axis.
YTICKS_FRACTION = [0.0, 0.25, 0.5, 0.75, 1.0]
YTICKLABELS_FRACTION = [f"{t * 100:g}" for t in YTICKS_FRACTION]

# (benchmark, arch, file stem, legend). There is no LISA ResNet-18 arm.
ROWS = (("gtsrb", "resnet-18", "resnet-18", False),
        ("gtsrb", "wideresnet", "wideresnet", False),
        ("lisa", "lisa-wideresnet", "wideresnet", True))


def _fmt_eps(v: float) -> str:
    return "0" if v == 0.0 else f"{v:g}"


def _cell(df: pd.DataFrame, arch: str, attack: str, pin: str, loss_form: str,
          lam: str) -> pd.DataFrame:
    """One panel: epsilon-indexed wide frame of the metrics this figure draws."""
    d = style.where(df, arch=arch, attack=attack, norm="linf", pin=pin,
                    loss_form=loss_form, lam=lam)
    if d.empty:
        return d
    wide = d.pivot_table(index="epsilon", columns="metric", values="value")
    return wide.sort_index()


def _rejection_pin(df: pd.DataFrame, arch: str) -> str | None:
    """Prefer the KL-pinned run, fall back to CE, report which.

    The title must not claim a pin its numbers did not come from: the two are
    different attacks and mislabelling them across a figure would be invisible.
    """
    have = set(df[(df["arch"] == arch) & (df["attack"] == "concept_inconsistency")
                  & (df["norm"] == "linf") & (df["loss_form"] == "product")
                  & (df["lam"] == "1.0")]["pin"])
    for pin in ("kl", "ce"):
        if pin in have:
            return pin
    return None


def _panels(df: pd.DataFrame, arch: str) -> list[dict]:
    out = []
    for attack, title in (("pgd", "PGD"), ("autoattack", "AutoAttack"),
                          ("targeted_evasion", "Targeted Evasion")):
        out.append({"wide": _cell(df, arch, attack, "", "", ""),
                    "title": title, "line": "detection"})
    pin = _rejection_pin(df, arch)
    if pin is not None:
        # KL is the preferred pin, so it needs no qualifier; a CE fallback still
        # has to announce itself.
        title = ("Concept Inconsistency" if pin == "kl"
                 else f"Concept Inconsistency ({pin.upper()})")
        out.append({"wide": _cell(df, arch, "concept_inconsistency", pin, "product", "1.0"),
                    "title": title,
                    "line": "false_alarm"})
    return out


def _draw(ax, wide: pd.DataFrame, title: str, line: str, ylabel: str) -> None:
    eps = list(wide.index)
    x = np.arange(len(eps))
    bottom = np.zeros(len(eps))
    for metric, label, color in STACK:
        vals = wide[metric].to_numpy()
        ax.bar(x, vals, bottom=bottom, width=0.6, label=label, align="center",
               linewidth=0, color=color, alpha=0.85)
        bottom += vals
    metric, label, marker, color = LINE[line]
    ax.plot(x, wide[metric].to_numpy(), marker=marker, color=color,
            linewidth=LINE_WIDTH, markersize=5, label=label, zorder=5)
    ax.set_xlabel(style.XLABEL_LINF)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([_fmt_eps(v) for v in eps])
    ax.set_ylim(0, 1.0)
    # Percent, to match the AUROC and accuracy figures. The
    # stacked bars sum to 1 by construction, so the data stays a fraction and only
    # the labels are scaled; the stack still fills the axis exactly.
    ax.set_yticks(YTICKS_FRACTION)
    ax.set_yticklabels(YTICKLABELS_FRACTION)
    ax.set_title(title)


def plot_row(panels: list[dict], outpath, legend: bool) -> str:
    ctx = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
           "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7}
    with mpl.rc_context(ctx):
        fig, axes = plt.subplots(1, len(panels), figsize=ROW_FIGSIZE, sharey=True)
        for j, (ax, pan) in enumerate(zip(axes, panels)):
            _draw(ax, pan["wide"], pan["title"], pan["line"],
                  ylabel="Fraction (\\%)" if j == 0 else "")

        # One key per distinct series: the four stack colours are shared by every
        # panel, the curve is not, so both of its meanings are listed.
        handles, labels = [], []
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)

        fig.tight_layout(pad=0.2, w_pad=0.3)
        leg = fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                         bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
                         frameon=False, handlelength=1.0, handletextpad=0.3,
                         columnspacing=0.9, borderpad=0.0)
        fig.canvas.draw()
        band = (leg.get_window_extent().height / fig.dpi + 0.02) / ROW_FIGSIZE[1]
        if not legend:
            leg.remove()
        fig.tight_layout(rect=[0, band, 1, 1], pad=0.2, w_pad=0.3)
        if legend:
            leg.set_bbox_to_anchor((0.5, band), transform=fig.transFigure)
        fig.savefig(outpath, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    return str(outpath)


def main(argv: list[str] | None = None) -> int:
    style.set_theme_bars()
    df = tables.load("behaviour", "id")
    for bench, arch, stem, legend in ROWS:
        panels = _panels(df, arch)
        missing = [p["title"] for p in panels if p["wide"].empty]
        if len(panels) != 4 or missing:
            print(f"  [skip] {bench} {stem}-bars-row.pdf: "
                  f"{len(panels)}/4 panels, empty={missing}")
            continue
        out = plot_row(panels, paths.figure_dir(bench) / f"{stem}-bars-row.pdf",
                       legend)
        print(f"  {tables.rel_source(out)}  ({[p['title'] for p in panels]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
