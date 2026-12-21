"""Per-head classification accuracy under attack: GTSRB | LISA.

Three series on GTSRB (label, colour, shape) and two on LISA (no colour model),
against the l_inf budget grid, for two attacks at once: PGD solid and Targeted
Evasion dotted. Colour says which head, line style says which attack, so the two
attacks can be compared head by head.

Writes (out/figures/combined/):
    acc-models-linf_wideresnet.pdf

Reads out/tables/accuracy/ only.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import paths
from eval_core import tables
from figures import style

# WideResNet only: there is no `lisa-resnet-18` arm, because its shape head is
# not fitted to the current LISA `class_to_shape` map. Add the pair here if
# that backbone is re-extracted.
ARCH_PAIRS = (("wideresnet", "lisa-wideresnet"),)

# The overlay figure's second axis. Colour is already spent on the head, so the
# attack gets the line style --dotted for the adaptive one.
OVERLAY_ATTACKS = (("pgd", "PGD", "-"),
                   ("targeted_evasion", "Targeted Evasion", ":"))

# Accuracy is reported in PERCENT, matching the AUROC panels. Five ticks, not style.YTICKS_AUROC's four: this axis runs to 0
# rather than being cropped at chance, so it has room for one more.
ACC_YTICKS = [0.0, 0.25, 0.5, 0.75, 1.0]
ACC_YTICKLABELS = [f"{t * 100:g}" for t in ACC_YTICKS]


def _series(df: pd.DataFrame, arch: str, attack: str, norm: str,
            grid: list[float]) -> dict[str, tuple[list[float], list[float]]]:
    d = style.where(df, arch=arch, attack=attack, norm=norm, metric="accuracy")
    d = d[d["epsilon"].isin(grid)]
    out = {}
    for head in style.HEAD_ORDER:
        h = d[d["head"] == head].sort_values("epsilon")
        if not h.empty:
            out[head] = (list(h["epsilon"]), list(h["value"]))
    return out


def plot_overlay(gtsrb: dict, lisa: dict, outfile: str, xlabel, xlim) -> str:
    """Both attacks on one pair of axes: colour = head, line style = attack.

    `gtsrb`/`lisa` map an attack key to what `_series` returns for it.
    """
    fig, axes = plt.subplots(1, 2, figsize=style.FIG_1x2)

    def draw(ax, per_attack, title):
        for attack, _label, ls in OVERLAY_ATTACKS:
            for head in style.HEAD_ORDER:
                series = per_attack.get(attack, {})
                if head not in series:
                    continue
                xs, ys = series[head]
                ax.plot(xs, ys, color=style.MODEL_COLORS[head],
                        marker=style.MODEL_MARKERS[head], linestyle=ls,
                        lw=style.LW, ms=style.MS, zorder=3)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(ACC_YTICKS)
        ax.set_yticklabels(ACC_YTICKLABELS)
        ax.set_xlabel(xlabel)
        ax.set_title(title)

    draw(axes[0], gtsrb, "GTSRB")
    axes[0].set_ylabel("Accuracy (\\%)")
    draw(axes[1], lisa, "LISA")

    # Two legend groups, because the figure has two axes of meaning. The head
    # keys are drawn solid and the attack keys in neutral grey: a coloured
    # attack key would imply the attack belongs to a head.
    handles = [
        Line2D([0], [0], color=style.MODEL_COLORS[h],
               marker=style.MODEL_MARKERS[h], linestyle="-",
               lw=style.LW, ms=style.MS, label=h)
        for h in style.HEAD_ORDER
    ] + [
        Line2D([0], [0], color="0.35", linestyle=ls, lw=style.LW, label=label)
        for _a, label, ls in OVERLAY_ATTACKS
    ]
    # One row. matplotlib fills a multi-column legend COLUMN-major, so ncol=3
    # over five keys reads "Label, Color | Shape, PGD | Targeted Evasion" and
    # splits the two groups across columns. One row keeps them in order.
    style.place_legend(fig, handles, [h.get_label() for h in handles],
                       ncol=len(handles))

    out = paths.figure_dir("combined") / outfile
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return str(out)


def main(argv: list[str] | None = None) -> int:
    style.set_theme()
    df = tables.load("accuracy", "id")
    for g_arch, l_arch in ARCH_PAIRS:
        g_all = {a: _series(df, g_arch, a, "linf", style.EPS_LINF)
                 for a, _lb, _ls in OVERLAY_ATTACKS}
        l_all = {a: _series(df, l_arch, a, "linf", style.EPS_LINF)
                 for a, _lb, _ls in OVERLAY_ATTACKS}
        missing = [f"{arch}/{a}"
                   for arch, per in ((g_arch, g_all), (l_arch, l_all))
                   for a, series in per.items() if not series]
        if missing:
            raise SystemExit(f"[accuracy] acc-models-linf_{g_arch}: no rows for "
                             f"{', '.join(missing)}")
        out = plot_overlay(g_all, l_all, f"acc-models-linf_{g_arch}.pdf",
                           style.XLABEL_LINF, style.XLIM_LINF)
        spans = ", ".join(
            f"{a} Label {g_all[a]['Label'][1][0]:.2f}->{g_all[a]['Label'][1][-1]:.2f}"
            for a, _lb, _ls in OVERLAY_ATTACKS)
        print(f"  {tables.rel_source(out)}  ({spans})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
