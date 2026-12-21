"""The l_inf threat models side by side on OOD data, WideResNet-40.

Companion to figures/id_attacks.py. One row per benchmark, five panels, one shared
legend under the pair. Columns run by increasing attacker capability with the
defence last; on OOD data the strongest attack is the *untargeted* one, so the
last two columns differ only in training.

Each panel averages the whole OOD suite -- four far-OOD sets plus the near-OOD
one, the *other* traffic-sign dataset. The averaging happens HERE, from
per-dataset rows in the table: the table records every dataset's value, the
figure decides what to aggregate. `n_sets` is printed because a panel averaging
four sets is not comparable with one averaging five, and nothing in the drawing
shows it. figures/ood_datasets.py draws the per-dataset split.

**The label-only scores are collapsed to one envelope**, the same
`draw_panel(collapse=True)` the ID figure uses.

**Each panel carries a rate strip underneath**, averaged over
the same OOD sets as the panel above it: the fraction of inputs whose predicted
concept tuple satisfies the knowledge base. **Consistency only** -- the ID
companion figure also plots label accuracy, and OOD inputs have no ground-truth
class for the label head to be right about, so `eval/metrics_accuracy.py` writes
no OOD rows at all.

Writes out/figures/combined/ood-attacks-linf_wideresnet.pdf.

Reads out/tables/{detection,behaviour}/ood/.

**Framing.** An `eval_type=ood` AUROC is error detection,
not ID-vs-OOD: the negative class is the clean in-distribution samples the model
classifies **correctly**, and the positive class is the attacked OOD inputs
**plus** the clean in-distribution samples it gets wrong. See
eval_core/detectors.ood_metrics.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

import paths
from eval_core import tables
from figures import style

NORM = "linf"

# The near-OOD set of each benchmark: the *other* traffic-sign dataset. An
# `ood_dataset` value, used by figures/ood_datasets.py.
NEAR_OOD: dict[str, str] = {"gtsrb": "LISA", "lisa": "GTSRB"}

# This figure overrides the shared AUROC window. The global
# `style.YLIM_AUROC` is (0.25, 1.05) and is used by every other AUROC panel;
# it is NOT moved, because these detectors separate at the ceiling -- at full
# scale MLN-OOD, Logic-OOD, Ensemble and Mahalanobis are one indistinguishable
# band in the two evasion columns.
#
# The cost of a truncated window: curves that collapse (Label-only under PGD
# and AutoAttack, Ensemble on LISA/AutoAttack) leave the bottom of the plot and
# simply stop, so they read as ENDING rather than as falling. The floor is 0.75
# to keep most of those points in frame now that the axis is log-scaled (below).
# A wider linear window would bury the separation at the ceiling, but the log scale keeps that separation however far down the floor
# goes, so there is no tradeoff between the two.
#
# figures/ood_datasets.py imports the same window, so its per-dataset panels stay
# comparable with the pooled figure they partition.
YLIM_AUROC = (0.75, 0.9995)
# Exactly the "nines" -- 90%, 99%, 99.9% -- plus the floor. Ticks at 0.85/0.95
# would overlap: under the log transform below, equal
# *decimal* spacing is not equal *screen* spacing (each successive nine is a
# fixed 1.0 apart, but 0.85/0.90/0.95 crowd into less than half that), so the
# three of them together overlap as text at this panel's height.
YTICKS_AUROC = [0.75, 0.90, 0.99, 0.999]

# **AUROC axis uses a "nines" (reliability-style) scale, not linear.** y' = -log10(1-AUROC), so equal spacing means equal *reduction in
# error*, the same convention uptime dashboards use for 99% / 99.9% / 99.99%.
# Higher still plots higher. Compared with a linear axis on the same data, it
# visibly separates MLN-OOD / Logic-OOD / Ensemble / Mahalanobis in the PGD and
# AutoAttack columns, where all four sit in one narrow band of AUROC at
# full scale. It does not suit figures/id_attacks.py: those panels spend most
# of their range below 0.75 (down to 0.25), and the transform compresses that
# region instead of the ceiling one -- there the linear window stays.
#
# 1.0 exactly is not representable (-log10(0) = inf), hence the 0.9995 cap;
# nothing in out/tables/detection/ood/ reaches 1.0 exactly.
def _nines_forward(y):
    return -np.log10(np.clip(1 - np.asarray(y, dtype=float), 1e-6, None))


def _nines_inverse(yp):
    return 1 - 10 ** (-np.asarray(yp, dtype=float))


@dataclass(frozen=True)
class Panel:
    title: str
    arch: str
    attack: str


@dataclass(frozen=True)
class Row:
    benchmark: str
    panels: tuple[Panel, ...]

    @property
    def ylabel(self) -> str:
        return self.benchmark.upper()


# (benchmark, (standard, adv-trained)). All seven detectors cover all five OOD
# sets on every panel; a detector covering fewer would put, say, a one-dataset
# Mahalanobis curve beside a five-dataset EBO curve inside one panel, which the
# `n_sets` check in `main` exists to catch.
ROWS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("gtsrb", ("wideresnet", "wideresnet-adv")),
    ("lisa", ("lisa-wideresnet", "lisa-wideresnet-adv")),
)


def _rows() -> tuple[Row, ...]:
    def row(bench: str, pair: tuple[str, str]) -> Row:
        wrn, wrn_adv = pair
        return Row(bench, (
            Panel("PGD", wrn, "pgd"),
            Panel("AutoAttack", wrn, "autoattack"),
            Panel("Targeted Evasion", wrn, "targeted_evasion"),
            Panel("Untargeted Evasion", wrn, "untargeted_evasion"),
            # The newline is a DISPLAY label and lives only here; it is never
            # used as a join key.
            Panel("Untargeted Evasion\n(adv. trained)", wrn_adv,
                  "untargeted_evasion"),
        ))

    return tuple(row(bench, pair) for bench, pair in ROWS)


def _suite_mean(df: pd.DataFrame, panel: Panel,
                ood_sets: tuple[str, ...] | None, by, metric: str) -> pd.DataFrame:
    """Mean `value` over `ood_sets` per `by` group, with the set count `n_sets`."""
    d = style.where(df, arch=panel.arch, attack=panel.attack, norm=NORM,
                    metric=metric)
    if ood_sets is not None:
        d = d[d["ood_dataset"].isin(ood_sets)]
    d = d[d["epsilon"].isin(style.EPS_LINF)]
    if d.empty:
        return d
    g = d.groupby(by, as_index=False)
    out = g["value"].mean()
    out["n_sets"] = g["value"].count()["value"].values
    return out


def panel_frame(df: pd.DataFrame, panel: Panel,
                ood_sets: tuple[str, ...] | None) -> pd.DataFrame:
    """Average one panel's AUROC over `ood_sets`, per (epsilon, detector)."""
    return _suite_mean(df, panel, ood_sets, ["epsilon", "detector"], "auroc")


def strip_frame(beh: pd.DataFrame, panel: Panel,
                ood_sets: tuple[str, ...] | None) -> pd.DataFrame:
    """KB-consistency for one panel, averaged over the same OOD sets as above.

    The averaging must match `panel_frame`'s exactly, or the strip would
    describe a different population from the curves it sits under.

    **Only consistency.** The strip carries label accuracy on the ID figures;
    here it cannot. An OOD input has no ground-truth class, so there is nothing
    for the label head to be right about -- `eval/metrics_accuracy.py` writes no
    OOD rows at all, and `eval/metrics_behaviour.py` only carries over the three
    label-free rates.
    """
    return _suite_mean(beh, panel, ood_sets, "epsilon", "kb_consistent_rate")


def finish_panel(ax) -> None:
    """The nines y axis, applied after style.draw_panel's linear AUROC window."""
    ax.set_yscale("function", functions=(_nines_forward, _nines_inverse))
    ax.set_ylim(*YLIM_AUROC)
    ax.set_yticks(YTICKS_AUROC)
    # Percent labels over unchanged [0,1] data: the nines transform operates on
    # the raw value, so scaling the series would have to change _nines_forward
    # and its 1e-6 clip too.
    ax.set_yticklabels([f"{t * 100:g}" for t in YTICKS_AUROC])


def plot_figure(rows: tuple[Row, ...], frames: list[list[pd.DataFrame]],
                strips: list[list[pd.DataFrame]]) -> str:
    """Both benchmarks in one image, the layout of figures/id_attacks."""
    blocks = [(f"{row.ylabel}\nAUROC (\\%)",
               [p.title for p in row.panels] if i == 0 else None, fr,
               [{"consistent": c} for c in st])
              for i, (row, fr, st) in enumerate(zip(rows, frames, strips))]
    return style.plot_stack(
        blocks, xlabel=style.XLABEL_LINF, xlim=style.XLIM_LINF,
        finish_panel=finish_panel, strip_keys=["consistent"],
        out=paths.figure_dir("combined") / "ood-attacks-linf_wideresnet.pdf")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python -m figures.ood_attacks").parse_args(argv)
    style.set_theme()
    df = tables.load("detection", "ood")
    beh = tables.load("behaviour", "ood")
    all_frames, all_strips, rows = [], [], _rows()
    for row in rows:
        frames = [panel_frame(df, p, None) for p in row.panels]
        strips = [strip_frame(beh, p, None) for p in row.panels]
        empty = [p.title.replace("\n", " ")
                 for p, f in zip(row.panels, frames) if f.empty]
        if empty:
            raise SystemExit(f"[ood_attacks] {row.benchmark}: no table rows for "
                             f"{', '.join(empty)}")
        bad = [f"{p.title.replace(chr(10), ' ')} "
               f"({len(c)}/{len(style.EPS_LINF)})"
               for p, c in zip(row.panels, strips)
               if len(c) != len(style.EPS_LINF)]
        if bad:
            raise SystemExit(f"[ood_attacks] {row.benchmark}: incomplete "
                             f"kb_consistent_rate series for "
                             f"{', '.join(bad)}")
        n_sets = sorted({int(n) for f in frames for n in f["n_sets"]})
        # The strip must average over the same sets as the panels above it.
        n_strip = sorted({int(n) for c in strips for n in c["n_sets"]})
        if n_sets != n_strip:
            raise SystemExit(f"[ood_attacks] {row.benchmark}: panels average "
                             f"{n_sets} sets but the strip averages "
                             f"{n_strip}")
        all_frames.append(frames)
        all_strips.append(strips)

    out = plot_figure(rows, all_frames, all_strips)
    n_sets = sorted({int(n) for fr in all_frames for f in fr
                     for n in f["n_sets"]})
    span = " | ".join(
        ", ".join(f"{c['value'].iloc[0]:.2f}->{c['value'].iloc[-1]:.2f}"
                  for c in (c.sort_values("epsilon") for c in st))
        for st in all_strips)
    print(f"  {tables.rel_source(out)}  (n_sets per cell: {n_sets}; "
          f"KB-consistent {span})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
