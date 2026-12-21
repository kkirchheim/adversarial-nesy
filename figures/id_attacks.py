"""The four threat models side by side on in-distribution data, WideResNet-40.

One row per benchmark, six panels each, one shared legend under the pair.
Panel order is by increasing attacker capability. Every panel is the same
quantity -- AUROC for separating correctly classified from misclassified
in-distribution inputs -- against the same budget grid, so only the threat
model changes across the row.

**Each panel carries a rate strip underneath**, on the same
shared x axis: the fraction of inputs whose predicted concept tuple satisfies
the knowledge base (`kb_consistent_rate`, out/tables/behaviour/id/) and the
Label head's accuracy (out/tables/accuracy/id/). Both are properties of the
attacked inputs, not detector scores, so both are drawn in greys outside the
detector palette and named in the shared legend.

Accuracy is the **Label** head only: the panel above separates correctly
classified from misclassified inputs, so the shape and colour heads would be
answering a different question.

**An adversarially trained panel's epsilon=0 column is a different model's
clean performance, not a shared origin** -- two columns on the l_inf row and
one on the l2 row, so no column in a row shares an origin with every other.
Nothing here averages across panels.

Writes (out/figures/combined/):
    id-attacks-{linf,l2}_{arch}.pdf  (plus the fpr95 / aupr variants of --metric)

Reads out/tables/{detection,behaviour,accuracy}/id/.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import pandas as pd

import paths
from eval_core import tables
from figures import style


# {--arch: ((benchmark, (standard, adv-trained), row label), ...)}. The rows are
# DATA, not a branch: `wideresnet` is two rows labelled by benchmark (empty label
# => the benchmark names the row), `resnet-18` is one. Keying the single-row path
# on "was an arch pair passed?" would silently render one row instead of two.
#
# `resnet-18` is GTSRB-only: there is no LISA ResNet-18 arm, because the corrected
# LISA shape heads exist for wrn40-2 alone.
ARCH_ROWS: dict[str, tuple[tuple[str, tuple[str, str], str], ...]] = {
    "wideresnet": (
        ("gtsrb", ("wideresnet", "wideresnet-adv"), ""),
        ("lisa", ("lisa-wideresnet", "lisa-wideresnet-adv"), ""),
    ),
    "resnet-18": (
        ("gtsrb", ("resnet-18", "resnet-18-adv"), "ResNet-18"),
    ),
}


# Metrics this module can draw, and how each one's axis reads. AUROC is the
# default.
#
# (ylim, yticks, axis label, filename infix). FPR95 and AUPR are plain rates on
# [0, 1]; only AUROC gets the truncated window, because only it is bounded
# below by chance at 0.5 in practice.
METRICS: dict[str, tuple[tuple[float, float], list[float], str, str]] = {
    "auroc": (style.YLIM_AUROC, style.YTICKS_AUROC, "AUROC (\\%)", ""),
    "fpr95tpr": ((0.0, 1.05), [0.0, 0.5, 1.0],
                 "FPR95 (\\%) $\\downarrow$", "-fpr95"),
    "aupr_in": ((0.0, 1.05), [0.0, 0.5, 1.0], "AUPR (\\%)", "-aupr"),
}


@dataclass(frozen=True)
class Panel:
    """One column: a title, and the table cell it selects.

    `pin`/`loss_form`/`lam` are empty for every attack but the Concept
    Inconsistency family, which parameterises its objective; they are part of the table's
    primary key, so a panel that leaves them empty selects exactly the runs
    that have no such parameters.
    """
    title: str
    arch: str
    attack: str
    pin: str = ""
    loss_form: str = ""
    lam: str = ""


@dataclass(frozen=True)
class Row:
    benchmark: str          # gtsrb | lisa
    panels: tuple[Panel, ...]
    # What the row's y-axis is labelled with. Empty means the benchmark, which
    # is right when the rows ARE the benchmarks. A single-row backbone figure
    # varies the backbone instead, so "GTSRB" would name the thing that is
    # constant and hide the thing that is not.
    label: str = ""

    @property
    def ylabel(self) -> str:
        return self.label or self.benchmark.upper()


def _rows(norm: str, arch: str = "wideresnet") -> tuple[Row, ...]:
    """The four columns on each benchmark; only the backbone prefix moves.

    Both rows end on Concept
    Inconsistency (the KL-pinned product-form run):

        l_inf   PGD | PGD (adv.) | AutoAttack | Targeted Evasion |
                Targeted Evasion (adv.) | Concept Inconsistency
        l2      PGD | PGD (adv.) | Targeted Evasion | Targeted Evasion (adv.) |
                Concept Inconsistency | Concept Inconsistency (adv.)

    The l2 row is fully paired: every attack appears
    twice, standard backbone then adversarially trained. It has no AutoAttack
    run -- there is no l2 AutoAttack extraction -- which is what leaves room for
    the third pair. Both Concept Inconsistency columns are the KL-pinned
    product-form run at lambda=1, on both backbones, so the pair differs only in
    training.

    Adversarially trained columns sit **beside the attack they defend against**
    rather than grouped at the end; the undefended columns still run in order
    of attacker capability.

    There is no l2 AutoAttack run, which is why the l2 row spends that slot on
    the adversarially trained backbone instead.
    """
    def row(bench: str, pair: tuple[str, str], row_label: str = "") -> Row:
        wrn, wrn_adv = pair
        def inconsistency(arch: str, title: str) -> Panel:
            return Panel(title, arch, "concept_inconsistency",
                         pin="kl", loss_form="product", lam="1.0")
        rejection = inconsistency(wrn, "Concept Inconsistency")
        if norm == "linf":
            panels = (
                Panel("PGD", wrn, "pgd"),
                # The newline is a DISPLAY label and lives only here. Six
                # columns at text width leave ~1.19in each, which one line of
                # "PGD (adv. trained)" does not fit.
                Panel("PGD\n(adv. trained)", wrn_adv, "pgd"),
                Panel("AutoAttack", wrn, "autoattack"),
                Panel("Targeted Evasion", wrn, "targeted_evasion"),
                Panel("Targeted Evasion\n(adv. trained)", wrn_adv,
                      "targeted_evasion"),
                rejection,
            )
        else:
            panels = (
                Panel("PGD", wrn, "pgd"),
                Panel("PGD\n(adv. trained)", wrn_adv, "pgd"),
                Panel("Targeted Evasion", wrn, "targeted_evasion"),
                Panel("Targeted Evasion\n(adv. trained)", wrn_adv,
                      "targeted_evasion"),
                rejection,
                inconsistency(wrn_adv, "Concept Inconsistency\n(adv. trained)"),
            )
        return Row(bench, panels, label=row_label)

    return tuple(row(bench, pair, row_label)
                 for bench, pair, row_label in ARCH_ROWS[arch])


def _select(df: pd.DataFrame, panel: Panel, norm: str, grid: list[float],
            **eq) -> pd.DataFrame:
    """One panel's rows of a relation, on the plotted budget grid.

    The detection curves and both strip series use this one key, which is what
    guarantees the strip describes the same runs as the curves above it.
    """
    d = style.where(df, arch=panel.arch, attack=panel.attack, norm=norm,
                    pin=panel.pin, loss_form=panel.loss_form, lam=panel.lam,
                    **eq)
    return d[d["epsilon"].isin(grid)]


def strip_frames(beh: pd.DataFrame, acc: pd.DataFrame, panel: Panel,
                 norm: str, grid: list[float]) -> dict[str, pd.DataFrame]:
    """The strip's two series, keyed as style.STRIP_SERIES expects.

    Accuracy is the **Label** head only: the strip sits under a detection
    panel whose positives are label misclassifications, so the shape and colour
    heads' accuracy would be answering a different question.
    """
    return {
        "consistent": _select(beh, panel, norm, grid,
                              metric="kb_consistent_rate"),
        "accuracy": _select(acc, panel, norm, grid,
                            metric="accuracy", head="Label"),
    }


def plot_figure(rows: tuple[Row, ...], frames: list[list[pd.DataFrame]],
                strips: list[list[dict]], norm: str, stem: str,
                metric: str = "auroc") -> str:
    """Both benchmarks in one image: metric + rate strip, stacked, one legend.

    The benchmark is a row label, which saves the duplicated x axis and the
    second legend.
    """
    ylim, yticks, ylabel, _infix = METRICS[metric]
    blocks = [(f"{row.ylabel}\n{ylabel}",
               [p.title for p in row.panels] if i == 0 else None, fr, st)
              for i, (row, fr, st) in enumerate(zip(rows, frames, strips))]
    return style.plot_stack(
        blocks,
        xlabel=style.XLABEL_LINF if norm == "linf" else style.XLABEL_L2,
        xlim=style.XLIM_LINF if norm == "linf" else style.XLIM_L2,
        # Chance at 0.5 is the right reference for an AUROC and meaningless
        # for a rate -- an FPR95 of 0.5 is not chance, it is a bad operating
        # point.
        panel_kw={"ylim": ylim, "yticks": yticks, "chance": metric == "auroc"},
        pad=0.8 if norm == "linf" else 0.65, w_pad=0.3,
        out=paths.figure_dir("combined") / f"{stem}.pdf")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m figures.id_attacks")
    p.add_argument("--norm", choices=("linf", "l2", "both"), default="both")
    # `wideresnet` is the two-row figure and the default; `resnet-18` is one
    # GTSRB row, because there is no LISA ResNet-18 arm.
    p.add_argument("--arch", choices=tuple(ARCH_ROWS), default="wideresnet")
    p.add_argument("--metric", choices=tuple(METRICS), default="auroc")
    ns = p.parse_args(argv)
    norms = ("linf", "l2") if ns.norm == "both" else (ns.norm,)

    style.set_theme()
    df = tables.load("detection", "id")
    beh = tables.load("behaviour", "id")
    acc = tables.load("accuracy", "id")

    for norm in norms:
        grid = style.EPS_LINF if norm == "linf" else style.EPS_L2
        all_frames, all_strips, rows = [], [], _rows(norm, ns.arch)
        for row in rows:
            frames = [_select(df, pl, norm, grid, metric=ns.metric)
                      for pl in row.panels]
            strips = [strip_frames(beh, acc, pl, norm, grid)
                      for pl in row.panels]
            # A panel that silently degrades to the grey placeholder produces a
            # plausible-looking but empty figure. Nothing here is allowed to.
            empty = [pl.title.replace("\n", " ")
                     for pl, f in zip(row.panels, frames) if f.empty]
            if empty:
                raise SystemExit(
                    f"[id_attacks] {row.benchmark}/{norm}: no table rows for "
                    f"{', '.join(empty)}")
            # Same standard for the strip. A short frame is worse than an
            # absent one: it draws a curve that stops early and looks like data.
            bad = [f"{pl.title.replace(chr(10), ' ')}/{k} ({len(f)}/{len(grid)})"
                   for pl, fr in zip(row.panels, strips)
                   for k, f in fr.items() if len(f) != len(grid)]
            if bad:
                raise SystemExit(
                    f"[id_attacks] {row.benchmark}/{norm}: incomplete strip "
                    f"series for {', '.join(bad)}")
            all_frames.append(frames)
            all_strips.append(strips)

        out = plot_figure(rows, all_frames, all_strips, norm,
                          f"id-attacks{METRICS[ns.metric][3]}-{norm}_{ns.arch}",
                          ns.metric)
        n = sum(len(f) for fr in all_frames for f in fr)

        def span(fr: dict, key: str) -> str:
            d = fr[key].sort_values("epsilon")["value"]
            return f"{d.iloc[0]:.2f}->{d.iloc[-1]:.2f}"
        cons_s = " | ".join(", ".join(span(fr, "consistent") for fr in st)
                            for st in all_strips)
        print(f"  {tables.rel_source(out)}  ({n} rows, "
              f"{len(rows)} x {len(rows[0].panels)} panels; "
              f"KB-consistent {cons_s})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
