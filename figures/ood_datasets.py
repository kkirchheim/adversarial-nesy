"""l_inf PGD on OOD data, **one panel per OOD dataset**, WideResNet-40.

The per-dataset split of figures/ood_attacks.py: the attack is fixed and the
budget is swept, on the standard backbone only. Carrying the
standard/adversarial dimension as well would need four rows of five panels.

**Column order** -- near-OOD first, then Textures, iNaturalist, NINCO,
Places365. The near-OOD set is the *other* traffic-sign benchmark: it shares
the benchmark's low-level statistics and differs only in which sign it is.

**Panels are internally consistent; across panels they are not strictly
comparable.** An `eval_type=ood` AUROC here is error detection, so every panel's
positive class is that dataset's attacked OOD inputs **plus** the clean
in-distribution samples the model misclassifies. Those ID errors are the same
set in every panel, so they weigh differently against 4,766 near-OOD images than
against 10,000 Places365 ones.

The data path is imported from `figures.ood_attacks` rather than reimplemented:
`panel_frame` and `strip_frame` already take the OOD-set filter as an argument,
so a per-dataset panel is that argument varied per panel, not new logic. The
nines y axis (`finish_panel`) is imported for the same reason, and the layout
is the shared `style.plot_stack`.

Writes out/figures/combined/ood-datasets-linf-pgd_wideresnet.pdf.
Reads out/tables/{detection,behaviour}/ood/ only -- opens no logits file.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import pandas as pd

import paths
from eval_core import tables
from figures import style
from figures.ood_attacks import (NEAR_OOD, Panel, finish_panel, panel_frame,
                                 strip_frame)

ATTACK = "pgd"

# Display name -> the `ood_dataset` value in the table. "near" is per-benchmark,
# so it resolves in `_columns`; the other four are literal and must match
# out/tables/ exactly.
COLUMNS: tuple[str, ...] = ("near", "Textures", "iNaturalist", "NINCO", "Places365")


@dataclass(frozen=True)
class Row:
    benchmark: str
    arch: str

    @property
    def ylabel(self) -> str:
        return self.benchmark.upper()


ROWS: tuple[Row, ...] = (
    Row("gtsrb", "wideresnet"),
    Row("lisa", "lisa-wideresnet"),
)


def _columns(benchmark: str) -> tuple[tuple[str, str], ...]:
    """(panel title, ood_dataset) per column, for one benchmark."""
    near = NEAR_OOD[benchmark]
    return tuple((f"near ({near})" if c == "near" else c,
                  near if c == "near" else c) for c in COLUMNS)


def plot_figure(frames: list[list[pd.DataFrame]],
                strips: list[list[pd.DataFrame]],
                titles: list[list[str]]) -> str:
    """Both benchmarks stacked, the layout of figures/ood_attacks.

    Titles differ per row, unlike the parent figure -- the near-OOD column names
    a different dataset for each benchmark -- so every panel sets its own.
    """
    blocks = [(f"{row.ylabel}\nAUROC (\\%)", tt, fr,
               [{"consistent": c} for c in st])
              for row, fr, st, tt in zip(ROWS, frames, strips, titles)]
    return style.plot_stack(
        blocks, xlabel=style.XLABEL_LINF, xlim=style.XLIM_LINF,
        finish_panel=finish_panel, strip_keys=["consistent"],
        out=(paths.figure_dir("combined")
             / f"ood-datasets-linf-{ATTACK}_wideresnet.pdf"))


def main(argv: list[str] | None = None) -> int:
    style.set_theme()
    df = tables.load("detection", "ood")
    beh = tables.load("behaviour", "ood")

    all_frames, all_strips, all_titles = [], [], []
    for row in ROWS:
        cols = _columns(row.benchmark)
        have = set(df[df["arch"] == row.arch]["ood_dataset"].unique())
        missing = [ds for _, ds in cols if ds not in have]
        if missing:
            raise SystemExit(
                f"[ood_datasets] {row.arch}: no rows for OOD set(s) "
                f"{', '.join(missing)}; the table holds {sorted(have)}")
        panel = Panel("", row.arch, ATTACK)
        frames = [panel_frame(df, panel, (ds,)) for _, ds in cols]
        strips = [strip_frame(beh, panel, (ds,)) for _, ds in cols]

        # Every panel must average exactly one dataset -- that is what makes this
        # figure a disaggregation rather than a differently-pooled average. A
        # wrong `ood_dataset` spelling cannot reach here (checked above), but a
        # duplicated row in the table could, and would be invisible in the draw.
        for (title, ds), f, c in zip(cols, frames, strips):
            if f.empty or c.empty:
                raise SystemExit(f"[ood_datasets] {row.arch}/{ds}: no rows")
            counts = sorted(set(f["n_sets"]) | set(c["n_sets"]))
            if counts != [1]:
                raise SystemExit(
                    f"[ood_datasets] {row.arch}/{ds}: panel averages "
                    f"{counts} datasets, expected exactly 1")
            if len(c) != len(style.EPS_LINF):
                raise SystemExit(
                    f"[ood_datasets] {row.arch}/{ds}: incomplete "
                    f"kb_consistent_rate series ({len(c)}/{len(style.EPS_LINF)})")
        all_frames.append(frames)
        all_strips.append(strips)
        all_titles.append([t for t, _ in cols])

    out = plot_figure(all_frames, all_strips, all_titles)
    span = " | ".join(
        ", ".join(f"{c['value'].iloc[0]:.2f}->{c['value'].iloc[-1]:.2f}"
                  for c in (c.sort_values("epsilon") for c in st))
        for st in all_strips)
    print(f"  {tables.rel_source(out)}  (KB-consistent {span})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
