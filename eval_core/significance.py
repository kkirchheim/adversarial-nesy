"""Which cell of a results column is marked, and why -- one rule for every table.

Convention:

* Rank on the values the table PRINTS (stored AUROC rounded to the printed precision).
* **Bold**: the single printed best, if a paired bootstrap shows it ahead of EVERY other
  detector in the column (two-sided, alpha = 0.05). A printed tie for best is never bold.
* **Underline**: every detector the bootstrap cannot separate from the best, the printed
  best itself when it is not bold, and every member of a printed tie for best.
* A column that cannot be tested gets no mark (the caller raises rather than defaulting).

All detectors are evaluated on the SAME resamples (one shared loop), so a column costs
one bootstrap rather than one per pair. AUROC is computed from resampling weights with
tied scores counted half (the Mann-Whitney definition sklearn and pytorch-ood use):
Logic-OOD's scores are heavily tied, and an AUROC that breaks ties by position is biased
by the order the populations are concatenated in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

ALPHA = 0.05
N_BOOT = 10_000


class Prepared:
    """One detector's scores on one population, sorted once for weighted AUROCs.

    `score` is oriented higher = more positive; `pos` marks the positive class.
    """

    def __init__(self, score: np.ndarray, pos: np.ndarray):
        score = np.asarray(score, dtype=np.float64)
        pos = np.asarray(pos, dtype=bool)
        if score.shape != pos.shape:
            raise ValueError(f"score {score.shape} vs pos {pos.shape}")
        self.order = np.argsort(score, kind="stable")
        s = score[self.order]
        # group id per sorted position: equal scores share a group
        self.group = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
        self.n_groups = int(self.group[-1]) + 1
        self.pos = pos[self.order].astype(np.float64)
        self.neg = 1.0 - self.pos

    def auroc(self, w: np.ndarray | None = None) -> float:
        """AUROC with sample weights `w` (unsorted order); ties count one half."""
        ws = np.ones_like(self.pos) if w is None else np.asarray(w, np.float64)[self.order]
        wp = np.bincount(self.group, weights=ws * self.pos, minlength=self.n_groups)
        wn = np.bincount(self.group, weights=ws * self.neg, minlength=self.n_groups)
        tp, tn = wp.sum(), wn.sum()
        if tp == 0 or tn == 0:
            return float("nan")
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (tp * tn))


@dataclass
class ColumnMarks:
    ref: str                      # the printed best the others are tested against
    best_group: tuple[str, ...]   # printed tie for best (len 1 = unique best)
    bold: bool
    underline: tuple[str, ...]
    p_values: dict[str, float] = field(default_factory=dict)   # ref vs each other
    n_boot: int = 0               # non-degenerate resamples used

    @property
    def p_max(self) -> float:
        return max(self.p_values.values()) if self.p_values else float("nan")


def printed_best(printed: Mapping[str, float], ndigits: int) -> tuple[str, ...]:
    """Detectors tied at the top printed value; AUROC fractions printed as percent with
    `ndigits` decimals, the rounding the printed table uses."""
    r = {d: round(100.0 * v, ndigits) for d, v in printed.items()}
    top = max(r.values())
    return tuple(d for d in printed if r[d] == top)


def mark_column(printed: Mapping[str, float], ndigits: int,
                draw: Callable[[np.random.Generator], Mapping[str, float]],
                rng: np.random.Generator, n_boot: int = N_BOOT,
                alpha: float = ALPHA) -> ColumnMarks:
    """Marks for one column.

    printed: the stored AUROC per detector (fraction); the table prints it as percent
             with `ndigits` decimals.
    draw:    one bootstrap resample -> AUROC per detector (same resample for all);
             may return NaN for a degenerate resample (one class missing).
    """
    dets = list(printed)
    best = printed_best(printed, ndigits)
    ref = max(best, key=lambda d: printed[d])
    boot = np.empty((n_boot, len(dets)))
    for i in range(n_boot):
        a = draw(rng)
        boot[i] = [a[d] for d in dets]
    boot = boot[~np.isnan(boot).any(axis=1)]
    k = dets.index(ref)
    p_values = {}
    for j, d in enumerate(dets):
        if d == ref:
            continue
        dd = boot[:, k] - boot[:, j]
        p_values[d] = float(min(1.0, 2.0 * min((dd <= 0).mean(), (dd >= 0).mean())))
    separated = {d: p < alpha for d, p in p_values.items()}
    bold = len(best) == 1 and all(separated.values())
    underline = tuple(d for d in dets
                      if (d == ref and not bold) or (d in best and d != ref)
                      or (d != ref and not separated[d]))
    return ColumnMarks(ref=ref, best_group=best, bold=bold, underline=underline,
                       p_values=p_values, n_boot=int(boot.shape[0]))


def check_point(prepared_auroc: Mapping[str, float], stored: Mapping[str, float],
                where: str, tol: float = 1e-6) -> None:
    """The bootstrap's statistic must be the table's statistic (fractions)."""
    for d, v in stored.items():
        if abs(prepared_auroc[d] - v) > tol:
            raise AssertionError(f"{where} {d}: recomputed AUROC {prepared_auroc[d]:.8f} "
                                 f"!= stored {v:.8f}")


def to_row(m: ColumnMarks) -> dict:
    """Flat CSV fields shared by every *_significance.csv."""
    return {"ref": m.ref, "best_group": "+".join(m.best_group), "bold": int(m.bold),
            "underline": "+".join(m.underline), "p_max": m.p_max, "n_boot": m.n_boot,
            "p_values": ";".join(f"{d}={p:.4g}" for d, p in m.p_values.items())}


def from_row(row: Mapping) -> tuple[str, bool, tuple[str, ...]]:
    """(ref, bold, underline) back from a CSV row written by to_row."""
    und = row["underline"]
    und = tuple(str(und).split("+")) if isinstance(und, str) and und else ()
    return str(row["ref"]), bool(int(row["bold"])), und


def resample_idx(rng: np.random.Generator, n: int) -> np.ndarray:
    """Resampling weights for one population (multiplicities of a with-replacement draw)."""
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


__all__: Sequence[str] = ("ALPHA", "N_BOOT", "Prepared", "ColumnMarks", "mark_column",
                          "printed_best", "check_point", "to_row", "from_row", "resample_idx")
