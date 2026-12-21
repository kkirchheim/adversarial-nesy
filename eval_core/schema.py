"""Per-relation column sets, and the key assertion that guards every write.

The relations share a core and differ by their subject column:

    detection   subject = a detector          (AUROC, FPR95, flag rates, ...)
    accuracy    subject = a classifier head   (accuracy)
    behaviour   no subject                    (rates describing the model or attack)
    confusion   no subject                    (confusion-matrix counts)

A relation omits a column it can never use rather than carrying it empty.
Carrying it empty would store rates in a detector-shaped table with every
metric column NaN.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

# Columns whose values are the measurement or its provenance -- everything else
# identifies the cell and is therefore part of the primary key.
VALUE_COLS: Final[frozenset[str]] = frozenset({
    "value", "value_lo", "value_hi", "n", "source", "producer",
})

_CELL: Final[tuple[str, ...]] = (
    "eval_type", "benchmark", "arch", "attack", "norm", "epsilon",
)
_MEASUREMENT: Final[tuple[str, ...]] = ("metric", "value", "n")
_PROVENANCE: Final[tuple[str, ...]] = ("source", "producer")

COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "detection": (
        *_CELL,
        "ood_dataset",
        "pin", "loss_form", "lam",
        "condition", "arm", "framing",
        "detector",
        "metric", "value", "value_lo", "value_hi", "n",
        *_PROVENANCE,
    ),
    # No ood_dataset: OOD inputs have no label to be right about, so accuracy
    # has no OOD axis. No value_lo/value_hi: this relation computes no intervals, and an
    # accuracy point estimate has never carried one here.
    # pin/loss_form/lam ARE needed here: the ConceptInconsistency family runs
    # the same attack at several objectives, and accuracy under it is a real
    # quantity. Omitting them would collapse rows onto shared keys, which
    # assert_unique_key catches.
    "accuracy": (
        *_CELL,
        "pin", "loss_form", "lam",
        "condition", "image",
        "head",
        *_MEASUREMENT,
        *_PROVENANCE,
    ),
    # Fact table over confusion-matrix cells. `n` is the cell's population
    # (the whole evaluated split), so a count can be read as a rate without
    # joining anything.
    "confusion": (
        *_CELL,
        # Same reason as the accuracy relation: the ConceptInconsistency
        # family runs the same attack at several objectives, so without these
        # three its cells collapse onto shared keys.
        "pin", "loss_form", "lam",
        "true_class", "pred_class",
        *_MEASUREMENT,
        *_PROVENANCE,
    ),
    "behaviour": (
        *_CELL,
        "ood_dataset",
        "pin", "loss_form", "lam",
        "condition", "arm", "framing",
        *_MEASUREMENT,
        *_PROVENANCE,
    ),
}

SUBJECT_COL: Final[dict[str, str | None]] = {
    "detection": "detector",
    "accuracy": "head",
    "behaviour": None,
    "confusion": None,
}


def key_columns(relation: str) -> list[str]:
    return [c for c in COLUMNS[relation] if c not in VALUE_COLS]


def frame(relation: str, rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a DataFrame with exactly this relation's columns, in order.

    Missing keys become the empty string rather than NaN: a CSV round-trip
    turns NaN into an empty field anyway, so writing NaN would mean the frame
    in memory and the frame read back differ.
    """
    cols = COLUMNS[relation]
    df = pd.DataFrame(rows)
    unknown = set(df.columns) - set(cols)
    if unknown:
        raise ValueError(f"{relation}: columns not in the schema: {sorted(unknown)}")
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[list(cols)]


def assert_unique_key(relation: str, df: pd.DataFrame) -> None:
    """Fail loudly on a duplicated cell.

    A comparison keyed on a non-unique key (say Epsilon, Arch) silently
    collapses rows and can report false movement. A declared, asserted key
    rules that class of mistake out.
    """
    key = key_columns(relation)
    dup = df.duplicated(key, keep=False)
    if dup.any():
        sample = df.loc[dup, key].head(20).to_string()
        raise AssertionError(
            f"{relation}: {int(dup.sum())} rows share a primary key.\n{sample}"
        )
