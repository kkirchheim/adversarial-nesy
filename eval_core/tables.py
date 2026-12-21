"""Partition paths, the validating writer, and the glob-and-concat loader.

Layout:

    out/tables/<relation>/<eval_type>/<benchmark>/<arch>.csv

`arch` is the partition leaf because it is the unit of change: swapping one
checkpoint or calibration should rewrite one file, not every file.

There is deliberately no manifest and no staleness oracle. The tables are
tracked, so a full rebuild followed by `git status out/tables` IS the staleness
report.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

import paths
from eval_core import schema, vocab


def partition_path(relation: str, eval_type: str, arch: str) -> Path:
    benchmark = vocab.benchmark_of(arch)
    return paths.TABLES / relation / eval_type / benchmark / f"{arch}.csv"


def _validate(relation: str, df: pd.DataFrame) -> None:
    allowed = vocab.METRICS_BY_RELATION[relation]
    bad = sorted(set(df["metric"]) - allowed)
    if bad:
        raise ValueError(
            f"{relation}: metrics outside the relation's vocabulary: {bad}. "
            f"Either the metric belongs to another relation, or it needs adding "
            f"to eval_core/vocab.py."
        )

    bad = sorted(set(df["attack"]) - vocab.ATTACKS)
    if bad:
        raise ValueError(f"{relation}: attacks outside the vocabulary: {bad}")

    subject = schema.SUBJECT_COL[relation]
    if subject is not None:
        universe = vocab.DETECTORS if subject == "detector" else vocab.HEADS
        bad = sorted(set(df[subject]) - universe)
        if bad:
            raise ValueError(f"{relation}: {subject} values outside the vocabulary: {bad}")

    bad = sorted(set(df["norm"]) - {"linf", "l2", ""})
    if bad:
        raise ValueError(f"{relation}: norm values outside the vocabulary: {bad}")

    schema.assert_unique_key(relation, df)


def write(relation: str, eval_type: str, arch: str,
          rows: list[dict[str, object]]) -> Path:
    """Validate and write one partition, whole. Returns the path written.

    A partition is always rewritten from scratch. No merge-with-previous-self:
    a merge can only ever add, so rows for a removed arch would outlive it.
    """
    df = schema.frame(relation, rows)
    _validate(relation, df)
    df = df.sort_values(schema.key_columns(relation), kind="mergesort")

    path = partition_path(relation, eval_type, arch)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load(relation: str, eval_type: str = "*", benchmark: str = "*",
         arch: str = "*") -> pd.DataFrame:
    """Glob-and-concat. The plotting layer never knows the data is split."""
    pattern = str(paths.TABLES / relation / eval_type / benchmark / f"{arch}.csv")
    found = sorted(glob.glob(pattern))
    if not found:
        raise FileNotFoundError(f"no partitions match {pattern}")

    frames = []
    for p in found:
        df = pd.read_csv(p, keep_default_na=False, dtype={"norm": str})
        # The partition columns are duplicated in every row on purpose, so a
        # file opened alone is self-describing. Assert the two agree -- a
        # mis-filed row should be an error, not a silent reassignment.
        parts = Path(p).parts
        want = {"eval_type": parts[-3], "benchmark": parts[-2],
                "arch": Path(p).stem}
        for col, expected in want.items():
            actual = set(df[col].unique())
            if actual - {expected}:
                raise AssertionError(
                    f"{p}: {col} column holds {sorted(actual)}, path says {expected!r}"
                )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def rel_source(path: str | os.PathLike[str]) -> str:
    """Repo-relative provenance string."""
    return os.path.relpath(str(path), str(paths.REPO_ROOT))
