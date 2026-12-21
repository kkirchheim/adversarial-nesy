#!/usr/bin/env python3
"""Generate LaTeX table bodies from ``out/tables/``.

Writes the table bodies to ``out/tex/tables/``. Every printed number is a
lookup into a CSV; a cell whose CSV row is missing raises instead of quietly
printing a dash, because a silent dash is how a table goes stale without anyone
noticing.

The physical bodies, ``physical-results.tex`` (detection AUROC) and
``physical-effectiveness.tex`` (what each attack achieved), cover **print batch 1 only** -- the 43
signs that were actually printed and photographed. The rest of the 129-pair v3
manifest is not used: nothing was printed from the other 86.

    physical_v3_results.csv          the targeted GRAPHITE arm, digital and
                                     recaptured, written by eval_v3_photos.py
    physical_batch1_detectors.csv    our three attacks, digital and recaptured,
                                     written by eval_batch1_photos.py

All four arms are scored in one framing -- correct versus misclassified over the
pooled clean and attacked population -- so every AUROC column is comparable with
every other. For the LISA-sourced untargeted-evasion arm that holds because a
LISA sign has no correct GTSRB label, so every prediction on one is misclassified
by construction (see eval_batch1_photos.py).

Usage:
    python -m tools.make_tables              # write the bodies
    python -m tools.make_tables --check      # exit 1 if a body on disk is stale
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

import paths
from tools.tex import (MissingCell, apply_marks, cited, grouped_head, header, mark,
                       one, pct, pct2, tabular)

OUT_DIR = paths.TEX_TABLES

# The detectors every partition of the detection relation carries. The
# operating-point and per-dataset tables read the relation only, so they use
# this list; clean-detection.tex and physical-results.tex use MAIN_DETECTORS.
DETECTORS: tuple[tuple[str, str], ...] = (
    ("MSP", "MSP"),
    ("GEN", "GEN"),
    ("EBO", "EBO"),
    ("Mahalanobis", "Mahalanobis"),
    ("MLN-OOD", "MLN-OOD"),
    ("Ensemble", "Ensemble"),
    ("Logic-OOD", "Logic-OOD"),
)

# The two adversarial-example detectors. Their clean scores come from out/tables/supplementary/ (kd.csv,
# feature_squeezing_clean.csv), their physical scores from the physical CSVs.
ADV_EXAMPLE_DETECTORS: tuple[tuple[str, str], ...] = (
    ("KD", "KD"),
    ("Feature Squeezing", "FS"),
)
MAIN_DETECTORS: tuple[tuple[str, str], ...] = (
    DETECTORS[:4] + ADV_EXAMPLE_DETECTORS + DETECTORS[4:])

V3_ARCH = {"RN": "ResNet-18", "WRN": "WideResNet-40"}
B1_ARCH = {"RN": "resnet-18-64", "WRN": "wrn40-64"}

# The middle element is the `arm` value in the CSV; the last is the display
# label. `detection_evasion` is displayed as "Targeted Evasion"; the CSV and the
# run directories keep the arm name.
ATTACKS = (
    ("v3", None, "GRAPHITE"),
    ("b1", "detection_evasion", "Targeted Evasion"),
    ("b1", "untargeted_evasion", "Untargeted Evasion"),
    ("b1", "concept_inconsistency", "Concept Inconsistency"),
)

# **The tables show the recaptured white-box arm only.** The digital condition
# is the matched simulation of a photograph and the WRN-40 rows are the
# *transfer* target (GRAPHITE was white-box against the ResNet-18-64 label head
# only). The CSVs carry every arm; transfer.tex shows the WRN-40 side.
COND, BB = "Physical", "RN"
COLUMNS = tuple((src, arm, COND, BB) for src, arm, _ in ATTACKS)

# Column headings, stacked over two lines: "Concept Inconsistency" alone is 21
# characters wide.
HEAD_LINES = {
    "GRAPHITE": ("GRAPHITE", ""),
    "Targeted Evasion": ("Targeted", "Evasion"),
    "Untargeted Evasion": ("Untargeted", "Evasion"),
    "Concept Inconsistency": ("Concept", "Inconsist."),
}

# Abbreviated metric headings for the effectiveness table.
EFF_HEAD = (r"$n$", "area", "acc.", "succ.", "targ.", "KB-cons.")

DASH = "--"
NL = " \\\\"


def auroc(v3: pd.DataFrame, b1: pd.DataFrame, col, detector: str,
          field: str = "AUROC") -> float:
    """`field` selects the point estimate or a bootstrap bound."""
    src, arm, cond, bb = col
    if src == "v3":
        return one(v3, {"Panel": "detection", "Metric": field, "Condition": cond,
                         "Arch": V3_ARCH[bb], "Group": detector}, "Value",
                    f"{col} {detector} {field}")
    return one(b1, {"arm": arm, "Condition": cond, "Arch": B1_ARCH[bb],
                     "Method": detector}, field, f"{col} {detector} {field}")


def v3_eff(v3: pd.DataFrame, metric: str, bb: str = BB, cond: str = COND) -> float:
    """One GRAPHITE (v3) effectiveness metric."""
    return one(v3, {"Panel": "effectiveness", "Condition": cond, "Arch": V3_ARCH[bb],
                    "Group": "-", "Metric": metric}, "Value", f"v3 {metric} {cond} {bb}")


def b1_eff(eff: pd.DataFrame, arm: str, col: str, bb: str = BB,
           cond: str = COND) -> float:
    """One batch-1 effectiveness value (`col` of physical_batch1_effectiveness.csv)."""
    return one(eff, {"arm": arm, "Condition": cond, "Arch": B1_ARCH[bb]}, col,
               f"effectiveness {arm} {col} {cond} {bb}")


def _half(v3, b1, col, detector: str) -> float:
    """Half-width of the 95% bootstrap interval, in percentage points.

    The percentile interval is mildly asymmetric, so this is a summary rather
    than the interval itself.
    """
    lo = auroc(v3, b1, col, detector, "AUROC_lo")
    hi = auroc(v3, b1, col, detector, "AUROC_hi")
    return 100.0 * (hi - lo) / 2.0


def _sig_lookup(sig: pd.DataFrame, col) -> "pd.Series":
    src, arm, cond, bb = col
    csv_arm = "" if arm is None else arm
    sel = sig[(sig["src"] == src) & (sig["arm"].fillna("") == csv_arm)
              & (sig["cond"] == cond) & (sig["bb"] == bb)]
    if len(sel) != 1:
        raise MissingCell(f"significance row for {col}: expected exactly 1, got {len(sel)}")
    return sel.iloc[0]


def physical_detection(v3: pd.DataFrame, b1: pd.DataFrame, sig: pd.DataFrame) -> str:
    """Detection AUROC, recaptured photographs, ResNet-18-64, one column per attack.

    Bold/underline follow eval_core.significance (see `tools.tex.apply_marks`):
    bold is the single printed best when physical/eval/compute_significance.py's
    paired bootstrap separates it from every other detector; underline is every
    detector it cannot separate from the best. A CSV computed for a different
    printed ranking is stale (rerun `physical.eval.compute_significance`) and is
    raised rather than silently rendered, same discipline as every other lookup
    in this module.
    """
    grid = {d: [auroc(v3, b1, c, d) for c in COLUMNS] for d, _ in MAIN_DETECTORS}
    fmt: dict[tuple[str, int], str] = {}
    for j, col in enumerate(COLUMNS):
        marks = apply_marks(_sig_lookup(sig, col),
                            {key: grid[key][j] for key, _ in MAIN_DETECTORS}, 1,
                            str(col), "physical.eval.compute_significance")
        for key, m in marks.items():
            fmt[(key, j)] = m

    # The citation rides on the SECOND header line, where the attack's second
    # word goes. GRAPHITE's is empty, so its citation sits under the name instead of
    # widening the column.
    head = [" & " + " & ".join(HEAD_LINES[label][0] for _, _, label in ATTACKS) + NL,
            " & " + " & ".join(cited(HEAD_LINES[label][1], key=label)
                               for _, _, label in ATTACKS) + NL]
    body = []
    for key, label in MAIN_DETECTORS:
        cells = []
        for j, (val, col) in enumerate(zip(grid[key], COLUMNS)):
            hw = _half(v3, b1, col, key)
            cells.append(mark(pct(val), fmt.get((key, j))) + r"\,{\tiny$\pm$"
                         + (f"{hw:.0f}" if hw >= 10 else f"{hw:.1f}") + "}")
        body.append(f"{cited(label):<20} & " + " & ".join(cells) + NL)
    return header("% Sources: out/tables/physical_v3_results.csv,",
                  "%          out/tables/physical_batch1_detectors.csv,",
                  "%          out/tables/physical_results_significance.csv") + tabular(
        "l" + "|c" * len(ATTACKS), head, body, "3pt", pre=(r"\small",))


def physical_effectiveness(v3: pd.DataFrame, eff: pd.DataFrame) -> str:
    """What each attack achieved, recaptured photographs, ResNet-18-64.

    The clean row at the top is the baseline for the accuracy and
    KB-consistency columns. Its KB-consistency is the rate at which Logic-OOD
    accepts an unattacked sign, i.e. one minus its false-alarm rate.

    Derivations, both from quantities `eval_v3_photos.py` stores under other
    names rather than from anything recomputed here:
      GRAPHITE accuracy   = 1 - "Untargeted ASR"   (identical by definition)
      KB-consistency      = 1 - "Logic-OOD hard TPR" on attacked rows,
                            1 - "Logic-OOD hard FPR" on clean rows.
    `physical/eval/common.hard_flag_rate` is
    `(~detector.consistent_logits(...)).mean()`, the same predicate as the
    arms' own `kb_consistent`, complemented.

    Transform robustness is deliberately absent: it is each attack's own
    success predicate evaluated under resampled transformations, so it means a
    different event in every row and does not compare across them.
    """
    # The v3 set's population size: five photographs of each printed sign,
    # which the pairing panel counts. Not a literal: a hardcoded 43 would
    # understate the recaptured population by a factor of five.
    sel = v3[(v3["Panel"] == "pairing") & (v3["Condition"] == COND)
             & (v3["Metric"] == "N") & (v3["Arch"] == V3_ARCH[BB])]
    if sel.empty:
        raise MissingCell(f"population size for the {COND} v3 set")
    n_v3 = int(sel["Value"].sum())

    def row(label, cells):
        return " & ".join([f"{cited(label):<22}", *map(str, cells)]) + NL

    body = [row("Clean (no attack)", (
        n_v3, DASH, pct(v3_eff(v3, "Clean accuracy")), DASH, DASH,
        pct(1.0 - v3_eff(v3, "Logic-OOD hard FPR"))))]
    for src, arm, label in ATTACKS:
        body.append(r"\cmidrule(lr){1-%d}" % (1 + len(EFF_HEAD)))
        # Area is a property of the printed pattern, computed once from the
        # Digital condition (clean vs. adversarial digital tensors) -- a
        # photograph does not add a second area.
        if src == "v3":
            asr = v3_eff(v3, "Untargeted ASR")
            cells = (n_v3, pct(v3_eff(v3, "Perturbation area", cond="Digital")),
                     pct(1.0 - asr), pct(asr), pct(v3_eff(v3, "Targeted ASR")),
                     pct(1.0 - v3_eff(v3, "Logic-OOD hard TPR")))
        else:
            r = {c: b1_eff(eff, arm, c)
                 for c in ("n", "accuracy", "success", "targeted", "kb_consistent")}
            cells = (int(r["n"]), pct(b1_eff(eff, arm, "area", cond="Digital")),
                     DASH if pd.isna(r["accuracy"]) else pct(r["accuracy"]),
                     pct(r["success"]),
                     DASH if pd.isna(r["targeted"]) else pct(r["targeted"]),
                     pct(r["kb_consistent"]))
        body.append(row(label, cells))

    return header("% Sources: out/tables/physical_v3_results.csv,",
                  "%          out/tables/physical_batch1_effectiveness.csv") \
        + tabular("lrccccc", [" & ".join(["Set", *EFF_HEAD]) + NL], body, "3pt")


# --------------------------------------------------------------------------- #
# pairing-flag.tex -- Logic-OOD flag rate by source/target pairing
# --------------------------------------------------------------------------- #
# Ordered from the pairing the knowledge base cannot object to, to the one it
# objects to most. Only the white-box backbone is used -- WideResNet-40-64 is a
# transfer target the attack never saw, and its success counts (10-61 per cell)
# will not carry a three-way split.
# Labels name what the target SHARES with the source, which is what decides
# whether the knowledge base has an objection.
PAIRING_ROWS = [
    ("same_attribute", r"Shape \& col."),
    ("same_shape_diff_color", r"Shape only"),
    ("different_attribute", r"Neither"),
]
PAIRING_ARCH = "resnet-18-64"
PAIRING_ARMS = [("graphite", "GRAPHITE"), ("detection_evasion", r"Targ.\ Ev.")]


# Row order for transfer.tex: clean first, then the four attacks. Matches
# figures/physical_outcomes.py::SETS, so the table and that figure show the
# same five populations.
TRANSFER_SETS = (
    ("clean", None, "Clean (no attack)"),
    ("v3", None, "GRAPHITE"),
    ("b1", "detection_evasion", "Targeted Evasion"),
    ("b1", "untargeted_evasion", "Untargeted Evasion"),
    ("b1", "concept_inconsistency", "Concept Inconsistency"),
)

# `Set` values in physical_hard_outcomes.csv, keyed by the arm name used above.
HARD_SET = {"detection_evasion": "Targeted Evasion",
            "concept_inconsistency": "Concept Inconsistency"}


def _hard_share(hard: pd.DataFrame, arch: str, set_name: str,
                num: str, den: tuple[str, ...]) -> float:
    """A conditional rate from the hard accept/reject cross-tab.

    Summed over the distance buckets, as figures/physical_outcomes.py does.
    The denominator is named explicitly rather than taken as the row total:
    both rates here condition on something the attack had to achieve first
    (a misclassification, or a preserved correct label), and dividing by the
    whole population would mix attack failures into the rate.
    """
    sel = hard[(hard["Arch"] == arch) & (hard["Set"] == set_name)]
    if sel.empty:
        raise MissingCell(f"hard outcomes for {arch} / {set_name}")
    tot = {c: float(sel[sel["category"] == c]["n"].sum()) for c in set(den) | {num}}
    bottom = sum(tot[c] for c in den)
    if bottom == 0:
        raise MissingCell(f"empty denominator for {arch} / {set_name} / {den}")
    return tot[num] / bottom


def physical_transfer(v3: pd.DataFrame, eff: pd.DataFrame, b1: pd.DataFrame,
                      hard: pd.DataFrame) -> str:
    """The recaptured prints scored on the backbone the attacks never saw.

    Every attack here was generated white-box against ResNet-18-64; WRN-40-64
    is a black-box transfer target that contributed nothing to any objective.
    The columns are therefore the same measurement on the same photographs,
    differing only in which network is shown them.

    Three marginals per set, then two conditional rates. Attack success can
    drop under transfer, so an unconditional evasion or false-alarm rate partly
    measures the attack failing. Conditioning on the precondition each attack
    needs -- a misclassification for evasion, a preserved correct label for the
    false alarm -- separates the two.

    Derivations, all from quantities the CSVs already store:
      Clean KB-consistency    = 1 - "Logic-OOD hard FPR"   (v3, clean rows)
      GRAPHITE KB-consistency = 1 - "Logic-OOD hard TPR"   (v3, attacked rows)
      GRAPHITE success        = "Untargeted ASR"
      the three adaptive arms = `success` / `kb_consistent` as stored
      Accepted | misclassified = accept_incorrect / (accept+reject)_incorrect
      Rejected | correct       = reject_correct   / (accept+reject)_correct
    """
    NETS = ("RN", "WRN")

    def cells(src, arm):
        """(success, kb-consistency, Logic-OOD AUROC) per backbone, or None."""
        out = {}
        for bb in NETS:
            if src == "clean":
                out[bb] = (None, 1.0 - v3_eff(v3, "Logic-OOD hard FPR", bb), None)
            elif src == "v3":
                out[bb] = (v3_eff(v3, "Untargeted ASR", bb),
                           1.0 - v3_eff(v3, "Logic-OOD hard TPR", bb),
                           auroc(v3, b1, ("v3", None, "Physical", bb), "Logic-OOD"))
            else:
                out[bb] = (b1_eff(eff, arm, "success", bb), b1_eff(eff, arm, "kb_consistent", bb),
                           auroc(v3, b1, ("b1", arm, "Physical", bb), "Logic-OOD"))
        return out

    def num(x):
        return "--" if x is None else pct(x)

    head = grouped_head(["Success", "KB-cons.", "Logic-OOD"], 2, 1, sep="") + [
        r"Set & WB & TR & WB & TR & WB & TR" + NL]
    body: list[str] = []
    for src, arm, label in TRANSFER_SETS:
        c = cells(src, arm)
        row = [cited(label)]
        for j in range(3):
            row += [num(c[bb][j]) for bb in NETS]
        body.append(" & ".join(row) + NL)

    body.append(r"\midrule")
    body.append(r"\multicolumn{7}{l}{\itshape Conditioned on the precondition the attack"
                r" must achieve first}" + NL)
    conds = (
        (r"Accepted $\mid$ misclassified", "detection_evasion",
         "accept_incorrect", ("accept_incorrect", "reject_incorrect")),
        (r"Rejected $\mid$ correct", "concept_inconsistency",
         "reject_correct", ("accept_correct", "reject_correct")),
    )
    for label, arm, numer, den in conds:
        vals = [_hard_share(hard, B1_ARCH[bb], HARD_SET[arm], numer, den) for bb in NETS]
        body.append(f"{label} & " + " & ".join(pct(v) for v in vals)
                    + r" & \multicolumn{4}{l}{" + HARD_SET[arm] + "}" + NL)
    return header("% Sources: out/tables/physical_v3_results.csv,",
                  "%          out/tables/physical_batch1_effectiveness.csv,",
                  "%          out/tables/physical_batch1_detectors.csv,",
                  "%          out/tables/physical_hard_outcomes.csv") + tabular(
        "lcccccc", head, body, "3pt")


def pairing_flag_rate(pair: pd.DataFrame) -> str:
    """Logic-OOD hard flag rate among successful attacks, by target pairing.

    Lower is better evasion. The denominator is attacks that changed the label,
    not all attacks: an unflagged *failed* attack is not a detection miss.
    """
    # Transposed relative to the obvious layout: the three pairings are COLUMNS
    # and (condition x attack) are rows. With a count and a percentage in every
    # cell, four data columns are too wide and three are not.
    heads = " & ".join(lbl for _, lbl in PAIRING_ROWS)
    body: list[str] = []
    for ci, cond in enumerate(("Digital", "Physical")):
        if ci:
            body.append(r"\midrule")
        for ai, (arm, arm_label) in enumerate(PAIRING_ARMS):
            lead = rf"\multirow{{2}}{{*}}{{{cond}}}" if ai == 0 else ""
            arm_label = cited(arm_label)
            cells = []
            for pt, _ in PAIRING_ROWS:
                where = {"Arch": PAIRING_ARCH, "arm": arm,
                         "Condition": cond, "pairing_type": pt}
                what = f"{pt}/{arm}/{cond}"
                succ = one(pair, {**where, "Metric": "Successes"}, "Value", f"n/{what}")
                flag = one(pair, {**where, "Metric": "Flagged successes"},
                            "Value", f"k/{what}")
                rate = one(pair, {**where, "Metric": "Flagged given success"},
                            "Value", f"rate/{what}")
                cells.append(rf"{flag:.0f}/{succ:.0f} ({pct(rate)}\%)")
            body.append(f"{lead} & {arm_label} & " + " & ".join(cells) + r" \\")
    return header("% Source: out/tables/physical_pairing.csv") + tabular(
        "llccc", [rf"\multicolumn{{2}}{{l}}{{Target shares}} & {heads} \\"], body, "3pt")


# --------------------------------------------------------------------------- #
# clean-detection.tex -- error-detection AUROC on CLEAN data
# --------------------------------------------------------------------------- #
# WideResNet-40 only -- forced, not merely chosen: out/tables/detection/ood/ has no `resnet-18-adv` partition for either
# benchmark, so the OOD x robust cells do not exist for the other backbone.
# (Its OOD partitions are also missing MLN-OOD and Mahalanobis entirely.)
CLEAN_ARCH: tuple[tuple[str, str, str], ...] = (
    ("GTSRB", "wideresnet", "wideresnet-adv"),
    ("LISA", "lisa-wideresnet", "lisa-wideresnet-adv"),
)

# Every attack sweep carries its own epsilon = 0 row, and they do not agree
# exactly: across (file, norm, detector, ood_dataset) groups the values can
# differ slightly on the same `n` (CLEAN_SPREAD_TOL bounds it). That is re-run
# nondeterminism over one population, not a population difference.
#
# Resolved by priority, NOT by averaging. Which attack sweeps exist varies by
# partition (`ood/GTSRB/resnet-18.csv` has no autoattack; the `-adv` files have
# no untargeted_evasion), so a mean would silently change the printed digit with
# the set of sweeps rather than with the measurement.
CLEAN_ATTACK_PRIORITY = ("pgd", "autoattack", "targeted_evasion",
                         "untargeted_evasion", "concept_inconsistency")
# Raise rather than print, if the sweeps ever disagree by more than this. At the
# table's 1-decimal-percent precision a 5e-3 spread is still under a half-digit.
CLEAN_SPREAD_TOL = 5e-3


def _clean_frame() -> pd.DataFrame:
    """Clean (epsilon = 0) error-detection AUROC, from the four ID/OOD partitions.

    `pin`/`loss_form`/`lam` are held empty: the false-alarm study writes extra
    rows under the same (attack, epsilon) keys, and including them would double
    up every cell.
    """
    root = paths.table_dir() / "detection"
    frames = [pd.read_csv(p) for p in sorted(root.glob("*/*/*.csv"))]
    if not frames:
        raise MissingCell(f"no detection partitions under {root}")
    # KD and Feature Squeezing live outside the relation (out/tables/supplementary/),
    # in the same long format; they carry no detector column of their own.
    sup = paths.supplementary_dir()
    for name, det in (("kd.csv", "KD"), ("feature_squeezing_clean.csv", "Feature Squeezing")):
        extra = pd.read_csv(sup / name, keep_default_na=False)
        extra = extra[extra["arch"].isin({a for _, s, v in CLEAN_ARCH for a in (s, v)})]
        frames.append(extra.assign(detector=det, epsilon=extra["epsilon"].astype(float)))
    df = pd.concat(frames, ignore_index=True)
    df = df.fillna({"ood_dataset": "", "pin": "", "loss_form": "", "lam": ""})
    for c in ("ood_dataset", "pin", "loss_form", "lam"):
        df[c] = df[c].astype(str).replace({"nan": ""})
    return df[(df["epsilon"] == 0.0) & (df["metric"] == "auroc")
              & (df["pin"] == "") & (df["loss_form"] == "")
              & (df["lam"] == "")]


def _clean_auroc(df: pd.DataFrame, bench: str, arch: str, eval_type: str,
                 detector: str) -> float:
    """One cell: AUROC averaged over the OOD suite (a single value for ID).

    The average is over `ood_dataset`, equally weighted, which is what
    ``figures/ood_attacks.panel_frame`` does for the pooled figure. Within one
    `ood_dataset` the several attack sweeps are collapsed by priority first, so
    the mean is over datasets only and never over sweeps.
    """
    sel = df[(df["benchmark"] == bench) & (df["arch"] == arch)
             & (df["eval_type"] == eval_type) & (df["detector"] == detector)]
    what = f"{bench}/{arch}/{eval_type}/{detector}"
    if sel.empty:
        raise MissingCell(f"clean AUROC {what}: no rows")
    per_set = []
    for ood, g in sel.groupby("ood_dataset"):
        spread = float(g["value"].max() - g["value"].min())
        if spread > CLEAN_SPREAD_TOL:
            raise MissingCell(
                f"clean AUROC {what} [{ood or 'ID'}]: attack sweeps disagree by "
                f"{spread:.2e} > {CLEAN_SPREAD_TOL:.0e}; the epsilon=0 rows are "
                f"no longer one measurement -- investigate before printing")
        order = {a: i for i, a in enumerate(CLEAN_ATTACK_PRIORITY)}
        pick = g.assign(_p=g["attack"].map(lambda a: order.get(a, len(order))))
        per_set.append(float(pick.sort_values(["_p", "attack"]).iloc[0]["value"]))
    return sum(per_set) / len(per_set)


def clean_detection() -> str:
    """Clean error-detection AUROC: detectors down, (benchmark x task x model) across.

    The column nesting puts the two models innermost, so Std. and Adv. are
    always neighbours within one task.
    """
    df = _clean_frame()
    # Nesting is benchmark -> task -> model: benchmark -> model -> task would
    # interleave ID and OOD and put an OOD column between ID standard and ID
    # robust.
    cols = [(b, a, e) for b, std, adv in CLEAN_ARCH
            for e in ("id", "ood") for a in (std, adv)]
    std_archs = {std for _, std, _ in CLEAN_ARCH}
    vals = {(d, c): _clean_auroc(df, c[0], c[1], c[2], d)
            for d, _ in MAIN_DETECTORS for c in cols}

    # Marks follow eval_core.significance, as in physical-results.tex and
    # adv-detectors.tex: rank at the precision the table PRINTS, bold only
    # the single printed best that the paired bootstrap (eval/clean_significance.py)
    # separates from every other detector, underline every detector it cannot
    # separate from the best. A printed tie for best is never bold.
    sig = pd.read_csv(paths.table_dir() / "clean_detection_significance.csv")
    fmt: dict[tuple[str, tuple], str] = {}
    for c in cols:
        bench, arch, eval_type = c
        sel = sig[(sig["benchmark"] == bench) & (sig["arch"] == arch)
                  & (sig["eval_type"] == eval_type)]
        if len(sel) != 1:
            raise MissingCell(f"clean significance row for {bench}/{eval_type}/{arch}: "
                              f"expected exactly 1, got {len(sel)}")
        marks = apply_marks(sel.iloc[0], {d: vals[(d, c)] for d, _ in MAIN_DETECTORS},
                             2, f"{bench}/{eval_type}/{arch}", "eval.clean_significance")
        for d, m in marks.items():
            fmt[(d, c)] = m

    # Three header rows: benchmark, then task, then model. The model labels are
    # abbreviated because they sit on all eight columns.
    head = (grouped_head([cited(b) for b, _, _ in CLEAN_ARCH], 4, 1)
            + grouped_head([t for _ in CLEAN_ARCH for t in ("ID", "OOD")], 2, 1)
            + [" & ".join(["Detector"] + ["Std." if a in std_archs else "Adv."
                                          for _, a, _ in cols]) + r" \\"])
    body = [" & ".join([cited(label)] + [mark(pct2(vals[(det, c)]), fmt.get((det, c)))
                                         for c in cols]) + r" \\"
            for det, label in MAIN_DETECTORS]
    # This tabcolsep assumes \footnotesize; at \small it overflows.
    return header("% Source: out/tables/detection/{id,ood}/*/*.csv and "
                  "out/tables/supplementary/{kd,feature_squeezing_clean}.csv, "
                  "rows with epsilon = 0.") + tabular(
        "l" + "cc" * (len(cols) // 2), head, body, "2.5pt")


# --------------------------------------------------------------------------- #
# operating-fpr.tex / operating-aupr.tex / ood-per-dataset.tex
# --------------------------------------------------------------------------- #
# Threshold-dependent and precision-oriented metrics at ONE operating point,
# plus the per-OOD-dataset breakdown the pooled figures average away.
#
# WideResNet-40, standard and adversarially trained, both benchmarks, l_inf at
# epsilon = 0.02.
#
# NO bold or underline anywhere in these three: in `clean_detection` bold means
# best AND significant under a paired bootstrap, and no significance CSV exists
# for these operating points.
OP_NORM = "linf"
OP_EPS = 0.02

# (benchmark, standard arch, adversarially trained arch) -- the same pairs
# `CLEAN_ARCH` uses, and forced for the same reason: out/tables/detection/ood/
# carries no `resnet-18-adv` partition.
OP_ARCH = CLEAN_ARCH

# (attack key, display label, extra selectors).
#
# Concept Inconsistency is the KL-pinned, product-form, lambda = 1 run, which is
# exactly what `figures/id_attacks.py` draws. Selecting it here by the same
# three keys is what stops the table and the figure describing different runs of
# the same attack -- nine (pin, loss_form, lam) combinations exist in the CSVs.
# The other four attacks write those columns empty.
OP_ATTACKS: tuple[tuple[str, str, dict], ...] = (
    ("pgd", "PGD", {}),
    ("autoattack", "AA", {}),
    ("targeted_evasion", r"T.Ev.", {}),
    ("untargeted_evasion", r"U.Ev.", {}),
    ("concept_inconsistency", r"C.Inc.",
     {"pin": "kl", "loss_form": "product", "lam": 1.0}),
)

# The near-OOD column holds a different dataset per benchmark -- LISA for the
# GTSRB-trained models and GTSRB for the LISA-trained ones -- so it is headed
# generically. The other four are shared.
OP_OOD_SETS = ("near", "Textures", "iNaturalist", "NINCO", "Places365")
OP_NEAR = {"GTSRB": "LISA", "LISA": "GTSRB"}


def _op_frame(eval_type: str) -> pd.DataFrame:
    root = paths.table_dir() / "detection" / eval_type
    frames = [pd.read_csv(p) for p in sorted(root.glob("*/*.csv"))]
    if not frames:
        raise MissingCell(f"no detection partitions under {root}")
    df = pd.concat(frames, ignore_index=True)
    df = df.fillna({"ood_dataset": "", "pin": "", "loss_form": ""})
    return df[(df["norm"] == OP_NORM) & (df["epsilon"] == OP_EPS)]


def _op_cell(df: pd.DataFrame, bench: str, arch: str, attack: str,
             extra: dict, detector: str, metric: str,
             ood_dataset: str = "") -> float:
    """One cell, or raise. `lam` is a float column, not a string: an unset lam
    is NaN and stays NaN through `fillna` (which only fills the three object
    columns), so the four plain attacks are selected by `isna` rather than by
    comparing against an empty string the way the object columns are.
    """
    sel = df[(df["benchmark"] == bench) & (df["arch"] == arch)
             & (df["attack"] == attack) & (df["detector"] == detector)
             & (df["metric"] == metric) & (df["ood_dataset"] == ood_dataset)]
    sel = sel[sel["pin"] == extra.get("pin", "")]
    sel = sel[sel["loss_form"] == extra.get("loss_form", "")]
    lam = extra.get("lam")
    sel = sel[sel["lam"].isna()] if lam is None else sel[sel["lam"] == lam]
    what = f"{bench}/{arch}/{attack}/{detector}/{metric}/{ood_dataset or 'ID'}"
    if len(sel) != 1:
        raise MissingCell(f"{what}: expected exactly 1 row, got {len(sel)}")
    return float(sel.iloc[0]["value"])


def std_adv_table(eval_type: str, groups, cell, source: str) -> str:
    """Detectors down, (group x standard/robust) across, one block per benchmark.

    `groups` is [(display label, key)]; `cell(df, bench, arch, key, detector)`
    looks one value up. Std. and Adv. are adjacent, as in `clean_detection`.
    """
    df = _op_frame(eval_type)
    head = grouped_head([g for g, _ in groups], 2, 2) + [
        " & ".join(["", "Detector"] + ["Std.", "Adv."] * len(groups)) + r" \\"]
    body: list[str] = []
    for i, (bench, std, adv) in enumerate(OP_ARCH):
        if i:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{{2 + 2 * len(groups)}}}{{l}}{{\textit{{{bench}}}}} \\")
        for det, label in DETECTORS:
            cells = [pct(cell(df, bench, arch, key, det))
                     for _, key in groups for arch in (std, adv)]
            body.append(" & ".join(["", cited(label)] + cells) + r" \\")
    return header(f"% Source: out/tables/detection/*/*/*.csv, {source}.") + tabular(
        "ll" + "cc" * len(groups), head, body, "3pt")


def operating_point(metric: str) -> str:
    """operating-fpr.tex / operating-aupr.tex: `metric` per ID attack."""
    return std_adv_table(
        "id", [(lab, (attack, extra)) for attack, lab, extra in OP_ATTACKS],
        lambda df, bench, arch, key, det: _op_cell(df, bench, arch, *key, det, metric),
        f"rows with metric = {metric}, norm = linf, epsilon = 0.02")


def ood_per_dataset() -> str:
    """AUROC per OOD dataset under PGD, instead of the suite average.

    `concept_inconsistency` writes no OOD partition at all, and the pooled
    figures average over the five sets, so this is the only surface on which a
    per-set difference is visible.
    """
    return std_adv_table(
        "ood", [(s, s) for s in OP_OOD_SETS],
        lambda df, bench, arch, s, det: _op_cell(
            df, bench, arch, "pgd", {}, det, "auroc", OP_NEAR[bench] if s == "near" else s),
        "rows with metric = auroc, attack = pgd, norm = linf, epsilon = 0.02")


def _paper_numbers_body() -> str:
    from tools import paper_numbers
    return paper_numbers.body()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="do not write; exit 1 if a body on disk differs")
    args = ap.parse_args(argv)

    t = paths.table_dir()
    v3 = pd.read_csv(t / "physical_v3_results.csv")
    b1 = pd.read_csv(t / "physical_batch1_detectors.csv")
    eff = pd.read_csv(t / "physical_batch1_effectiveness.csv")
    sig = pd.read_csv(t / "physical_results_significance.csv")
    pair = pd.read_csv(t / "physical_pairing.csv")
    hard = pd.read_csv(t / "physical_hard_outcomes.csv")
    bodies = {
        "physical-results.tex": physical_detection(v3, b1, sig),
        "physical-effectiveness.tex": physical_effectiveness(v3, eff),
        "pairing-flag.tex": pairing_flag_rate(pair),
        "transfer.tex": physical_transfer(v3, eff, b1, hard),
        "clean-detection.tex": clean_detection(),
        "operating-fpr.tex": operating_point("fpr95tpr"),
        "operating-aupr.tex": operating_point("aupr_out"),
        "ood-per-dataset.tex": ood_per_dataset(),
        # Imported here: paper_numbers reuses this module's helpers.
        "numbers.tex": _paper_numbers_body(),
    }
    from tools import supplementary_tables
    bodies.update(supplementary_tables.bodies())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name, text in bodies.items():
        path = OUT_DIR / name
        old = path.read_text() if path.exists() else None
        if args.check:
            state = "OK" if old == text else ("STALE" if old is not None else "MISSING")
            print(f"  {state:<8} out/tex/tables/{name}")
            rc |= 0 if state == "OK" else 1
        else:
            path.write_text(text)
            print(f"  wrote out/tex/tables/{name} ({len(text.splitlines())} lines)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
