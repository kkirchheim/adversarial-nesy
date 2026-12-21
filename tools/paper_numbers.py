"""Result numbers as LaTeX macros, plus assertions on stated bounds.

Writes ``out/tex/tables/numbers.tex``: one ``\\newcommand`` per number, each
looked up from ``out/tables/``. Text that writes ``$\\physCleanKB\\%$``
in place of a typed number follows a re-run. ``tools.make_tables``
registers the file beside the generated tables, so ``--check`` reports it
STALE the same way.

Rules, the same as make_tables.py's:

* A lookup matches exactly one row, or raises ``MissingCell``. A macro is never
  a placeholder.
* Precision lives in ``FORMATS`` and nowhere else. A macro holds the number only;
  the ``\\%`` and the ``$p$`` are left to the surrounding text.
* A *bound* rather than a value (error above 2%, within 0.05 of clean) is not
  a macro; a ``claim()`` here asserts it still holds, raising ``ClaimBroken``
  if a re-run breaks it.

One input is not in ``out/tables/``: GTSRB's ``Meta.csv`` (the class to
(shape, colour) map, for the share of errors the knowledge base cannot see).

Usage: python -m tools.make_tables   (writes or --checks numbers.tex with the rest)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

import pandas as pd

import paths
from eval_core import tables
from tools.make_tables import B1_ARCH, V3_ARCH, _hard_share, b1_eff, v3_eff
from tools.tex import MissingCell, header, one, pct, pct2


class ClaimBroken(AssertionError):
    """An asserted bound no longer holds for the current results."""


def claim(ok: bool, what: str) -> None:
    if not ok:
        raise ClaimBroken(what)


def _p(x: float) -> str:
    # 10,000 resamples: a p of 0 means no resample crossed zero, so < 1e-4.
    return "< 0.0001" if x < 1e-4 else f"= {x:.3f}"


FORMATS: dict[str, Callable[[float], str]] = {
    "pct1": pct,                               # a rate or AUROC, as a percentage
    "pct2": pct2,                              # clean accuracies, tiny rates
    "pts1": lambda x: f"{100 * abs(x):.1f}",   # an AUROC gap, unsigned
    "count": lambda x: f"{round(x):,}".replace(",", "{,}"),
    "times": lambda x: f"{round(x):d}",        # a ratio printed as "59x"
    "floor2": lambda x: f"{math.floor(100 * x) / 100:.2f}",  # a lower bound
    "floorpct1": lambda x: f"{math.floor(1000 * x) / 10:.1f}",  # a lower bound, in percent
    "p": _p,
    "eps": lambda x: f"{x:g}",                 # an epsilon, as the figures label it
    "dec0": lambda x: f"{x:.0f}",              # a time, whole units
    "dec1": lambda x: f"{x:.1f}",              # a time, one decimal
}


def fmt(x: float, kind: str) -> str:
    if kind not in FORMATS:
        raise ValueError(f"unknown format {kind!r}")
    if x is None or (isinstance(x, float) and math.isnan(x)):
        raise MissingCell(f"NaN value for format {kind}")
    return FORMATS[kind](float(x))


# Commands a macro must not shadow. \newcommand would refuse most of these
# anyway; the check makes the failure a Python error naming the macro.
_RESERVED = {"ref", "cite", "label", "caption", "item", "emph", "text", "max",
             "min", "dim", "deg", "det", "exp", "log", "ln", "sin", "cos"}


@dataclass(frozen=True)
class Number:
    name: str     # macro name: letters only, so it survives \newcommand
    value: float
    kind: str     # a key of FORMATS
    source: str   # written as a comment beside the macro

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z]+", self.name):
            raise ValueError(f"macro name {self.name!r} must be letters only")
        if self.name in _RESERVED:
            raise ValueError(f"macro name {self.name!r} shadows a LaTeX command")
        if self.kind not in FORMATS:
            raise ValueError(f"{self.name}: unknown format {self.kind!r}")


HEADER = header("% Every result number the prose quotes. Sources are relative to "
                "code/out/tables/.", by="code/tools/paper_numbers.py (via tools.make_tables)")


def render(nums: list[Number]) -> str:
    seen: set[str] = set()
    lines = []
    for n in nums:
        if n.name in seen:
            raise ValueError(f"duplicate macro {n.name}")
        seen.add(n.name)
        lines.append(f"\\newcommand{{\\{n.name}}}{{{fmt(n.value, n.kind)}}}"
                     f"  % {n.source}")
    return HEADER + "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# The numbers.
# --------------------------------------------------------------------------

ACC = {"attack": "pgd", "norm": "linf", "metric": "accuracy"}
CI = {"attack": "concept_inconsistency", "norm": "linf", "pin": "kl",
      "loss_form": "product"}


def _digital(N: list[Number]) -> None:
    acc = tables.load("accuracy", "id")
    beh = tables.load("behaviour", "id")
    det = tables.load("detection", "id")

    # Clean accuracy per head.
    for bench, arch, tag in (("GTSRB", "wideresnet", "Gtsrb"),
                             ("GTSRB", "wideresnet-adv", "GtsrbAdv"),
                             ("LISA", "lisa-wideresnet", "Lisa"),
                             ("LISA", "lisa-wideresnet-adv", "LisaAdv")):
        heads = ("Label", "Color", "Shape") if bench == "GTSRB" else ("Label", "Shape")
        for head in heads:
            v = one(acc, {**ACC, "benchmark": bench, "arch": arch, "epsilon": 0.0,
                          "head": head})
            N.append(Number(f"acc{tag}{head}", v, "pct2",
                            f"accuracy/id/{bench}/{arch}.csv pgd eps=0 {head}"))
        if arch.endswith("-adv"):
            # Adversarially trained: clean label error above 2%.
            claim(1 - N[-len(heads)].value > 0.02,
                  f"{arch}: clean label error no longer above 2%")

    # PGD label errors, and the share the knowledge base cannot see.
    g = acc[(acc["benchmark"] == "GTSRB") & (acc["arch"] == "wideresnet")]
    a02 = one(g, {**ACC, "epsilon": 0.02, "head": "Label"})
    n02 = one(g, {**ACC, "epsilon": 0.02, "head": "Label"}, "n")
    N.append(Number("pgdErrCount", round((1 - a02) * n02), "count",
                    "accuracy/id/GTSRB/wideresnet.csv pgd eps=0.02 Label, (1-acc)*n"))
    N.append(Number("pgdErrSameAttr", _same_attr_share(), "pct1",
                    "confusion/id/GTSRB/wideresnet.csv pgd eps=0.02, off-diagonal mass "
                    "with true shape and colour (Meta.csv)"))

    def kb_kept(arch: str) -> float:
        b = beh[(beh["benchmark"] == "GTSRB") & (beh["arch"] == arch)
                & (beh["attack"] == "pgd") & (beh["norm"] == "linf")
                & (beh["epsilon"] == 0.04)]
        acc_i = one(b, {"metric": "kb_accept_incorrect"})
        rej_i = one(b, {"metric": "kb_reject_incorrect"})
        return acc_i / (acc_i + rej_i)
    N.append(Number("pgdKbConsAdv", kb_kept("wideresnet-adv"), "pct1",
                    "behaviour/id/GTSRB/wideresnet-adv.csv pgd eps=0.04, accept|incorrect"))
    N.append(Number("pgdKbConsStd", kb_kept("wideresnet"), "pct1",
                    "behaviour/id/GTSRB/wideresnet.csv pgd eps=0.04, accept|incorrect"))

    # Concept Inconsistency, GTSRB WRN-40, eps 0.04.
    def ci(df, bench, arch, eps, **kw):
        return one(df, {**CI, "benchmark": bench, "arch": arch, "epsilon": eps, **kw})
    src = "concept_inconsistency kl product"
    N.append(Number("ciLabelAcc", ci(acc, "GTSRB", "wideresnet", 0.04, head="Label",
                                     metric="accuracy"), "pct1",
                    f"accuracy/id/GTSRB/wideresnet.csv {src} eps=0.04 Label"))
    N.append(Number("ciPredKept", ci(beh, "GTSRB", "wideresnet", 0.04,
                                     metric="prediction_kept"), "pct1",
                    f"behaviour/id/GTSRB/wideresnet.csv {src} eps=0.04"))
    N.append(Number("ciRejectCorrect", ci(beh, "GTSRB", "wideresnet", 0.04,
                                          metric="kb_reject_rate_given_correct"), "pct1",
                    f"behaviour/id/GTSRB/wideresnet.csv {src} eps=0.04"))
    N.append(Number("ciRejectCorrectClean", ci(beh, "GTSRB", "wideresnet", 0.0,
                                               metric="kb_reject_rate_given_correct"),
                    "pct2", f"behaviour/id/GTSRB/wideresnet.csv {src} eps=0"))
    for name, d, eps in (("ciLogicClean", "Logic-OOD", 0.0), ("ciLogic", "Logic-OOD", 0.04),
                         ("ciEnsemble", "Ensemble", 0.04), ("ciMln", "MLN-OOD", 0.04)):
        N.append(Number(name, ci(det, "GTSRB", "wideresnet", eps, detector=d,
                                 metric="auroc"), "pct1",
                        f"detection/id/GTSRB/wideresnet.csv {src} eps={eps} {d} AUROC"))

    # The same attack on LISA.
    N.append(Number("ciLisaRejectCorrect", ci(beh, "LISA", "lisa-wideresnet", 0.04,
                                              metric="kb_reject_rate_given_correct"),
                    "pct1", f"behaviour/id/LISA/lisa-wideresnet.csv {src} eps=0.04"))
    for name, eps in (("ciLisaLogicClean", 0.0), ("ciLisaLogic", 0.04)):
        N.append(Number(name, ci(det, "LISA", "lisa-wideresnet", eps, detector="Logic-OOD",
                                 metric="auroc"), "pct1",
                        f"detection/id/LISA/lisa-wideresnet.csv {src} eps={eps} Logic-OOD"))

    # Rejection pinning: CE vs KL.
    hist = pd.read_csv(paths.TABLES / "score_hist.csv", keep_default_na=False)
    for name, arch in (("tailRatioWrn", "wideresnet"), ("tailRatioRn", "resnet-18")):
        h = hist[(hist["benchmark"] == "GTSRB") & (hist["arch"] == arch)
                 & (hist["attack"] == "concept_inconsistency") & (hist["pin"] == "ce")
                 & (hist["detector"] == "MSP") & (hist["subset"] == "all")]
        # The clean population is stored at epsilon 0, the attacked one at 0.02.
        frac = {pop: h[(h["population"] == pop) & (h["epsilon"] == eps)]["tail_frac"].unique()
                for pop, eps in (("clean", 0.0), ("attacked", 0.02))}
        for pop, v in frac.items():
            if len(v) != 1:
                raise MissingCell(f"score_hist {arch} {pop}: {len(v)} tail_frac values")
        N.append(Number(name, frac["clean"][0] / frac["attacked"][0], "times",
                        f"score_hist.csv GTSRB {arch} CI pin=ce MSP eps=0.02, "
                        "clean/attacked tail_frac"))

    gw = det[(det["benchmark"] == "GTSRB") & (det["arch"] == "wideresnet")
             & (det["attack"] == "concept_inconsistency") & (det["norm"] == "linf")
             & (det["loss_form"] == "product")
             & (det["metric"] == "auroc")]
    ce = [one(gw, {"pin": "ce", "epsilon": 0.04, "detector": d})
          for d in ("MLN-OOD", "Mahalanobis")]
    N.append(Number("ceFeatFloor", min(ce), "floorpct1",
                    "detection/id/GTSRB/wideresnet.csv CI pin=ce eps=0.04, "
                    "min(MLN-OOD, Mahalanobis) AUROC"))
    # Under KL, every other detector stays within 0.05 of clean at every stored
    # epsilon. The Ensemble averages the very heads the attack manipulates and is
    # NOT within 0.05; its worst AUROC under KL is a macro instead.
    kl = gw[gw["pin"] == "kl"]
    attacked = sorted(e for e in kl["epsilon"].unique() if e > 0)
    for d in sorted(set(kl["detector"]) - {"Logic-OOD", "Ensemble"}):
        clean = one(kl, {"epsilon": 0.0, "detector": d})
        drop = max(clean - one(kl, {"epsilon": e, "detector": d}) for e in attacked)
        claim(drop < 0.05, f"KL pinning: {d} drops {drop:.3f} >= 0.05")
    ens = {e: one(kl, {"epsilon": e, "detector": "Ensemble"}) for e in attacked}
    worst = min(ens, key=ens.get)
    N.append(Number("klEnsembleMin", ens[worst], "pct1",
                    "detection/id/GTSRB/wideresnet.csv CI pin=kl Ensemble AUROC, min over eps>0"))
    N.append(Number("klEnsembleMinEps", worst, "eps",
                    "epsilon at which klEnsembleMin occurs"))


def _same_attr_share() -> float:
    """Share of GTSRB WRN-40 label errors at PGD eps=0.02 whose predicted
    class has the true class's shape AND colour, i.e. errors the knowledge
    base cannot flag."""
    meta = pd.read_csv(paths.GTSRB_ROOT / "GTSRB" / "Meta.csv")
    attr = {int(r.ClassId): (int(r.ShapeId), int(r.ColorId)) for r in meta.itertuples()}
    c = tables.load("confusion", "id", "GTSRB", "wideresnet")
    c = c[(c["attack"] == "pgd") & (c["norm"] == "linf") & (c["epsilon"] == 0.02)
          & (c["metric"] == "count") & (c["pin"] == "")]
    t = c["true_class"].astype(int)
    p = c["pred_class"].astype(int)
    off = c[t != p]
    if off.empty:
        raise MissingCell("confusion pgd eps=0.02: no off-diagonal rows")
    same = off[[attr[a] == attr[b] for a, b in zip(off["true_class"].astype(int),
                                                     off["pred_class"].astype(int))]]
    return float(same["value"].sum() / off["value"].sum())


def _physical(N: list[Number]) -> None:
    t = paths.table_dir()
    v3 = pd.read_csv(t / "physical_v3_results.csv")
    b1 = pd.read_csv(t / "physical_batch1_detectors.csv")
    eff = pd.read_csv(t / "physical_batch1_effectiveness.csv")
    pairs = pd.read_csv(t / "physical_pair_significance.csv", keep_default_na=False)
    pairing = pd.read_csv(t / "physical_pairing.csv")
    hard = pd.read_csv(t / "physical_hard_outcomes.csv")

    # Physical effectiveness, RN-18-64 white-box.
    N.append(Number("physCleanAcc", v3_eff(v3, "Clean accuracy"), "pct1",
                    "physical_v3_results.csv Physical ResNet-18 Clean accuracy"))
    N.append(Number("physCleanKB", 1 - v3_eff(v3, "Logic-OOD hard FPR"), "pct1",
                    "physical_v3_results.csv 1 - Logic-OOD hard FPR"))
    N.append(Number("physGraphiteSuccess", v3_eff(v3, "Untargeted ASR"), "pct1",
                    "physical_v3_results.csv Untargeted ASR"))
    N.append(Number("physGraphiteKB", 1 - v3_eff(v3, "Logic-OOD hard TPR"), "pct1",
                    "physical_v3_results.csv 1 - Logic-OOD hard TPR"))
    N.append(Number("physTeKB", b1_eff(eff, "detection_evasion", "kb_consistent"), "pct1",
                    "physical_batch1_effectiveness.csv detection_evasion kb_consistent"))
    N.append(Number("physCiKB", b1_eff(eff, "concept_inconsistency", "kb_consistent"),
                    "pct1", "physical_batch1_effectiveness.csv concept_inconsistency kb_consistent"))
    N.append(Number("physCiAcc", b1_eff(eff, "concept_inconsistency", "accuracy"), "pct1",
                    "physical_batch1_effectiveness.csv concept_inconsistency accuracy"))

    # No correctly classified clean photograph is rejected.
    clean = hard[(hard["Arch"] == B1_ARCH["RN"]) & (hard["Set"] == "Clean")]
    claim(clean[clean["category"] == "reject_correct"]["n"].sum() == 0,
          "a correctly classified clean photograph is now rejected")

    # The NeSy-vs-baseline gaps and their paired-bootstrap p-values.
    for tag, src, arm in (("Graphite", "v3", ""), ("Ci", "b1", "concept_inconsistency")):
        for dtag, a, b in (("Logic", "Logic-OOD", "Ensemble"), ("Mln", "MLN-OOD", "Mahalanobis")):
            where = {"src": src, "arm": arm, "bb": "RN", "a": a, "b": b}
            s = f"physical_pair_significance.csv {src} {arm or 'graphite'} {a} - {b}"
            N.append(Number(f"phys{tag}{dtag}Gap", one(pairs, where, "diff"), "pts1", s))
            N.append(Number(f"phys{tag}{dtag}P", one(pairs, where, "p_value"), "p", s))
    # Each gap has an expected direction; fail if a re-run flips one.
    for tag, sign in (("GraphiteLogic", 1), ("GraphiteMln", 1), ("CiLogic", -1), ("CiMln", -1)):
        v = next(n.value for n in N if n.name == f"phys{tag}Gap")
        claim(v * sign > 0, f"phys{tag}Gap changed sign: {v:+.4f}")

    # Flag rates by pairing (pairing-flag.tex).
    for arm, atag in (("graphite", "Graphite"), ("detection_evasion", "Te")):
        for cond in ("Digital", "Physical"):
            for pt, ptag in (("same_shape_diff_color", "Color"),
                             ("different_attribute", "Both")):
                v = one(pairing, {"Arch": "resnet-18-64", "arm": arm, "Condition": cond,
                                  "pairing_type": pt, "Metric": "Flagged given success"},
                        "Value")
                N.append(Number(f"flag{atag}{cond}{ptag}", v, "pct1",
                                f"physical_pairing.csv {arm} {cond} {pt}"))

    # Transfer (transfer.tex): white-box RN vs transfer WRN.
    for bb, s in (("RN", "WB"), ("WRN", "TR")):
        N.append(Number(f"trGraphiteSuccess{s}", v3_eff(v3, "Untargeted ASR", bb), "pct1",
                        f"physical_v3_results.csv Untargeted ASR {V3_ARCH[bb]}"))
        for arm, atag in (("detection_evasion", "Te"), ("concept_inconsistency", "Ci")):
            N.append(Number(f"tr{atag}Success{s}", b1_eff(eff, arm, "success", bb), "pct1",
                            f"physical_batch1_effectiveness.csv {arm} success {B1_ARCH[bb]}"))
        N.append(Number(f"trTeAccept{s}", _hard_share(
            hard, B1_ARCH[bb], "Targeted Evasion", "accept_incorrect",
            ("accept_incorrect", "reject_incorrect")), "pct1",
            f"physical_hard_outcomes.csv Targeted Evasion accept|incorrect {B1_ARCH[bb]}"))
        N.append(Number(f"trCiReject{s}", _hard_share(
            hard, B1_ARCH[bb], "Concept Inconsistency", "reject_correct",
            ("accept_correct", "reject_correct")), "pct1",
            f"physical_hard_outcomes.csv Concept Inconsistency reject|correct {B1_ARCH[bb]}"))
        N.append(Number(f"trCiLogic{s}", one(b1, {"arm": "concept_inconsistency",
                                                  "Condition": "Physical",
                                                  "Arch": B1_ARCH[bb],
                                                  "Method": "Logic-OOD"}, "AUROC"), "pct1",
                        f"physical_batch1_detectors.csv concept_inconsistency Logic-OOD "
                        f"{B1_ARCH[bb]}"))


def _l2(N: list[Number]) -> None:
    """Assertions on the l2 ID attacks at eps = 1.0; writes no macro."""
    det = tables.load("detection", "id")
    eps = 1.0

    def au(arch, attack, d, bench="GTSRB"):
        w = {"benchmark": bench, "arch": arch, "attack": attack, "norm": "l2",
             "epsilon": eps, "detector": d, "metric": "auroc"}
        if attack == "concept_inconsistency":
            w |= {"pin": "kl", "loss_form": "product"}
        return one(det, w)

    # On both benchmarks:
    for bench, std, adv in (("GTSRB", "wideresnet", "wideresnet-adv"),
                            ("LISA", "lisa-wideresnet", "lisa-wideresnet-adv")):
        claim(abs(au(std, "targeted_evasion", "Logic-OOD", bench)
                  - au(std, "targeted_evasion", "Ensemble", bench)) < 5e-4,
              f"{bench} l2 TE: Logic-OOD no longer equals the Ensemble")
        claim(abs(au(std, "targeted_evasion", "MLN-OOD", bench)
                  - au(std, "targeted_evasion", "Mahalanobis", bench)) < 0.01,
              f"{bench} l2 TE: MLN-OOD more than a point from Mahalanobis")
        claim(au(std, "pgd", "Logic-OOD", bench) > au(std, "pgd", "Ensemble", bench)
              and au(std, "pgd", "MLN-OOD", bench) > au(std, "pgd", "Mahalanobis", bench),
              f"{bench} l2 PGD: a NeSy detector no longer beats its counterpart")
        claim(max(au(std, "pgd", d, bench) for d in ("MSP", "EBO", "GEN")) < 0.5,
              f"{bench} l2 PGD: a label-only detector is no longer below chance")
        # Concept Inconsistency on the adversarially trained backbone: the
        # largest drop from clean of any detector is Logic-OOD's.
        drops = {}
        for d in ("MSP", "EBO", "GEN", "Mahalanobis", "MLN-OOD", "Ensemble", "Logic-OOD"):
            w = {"benchmark": bench, "arch": adv, "attack": "concept_inconsistency",
                 "norm": "l2", "detector": d, "metric": "auroc", "pin": "kl",
                 "loss_form": "product"}
            drops[d] = one(det, w | {"epsilon": 0.0}) - one(det, w | {"epsilon": eps})
        claim(max(drops, key=drops.get) == "Logic-OOD",
              f"{bench} l2 CI (adv.): largest drop is {max(drops, key=drops.get)}")


def _supplementary(N: list[Number]) -> None:
    """Extra detectors, the KB ablation, concept errors, and cost."""
    import json
    src = paths.TABLES / "supplementary"

    # KD stays close to, and mostly below, Mahalanobis on every stored ID attack cell.
    kd = pd.read_csv(src / "kd.csv", keep_default_na=False)
    kd = kd[(kd["eval_type"] == "id") & (kd["metric"] == "auroc")]
    det = tables.load("detection", "id")
    keys = ["benchmark", "arch", "attack", "norm", "pin", "loss_form", "lam", "epsilon"]

    def norm(df):
        df = df.copy()
        for k in ("pin", "loss_form"):
            df[k] = df[k].fillna("").astype(str)
        df["lam"] = pd.to_numeric(df["lam"], errors="coerce").fillna(-1).astype(float)
        df["epsilon"] = df["epsilon"].astype(float).round(4)
        return df
    maha = norm(det[(det["detector"] == "Mahalanobis") & (det["metric"] == "auroc")])
    kd = norm(kd)
    m = kd.merge(maha, on=keys, suffixes=("_kd", "_maha"))
    m = m[m["epsilon"] > 0]
    if len(m) == 0 or len(m) != len(kd[kd["epsilon"] > 0]):
        raise MissingCell(f"KD/Mahalanobis join: {len(m)} of {len(kd[kd['epsilon'] > 0])}")
    gap = m["value_kd"] - m["value_maha"]
    claim(gap.median() < 0 and (gap > 0).mean() < 0.5,
          "KD no longer mostly below Mahalanobis on the stored ID attack cells")
    claim(gap.abs().median() < 0.1, "KD no longer close to Mahalanobis (median gap >= 10 pts)")

    # Feature Squeezing on the recorded rerun.
    fs = pd.read_csv(src / "feature_squeezing.csv")
    fs["epsilon"] = fs["epsilon"].round(4)

    def fsv(attack, eps, d="Feature Squeezing"):
        return one(fs, {"attack": attack, "epsilon": eps, "detector": d}, "auroc")
    claim(fsv("pgd", 0.005) > fsv("pgd", 0.02) > fsv("pgd", 0.04),
          "FS no longer degrades monotonically with the PGD budget")
    claim(fsv("pgd", 0.04) < 0.5, "FS no longer below random guessing under PGD at eps 0.04")
    ue = fs[(fs["attack"] == "untargeted_evasion") & (fs["epsilon"] == 0.02)]
    claim(ue.loc[ue["auroc"].idxmax(), "detector"] == "Feature Squeezing",
          "FS no longer the strongest detector against Untargeted Evasion")
    claim(fsv("concept_inconsistency", 0.02) > 0.9, "FS affected by Concept Inconsistency")
    # Max difference between the rerun and the stored run.
    rr = fs.dropna(subset=["auroc_stored_run"])
    N.append(Number("fsRerunMaxDiff", (rr["auroc"] - rr["auroc_stored_run"]).abs().max(),
                    "pts1", "supplementary/feature_squeezing.csv max |auroc - auroc_stored_run|"))

    # Concept errors: Logic-OOD's clean AUROC drops, MLN-OOD's barely moves.
    ab = pd.read_csv(src / "kb_ablation.csv")
    nz = ab[(ab["exp"] == "noise") & (ab["epsilon"] == 0.0)]

    def nmean(variant, d):
        sel = nz[(nz["variant"] == variant) & (nz["detector"] == d)]
        if len(sel) != 5:
            raise MissingCell(f"noise {variant} {d}: {len(sel)} rows")
        return float(sel["auroc"].mean())
    claim(nmean("shape-0.0", "Logic-OOD") - nmean("shape-0.1", "Logic-OOD") > 0.05,
          "Logic-OOD no longer drops by > 5 pts at 10% concept errors")
    claim(abs(nmean("shape-0.0", "MLN-OOD") - nmean("shape-0.1", "MLN-OOD")) < 0.02,
          "MLN-OOD moves by >= 2 pts at 10% concept errors")

    # KB ablation: MLN-OOD hardly changes across knowledge bases (PGD, eps 0.02).
    kb = ab[(ab["exp"] == "kb") & (ab["attack"] == "pgd") & (ab["epsilon"] == 0.02)]
    mln = kb[kb["detector"] == "MLN-OOD"].groupby("variant")["auroc"].mean()
    claim(mln.max() - mln.min() < 0.05, "MLN-OOD spread across knowledge bases >= 5 pts")

    # Clean detection: where KD and FS rank.
    from tools.make_tables import CLEAN_ARCH, MAIN_DETECTORS, _clean_auroc, _clean_frame
    cf = _clean_frame()
    for bench, std, adv in CLEAN_ARCH:
        ood = {d: _clean_auroc(cf, bench, adv, "ood", d) for d, _ in MAIN_DETECTORS}
        idv = {d: _clean_auroc(cf, bench, adv, "id", d) for d, _ in MAIN_DETECTORS}
        claim(max(ood, key=ood.get) == "KD",
              f"{bench} adv. clean OOD: best detector is {max(ood, key=ood.get)}, not KD")
        claim(idv["KD"] < min(idv[d] for d in ("MSP", "MLN-OOD", "Ensemble", "Logic-OOD")),
              f"{bench} adv. clean ID: KD no longer behind MSP and the NeSy detectors")
        for arch in (std, adv):
            o = {d: _clean_auroc(cf, bench, arch, "ood", d) for d, _ in MAIN_DETECTORS}
            claim(sorted(o, key=o.get).index("Feature Squeezing") <= 2,
                  f"{bench} {arch} clean OOD: FS no longer among the three weakest")

    # Cost.
    c = json.loads((src / "cost.json").read_text())
    r = c["reasoning"]
    N.append(Number("costKbUs", r["logic_check_us_per_img_cpu_as_implemented"], "dec0",
                    "supplementary/cost.json reasoning.logic_check_us_per_img_cpu_as_implemented"))
    N.append(Number("costMlnFitS", r["mln_fit_s_cpu"], "dec1",
                    "supplementary/cost.json reasoning.mln_fit_s_cpu"))


def numbers() -> list[Number]:
    N: list[Number] = []
    _digital(N)
    _l2(N)
    _physical(N)
    _supplementary(N)
    return N


def body() -> str:
    return render(numbers())
