"""Supplementary table bodies, from ``out/tables/supplementary/``.

Registered in ``tools/make_tables.py`` beside the other generated bodies, so
``python -m tools.make_tables --check`` reports them STALE the same way.

    feature_squeezing.csv   all detectors re-scored on the recorded rerun (GTSRB WRN-40)
                            -> adv-detectors.tex
    kb_ablation.csv         knowledge-base ablation (exp = kb) -> kb-ablation.tex
                            simulated concept errors (exp = noise) -> concept-noise.tex
    cost.json               compute cost on one A100 -> cost.tex
"""
from __future__ import annotations

import json

import pandas as pd

import paths
from tools.tex import MissingCell, apply_marks, grouped_head, header, mark, one, pct, tabular


def _src() -> "paths.Path":
    return paths.TABLES / "supplementary"


def _header(source: str) -> str:
    return header(f"% Source: out/tables/supplementary/{source}",
                  by="code/tools/supplementary_tables.py (via tools.make_tables)")


# ---------------------------------------------------------------- detectors
ADV_DETECTORS = (("MSP", "MSP"), ("Ensemble", "Ens."), ("Logic-OOD", "Logic"),
                 ("Mahalanobis", "Maha."), ("MLN-OOD", "MLN"), ("KD", "KD"),
                 ("Feature Squeezing", "FS"))
ADV_ROWS = (("pgd", "PGD"), ("targeted_evasion", "Targeted Evasion"),
            ("untargeted_evasion", "Untargeted Evasion"),
            ("concept_inconsistency", "Concept Inconsistency"))
ADV_EPS = (0.005, 0.02, 0.04)


def adv_detectors() -> str:
    df = pd.read_csv(_src() / "feature_squeezing.csv")
    df["epsilon"] = df["epsilon"].round(4)
    sig = pd.read_csv(_src() / "adv_detectors_significance.csv")
    sig["epsilon"] = sig["epsilon"].round(4)
    out = []
    for i, (attack, label) in enumerate(ADV_ROWS):
        if i:
            out.append(r"\midrule")
        for j, eps in enumerate(ADV_EPS):
            vals = {d: one(df, {"attack": attack, "epsilon": eps, "detector": d}, "auroc")
                    for d, _ in ADV_DETECTORS}
            row = sig[(sig.attack == attack) & (sig.epsilon == eps)]
            if len(row) != 1:
                raise MissingCell(f"adv_detectors_significance.csv: {attack} eps={eps}: "
                                  f"{len(row)} rows")
            first = rf"\multirow{{{len(ADV_EPS)}}}{{*}}{{{label}}}" if j == 0 else ""
            marks = apply_marks(row.iloc[0], vals, 1, "adv_detectors_significance.csv",
                                "supplementary.adv_detectors_significance")
            out.append(" & ".join([first, f"{eps:g}"]
                                  + [mark(pct(v), marks.get(d)) for d, v in vals.items()])
                       + r" \\")
    head = [" & ".join(["Attack", r"$\epsilon$"] + [h for _, h in ADV_DETECTORS]) + r" \\"]
    return _header("feature_squeezing.csv (metric: AUROC, column auroc); marks: "
                   "adv_detectors_significance.csv") + tabular(
        "l" + "c" * (1 + len(ADV_DETECTORS)), head, out, "2.5pt")


# ---------------------------------------------------------------- KB ablation
KB_VARIANTS = (("full", "All rules"), ("shape-only", "Shape rules only"),
               ("color-only", "Color rules only"), ("drop-0.25", r"Rules for 75\,\% of classes"),
               ("drop-0.5", r"Rules for 50\,\% of classes"),
               ("drop-0.75", r"Rules for 25\,\% of classes"))
KB_EPS = 0.02


def _kb_mean(kb: pd.DataFrame, attack: str, variant: str, detector: str, col: str) -> float:
    sel = kb[(kb["attack"] == attack) & (kb["variant"] == variant)
             & (kb["detector"] == detector) & (kb["epsilon"].round(4) == KB_EPS)]
    n_expected = 5 if variant.startswith("drop-") else 1
    if len(sel) != n_expected:
        raise MissingCell(f"kb {attack} {variant} {detector}: {len(sel)} rows, want {n_expected}")
    return float(sel[col].mean())


def kb_ablation() -> str:
    d = pd.read_csv(_src() / "kb_ablation.csv")
    kb = d[d["exp"] == "kb"]
    out = []
    for variant, label in KB_VARIANTS:
        cells = [_kb_mean(kb, "pgd", variant, det, "auroc")
                 for det in ("Ensemble", "Logic-OOD", "MLN-OOD")]
        cells += [_kb_mean(kb, "concept_inconsistency", variant, det, "auroc")
                  for det in ("Logic-OOD", "MLN-OOD")]
        cells.append(_kb_mean(kb, "concept_inconsistency", variant, "Logic-OOD", "reject_correct"))
        out.append(" & ".join([label] + [pct(v) for v in cells]) + r" \\")
        if variant == "color-only":
            out.append(r"\midrule")
    head = grouped_head(["PGD", "Concept Inconsistency"], 3, 1, sep="") + [
        r"Knowledge base & Ens. & Logic & MLN & Logic & MLN & Rej. \\"]
    return _header("kb_ablation.csv (exp = kb, epsilon = 0.02; drop-k: mean over 5 seeds)") \
        + tabular("lcccccc", head, out, "3pt")


# ---------------------------------------------------------------- concept noise
NOISE_P = (0.0, 0.01, 0.02, 0.05, 0.1)


def _noise_mean(nz: pd.DataFrame, eps: float, which: str, p: float, det: str, col: str) -> float:
    sel = nz[(nz["epsilon"].round(4) == eps) & (nz["variant"] == f"{which}-{p}")
             & (nz["detector"] == det)]
    if len(sel) != 5:
        raise MissingCell(f"noise {eps} {which}-{p} {det}: {len(sel)} rows, want 5")
    return float(sel[col].mean())


def concept_noise() -> str:
    d = pd.read_csv(_src() / "kb_ablation.csv")
    nz = d[d["exp"] == "noise"]
    out = []
    for p in NOISE_P:
        cells = []
        for which in ("shape", "both"):
            cells.append(_noise_mean(nz, 0.0, which, p, "Logic-OOD", "reject_correct"))
            cells += [_noise_mean(nz, 0.0, which, p, det, "auroc")
                      for det in ("Logic-OOD", "MLN-OOD")]
        out.append(" & ".join([f"{100 * p:g}\\,\\%"] + [pct(v) for v in cells]) + r" \\")
    head = grouped_head(["Shape errors", "Shape and color errors"], 3, 1, sep="") + [
        r"Error rate & Rej. & Logic & MLN & Rej. & Logic & MLN \\"]
    return _header("kb_ablation.csv (exp = noise, clean inputs, mean over 5 seeds)") \
        + tabular("lcccccc", head, out, "3pt")


# ---------------------------------------------------------------- cost
def cost() -> str:
    c = json.loads((_src() / "cost.json").read_text())
    w, r = c["wrn40-2@32"], c["resnet18@64"]
    rows = [
        ("Parameters (M)", lambda a: f"{a['params_M']:.1f}"),
        (r"Training, 10 ep.\ (min)", lambda a: f"{a['train_std_10ep_min_per_predictor']:.1f}"),
        (r"Adv.\ training, 50 ep.\ (min)", lambda a: f"{a['train_adv_50ep_min_per_predictor']:.0f}"),
        (r"Throughput, 1 net (k\,img/s)", lambda a: f"{a['infer_bs512_img_s_1net'] / 1e3:.1f}"),
        (r"Throughput, 3 nets (k\,img/s)", lambda a: f"{a['infer_bs512_img_s_3nets'] / 1e3:.1f}"),
        (r"Latency, 1 net (ms)", lambda a: f"{a['infer_bs1_ms_1net']:.1f}"),
        (r"Latency, 3 nets (ms)", lambda a: f"{a['infer_bs1_ms_3nets']:.1f}"),
    ]
    body = [f"{label} & {f(w)} & {f(r)} \\\\" for label, f in rows]
    return _header(f"cost.json ({c['gpu']}, torch {c['torch']})") + tabular(
        "lcc", [r" & WideResNet-40 & ResNet-18 \\"], body)


def bodies() -> dict[str, str]:
    return {"adv-detectors.tex": adv_detectors(), "kb-ablation.tex": kb_ablation(),
            "concept-noise.tex": concept_noise(), "cost.tex": cost()}
