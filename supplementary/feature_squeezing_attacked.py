"""Score every detector, Feature Squeezing included, on the recorded attack rerun.

Input: the directory supplementary.feature_squeezing_record writes for the matrix of
supplementary.feature_squeezing_matrix, one cell per file triple
``<benchmark>_<arch>_<Attack>_<tag>_{logits,features,feature_squeezing}.pt``.

FS needs the adversarial images, which the stored attacks do not keep, so the attacks are
re-run. Every detector is scored on the rerun, so FS is compared with the others on the
same inputs; the stored relation is not touched. Targets follow the detection relation
(eval/metrics_detection.py): ID cells separate correctly classified from misclassified
attacked inputs; OOD cells put the attacked OOD inputs and the clean ID errors against the
clean, correctly classified ID inputs, whose clean population is this rerun's own PGD
l_inf epsilon-0 ID cell.

Writes ``out/tables/supplementary/feature_squeezing_attacked.csv`` in the long format of
``kd.csv`` plus a ``detector`` column.

Usage:  python -m supplementary.feature_squeezing_attacked <dir>
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd
import torch
from pytorch_ood.metrics import OODMetrics

import paths
from eval_core import detectors, profiles
from supplementary import kd as K

FOLDERS = {"PGD", "Auto", "L2PGD", "TargetedEvasion", "UntargetedEvasion", "ConceptInconsistency"}


def parse(stem: str):
    """<bench>_<arch>_<Attack>_<ds>_<rest> -> (profile, arch, AttackSpec, ds)."""
    base = os.path.basename(stem)
    bench, rest = base.split("_", 1)
    for folder in FOLDERS:
        key = f"_{folder}_"
        if key in rest:
            arch_dir, tag = rest.split(key, 1)
            break
    else:
        raise ValueError(f"no attack folder in {base}")
    ds, _, suffix = tag.partition("_")
    fname = f"{ds}_label_attacked_logits" + (f"_{suffix}" if suffix else "") + ".pt"
    profile = profiles.PROFILES[bench.lower()]
    arch = ("lisa-" if bench == "lisa" else "") + arch_dir
    cands = [s for s in profiles._STANDARD + profiles._DETECTOR_AWARE
             if s.folder == folder and s.fname.format(ds=ds) == fname]
    spec = cands[0] if cands else profiles._parse_false_alarm(fname)
    if spec is None:
        raise ValueError(f"cannot map {base} to an attack spec")
    return profile, arch, spec, ds


def load(stem: str, profile, eps: float):
    data = torch.load(stem + "_logits.pt", map_location="cpu", weights_only=False)
    feats = torch.load(stem + "_features.pt", map_location="cpu", weights_only=False)
    fs = torch.load(stem + "_feature_squeezing.pt", map_location="cpu", weights_only=False)
    lg = profiles.head_logits(profile, data, eps)
    return lg, profiles.stack(feats, eps, "label"), fs[eps]


def scores(profile, arch, lg, ft, fs) -> dict[str, torch.Tensor]:
    sc = {k: v.detach().float() for k, v in detectors.id_scores(profile, arch, lg, ft).items()}
    bank, sigma = K.bank_for(arch)
    sc["KD"] = K.score(ft, lg, bank, sigma)
    sc["Feature Squeezing"] = fs.float()
    return sc


def _metrics(s: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    return detectors.named_metrics(OODMetrics().update(s, target))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    args = ap.parse_args(argv)
    stems = sorted(p[: -len("_feature_squeezing.pt")]
                   for p in glob.glob(os.path.join(args.src, "*_feature_squeezing.pt")))
    cells = [(s, *parse(s)) for s in stems]
    rows, clean = [], {}
    # clean ID population per backbone: the rerun's PGD l_inf ID cell at epsilon 0
    for stem, profile, arch, spec, ds in cells:
        if spec.folder == "PGD" and ds == profile.benchmark:
            lg, ft, fs = load(stem, profile, 0.0)
            tgt = torch.where(lg["Label"].argmax(1) == profile.ground_truth["Label"], 1, -1)
            clean[arch] = (scores(profile, arch, lg, ft, fs), tgt)
    for stem, profile, arch, spec, ds in cells:
        data = torch.load(stem + "_logits.pt", map_location="cpu", weights_only=False)
        is_id = ds == profile.benchmark
        if not is_id and arch not in clean:
            print(f"skip {os.path.basename(stem)}: no clean ID cell for {arch} yet")
            continue
        base = dict(benchmark=profile.benchmark, arch=arch, attack=spec.attack, norm=spec.norm,
                    pin=spec.pin, loss_form=spec.loss_form, lam=spec.lam,
                    eval_type="id" if is_id else "ood", ood_dataset="" if is_id else ds)
        for eps in profiles.epsilons(data):
            lg, ft, fs = load(stem, profile, eps)
            sc = scores(profile, arch, lg, ft, fs)
            if is_id:
                target = torch.where(lg["Label"].argmax(1) == profile.ground_truth["Label"], 1, -1)
                if (target == 1).all() or (target == -1).all():
                    continue
            for det, s in sc.items():
                if is_id:
                    met = _metrics(s, target)
                else:
                    cs, ct = clean[arch]
                    met = _metrics(torch.cat([s, cs[det]]),
                                   torch.cat([-torch.ones(len(s), dtype=torch.long), ct]))
                for k, v in met.items():
                    rows.append(base | dict(epsilon=eps, detector=det, metric=k, value=v))
        print(f"{os.path.basename(stem)}: {len(rows)} rows so far", flush=True)
    out = paths.supplementary_dir() / "feature_squeezing_attacked.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
