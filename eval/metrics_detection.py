"""Detection relation: how well each detector separates the cases it should.

    --eval-type id    attacked in-distribution, correct vs misclassified
    --eval-type ood   attacked OOD + misclassified clean in-distribution,
                      against correctly classified clean in-distribution

Both eval types compute the same task -- error detection -- and differ only in
what supplies the positive class. Scoring attacked OOD against the *whole*
clean ID split would be ID-vs-OOD detection instead. See
eval_core/detectors.ood_metrics.

The heaviest relation: it reads logits *and* features and needs a calibration
per backbone. That is why it is its own script -- accuracy and behaviour have no
business being slowed down, or put at risk, by a missing calibration file.

The parameterised ConceptInconsistency family is covered too: its runs are
*discovered* from the filenames on disk (Profile.false_alarm_specs) rather than
enumerated, so the table records every run that exists.
"""

from __future__ import annotations

import sys

from tqdm.auto import tqdm

from eval_core import cli, detectors, profiles, tables

RELATION = "detection"


def _id_rows(profile, arch, spec, data, path, source, producer, desc):
    """ID rows for one already-loaded {epsilon: {head: ...}} mapping."""
    rows: list[dict[str, object]] = []
    eps_grid = profiles.epsilons(data)
    fdata = profiles.load_features(path)

    def emit(epsilon, got, n):
        for det, metrics in got.items():
            for metric, value in metrics.items():
                rows.append({**profiles.cell("id", profile, arch, spec, epsilon),
                             "ood_dataset": "", "detector": det, "metric": metric,
                             "value": value, "n": n, "source": source, "producer": producer})

    # The operating point is fixed at epsilon 0 and held across the grid --
    # see detectors.operating_point for why.
    op = None
    if 0.0 in eps_grid:
        op = detectors.operating_point(profile, arch, profiles.head_logits(profile, data, 0.0))
    for epsilon in tqdm(eps_grid, desc=desc, leave=False):
        logits = profiles.head_logits(profile, data, epsilon)
        feats = profiles.features_at(fdata, epsilon)
        emit(epsilon, detectors.id_metrics(profile, arch, logits, feats),
             detectors.n_samples(logits))
        if op is not None:
            correct, thr = op
            emit(epsilon, detectors.operating_metrics(profile, arch, logits, correct, thr),
                 int(correct.sum()))
    return rows


def compute_id(profile, arch: str, producer: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in profile.all_specs(arch):
        path = profile.logits_path(arch, spec)
        data = profiles.load_logits(path)
        if data is None:
            continue
        rows += _id_rows(profile, arch, spec, data, path, tables.rel_source(path),
                         producer, f"id {arch} {spec.attack}/{spec.norm}")

    return rows


def compute_ood(profile, arch: str, producer: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    # Clean in-distribution supplies the negative class (its correct half) and
    # part of the positive class (its errors) throughout, and is attack-invariant
    # at epsilon 0.
    clean_path = profile.logits_path(arch, profile.clean_spec)
    clean_data = profiles.load_logits(clean_path)
    if clean_data is None:
        print(f"  [skip] {arch}: no clean ID reference, OOD rows impossible")
        return rows
    id_logits = profiles.head_logits(profile, clean_data, 0.0)
    id_feats = profiles.features_at(profiles.load_features(clean_path), 0.0)
    # Which clean ID samples the model gets right. These are the ONLY negatives;
    # the rest of the split joins the attacked OOD inputs on the positive side.
    # See detectors.ood_metrics for why.
    id_correct = id_logits["Label"].max(dim=1).indices == profile.ground_truth["Label"]
    print(f"  [{arch}] clean-correct ID {int(id_correct.sum())}/{id_correct.numel()} "
          f"= the negative class; the other "
          f"{int((~id_correct).sum())} join attacked OOD as positives")

    for spec in profile.all_specs(arch):
        for ds in profile.ood_datasets:
            path = profile.logits_path(arch, spec, dataset=ds)
            data = profiles.load_logits(path, quiet=True)
            if data is None:
                continue
            source = tables.rel_source(path)
            fdata = profiles.load_features(path)
            for epsilon in tqdm(profiles.epsilons(data),
                                desc=f"ood {arch} {spec.attack}/{spec.norm} {ds}",
                                leave=False):
                ood_logits = profiles.head_logits(profile, data, epsilon)
                ood_feats = profiles.features_at(fdata, epsilon)
                n = detectors.n_samples(ood_logits) + detectors.n_samples(id_logits)
                got = detectors.ood_metrics(profile, arch, ood_logits, ood_feats,
                                            id_logits, id_feats, id_correct)
                for det, metrics in got.items():
                    for metric, value in metrics.items():
                        rows.append({**profiles.cell("ood", profile, arch, spec, epsilon),
                                     "ood_dataset": ds, "detector": det, "metric": metric,
                                     "value": value, "n": n, "source": source,
                                     "producer": producer})
    return rows


def compute(profile, arch: str, producer: str, eval_type: str) -> list[dict[str, object]]:
    return (compute_id if eval_type == "id" else compute_ood)(profile, arch, producer)


def main(argv: list[str] | None = None) -> int:
    return cli.run("eval.metrics_detection", RELATION, compute, argv,
                   eval_types=("id", "ood"))


if __name__ == "__main__":
    sys.exit(main())
