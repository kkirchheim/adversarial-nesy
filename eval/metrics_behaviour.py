"""Behaviour relation: rates describing the model under attack, or the attack.

No subject. These numbers are not a detector's and not a head's -- they say
what the attack did to the model's output, on the full test split:

    prediction_kept      fraction still predicting what the eps=0 pass
                         predicted. STABILITY, NOT CORRECTNESS: a model can
                         keep 100 % of its predictions while being wrong
                         about all of them.
    success_rate         fraction whose prediction CHANGED. Stored rather than
                         derived as 1 - prediction_kept: the means are computed
                         in float32, so flipping a stored value in float64
                         drifts by ~3e-8 -- enough to move a figure's bytes. A
                         plotting layer that does arithmetic on stored values
                         reintroduces exactly the drift the tables exist to
                         remove. Note also that the sign convention is not
                         universal: for the ConceptInconsistency family a *preserved*
                         prediction is the attack succeeding, so this metric is
                         only written where changing the label is the goal.
    kb_consistent_rate   fraction whose predicted concept tuple satisfies the
                         knowledge base.
    kb_* cross-tab       the four joint rates of (KB accepts / rejects) x
                         (prediction correct / incorrect), plus the two
                         conditional rates: rejections among the errors (what
                         the KB catches) and among the correct predictions (what
                         it costs). The four joint rates sum to 1 by
                         construction, which is what makes them stackable.

These are rates, not detector scores, which is why they form their own relation
rather than sitting in a detector-shaped table.

With `--eval-type ood` the same rates are computed on each OOD set instead of
on the benchmark's own test split. Two of the metrics do not survive that move
and are not written: the accept/reject x correct/incorrect cross-tab needs
ground-truth labels, and OOD inputs have none. `kb_consistent_rate`,
`prediction_kept` and `success_rate` are all label-free and do carry over.

Reads logits only, and never a calibration or a feature tensor.
"""

from __future__ import annotations

import sys

import torch

from eval_core import cli, profiles, tables

RELATION = "behaviour"


def _rates(profile: profiles.Profile, arch: str, spec: profiles.AttackSpec,
           data: dict, path: str, producer: str, eval_type: str,
           ood_dataset: str = "") -> list[dict[str, object]]:
    source = tables.rel_source(path)
    gt = profile.ground_truth["Label"] if eval_type == "id" else None
    clean_pred: torch.Tensor | None = None
    clean_correct: torch.Tensor | None = None
    rows: list[dict[str, object]] = []

    for epsilon in profiles.epsilons(data):
        logits = profiles.head_logits(profile, data, epsilon)
        pred = logits["Label"].max(dim=1).indices
        if clean_pred is None:          # the grid starts at 0.0, the clean pass
            clean_pred = pred
            if gt is not None:
                clean_correct = pred == gt
        consistent = profile.logic_ood.consistent_logits(profiles.lower_heads(logits))
        n = int(pred.numel())

        measured = [
            ("prediction_kept", (pred == clean_pred).float().mean().item()),
            ("kb_consistent_rate", consistent.float().mean().item()),
        ]
        if spec.attack != "concept_inconsistency":
            measured.append(
                ("success_rate", (pred != clean_pred).float().mean().item()))

        if clean_correct is not None and clean_correct.any():
            # False-alarm rate: KB rejections among inputs correct on the clean pass.
            measured.append(("kb_reject_rate_clean_correct",
                             1.0 - consistent[clean_correct].float().mean().item()))

        if gt is not None:
            correct = pred == gt
            n_wrong = (~correct).float().sum().item()
            n_right = correct.float().sum().item()
            measured += [
                ("kb_accept_correct", (consistent & correct).float().mean().item()),
                ("kb_accept_incorrect", (consistent & ~correct).float().mean().item()),
                ("kb_reject_correct", (~consistent & correct).float().mean().item()),
                ("kb_reject_incorrect", (~consistent & ~correct).float().mean().item()),
                # Guarded denominators: at epsilon 0 on a strong backbone the
                # error set can be tiny. 1e-12 matches figures/bars.py's guard.
                ("kb_reject_rate_given_incorrect",
                 (~consistent & ~correct).float().sum().item() / max(1e-12, n_wrong)),
                ("kb_reject_rate_given_correct",
                 (~consistent & correct).float().sum().item() / max(1e-12, n_right)),
            ]

        for metric, value in measured:
            rows.append({
                **profiles.cell(eval_type, profile, arch, spec, epsilon),
                "ood_dataset": ood_dataset,
                "metric": metric, "value": value, "n": n,
                "source": source, "producer": producer,
            })
    return rows


def compute(profile: profiles.Profile, arch: str, producer: str,
            eval_type: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in profile.all_specs(arch):
        datasets = [""] if eval_type == "id" else list(profile.ood_datasets)
        for ds in datasets:
            path = profile.logits_path(arch, spec, dataset=ds or None)
            data = profiles.load_logits(path, quiet=bool(ds))
            if data is None:
                continue
            rows += _rates(profile, arch, spec, data, path, producer,
                           eval_type, ood_dataset=ds)
    return rows


def main(argv: list[str] | None = None) -> int:
    return cli.run("eval.metrics_behaviour", RELATION, compute, argv,
                   eval_types=("id", "ood"))


if __name__ == "__main__":
    sys.exit(main())
