"""Accuracy relation: per-head classification accuracy under each attack.

The cheapest of the four relations, and deliberately the most isolated: this
script never opens a calibration file, never builds an MLN and never reads a
feature tensor, so it cannot be wrong for any of the reasons detection can.
Reads logits only: features are most of the bytes and accuracy needs none of
them.
"""

from __future__ import annotations

import sys

from eval_core import cli, profiles, tables

RELATION = "accuracy"


def _rows(profile: profiles.Profile, arch: str, spec: profiles.AttackSpec,
          data: dict, path: str, producer: str) -> list[dict[str, object]]:
    gt = profile.ground_truth
    source = tables.rel_source(path)
    out: list[dict[str, object]] = []
    for epsilon in profiles.epsilons(data):
        logits = profiles.head_logits(profile, data, epsilon)
        for head, lg in logits.items():
            correct = lg.max(dim=1).indices == gt[head]
            out.append({
                **profiles.cell("id", profile, arch, spec, epsilon), "head": head,
                "metric": "accuracy",
                "value": correct.float().mean().item(),
                "n": int(correct.numel()),
                "source": source, "producer": producer,
            })
    return out


def compute(profile: profiles.Profile, arch: str, producer: str,
            eval_type: str = "id") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in profile.all_specs(arch):
        path = profile.logits_path(arch, spec)
        data = profiles.load_logits(path)
        if data is not None:
            rows += _rows(profile, arch, spec, data, path, producer)
    return rows


def main(argv: list[str] | None = None) -> int:
    return cli.run("eval.metrics_accuracy", RELATION, compute, argv)


if __name__ == "__main__":
    sys.exit(main())
