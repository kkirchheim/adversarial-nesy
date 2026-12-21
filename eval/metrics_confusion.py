"""Confusion relation: the (true class, predicted class) cross-tab under attack.

Two outputs, deliberately of different shapes:

**Fact table** -- `out/tables/confusion/id/<BENCH>/<arch>.csv`, one row per
non-zero cell, `metric=count`. Only non-zero cells are written: a 43x43 matrix
over ~12,600 samples is overwhelmingly zeros, and storing them would multiply
the table tenfold to say nothing. `n` carries the cell's population, so a count
reads as a rate without joining anything.

**Dimension table** -- `out/tables/confusion/kb_<BENCH>.csv`, written once per
benchmark. It holds the class names and, per (true, pred) pair, whether the
knowledge base accepts the *predicted* label paired with the *true* class's
shape and colour. That is a property of the KB alone: no logits, no arch, no
epsilon. Writing it per (arch, attack, epsilon) cell would imply a dependence
that does not exist, and would repeat 1,849 constant rows for every cell.

The figure needs both, and `figures/` may open neither a dataset nor a detector,
which is why the class names live here rather than being looked up at draw time.
"""

from __future__ import annotations

import csv
import sys

import torch
from tqdm.auto import tqdm

import paths
from eval_core import cli, profiles, tables

RELATION = "confusion"


def compute(profile: profiles.Profile, arch: str, producer: str,
            eval_type: str = "id") -> list[dict[str, object]]:
    gt = profile.ground_truth["Label"]
    rows: list[dict[str, object]] = []
    for spec in profile.all_specs(arch):
        path = profile.logits_path(arch, spec)
        data = profiles.load_logits(path)
        if data is None:
            continue
        source = tables.rel_source(path)
        for epsilon in tqdm(profiles.epsilons(data),
                            desc=f"{arch} {spec.attack}/{spec.norm}", leave=False):
            pred = profiles.head_logits(profile, data, epsilon)["Label"].max(dim=1).indices
            n = int(pred.numel())
            pairs, counts = torch.unique(
                torch.stack([gt, pred], dim=1), dim=0, return_counts=True)
            for (t, p), c in zip(pairs.tolist(), counts.tolist()):
                rows.append({
                    **profiles.cell("id", profile, arch, spec, epsilon),
                    "true_class": int(t), "pred_class": int(p),
                    "metric": "count", "value": float(c), "n": n,
                    "source": source, "producer": producer,
                })
    return rows


def write_kb_dimension(profile: profiles.Profile, producer: str) -> str:
    """Class names + the static KB verdict for every (true, pred) pair."""
    data = profile._dataset
    detector = profile.logic_ood
    # GTSRB exposes `class_to_name`; LISA exposes `classes` instead.
    names = (data.class_to_name if hasattr(data, "class_to_name")
             else dict(enumerate(data.classes)))
    n_cls = len(names)
    n_shape = 1 + max(data.class_to_shape.values())
    has_color = "Color" in profile.heads
    n_color = 1 + max(data.class_to_color.values()) if has_color else 0

    out = paths.TABLES / RELATION / f"kb_{profile.benchmark}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["benchmark", "true_class", "true_name", "pred_class",
                    "pred_name", "kb_consistent_pair", "producer"])
        for t in range(n_cls):
            # One-hot the TRUE class's shape and colour, then ask the KB about
            # every candidate predicted label at once (row p = label p). This is
            # the question the figure's cell colouring asks: would the KB have
            # caught this confusion?
            heads = {"label": torch.eye(n_cls)}
            heads["shape"] = torch.zeros(n_cls, n_shape)
            heads["shape"][:, data.class_to_shape[t]] = 1.0
            if has_color:
                heads["color"] = torch.zeros(n_cls, n_color)
                heads["color"][:, data.class_to_color[t]] = 1.0
            ok = detector.consistent_logits(heads)
            for p in range(n_cls):
                w.writerow([profile.benchmark, t, names[t], p,
                            names[p], int(ok[p]), producer])
    return str(out)


def _write_kb(profile: profiles.Profile, args: cli.Args) -> None:
    dim = write_kb_dimension(profile, f"python -m eval.metrics_confusion "
                                      f"--benchmark {args.benchmark}")
    print(f"[confusion/kb] -> {tables.rel_source(dim)}")


def main(argv: list[str] | None = None) -> int:
    return cli.run("eval.metrics_confusion", RELATION, compute, argv, before=_write_kb)


if __name__ == "__main__":
    sys.exit(main())
