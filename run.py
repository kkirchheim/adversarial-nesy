#!/usr/bin/env python3
"""Run the evaluation and figure pipeline.

Usage:
    python run.py all                       # every stage, in dependency order
    python run.py tables figures            # selected stages
    python run.py figures --only bars       # one module within a stage
    python run.py all --dry-run             # list what would run

Environment: ``conda run -n adv-nesy python run.py ...``

One kind of step
----------------
Every stage is a list of dotted package modules, imported by name and
parameterised by argv.

Stages: ``tables`` (metrics scripts, one CSV partition per run), ``figures``
(plotting modules that read ``out/tables/``) and ``physical`` (photograph
evaluation, whose CSVs the physical tables and figures read).

Data layout:

* The ``tables`` and ``figures`` stages never run a model -- they replay cached
  logits from ``data/logits/`` on the CPU, so they are deterministic and need
  no GPU.
* The ``physical`` stage runs models on photographs, so it is GPU-dependent.
  Its CSVs have reproduced byte-identically across re-runs because
  ``eval_v3_photos`` reads its stored tensors rather than recomputing them;
  treat that as measured, not guaranteed.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
import traceback
from dataclasses import dataclass

import paths


@dataclass(frozen=True)
class Step:
    """One module invocation.

    ``argv`` is handed to ``main(argv)`` directly rather than assigned to
    ``sys.argv``: every ``eval/metrics_*.py`` takes ``main(argv=None)`` for
    exactly this reason. A runner that mutates ``sys.argv`` makes a module's
    argument parser read the *stage names* as its own arguments.

    An empty ``argv`` is still passed as ``[]``, never omitted: ``main(None)``
    would make argparse fall back to ``sys.argv[1:]``, i.e. the stage names.
    """
    module: str                         # dotted, e.g. "eval.metrics_detection"
    argv: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """A name unique across a stage, and close to what you would type."""
        return " ".join((self.module, *self.argv))


def _metrics_steps() -> tuple[Step, ...]:
    """The four relations across both benchmarks -- 12 partition-writing runs.

    ``--all`` means every arch of the benchmark, so one step writes one
    relation's partitions for one (benchmark, eval_type). ``accuracy`` and
    ``confusion`` have a single eval_type and take no ``--eval-type``.
    """
    steps: list[Step] = []
    for benchmark in ("gtsrb", "lisa"):
        base = ("--benchmark", benchmark, "--all")
        steps.append(Step("eval.metrics_accuracy", base))
        steps.append(Step("eval.metrics_confusion", base))
        for eval_type in ("id", "ood"):
            for relation in ("detection", "behaviour"):
                steps.append(Step(f"eval.metrics_{relation}",
                                  base + ("--eval-type", eval_type)))
    # Standalone, and outside the loop deliberately: it writes one CSV rather
    # than a relation's partitions, is GTSRB-only, and takes no --benchmark.
    # See its docstring for why a histogram bin is not a relation row.
    steps.append(Step("eval.metrics_score_hist", ()))
    # Supplementary analyses (KD detector, knowledge-base ablation and concept
    # errors). They write out/tables/supplementary/, outside the relations. The
    # Feature Squeezing rerun and the cost benchmark need a GPU and are not
    # steps; their outputs are tracked (see supplementary/__init__.py).
    steps.append(Step("supplementary.kd", ()))
    steps.append(Step("supplementary.kb_ablation", ()))
    # Significance marks for the clean-detection and adversarial-detector tables
    # (eval_core/significance.py). Last: clean_significance asserts its point
    # AUROCs against the detection relation written above, and
    # adv_detectors_significance against feature_squeezing.csv. Both need the
    # per-sample features (Mahalanobis, KD, MLN-OOD), which ship separately.
    steps.append(Step("eval.clean_significance", ()))
    steps.append(Step("supplementary.adv_detectors_significance", ()))
    return tuple(steps)


# The figures. Every module here reads out/tables/ and opens no
# logits file -- that split is the point, and a figure needing a number no
# table holds is a new metrics script, not a computation in the plotting layer.
# `style.py` is the shared theme library, not a script, and deliberately has no
# __main__ guard. `physical_outcomes` reads a CSV the `physical` stage writes.
#
# A module appears once per argv it is run with: a step is "module + argv",
# and `run.py figures` has to reproduce every figure, not the last one
# invoked. `id_attacks` defaults to the two-row WideResNet AUROC figure; its
# extra steps are the two operating-point metrics and the GTSRB ResNet-18 row (there is no LISA
# ResNet-18 arm). `figures.bars` needs no extra step -- it already emits
# gtsrb/resnet-18-bars-row.pdf.
_FIGURE_STEPS: tuple[Step, ...] = (
    Step("figures.id_attacks"),
    Step("figures.ood_attacks"),
    Step("figures.ood_datasets"),
    Step("figures.accuracy"),
    Step("figures.bars"),
    Step("figures.confusion"),
    Step("figures.rejection_pinning"),
    Step("figures.score_hist"),
    Step("figures.physical_outcomes"),
    Step("figures.id_attacks", ("--metric", "fpr95tpr", "--norm", "linf")),
    Step("figures.id_attacks", ("--metric", "aupr_in", "--norm", "linf")),
    Step("figures.id_attacks", ("--arch", "resnet-18")),
)


STAGES: dict[str, tuple[Step, ...]] = {
    # eval_batch1_photos writes physical_batch1_{detectors,effectiveness}.csv.
    # export_examples writes the per-photograph concept predictions.
    # compute_significance is the paired bootstrap (eval_core/significance.py)
    # behind the physical-results marks
    # (tools/make_tables.py::physical_detection); it reads
    # physical_v3_results.csv and physical_batch1_detectors.csv, so it must run
    # after eval_v3_photos and eval_batch1_photos.
    "physical": (
        Step("physical.eval.eval_v3_photos"),
        Step("physical.eval.eval_batch1_photos"),
        Step("physical.eval.export_examples"),
        Step("physical.eval.bootstrap_compare"),
        Step("physical.eval.compute_significance"),
    ),
    "tables": _metrics_steps(),
    "figures": _FIGURE_STEPS,
}

# Dependency order for `all`. `physical` precedes `figures` because
# figures/physical_outcomes.py reads out/tables/physical_hard_outcomes.csv,
# and `tables` precedes `figures` because every figure module reads a relation.
ALL_ORDER = ["physical", "tables", "figures"]


def run_steps(steps: tuple[Step, ...], dry_run: bool) -> list[tuple[str, str]]:
    """Run steps in order, reporting each, and keep going past a failure.

    Results are a list of pairs, not a dict keyed on the label, so two steps
    with the same label cannot collapse into one summary line.
    """
    results: list[tuple[str, str]] = []

    for step in steps:
        label = step.label
        if dry_run:
            print(f"  would run  {label}")
            results.append((label, "DRY-RUN"))
            continue

        print(f"\n{'=' * 60}\n  {label}\n{'=' * 60}")
        t0 = time.time()
        try:
            module = importlib.import_module(step.module)
            module.main(list(step.argv))
            results.append((label, "OK"))
        # SystemExit is caught alongside Exception because it is a BaseException
        # and would otherwise escape this handler and abort the entire run (a
        # stray `sys.exit()` or argparse error in one script), defeating the
        # "keep going" intent.
        # KeyboardInterrupt is deliberately NOT caught: Ctrl-C must still stop.
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            results.append((label, f"FAILED: {type(exc).__name__}: {exc}"))
        print(f"  [{label}] {time.time() - t0:.1f}s")

    return results


def select(steps: tuple[Step, ...], only: list[str]) -> tuple[Step, ...]:
    """Filter a stage by module name -- dotted or bare, with or without prefix.

    A name can match more than one step: `metrics_detection` runs for both
    eval_types, and `id_attacks` for each of its argvs. Selecting all of them
    is the useful reading of `--only`.
    """
    names = set(only)
    chosen = tuple(s for s in steps
                   if s.module in names or s.module.rsplit(".", 1)[-1] in names)
    if not chosen:
        have = sorted({s.module for s in steps})
        raise SystemExit(f"--only {only} matched nothing; have {have}")
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run evaluation and figure stages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="stages: " + ", ".join(ALL_ORDER) + ", all",
    )
    parser.add_argument("stages", nargs="+", help="stage name(s), or 'all'")
    parser.add_argument("--only", nargs="+", metavar="MODULE",
                        help="run only these modules within the stage")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would run, without running it")
    args = parser.parse_args()

    requested = ALL_ORDER if "all" in args.stages else args.stages
    unknown = [s for s in requested if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; have {list(STAGES)} or 'all'")
    if args.only and len(requested) > 1:
        raise SystemExit("--only applies to a single stage")

    t0 = time.time()
    summary: dict[str, list[tuple[str, str]]] = {}
    for stage in requested:
        steps = STAGES[stage]
        if args.only:
            steps = select(steps, args.only)
        summary[stage] = run_steps(steps, args.dry_run)

    print(f"\n{'=' * 60}\n  Summary\n{'=' * 60}")
    failed = 0
    for stage, results in summary.items():
        for label, status in results:
            if status.startswith("FAILED"):
                failed += 1
            # `figures.bars` under stage `figures` reads better as `figures/bars`.
            print(f"  {stage + '/' + label.removeprefix(stage + '.'):62s} {status}")
    print(f"\n  Total: {time.time() - t0:.1f}s")
    if not args.dry_run:
        print(f"  Figures: {os.path.relpath(paths.FIGURES, paths.REPO_ROOT)}/")
        print(f"  Tables:  {os.path.relpath(paths.TABLES, paths.REPO_ROOT)}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
