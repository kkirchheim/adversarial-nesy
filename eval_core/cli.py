"""The shared argument parser, main loop, and the `producer` provenance string.

One command regenerates one partition file. That promise is exact because the
relations are separate scripts, so a command never writes more than one.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

from eval_core import profiles, tables


@dataclass(frozen=True)
class Args:
    benchmark: str
    archs: tuple[str, ...]
    eval_type: str
    prefix: str             # the producer string up to ` --arch`

    def producer(self, arch: str) -> str:
        return f"{self.prefix} --arch {arch}"


def parse(module: str, argv: list[str] | None = None, *,
          eval_types: tuple[str, ...] = ("id",)) -> Args:
    p = argparse.ArgumentParser(prog=f"python -m {module}")
    p.add_argument("--benchmark", required=True, choices=sorted(profiles.PROFILES))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--arch", help="one arch -- writes exactly one partition file")
    g.add_argument("--all", action="store_true", help="every arch of this benchmark")
    if len(eval_types) > 1:
        p.add_argument("--eval-type", required=True, choices=list(eval_types))
    ns = p.parse_args(argv)

    profile = profiles.PROFILES[ns.benchmark]
    if ns.all:
        archs = profile.archs
    else:
        if ns.arch not in profile.archs:
            p.error(f"--arch {ns.arch!r} is not in benchmark {ns.benchmark!r}; "
                    f"choose from {list(profile.archs)}")
        archs = (ns.arch,)

    eval_type = getattr(ns, "eval_type", eval_types[0])
    parts = [f"python -m {module}", f"--benchmark {ns.benchmark}"]
    if len(eval_types) > 1:
        parts.append(f"--eval-type {eval_type}")
    return Args(benchmark=ns.benchmark, archs=archs, eval_type=eval_type,
                prefix=" ".join(parts))


def run(module: str, relation: str,
        compute: Callable[[profiles.Profile, str, str, str], list[dict[str, object]]],
        argv: list[str] | None = None, *, eval_types: tuple[str, ...] = ("id",),
        before: Callable[[profiles.Profile, Args], None] | None = None) -> int:
    """The shared main loop: one partition per arch, `compute(profile, arch,
    producer, eval_type)` supplying its rows. `before` runs once, after parsing."""
    args = parse(module, argv, eval_types=eval_types)
    profile = profiles.PROFILES[args.benchmark]
    if before is not None:
        before(profile, args)
    for arch in args.archs:
        rows = compute(profile, arch, args.producer(arch), args.eval_type)
        tag = f"[{relation}/{args.eval_type}/{arch}]"
        if not rows:
            print(f"{tag} nothing written")
            continue
        path = tables.write(relation, args.eval_type, arch, rows)
        print(f"{tag} {len(rows):6d} rows -> {tables.rel_source(path)}")
    return 0
