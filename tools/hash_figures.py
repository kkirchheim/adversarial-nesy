#!/usr/bin/env python3
"""Write and compare artifact-content ledgers, to check that a change left artifact content alone.

Covers **both** generated artifact trees: every image under ``out/figures/``
and every CSV under ``out/tables/``. The
tables are included because the figures are drawn from them,
so a figure-only ledger would miss the thing most likely to move.

``figure_hash.content_hash()`` answers "did this one artifact's content
change?" -- it strips PDF generator metadata and hashes anything else as-is, so
it is already correct for CSVs. This wraps it into the two operations a
refactor gate needs:

    python -m tools.hash_figures --write  <ledger.tsv>   # freeze a baseline
    python -m tools.hash_figures --compare <ledger.tsv>  # gate against it

``--compare`` exits non-zero on any CHANGED, MISSING or NEW artifact, so it can
sit directly in a gate script. The ledger format is a ``#``-comment header, then
``path<TAB>size<TAB>sha1``, sorted by path.

The header records the invocation, environment and TeX version, because the
pipeline's output is invocation-dependent -- first-writer-wins across stages, so
a partial invocation does not reproduce what ``run.py all`` produces -- and
because ``text.usetex`` ties every hash to the TeX install. A ledger without
that context cannot be reproduced.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import paths
from tools.figure_hash import content_hash

SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}
TABLE_SUFFIXES = {".csv"}


def _artifacts() -> list[Path]:
    """Every generated artifact, figures and tables alike.

    The archive of superseded tables under ``out/tables/`` is deliberately
    included. Those CSVs are frozen -- nothing writes them -- so a CHANGED line
    against one of them means something reached into the archive, which is
    exactly the kind of accident a ledger should surface rather than skip.
    """
    figures = (p for p in paths.FIGURES.rglob("*") if p.suffix.lower() in SUFFIXES)
    tables = (p for p in paths.TABLES.rglob("*") if p.suffix.lower() in TABLE_SUFFIXES)
    return sorted({*figures, *tables})


def _rel(p: Path) -> str:
    return str(p.relative_to(paths.REPO_ROOT.parent))


def _scan() -> dict[str, tuple[int, str]]:
    return {_rel(p): (p.stat().st_size, content_hash(p)) for p in _artifacts()}


def _version(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except Exception:
        return "unavailable"


def _editable_src(module: str) -> str:
    """Report a dependency's version, plus its git revision if it is installed
    from a git checkout (an editable install can change with a ``git pull``
    that no pin records). ``pytorch_ood`` computes every detector score, so its
    exact code is an input to the figures and belongs in the ledger.
    """
    try:
        mod = __import__(module)
        src = Path(mod.__file__).resolve().parent
        rev = subprocess.run(["git", "-C", str(src), "describe", "--tags", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=10)
        version = getattr(mod, "__version__", "?")
        if rev.returncode == 0:
            return f"{version} @ {rev.stdout.strip()}  ({src})"
        return f"{version}  ({src})"
    except Exception:
        return "unavailable"


def _header(invocation: str) -> list[str]:
    import matplotlib

    return [
        "# Artifact content ledger: out/figures/**.{pdf,png,jpg} + out/tables/**.csv.",
        "# Hash = SHA-1 after stripping PDF generator metadata (see tools/figure_hash.py);",
        "#        every other file is hashed as-is, having no volatile fields.",
        "# Oracle for: did any figure or table CONTENT change? A purely structural",
        "#        change must leave it unchanged.",
        f"# Captured      {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"# Invocation    {invocation}",
        "#   (output is invocation-dependent -- a ledger without its command is not reproducible)",
        f"# Python        {sys.version.split()[0]}",
        f"# matplotlib    {matplotlib.__version__}",
        f"# numpy         {__import__('numpy').__version__}",
        f"# pytorch_ood   {_editable_src('pytorch_ood')}",
        f"# TeX           {_version(['latex', '--version'])}",
        f"# PYTHONHASHSEED {os.environ.get('PYTHONHASHSEED', '<unset>')}",
    ]


def _load(ledger: Path) -> dict[str, tuple[int, str]]:
    rows = {}
    for line in ledger.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        path, size, sha = line.split("\t")
        rows[path] = (int(size), sha)
    return rows


def write(ledger: Path, invocation: str) -> int:
    rows = _scan()
    lines = _header(invocation) + [f"{p}\t{s}\t{h}" for p, (s, h) in sorted(rows.items())]
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("\n".join(lines) + "\n")
    n_csv = sum(1 for p in rows if p.endswith(".csv"))
    print(f"wrote {len(rows)} artifacts ({len(rows) - n_csv} figures, {n_csv} tables) "
          f"-> {ledger}")
    return 0


def compare(ledger: Path) -> int:
    want, have = _load(ledger), _scan()
    changed = [p for p in want.keys() & have.keys() if want[p][1] != have[p][1]]
    missing = sorted(want.keys() - have.keys())
    new = sorted(have.keys() - want.keys())

    for p in sorted(changed):
        print(f"CHANGED  {p}\n           was {want[p][1]} ({want[p][0]}B)\n           now {have[p][1]} ({have[p][0]}B)")
    for p in missing:
        print(f"MISSING  {p}")
    for p in new:
        print(f"NEW      {p}")

    ok = len(want.keys() & have.keys()) - len(changed)
    print(f"\n{ok}/{len(want)} identical, {len(changed)} changed, {len(missing)} missing, {len(new)} new")
    return 1 if (changed or missing or new) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="LEDGER", help="freeze current artifacts as a baseline")
    g.add_argument("--compare", metavar="LEDGER", help="gate current artifacts against a baseline")
    ap.add_argument("--invocation", default="<unrecorded>",
                    help="the run.py command that produced these artifacts (required for a meaningful --write)")
    args = ap.parse_args()

    if args.write:
        return write(Path(args.write), args.invocation)
    return compare(Path(args.compare))


if __name__ == "__main__":
    sys.exit(main())
