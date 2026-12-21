"""Gate tooling: generated LaTeX fragments in out/tex/ and the artifact-content ledger.

Everything here checks, copies or formats generated artifacts. Nothing here
draws a plot; ``paper_numbers.py`` derives number macros from ``out/tables/``
and asserts their stated bounds. These sit apart from the pipeline they gate:

    figure_hash.py    normalized content hash (PDF generator metadata stripped)
    hash_figures.py   ledger writer/comparator over out/figures/ + out/tables/
    make_tables.py    out/tables/  -> out/tex/tables/*.tex
    supplementary_tables.py  supplementary table bodies, called by make_tables.py
    paper_numbers.py  out/tables/  -> LaTeX number macros
    tex.py            LaTeX table primitives the three above share
    make_examples.py  physical example crops and their values

This is a package so the scripts can import ``paths`` and each other through
the installed distribution instead of inserting a parent on ``sys.path``
(invoked by file path, ``sys.path[0]`` would be ``tools/``). Invoke them
as modules:

    python -m tools.make_tables --check
    python -m tools.make_examples --check
"""
