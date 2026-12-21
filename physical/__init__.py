"""The physical (GRAPHITE) side: generation and evaluation in one package.

    attack/   generation: GRAPHITE attacks, print PDFs, photo cropping and labelling
    eval/     evaluation: the physical tables and figures

**The two halves are not the same kind of code, and the split is the point.**

``attack/`` is a **recipe tree**. Nothing in it runs during evaluation: these
scripts produced the immutable physical attack data and will not run again, so an
unused module there is still the only record of how an evaluated arm was made --
*unused is not retirable when the script is the recipe.* Two pipelines, both
documented in this directory's README: the 5-step GRAPHITE chain and the
6-step chain for the three attacks from the paper.

``eval/`` is **live**. Its modules are the ``run.py physical`` stage and
they write the physical CSVs under ``out/tables/``.

``paths.physical_results()`` is the single bridge between them: ``attack/``
writes ``data/physical/results/``, ``eval/`` reads it.

Because ``attack/`` never runs, **packaging it is verified by importability, not
by output** -- there is no figure or CSV whose hash could catch a mistake there.
``eval/`` is the opposite: it is covered by the artifact ledger.

Both halves are packages: modules import each other by package path, so none
of them needs to touch ``sys.path``.
"""
