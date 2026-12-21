"""The physical evaluation: the `run.py physical` stage.

Evaluates detectors on the printed
and recaptured signs that ``physical/attack/`` produced, at 64x64 only
(``resnet-18-64``, ``wrn40-64``). The photographs come from the released
dataset in ``paths.signs_dataset()`` and their pre-print counterparts beside them, both
through ``physical/dataset.py``. Nothing here
reads ``paths.physical_results()``, except that ``eval_batch1_photos`` writes its
write-once per-arm logits there.

The core modules of the stage, in this order:

    eval_v3_photos.py      the 430-photo batch-001 set + the matched digital
                           condition -> out/tables/physical_v3_results.csv
    eval_batch1_photos.py  our three attacks, 585 photographs ->
                           physical_batch1_{detectors,effectiveness}.csv
    bootstrap_compare.py   paired bootstrap, --metric {auroc,fpr95}; writes NO file

``eval_batch1_photos`` writes both CSVs of the three attacks, so it must stay on the stage list.

``bootstrap_compare`` writes nothing: its paired-bootstrap comparisons go to stdout.

**Outside the relations.** ``eval_v3_photos`` and ``eval_batch1_photos``
compute their own numbers, the only table producers not going
through ``eval_core/tables.py``. There is no physical relation.
"""
