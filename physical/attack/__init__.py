"""GRAPHITE attack generation and photo preparation — a **recipe tree**.

Nothing here runs during evaluation. These scripts produced the immutable
physical attack data; they are kept as the record of how the evaluated arms
were made. Two pipelines, both documented in the parent
directory's README — the v3 chain and the batch-1 print-export chain.

Because the tree never runs, **packaging it is verified by importability, not by
output**: there is no figure or CSV whose hash could catch a mistake here. That
is the opposite of ``physical/eval/``, which the artifact ledger covers.

Two traps recorded in the README and repeated here: the caption-reading scripts
(``process_v3_photos_grouped.py``, ``process_batch1_print_export_photos.py``) need
the isolated ``photo_ocr`` env to run (``pytesseract`` must stay out of
``adv-nesy`` -- installing the binary into a shared env can replace that env's
CPython; ``process_v3_photos.ocr_caption`` imports it lazily, so everything
imports without it), and five modules have no ``__main__`` guard (``_fast_tf``,
``graphite_logicood``, ``graphite_untargeted_evasion``, ``locate_print``,
``process_v3_photos``).
"""
