"""Supplementary experiments.

Each module writes to ``out/tables/supplementary/`` (``paths.supplementary_dir``);
``tools/supplementary_tables.py`` and ``tools/paper_numbers.py`` read it.

| Module | Output | Runs |
|---|---|---|
| ``kd`` | ``kd.csv``: kernel-density detector on every stored attack cell | ``run.py tables``, CPU |
| ``kb_ablation`` | ``kb_ablation.csv``: KB ablation + simulated concept errors | ``run.py tables``, CPU |
| ``feature_squeezing_clean`` | ``feature_squeezing_clean.csv`` + per-sample ``data/supplementary/fs_clean/``: FS on the clean ID/OOD test sets | CPU, by hand |
| ``feature_squeezing_record`` | logits, features, FS scores (images optional) of one recorded attack rerun cell | GPU, by hand |
| ``feature_squeezing_matrix`` | the cell list of the full rerun (one record command per line) | -- |
| ``feature_squeezing_score`` | ``feature_squeezing.csv``: every detector on the recorded rerun | CPU, needs the record outputs |
| ``feature_squeezing_attacked`` | ``feature_squeezing_attacked.csv``: every detector on the full rerun (all epsilon-sweep cells) | CPU, needs the record outputs |
| ``bench_cost`` | ``cost.json``: training/inference cost | GPU, by hand |
| ``adv_detectors_significance`` | ``adv_detectors_significance.csv``: significance marks per (attack, epsilon) row | ``run.py tables``, CPU, needs ``paths.fs_rerun_dir()`` (skipped without it) |

The recorded Feature Squeezing reruns and the cost benchmark ran on GPU.
Their outputs are tracked; the recorded images and logits are not. Physical KD and FS are
computed by ``physical/eval/common.py`` in the ``physical`` stage.
"""
