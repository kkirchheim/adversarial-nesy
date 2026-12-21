"""Metrics scripts: one per relation, each writing exactly one partition file
per invocation.

    python -m eval.metrics_accuracy  --benchmark gtsrb --arch wideresnet
    python -m eval.metrics_detection --benchmark lisa  --arch lisa-wideresnet --eval-type ood
    python -m eval.metrics_behaviour --benchmark gtsrb --all

Physical has its own scripts under physical/eval/ -- its axes (photo condition,
attack arm, no epsilon grid) do not fit the GTSRB/LISA profile.
"""
