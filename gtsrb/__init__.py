"""GTSRB: the dataset, its training script, and the Mahalanobis recipe scripts.

One benchmark, one directory. The two Mahalanobis recipes serve LISA too (a
`lisa-` arch selects it), so they exist once, here.

    dataset.py                 the GTSRB Dataset, 43 classes, 5 shapes, 4 colors
    train.py                   trains the label/shape/color heads; `python -m gtsrb.train`
    extract_train_features.py  writes data/features/.../train.pt -- a LIVE input
    fit_maha_calibration.py    provenance of eval_core.calibration.LOGNORM_PARAMS

**`GTSRB` is re-exported here on purpose.** The ~20 call sites across
`mln.py`, `eval_core/profiles.py`, `physical/`, and the attack scripts use
`from gtsrb import GTSRB`. Import it that way, not as `gtsrb.dataset.GTSRB`.

The two recipe scripts are on no `run.py` stage, deliberately: they write
inputs to the evaluation and must not be re-run casually. They stay because they
are the only record of how those inputs were made.
"""

from gtsrb.dataset import GTSRB

__all__ = ["GTSRB"]
