"""LISA: the dataset, its training script, and its MLN fit.

The LISA counterpart of `gtsrb/`, with two heads instead of three (shape only;
there is no colour predictor for LISA). The Mahalanobis recipes
(`extract_train_features`, `fit_maha_calibration`) are the ones in `gtsrb/`,
which cover the `lisa-` archs.

    dataset.py                 the LISA VisionDataset, 47 classes, 8 shapes
    train.py                   trains the label/shape heads; `python -m lisa.train`
    fit_mln.py                 refits the LISA MLN weights in mln.py

**`LISA` is re-exported here on purpose**, so `from lisa import LISA` keeps
resolving. Import it that way, not as `lisa.dataset.LISA`.

One thing to know about this class: `class_to_shape` is a **class attribute**, so
several call sites pass the class itself rather than an instance (`meta = LISA`)
to read the attribute map without constructing -- and constructing downloads.
That is why the re-export must be the class, not an instance.
"""

from lisa.dataset import LISA

__all__ = ["LISA"]
