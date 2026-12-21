"""Log-normal calibration of the Mahalanobis distance, for every backbone.

**One dict, keyed by a globally unique arch name.** Arch names are unique
(`resnet-18` vs `lisa-resnet-18` vs `resnet18-64`), so a single table cannot mix
up parameters between benchmarks. A missing key makes `LOGNORM_PARAMS.get(...)`
return None, and MLN-OOD is then absent rather than computed some other way.

Provenance. Every entry is a Mahalanobis detector fit on a backbone's full
training features, then lognorm.fit on the distances of a held-out slice of
the same images. Both scripts print their fits next to the stored entries.
    GTSRB  gtsrb/fit_maha_calibration.py. WideResNet: the 4209-image
           validation split, random_split([35000, 4209], seed 123). ResNet-18:
           StratifiedShuffleSplit(test_size=0.1, seed=123).
    LISA   gtsrb/fit_maha_calibration.py, stratified slice. lisa-resnet-18
           has no entry: it ships no weights, logits or training features
           (no entries: none can be refit, see below).
    PHYS   the WideResNet recipe (validation split) on
           data/features/physical/<backbone>/train.pt. No script ships for
           it; calibration_indices(..., "val") in gtsrb/fit_maha_calibration.py
           reproduces both entries exactly.
"""

from __future__ import annotations

from typing import Final

# (shape, loc, scale) for scipy.stats.lognorm, with the KS goodness-of-fit
# p-value recorded at fit time.
#
# Fitted for the pytorch-ood version whose Mahalanobis divides the covariance by N
# and uses a ridge of 1e-10, so distances are ~N times larger than with an
# un-normalised sum of outer products; loc/scale are on that scale. lisa-resnet-18
# has no entry: that backbone ships no weights or training features, and an entry
# on a different scale would silently miscalibrate.
LOGNORM_PARAMS: Final[dict[str, tuple[float, float, float]]] = {
    # --- GTSRB ---
    "wideresnet": (0.714172899723053, 9.938925266267141, 42.659454345703125),             # KS p=0.2907
    "wideresnet-adv": (0.6848375797271729, 8.214322566985564, 43.37470626831055),         # KS p=0.2161
    "resnet-18": (0.6574316620826721, 29.39692974090472, 183.89341735839844),             # KS p=0.6792
    "resnet-18-adv": (0.6173509955406189, 2.764619946480491, 213.21435546875),            # KS p=0.1380
    # --- LISA ---
    # n_cal=663 each.
    "lisa-wideresnet": (0.7929482460021973, 5.236154794693324, 42.20472717285156),        # KS p=0.2510
    "lisa-wideresnet-adv": (0.6529210209846497, 4.314742326735502, 48.044254302978516),   # KS p=0.7977
    # --- PHYSICAL, the 64x64 backbones ---
    # Fit by the same recipe against the physical tree's own training features.
    #
    # Naming trap: the arch is `resnet-18-64` with a hyphen before the 64, the
    # feature file is `resnet-18-64.pt`, and the calibration key is `resnet18-64`
    # without it. `physical.eval.common` bridges the two through
    # `_MLN_BACKBONE`; the mismatch is intentional, because the fits are keyed on
    # the MLN backbone name, not the arch name.
    "resnet18-64": (0.6572974920272827, 28.274958610533762, 186.8902587890625),           # KS p=0.7487
    "wrn40-64": (0.6943811178207397, 7.494963407516352, 44.8918571472168),                # KS p=0.0159
}
