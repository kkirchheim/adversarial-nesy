"""Near-OOD population definitions: which classes are removed when one traffic-sign
benchmark is used as near-OOD data for the other.

A class is removed from the OOD set only when the same sign exists in the
*in-distribution* label space, because labelling such an image OOD is a
ground-truth error -- a perfect ID model should classify it, not reject it.

Classes that merely *look* like an ID sign but have no ID counterpart stay in. GTSRB has
no no-right-turn or no-left-turn class, so LISA 29/33 are genuinely OOD for a GTSRB model
and a perfect model has no correct answer for them; removing them would be measuring
something else.

The lists are spelled once, here, so every script that filters near-OOD data
uses the same definition. Two LISA classes that look like nothing in GTSRB --
25 ``thruMergeRight`` (a diamond full of text) and 39 ``turnRight`` -- are
deliberately not removed, and the GTSRB side is filtered as the mirror image of
the LISA side.

Population sizes under these lists:

===========================  ==========================  =========
Arm                          split                       n
===========================  ==========================  =========
LISA as near-OOD for GTSRB   ``LISA(train=True)``            4,872
GTSRB as near-OOD for LISA   ``GTSRB(train=False)``         11,280
===========================  ==========================  =========

LISA contributes its train pool rather than its test split deliberately: GTSRB heads never
saw any LISA data, so LISA's train/test boundary carries no leakage meaning in that
direction, and the test split would cost 4,872 -> 903.
"""

# LISA classes removed when LISA is the near-OOD set for a GTSRB-trained model.
#   0  stop        <-> GTSRB 14 stop
#   24 yield       <-> GTSRB 13 give way
#   36 doNotEnter  <-> GTSRB 17 no entry
LISA_MINUS_GTSRB = [0, 24, 36]

# GTSRB classes removed when GTSRB is the near-OOD set for a LISA-trained model.
# The mirror of the above.
#   13 give way    <-> LISA 24 yield
#   14 stop        <-> LISA 0  stop
#   17 no entry    <-> LISA 36 doNotEnter
GTSRB_MINUS_LISA = [13, 14, 17]
