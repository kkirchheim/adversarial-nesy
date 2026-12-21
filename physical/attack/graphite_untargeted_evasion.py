"""GRAPHITE under the Untargeted Evasion objective.

What this attack is
-------------------
The targeted physical attacks pick a target class first.
This one does not.  It dispenses with the target entirely and maximises the
plausibility of whatever triple the three heads happen to produce:

.. math::

    S(x') = \\sum_i w_i \\Big[ 1 - p_y(c_i \\mid x')
            + p_y(c_i \\mid x') \\prod_{j \\in A} p_j(a_j(c_i) \\mid x') \\Big]

-- the expectation of the knowledge base's per-class indicator under the three
heads' softmaxes, taken as independent, weighted by the MLN's rule weights.  Since
:math:`\\sum_i w_i` does not depend on :math:`x'`, maximising :math:`S` is exactly
minimising the expected inconsistency
:math:`\\sum_i w_i\\, p_y(c_i)\\,[1 - \\prod_j p_j(a_j(c_i))]`: the optimiser may
move probability mass off an incoherent class, or repair the attributes of the
class it already predicts, and picks whichever is cheaper.

Why it matters here
-------------------
The images this arm attacks are **LISA signs scored through the GTSRB
``resnet18-64`` heads** -- LISA as the near-OOD traffic-sign set -- and they are
selected because the GTSRB knowledge base is *violated* on the clean image, i.e.
Logic-OOD's hard flag already fires.  Success is therefore not "make the model
wrong" but "make the model's triple internally coherent", so that Logic-OOD stops
flagging a sign that is still out of distribution.  This is the evasion direction
the targeted attacks cannot express on OOD input, where there is no ID label.

What is overridden, and what deliberately is not
------------------------------------------------
This subclasses :class:`graphite_logicood.GRAPHITELogicOOD` and changes exactly
the two things the spec allows:

1. **The objective.**  :meth:`_logic_loss_batch` is replaced
   by ``-S(x')``.  GRAPHITE descends the loss (``adv -= step * sign(avg_grad)``),
   so descending ``-S`` ascends ``S``.  The surrogate itself is not re-derived
   here: :func:`attack_evasion.soft_mln_term` -- the digital
   implementation of the same equation, used by ``--objective mln-evasion`` -- is
   imported and called.  One equation, one implementation.

2. **The transform-robustness success gate** (:meth:`_hit`).
   Success becomes ``colour == KB_color[label] and shape == KB_shape[label]``
   on the **argmax** triple, with no reference to any target class.  This is the
   change that matters for the sticker, exactly as in ``graphite_logicood``:
   ``_eval`` both early-stops the EOT loop and gates the greedy mask reduction, so
   a label-only gate would let the mask search delete the very patches that were
   holding the triple together.

Everything else -- the batched transforms, the cached transform bank, the
vectorised patch search, the per-image seeding, the coroutine form for the batched
runner -- is inherited unchanged, so this arm and the Logic-OOD arm differ in the
objective and the gate and in nothing else.

``target_label`` is still threaded through by ART's plumbing and by the inherited
``_perturb``; every method below ignores it.  The runner passes the clean
prediction so ART's one-hot round trip has something well formed to carry.
"""

from __future__ import annotations

import torch

from physical.attack.graphite_logicood import L_DIM, GRAPHITELogicOOD, split_logits  # noqa: E402
# The one implementation of the surrogate S. Imported, not re-derived: this is
# the same function the digital `--objective mln-evasion` arm optimises.
from attack_evasion import soft_mln_term  # noqa: E402


class MaskProgressGuard:
    """Stops ``_perturb`` when its greedy mask reduction can no longer make progress.

    Mixed into both attacks below.  It is a no-op on every round that shrinks the
    mask, so it changes nothing about a normal run.  ``stalled_round`` records the
    round it fired on, or -1, so "did this guard ever matter?" is a column in the
    results rather than a belief.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._eval_mask_px: dict[int, int] = {}
        self.stalled_round = -1

    @staticmethod
    def _mask_px(mask) -> int:
        """Surviving mask pixels, counted the way ``_perturb``'s trace counts them."""
        m = mask[0] if mask.dim() == 3 else mask
        return int((m > 0.5).sum().item())

    def _stalled(self, mask) -> bool:
        """Has the greedy mask reduction stopped making progress?

        **Why this guard exists.**  ``_perturb``'s outer loop terminates only when
        transform robustness falls below ``min_tr``.  Under a *targeted* gate that
        always happens eventually: strip the patch away and the clean image does
        not predict the target class.  Under the **untargeted** gate it need not.  Some of
        the selected LISA signs are KB-inconsistent at the untransformed 64x64
        resolution -- which is how they were selected -- yet KB-*consistent* under
        most of GRAPHITE's EOT views.
        For such a row the mask reduces to nothing, ``_select_patch`` returns
        ``None`` forever, the gate keeps reporting ~0.99, and ``_perturb`` spins
        without end.

        The stop condition is "the mask is empty, or it did not shrink since the
        previous round's evaluation" -- which covers the empty mask and also the
        subtler case of leftover pixels that no stride-aligned candidate window can
        reach.  It is compared against the count this method itself saw one round
        earlier, **not** against ``trace[-1]["mask_px"]``, which is the previous
        round's *pre*-removal count and therefore fires one round too late: by then
        ``_perturb`` has already overwritten ``prev_attack`` with the empty-mask
        iterate, which is the clean image, and the last good adversarial is lost.
        A selected patch always clears at least one pixel
        (``_select_patch`` skips windows whose mask is already empty), so a round
        that made progress strictly decreases the count and never trips the guard.

        Declaring TR = 0 rather than breaking out is deliberate: it needs no change
        to the inherited ``_perturb`` (which another arm shares), and it is the
        honest reading -- a patch attack whose patch has been reduced to nothing is
        not succeeding, it is reporting the clean image's own behaviour.  The
        returned adversarial is ``prev_attack``, i.e. the last iterate produced with
        a non-empty mask, which is the same thing GRAPHITE returns on any other
        termination.
        """
        px = self._mask_px(mask)
        rnd = len(self.trace)            # trace gains one entry per finished round
        prev = self._eval_mask_px.get(rnd - 1)
        self._eval_mask_px[rnd] = px     # idempotent: same mask every step of a round
        out = px == 0 or (prev is not None and px >= prev)
        if out and self.stalled_round < 0:
            self.stalled_round = rnd
        return out

    def _eval_gen(self, ft, x, x_adv, mask, target_label, n_xforms):
        """The gate ``perturb_gen`` drives: the inherited one, plus the progress guard.

        Both the sequential and the batched path run through here.
        """
        if self._stalled(mask):
            return 0.0
        return (yield from super()._eval_gen(ft, x, x_adv, mask, target_label, n_xforms))

    def _eval_raw(self, x, x_adv, mask, target_label, xforms) -> float:
        """The inherited measurement, with no progress guard.

        What to call for a reported number after the attack has finished: the
        post-hoc call passes the ORIGINAL full mask, which is larger than the final
        one and would otherwise trip the guard and report 0.
        """
        return self._drive(GRAPHITELogicOOD._eval_gen(
            self, self._ft, x, x_adv, mask, target_label, len(xforms)))


class GRAPHITELabelOnlyGuarded(MaskProgressGuard, GRAPHITELogicOOD):
    """Stock label-only GRAPHITE (the control arm) plus the progress guard.

    Identical to ``run_logicood_attack.py --baseline`` -- same objective, same
    label-only gate, same inherited ``_perturb`` -- on every row where the mask
    reduction terminates, which is every row where stock GRAPHITE terminates at
    all.  The guard is here only so that a control row cannot hang the way an
    evasion row can; ``stalled_round`` reports whether it ever engaged, and if it
    is -1 for all rows then this arm *is* stock GRAPHITE.
    """


class GRAPHITEUntargetedEvasion(MaskProgressGuard, GRAPHITELogicOOD):
    """GRAPHITE whose objective is S(x') and whose gate is KB consistency alone."""

    def __init__(self, *, kb_color, kb_shape, mln_weights, **kwargs):
        """
        :param kb_color: mapping class id -> expected colour id (GTSRB.class_to_color).
        :param kb_shape: mapping class id -> expected shape id (GTSRB.class_to_shape).
        :param mln_weights: the 43 fitted MLN rule weights, ``w_i`` in S, from
            ``TrafficSignMLN(backbone="resnet18-64", dataset="gtsrb").mln.w``.  They
            are near-uniform for every clean-trained backbone here, so they barely
            steer the objective -- but they are the weights S is defined with.
        """
        # w_color/w_shape are the Logic-OOD arm's CE weights; this objective has no
        # such terms, so they are pinned to 0 to make a stray inherited use inert.
        kwargs.setdefault("w_color", 0.0)
        kwargs.setdefault("w_shape", 0.0)
        super().__init__(kb_color=kb_color, kb_shape=kb_shape, **kwargs)
        self._kb_color_t = torch.as_tensor(
            [int(kb_color[c]) for c in range(L_DIM)], dtype=torch.long)
        self._kb_shape_t = torch.as_tensor(
            [int(kb_shape[c]) for c in range(L_DIM)], dtype=torch.long)
        self._w = torch.as_tensor(mln_weights, dtype=torch.float32).reshape(-1)
        if self._w.numel() != L_DIM:
            raise ValueError(f"expected {L_DIM} MLN rule weights, got {self._w.numel()}")

    # -- device-local copies of the three constant vectors -------------------
    def _consts(self, device):
        if self._kb_color_t.device != device:
            self._kb_color_t = self._kb_color_t.to(device)
            self._kb_shape_t = self._kb_shape_t.to(device)
            self._w = self._w.to(device)
        return self._kb_color_t, self._kb_shape_t, self._w

    # -- 1. the objective ----------------------------------------------------
    def _soft_satisfaction(self, logits: torch.Tensor) -> torch.Tensor:
        """:math:`S(x')`, one value per row of ``logits``."""
        self._check_logits()
        lab, col, shp = split_logits(logits)
        kb_c, kb_s, w = self._consts(logits.device)
        return soft_mln_term(
            lab.softmax(dim=1), shp.softmax(dim=1), w, kb_s,
            color_probs=col.softmax(dim=1), color_idx=kb_c,
        )

    def _logic_loss_batch(self, logits: torch.Tensor, target_label=None):
        """``-S(x')`` summed over the batch. ``target_label`` is accepted for
        signature parity and ignored."""
        return -self._soft_satisfaction(logits.float()).sum()

    # -- 2. the success gate -------------------------------------------------
    def _hit(self, logits: torch.Tensor, target_label=None) -> torch.Tensor:
        """Hard KB consistency of the argmax triple -- Logic-OOD's flag, negated.

        ``target_label`` is accepted for signature parity and ignored.
        """
        lab, col, shp = split_logits(logits)
        kb_c, kb_s, _ = self._consts(logits.device)
        pl = lab.argmax(dim=1)
        return (col.argmax(dim=1) == kb_c[pl]) & (shp.argmax(dim=1) == kb_s[pl])
