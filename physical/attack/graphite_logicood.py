"""GRAPHITE made adaptive against Logic-OOD.

Logic-OOD flags an input when the three heads' argmax predictions violate the
knowledge base: predicted label ``t`` must come with ``KB_color[t]`` and
``KB_shape[t]``. Stock GRAPHITE optimises the label head alone, so on pairs whose
source and target differ in shape or colour the attack succeeds at the label head
and is then rejected by the KB. This module attacks all three heads at once.

Two changes to ART 1.20.1's ``GRAPHITEWhiteboxPyTorch``, and both are needed:

1. **The objective.**  ``L = CE(label, t) + w_c*CE(color, KB_color[t])
   + w_s*CE(shape, KB_shape[t])``.  No MLN and no lambda: the KB determines the
   auxiliary targets from ``t``.  (The MLN would add nothing here -- it is
   degenerate on every clean-trained backbone we have, so ``mln.prob`` on an
   argmax triple is the hard KB flag rescaled.)

2. **The transform-robustness gate** (``_eval``).  Success becomes the 3-way test
   ``label==t and color==KB_color[t] and shape==KB_shape[t]``.  This is the change
   that matters for the sticker: ``_eval`` both early-stops the EOT loop and gates
   GRAPHITE's greedy mask reduction, so leaving it label-only would let the mask
   search delete exactly the patches holding attribute consistency together.

Patch ranking comes along for free -- GRAPHITE ranks patches by
``|avg_grad * pert|`` and that gradient carries all three terms.

Two further changes are performance only, and each is meant to leave ART's results
unchanged:

3. **Batched transforms, cached transform bank.**  ART applies its ``num_xforms``
   transforms one image at a time and rebuilds the perspective matrix (on the CPU,
   via cv2) and the blur ``Conv2d`` on every call, although both depend only on the
   transform *parameters*.  That is ~94% of a step.  ``_fast_tf.FastTransforms``
   precomputes the bank once and warps in groups of equal output size; its output is
   bit-identical to ``transform_wb``.  The gradient loop is batched too, which is
   exact because ``grad(sum_i L_i) == sum_i grad(L_i)``, up to float rounding;
   GRAPHITE steps on ``sign(avg_grad)``, so the trajectory is unchanged.

4. **Vectorised patch search.**  ART's mask reduction scans a 31x31 candidate grid in
   Python, two GPU syncs per candidate, ~3.8k syncs per round.  ``_select_patch``
   does it in two convolutions and one ``argmin``, preserving ART's tie-break (first
   minimum in i-then-j order).

``perturb_gen`` below is ART 1.20.1's ``_perturb``, copied and patched at the sites
marked ``[vs ART]`` inline, with its two network calls turned into ``yield``s so
the multi-image runner can batch them; ``_perturb`` drives it one request at a
time.  It is duplicated rather than hooked because ART does not factor the loss out
of the loop.  To re-derive it against a future ART, diff ``perturb_gen`` against
``art/attacks/evasion/graphite/graphite_whitebox_pytorch.py``.
"""

from __future__ import annotations

import contextlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from art.attacks.evasion import GRAPHITEWhiteboxPyTorch
from art.attacks.evasion.graphite.utils import get_transform_params
from physical.attack._fast_tf import FastTransforms

# GTSRB attribute head widths, in the order mln.py's domain uses them.
L_DIM, C_DIM, S_DIM = 43, 4, 5


class LogicOODComposite(nn.Module):
    """Label/colour/shape heads as one model returning concatenated logits.

    ART's ``PyTorchClassifier`` wraps a single module, so the three heads are
    presented as one with ``nb_classes = L_DIM + C_DIM + S_DIM``.  The label block
    comes first, so a target class ``t < L_DIM`` survives ART's one-hot round trip
    (``check_and_transform_label_format`` then ``argmax``) unchanged.
    """

    def __init__(self, label_net: nn.Module, color_net: nn.Module, shape_net: nn.Module):
        super().__init__()
        self.label_net = label_net
        self.color_net = color_net
        self.shape_net = shape_net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each head is truncated to its knowledge-base arity before concatenation.
        # The 64x64 ResNet-18 heads already emit exactly 43/4/5, but the WRN-40 ones
        # emit 1000 apiece, and concatenating those raw would make `split_logits`
        # slice a 3000-wide vector as if it were 52 -- silently scoring noise. The
        # surplus outputs are inert (argmax over the full width equals argmax over
        # the truncation on every clean and adversarial image checked), so this is a
        # no-op for ResNet-18 and the correct reading for WRN-40.
        return torch.cat(
            [
                self.label_net(x)[:, :L_DIM],
                self.color_net(x)[:, :C_DIM],
                self.shape_net(x)[:, :S_DIM],
            ],
            dim=1,
        )


def split_logits(logits: torch.Tensor):
    """Concatenated composite output -> (label, colour, shape) logit blocks."""
    return (
        logits[:, :L_DIM],
        logits[:, L_DIM : L_DIM + C_DIM],
        logits[:, L_DIM + C_DIM : L_DIM + C_DIM + S_DIM],
    )


class GRAPHITELogicOOD(GRAPHITEWhiteboxPyTorch):
    """GRAPHITE whose success criterion is KB consistency, not just the label."""

    def __init__(self, *, kb_color, kb_shape, w_color: float = 1.0, w_shape: float = 1.0,
                 xform_chunk: int = 100, verbose: bool = False,
                 label_only_gate: bool = False, amp: str = "off",
                 compile_eval: bool = False, img_seed: int | None = None,
                 resample_xforms: bool = False, **kwargs):
        """
        :param kb_color: mapping class id -> expected colour id (GTSRB.class_to_color).
        :param kb_shape: mapping class id -> expected shape id (GTSRB.class_to_shape).
        :param w_color: weight on the colour cross-entropy term.
        :param w_shape: weight on the shape cross-entropy term.
        :param xform_chunk: transforms per batched forward/backward.  Purely a
            memory/speed knob -- results do not depend on it.
        :param resample_xforms: redraw the EOT transform bank at the top of every
            mask-reduction round after the first, instead of optimising all ~140
            rounds against the one bank drawn for the image.  Off by default.  See
            :meth:`_resample_xform_bank` for why
            the redraw cannot use the global NumPy stream.
        :param img_seed: if given, this image's transform bank and random starts are
            drawn from streams seeded by this value alone, so they do not depend on
            how much randomness earlier images consumed.  Required by the multi-image
            batched runner (interleaving K images would otherwise reshuffle every
            draw); with ``None`` the global NumPy/torch streams are used as the
            sequential arms used them.
        """
        super().__init__(**kwargs)
        self.img_seed = None if img_seed is None else int(img_seed)
        self.kb_color = kb_color
        self.kb_shape = kb_shape
        self.w_color = float(w_color)
        self.w_shape = float(w_shape)
        self.xform_chunk = int(xform_chunk)
        self.resample_xforms = bool(resample_xforms)
        self.verbose = bool(verbose)
        # Label-only success gate == ART's original criterion. With w_color =
        # w_shape = 0 this makes the whole attack stock GRAPHITE, so the
        # baseline arm runs through the same fast path as the adaptive one and
        # the objective is the only difference between them.
        self.label_only_gate = bool(label_only_gate)
        # Mixed precision. GRAPHITE consumes only sign(avg_grad), so the question is
        # whether the SIGN pattern survives, not whether the gradient is accurate.
        # fp16 keeps the sign pattern closer to eager fp32 than bf16 does and is
        # faster, so bf16 is not offered.
        # Losses are always computed in fp32 (logits are cast back) for stability.
        if amp not in ("off", "fp16"):
            raise ValueError(f"amp must be 'off' or 'fp16', got {amp!r}")
        self.amp_dtype = torch.float16 if amp == "fp16" else None
        # torch.compile helps the eval pass (pure forward: 13.8 -> 6.4 ms) but NOT the
        # gradient pass (27.7 eager fp16 -> 28.3 compiled), so only the forward is
        # compiled. Warmup is ~30 s, paid once per process.
        self.compile_eval = bool(compile_eval)
        self._eval_fn = None
        # Per-round (steps, transform-robustness, surviving mask pixels). ART
        # gives no way to see whether a run converged or ran out of steps.
        self.trace: list[dict] = []

    def aux_targets(self, target_label: int) -> tuple[int, int]:
        """The colour and shape the KB demands of ``target_label``."""
        return int(self.kb_color[int(target_label)]), int(self.kb_shape[int(target_label)])

    def _check_logits(self):
        # ART picks CE vs NLL from use_logits; these losses are only correct for the
        # CE branch, so refuse rather than silently optimise the wrong objective
        # if someone swaps in softmax-output heads.
        if not getattr(self, "use_logits", True):
            raise ValueError(
                f"{type(self).__name__} requires heads that emit logits; the estimator "
                "returned probabilities (ART set use_logits=False)."
            )

    @staticmethod
    def _as4d(t):
        return t if t.dim() == 4 else t.unsqueeze(0)

    def _logic_loss_batch(self, logits: torch.Tensor, target_label):
        """Summed objective over a batch of transforms sharing the same targets."""
        self._check_logits()
        lab, col, shp = split_logits(logits)
        t_col, t_shp = self.aux_targets(target_label)
        n = logits.shape[0]
        full = lambda v: torch.full((n,), int(v), device=logits.device, dtype=torch.long)  # noqa: E731
        return (
            F.cross_entropy(lab, full(target_label), reduction="sum")
            + self.w_color * F.cross_entropy(col, full(t_col), reduction="sum")
            + self.w_shape * F.cross_entropy(shp, full(t_shp), reduction="sum")
        )

    def _seed_streams(self):
        """Pin this image's randomness to ``img_seed``; return its torch generator.

        Two independent streams feed one ``_perturb``: NumPy's *global* one, which
        ``get_transform_params`` draws the transform bank from, and torch's, which the
        per-round uniform random start comes from.  Both are consumed in execution
        order, so with several images in flight the draws an image gets would depend
        on how many rounds its neighbours had already run -- equivalence would be lost
        for a reason that has nothing to do with batching.  Seeding per image makes a
        pair's randomness a function of the pair, not of the schedule.

        The transform bank is drawn once, before the first ``yield``, so re-seeding
        the global NumPy stream here cannot race with another generator.  The random
        start is drawn *between* yields, so it takes an explicit generator instead.
        """
        if self.img_seed is None:
            return None
        np.random.seed(self.img_seed % (2**32))
        return torch.Generator(device="cpu").manual_seed(self.img_seed)

    def _resample_xform_bank(self, obj_width, focal, round_idx):
        """Redraw the EOT transform bank for ``round_idx`` (>= 1).

        ``get_transform_params`` draws from NumPy's *global* stream.  For the bank
        drawn at the top of ``perturb_gen`` that is safe: it happens before the
        coroutine's first ``yield``, so no other coroutine can interleave with it.
        A redraw, however, sits *between* yields, where another coroutine's
        ``_seed_streams`` may have reseeded the global stream in the meantime -- so
        drawing from it would make this image's bank a function of which images
        share its batch, which is exactly the dependency ``img_seed`` exists to
        remove.

        So when this image has an ``img_seed``, the redraw runs under a
        saved-and-restored global state, seeded from ``(img_seed, round_idx)``.  The
        bank is then a pure function of the pair and the round -- identical for any
        K and any batch composition -- and the global stream is left byte-for-byte
        as it was found, so no other coroutine can observe that this happened.

        With ``img_seed is None`` (the sequential ``--seed-mode global`` path) there
        is only one attack in flight, so drawing from the global stream in execution
        order is well defined and is what the rest of that path does.
        """
        if self.img_seed is None:
            return self._draw_xforms(obj_width, focal)
        state = np.random.get_state()
        try:
            np.random.seed((self.img_seed + 7_919 * int(round_idx)) % (2**32))
            return self._draw_xforms(obj_width, focal)
        finally:
            np.random.set_state(state)

    def _draw_xforms(self, obj_width, focal):
        """One EOT transform bank, drawn from NumPy's global stream (as ART does)."""
        return get_transform_params(
            self.num_xforms, self.rotation_range, self.dist_range, self.gamma_range,
            self.crop_percent_range, self.off_x_range, self.off_y_range,
            self.blur_kernels, obj_width, focal,
        )

    def _bank(self, xforms, img, clip_min, clip_max, pts):
        """The precomputed transform bank for ``xforms`` (see ``_fast_tf.py``)."""
        return FastTransforms(
            xforms, self.net_size, img.shape[-2], img.shape[-1], img.shape[-3],
            self.estimator.device, img.dtype, clip_min, clip_max, pts,
        )

    def _autocast(self):
        return (torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None
                else contextlib.nullcontext())

    def _eval_forward(self, batch):
        """Forward used by the success gate only (no gradient needed)."""
        if self.compile_eval and self._eval_fn is None:
            # `estimator.model` was verified to be exactly what `_predict_framework`
            # returns (max|diff| = 0), so compiling it changes nothing but speed.
            self._eval_fn = torch.compile(self.estimator.model)
        fn = self._eval_fn if self.compile_eval else self.estimator.model
        with self._autocast():
            return fn(batch).float()

    def _drive(self, gen):
        """Run a ``perturb_gen``-protocol coroutine alone, serving each request in turn.

        This is how the sequential path (``_perturb``, ``_eval``) executes: the same
        coroutine the batched runner drives, with every request served as its own
        forward (and backward), i.e. :class:`BatchedAttackRunner` at K=1.
        """
        reply = None
        try:
            while True:
                req = gen.send(reply)
                if req[0] == "grad":
                    _, batch, loss_fn, wrt, y_onehot = req
                    with self._autocast():
                        logits, _ = self.estimator._predict_framework(
                            batch.to(self.estimator.device), y_onehot)
                    reply = torch.autograd.grad(loss_fn(logits.float()), wrt)[0]
                else:
                    with torch.no_grad():
                        reply = self._eval_forward(req[1].to(self.estimator.device))
        except StopIteration as stop:
            return stop.value

    def _select_patch(self, grads, mask2d):
        """Lowest mask-normalised |grad*pert| patch, as ART's search would pick.

        ART scans a 31x31 grid of candidate patches in Python, and every candidate
        costs two GPU->CPU syncs (`.item()` and a bool test).  That is ~3.8k syncs
        per mask-reduction round and, once the EOT loop is fast, it dominates the
        whole attack.  This computes every patch sum in two convolutions and takes
        one argmin.

        Tie-breaking matches ART: ``argmin`` returns the first minimum in row-major
        order, which is the same i-then-j order ART scans in.  Candidates whose mask
        is already entirely removed are excluded, exactly as ART's ``> 0`` test does.

        :return: ``(i, j)`` top-left corner, or ``None`` if no candidate remains.
        """
        k, st = int(self.patch_removal_size), int(self.patch_removal_interval)
        ones = torch.ones(1, 1, k, k, device=grads.device, dtype=grads.dtype)
        g_sum = F.conv2d(grads[None, None], ones, stride=st)[0, 0]
        m_sum = F.conv2d(mask2d[None, None].to(grads.dtype), ones, stride=st)[0, 0]
        ratio = torch.where(m_sum > 0, g_sum / m_sum, torch.full_like(g_sum, float("inf")))
        if bool(torch.isinf(ratio).all()):
            return None
        flat = int(ratio.reshape(-1).argmin())
        return (flat // ratio.shape[1]) * st, (flat % ratio.shape[1]) * st

    def _hit(self, logits: torch.Tensor, target_label) -> torch.Tensor:
        """Per-row success test of the gate: the KB triple, or the label alone.

        Subclasses that change what success means override this, and only this;
        :meth:`_eval` and :meth:`_eval_gen` count its ``True`` rows.
        """
        lab, col, shp = split_logits(logits)
        hit = lab.argmax(dim=1) == int(target_label)
        if not self.label_only_gate:
            t_col, t_shp = self.aux_targets(target_label)
            hit = hit & (col.argmax(dim=1) == t_col) & (shp.argmax(dim=1) == t_shp)
        return hit

    def _eval(self, x, x_adv, mask, target_label, y_onehot, xforms, clip_min, clip_max, pts) -> float:
        """Transform-robustness under :meth:`_hit`, scored on the cached bank ``self._ft``.

        ART 1.20.1's signature.  Only ``len(xforms)`` is read from ``xforms``: like
        the in-loop gate, it scores against the bank drawn for the attack.
        """
        return self._drive(self._eval_gen(self._ft, x, x_adv, mask, target_label, len(xforms)))

    def _perturb(self, x, y, mask, obj_width, focal, clip_min, clip_max, pts):
        """ART's per-image attack hook: :meth:`perturb_gen`, driven sequentially."""
        return self._drive(self.perturb_gen(x, y, mask, obj_width, focal, clip_min, clip_max, pts))

    # ------------------------------------------------------------------
    # The attack, as a coroutine.
    #
    # `perturb_gen` is ART 1.20.1's `_perturb`, with its TWO network call sites
    # -- the per-step gradient and the `_eval` gate -- replaced by `yield`s.
    # Run alone through `_drive` it is the sequential attack (`--batch-k 0`);
    # `BatchedAttackRunner` drives several at once and changes only HOW an
    # image's tensors reach the GPU (concatenated with other images' tensors into
    # one forward/backward), never WHAT is computed for that image.
    #
    # Protocol, request -> reply:
    #   ("grad", batch, loss_fn, wrt, y_onehot) -> d(sum_over_batch loss)/d wrt
    #   ("eval", batch)                          -> logits, no grad
    # ------------------------------------------------------------------

    def _avg_grad_gen(self, ft, img, adv_img, mask_tensor, n_xforms, target_label,
                      y_onehot_tensor):
        """Mean gradient of the objective over the bank's ``n_xforms`` transforms.

        [vs ART] ART runs one forward+backward per transform; this stacks a chunk of
        transforms and takes one backward, which is equivalent because
        ``grad(sum_i L_i) == sum_i grad(L_i)``.  Exact for any grouping the driver chooses: the driver sums the K images'
        losses and takes ONE backward, and ``grad(sum_i L_i) == sum_i grad(L_i)``
        because the K graphs are disjoint -- image i's loss has zero derivative
        with respect to image j's ``adv_img``.  The per-image reduction stays
        ``sum`` over transforms followed by a divide by ``n_xforms``; nothing
        divides by the batch size, so admitting more images does not rescale any
        image's gradient.
        """
        total = torch.zeros_like(adv_img)
        for i in range(0, n_xforms, self.xform_chunk):
            batch = ft.apply(self._as4d(img), self._as4d(adv_img), mask_tensor,
                             range(i, min(i + self.xform_chunk, n_xforms)))
            loss_fn = lambda lg, t=target_label: self._logic_loss_batch(lg.float(), t)  # noqa: E731
            total = total + (yield ("grad", batch, loss_fn, adv_img, y_onehot_tensor))
        return total / n_xforms

    def _eval_gen(self, ft, x, x_adv, mask, target_label, n_xforms):
        """The transform-robustness success gate: fraction of the bank passing :meth:`_hit`."""
        if len(x_adv.shape) == 4:
            x_adv = x_adv.squeeze(0)
        successes = 0
        for i in range(0, n_xforms, self.xform_chunk):
            with torch.no_grad():
                batch = ft.apply(self._as4d(x), self._as4d(x_adv), mask,
                                 range(i, min(i + self.xform_chunk, n_xforms)))
            logits = yield ("eval", batch)
            successes += int(self._hit(logits, target_label).sum().item())
        return successes / n_xforms

    def perturb_gen(self, x, y, mask, obj_width, focal, clip_min, clip_max, pts):
        """ART's ``_perturb`` for one example, with its network calls yielded.

        Same signature and return value as ART's ``_perturb``; it must be driven,
        by :meth:`_drive` (sequential) or :class:`BatchedAttackRunner`.  Deviations
        from ART are marked ``[vs ART]``.
        """
        x = (x.copy() - clip_min) / (clip_max - clip_min)

        mask = mask / np.max(mask)
        mask = np.where(mask > 0.5, 1.0, 0.0)

        x_copy = x.copy()
        mask_copy = mask.copy()
        y_onehot = y.copy()
        y = np.argmax(y, axis=0)

        img = torch.tensor(x_copy, requires_grad=True, device=self.estimator.device)
        mask_tensor = torch.tensor(mask_copy, requires_grad=True,
                                   device=self.estimator.device).to(img.dtype)
        y_onehot_tensor = torch.tensor(y_onehot, requires_grad=True,
                                       device=self.estimator.device)

        # [vs ART] Pin this image's randomness to img_seed (no-op when img_seed is
        # None). See _seed_streams.
        rng_t = self._seed_streams()

        xforms = self._draw_xforms(obj_width, focal)
        n_xforms = len(xforms)

        # [vs ART] Precompute the transform bank (perspective matrices and blur
        # kernels depend only on the xform parameters, not on the image, yet ART
        # rebuilds them every step). Bit-identical to transform_wb. Kept on `self`
        # as well as locally: the driver re-scores the finished adversarial through
        # `_eval`, which reads `self._ft`.
        self._ft = ft = self._bank(xforms, img, clip_min, clip_max, pts)

        target_label = y
        rounds = 0
        transform_robustness = -1.0
        prev_attack = img.detach().clone()
        while True:
            # [vs ART] --resample-xforms. ART optimises all ~140 rounds against the
            # one bank drawn above, which is textbook EOT overfitting. When on, the
            # bank is redrawn at the top of every round after the first. The redraw
            # happens BETWEEN yields, so it must not touch the global NumPy stream --
            # _resample_xform_bank does it under a saved/restored state keyed on
            # (img_seed, round), which makes the bank independent of which images
            # share this batch. No-op when off.
            if self.resample_xforms and rounds > 0:
                xforms = self._resample_xform_bank(obj_width, focal, rounds)
                self._ft = ft = self._bank(xforms, img, clip_min, clip_max, pts)
            adv_img = img.detach().clone()
            adv_img = torch.where(mask_tensor > 0.5, prev_attack, adv_img)
            rand_start = (
                torch.FloatTensor(*img.size())
                .uniform_(self.rand_start_epsilon_range[0], self.rand_start_epsilon_range[1],
                          generator=rng_t)
                .to(adv_img.device)
            )
            adv_img = (adv_img + mask_tensor * rand_start).detach()
            adv_img = torch.clamp(adv_img, 0, 1).to(img.dtype)
            adv_img.requires_grad = True
            final_avg_grad = torch.zeros(img.size())

            loop_length = self.steps if rounds > 0 else self.first_steps
            _t_round = time.time()
            _steps_used = 0
            for _ in range(loop_length):
                avg_grad = yield from self._avg_grad_gen(
                    ft, img, adv_img, mask_tensor, n_xforms, target_label, y_onehot_tensor)

                avg_grad_sign = avg_grad.clone()
                avg_grad_sign = torch.sign(avg_grad_sign)
                avg_grad_sign[torch.isnan(avg_grad_sign)] = 0
                adv_img = adv_img - mask_tensor * self.step_size * avg_grad_sign

                adv_img = adv_img.clamp(0, 1)
                transform_robustness = yield from self._eval_gen(
                    ft, img.detach().clone(), adv_img, mask_tensor, target_label, n_xforms)
                final_avg_grad = avg_grad
                _steps_used += 1
                if transform_robustness >= self.min_tr:
                    break

            self.trace.append(dict(
                round=rounds, steps=_steps_used, tr=float(transform_robustness),
                mask_px=int((mask_tensor[0] > 0.5).sum().item()),
                secs=round(time.time() - _t_round, 1)))
            if self.verbose:
                _r = self.trace[-1]
                print(f"      round {_r['round']:3d} steps={_r['steps']:4d} "
                      f"tr={_r['tr']:.3f} mask_px={_r['mask_px']:5d} "
                      f"{_r['secs']:.1f}s", flush=True)
            if transform_robustness < self.min_tr:
                break

            prev_attack = adv_img.detach().clone()

            pert = adv_img - img
            final_avg_grad[torch.isnan(final_avg_grad)] = 0
            final_avg_grad = mask_tensor * final_avg_grad * pert
            pixelwise_avg_grads = torch.sum(torch.abs(final_avg_grad), dim=0)

            # [vs ART] Vectorised patch search (see _select_patch). Selection is
            # identical; only the ~3.8k per-round GPU syncs are gone. ART zeroes the
            # patch in channel 0 and, for a 3-channel image, in channels 1 and 2;
            # the mask has the image's channel count, so that is every channel.
            for _ in range(self.num_patches_to_remove):
                min_patch_grad_idx = self._select_patch(pixelwise_avg_grads, mask_tensor[0])
                if min_patch_grad_idx is None:
                    break
                i, j = min_patch_grad_idx
                mask_tensor[
                    :,
                    int(round(i)) : int(round(i + self.patch_removal_size)),
                    int(round(j)) : int(round(j + self.patch_removal_size)),
                ] = 0

            rounds += 1

        out = prev_attack.detach().clone().cpu().numpy()
        adversarial = np.clip(out.copy() * (clip_max - clip_min) + clip_min, clip_min, clip_max)
        return adversarial


# ---------------------------------------------------------------------------
# Held-out robustness
# ---------------------------------------------------------------------------
def held_out_views(x_adv_np, device, n_samples=50, seed=1234, image_size=64):
    """``n_samples`` fresh views of one adversarial, drawn from FIXED's ranges.

    Fresh transforms, not the ones GRAPHITE optimised against: rotation, scale,
    offset, gamma and blur from a fixed-seed generator, rotation+crop+offset
    approximated as one affine warp (``FIXED``'s ``dist_range`` is ``(0, 0)``).
    Every held-out robustness number of the GRAPHITE scripts is computed on these
    views (``held_out_stats``; ``graphite_hpo_v2.held_out_robust_success``).
    """
    import kornia

    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.from_numpy(x_adv_np).to(device).repeat(n_samples, 1, 1, 1)
    angles = (torch.rand(n_samples, generator=g) * 60.0 - 30.0).to(device)
    scales = (1.0 + (torch.rand(n_samples, generator=g) * 2 - 1) * 0.03125).to(device)
    off_x = ((torch.rand(n_samples, generator=g) * 2 - 1) * 0.03125 * image_size).to(device)
    off_y = ((torch.rand(n_samples, generator=g) * 2 - 1) * 0.03125 * image_size).to(device)
    gammas = (1.0 + torch.rand(n_samples, generator=g)).to(device)
    blur_choices = torch.randint(0, 2, (n_samples,), generator=g)

    center = torch.tensor([[image_size / 2, image_size / 2]], device=device).repeat(n_samples, 1)
    M = kornia.geometry.transform.get_rotation_matrix2d(
        center, angles, scales.unsqueeze(1).repeat(1, 2))
    M[:, :, 2] += torch.stack([off_x, off_y], dim=1)
    xw = kornia.geometry.transform.warp_affine(
        x, M, dsize=(image_size, image_size), padding_mode="border")
    xg = kornia.enhance.adjust_gamma(xw.clamp(0, 1), gammas)
    out = xg.clone()
    m = blur_choices == 1
    if m.any():
        out[m] = kornia.filters.gaussian_blur2d(xg, (3, 3), (1.0, 1.0))[m]
    return out.clamp(0, 1)


@torch.no_grad()
def held_out_stats(model, x_adv_np, kb_color, kb_shape, device, target=None,
                   n_samples=50, seed=1234):
    """Fraction of fresh views that are KB-consistent (and, if given, hit ``target``).

    :return: ``(consistent_rate, label_hit_rate, hit_and_consistent_rate)``; the
        last two are ``-1.0`` when ``target is None``, which is the untargeted arm.
    """
    views = held_out_views(x_adv_np, device, n_samples=n_samples, seed=seed)
    lab, col, shp = split_logits(model(views))
    pl = lab.argmax(1)
    exp_c = torch.tensor([int(kb_color[int(i)]) for i in pl.tolist()], device=device)
    exp_s = torch.tensor([int(kb_shape[int(i)]) for i in pl.tolist()], device=device)
    consistent = (col.argmax(1) == exp_c) & (shp.argmax(1) == exp_s)
    if target is None:
        return consistent.float().mean().item(), -1.0, -1.0
    hit = pl == int(target)
    return (consistent.float().mean().item(), hit.float().mean().item(),
            (hit & consistent).float().mean().item())


# ----------------------------------------------------------------------------
# Multi-image batched runner
# ----------------------------------------------------------------------------


def prepare_generate(attack, x, target, mask, clip_min=0.0, clip_max=1.0):
    """The part of ART's ``GRAPHITEWhiteboxPyTorch.generate`` that precedes ``_perturb``.

    Reproduced here (not reimplemented: compare
    ``art/attacks/evasion/graphite/graphite_whitebox_pytorch.py``) because the
    batched runner drives ``perturb_gen`` directly and so never enters
    ``generate``.  Covers the one-hot round trip, the mask broadcast, the dtype
    cast and the ``use_logits`` probe.

    :return: ``(x_i, y_onehot_i, mask_i)`` -- the three per-image arrays ``_perturb``
        and ``perturb_gen`` take.
    """
    from art.config import ART_NUMPY_DTYPE
    from art.utils import check_and_transform_label_format, is_probability
    from art.attacks.evasion.graphite.utils import convert_to_network

    y = check_and_transform_label_format(np.array([int(target)], dtype=np.int64),
                                         attack.estimator.nb_classes)
    x_adv = x.astype(ART_NUMPY_DTYPE)
    if len(mask.shape) == len(x.shape):
        mask = mask.astype(ART_NUMPY_DTYPE)
    else:
        mask = np.array([mask.astype(ART_NUMPY_DTYPE)] * x.shape[0])

    y_pred = attack.estimator.predict(
        np.transpose(
            convert_to_network(np.transpose(x_adv[0], (1, 2, 0)), attack.net_size,
                               clip_min, clip_max)[np.newaxis, :, :, :],
            (0, 3, 1, 2),
        )
    )
    attack.use_logits = not is_probability(y_pred)
    return x_adv[0], y[0], mask[0]


class BatchedAttackRunner:
    """Runs up to ``max_active`` ``perturb_gen`` coroutines against one GPU call.

    Each tick: collect every active generator's pending request, group by kind,
    concatenate the same-kind requests into ONE forward (and, for gradient
    requests, one backward over the summed losses), split the result and send each
    generator its own slice.  A generator that returns is removed and the next
    queued image takes its place immediately, so the batch stays full rather than
    being padded by finished images.

    Requests of different kinds in the same tick are served as two batched calls;
    they are not merged.

    Why this is exact:

    * the K per-image graphs are disjoint, so ``grad(sum_i L_i)`` restricted to
      image i is ``grad(L_i)`` -- one backward over the sum gives every image the
      gradient it would have got alone;
    * every reduction is ``sum`` over an image's own transforms followed by a
      divide by that image's ``num_xforms``; nothing divides by the batch size, so
      K does not rescale anything;
    * the models are in ``eval()`` mode (asserted below), so BatchNorm uses running
      statistics and no image can influence another through a batch statistic;
    * each image's transform bank and random starts come from streams seeded by
      that image alone (``img_seed``), so they do not depend on the schedule.

    What is left is cuDNN's freedom to pick a different kernel at a different batch
    size.  That is a numerical difference, not an algorithmic one, and it is what
    the K=4/K=8 equivalence runs measure.
    """

    def __init__(self, template_attack, max_active: int = 4, channels_last: bool = False):
        self.attack = template_attack
        self.estimator = template_attack.estimator
        self.max_active = int(max_active)
        self.channels_last = bool(channels_last)
        self.device = self.estimator.device
        self._assert_eval_mode()
        self._check_preprocessing()
        if self.channels_last:
            # Opt-in: measured to help only at large batch size. Off by default.
            self.estimator.model.to(memory_format=torch.channels_last)
        # Call and row counters, for the throughput report.
        self.stats = {"grad_calls": 0, "grad_rows": 0, "eval_calls": 0, "eval_rows": 0}
        self.elapsed: dict[int, float] = {}

    def _assert_eval_mode(self):
        """Refuse to run with any module in training mode.

        With BatchNorm in train mode a batched forward would normalise over the
        concatenated K x num_xforms rows, coupling the images and making batching
        genuinely non-equivalent rather than merely numerically different.
        """
        training = [n for n, m in self.estimator.model.named_modules() if m.training]
        if training:
            raise RuntimeError(
                "BatchedAttackRunner requires eval() mode on every submodule; these "
                f"are training: {training[:5]}{'...' if len(training) > 5 else ''}"
            )

    def _check_preprocessing(self):
        """Batching is only exact if the estimator's preprocessing is per-sample."""
        from art.preprocessing.standardisation_mean_std.pytorch import (
            StandardisationMeanStdPyTorch,
        )
        ops = getattr(self.estimator, "preprocessing_operations", [])
        bad = [o for o in ops if not isinstance(o, StandardisationMeanStdPyTorch)]
        if bad:
            raise RuntimeError(
                "BatchedAttackRunner needs elementwise (per-sample) preprocessing; "
                f"estimator has {bad}"
            )

    def _cat(self, batches):
        big = batches[0] if len(batches) == 1 else torch.cat(batches, dim=0)
        big = big.to(self.device)
        if self.channels_last:
            big = big.contiguous(memory_format=torch.channels_last)
        return big

    def _serve_grad(self, reqs):
        sizes = [r[1].shape[0] for r in reqs]
        big = self._cat([r[1] for r in reqs])
        self.stats["grad_calls"] += 1
        self.stats["grad_rows"] += int(big.shape[0])
        with self.attack._autocast():
            # `y` is only threaded through the (elementwise) preprocessing and the
            # return value is discarded, so any image's one-hot serves for the batch.
            logits, _ = self.estimator._predict_framework(big, reqs[0][4])
        logits = logits.float()
        total, wrts, off = None, [], 0
        for r, n in zip(reqs, sizes):
            loss = r[2](logits[off:off + n])
            off += n
            total = loss if total is None else total + loss
            wrts.append(r[3])
        return list(torch.autograd.grad(total, wrts))

    def _serve_eval(self, reqs):
        sizes = [r[1].shape[0] for r in reqs]
        with torch.no_grad():
            big = self._cat([r[1] for r in reqs])
            self.stats["eval_calls"] += 1
            self.stats["eval_rows"] += int(big.shape[0])
            logits = self.attack._eval_forward(big)
        out, off = [], 0
        for n in sizes:
            out.append(logits[off:off + n])
            off += n
        return out

    def run(self, jobs):
        """Drive ``jobs`` to completion, yielding ``(index, adversarial)`` as each ends.

        ``jobs`` is a list of ``(attack, kwargs)``; ``kwargs`` is what
        ``perturb_gen`` takes.  Results come out in completion order, not job
        order, and the caller is expected to key on the returned index.
        """
        queue = list(enumerate(jobs))
        active: list[list] = []  # [job_index, generator, request, reply]
        admitted: dict[int, float] = {}
        while queue or active:
            while queue and len(active) < self.max_active:
                ji, (attack, kwargs) = queue.pop(0)
                gen = attack.perturb_gen(**kwargs)
                admitted[ji] = time.time()
                try:
                    active.append([ji, gen, next(gen), None])
                except StopIteration as stop:  # pragma: no cover - 0-round attack
                    self.elapsed[ji] = time.time() - admitted[ji]
                    yield ji, stop.value
            if not active:
                break
            by_kind: dict[str, list[list]] = {}
            for slot in active:
                by_kind.setdefault(slot[2][0], []).append(slot)
            for kind, slots in by_kind.items():
                serve = self._serve_grad if kind == "grad" else self._serve_eval
                for slot, reply in zip(slots, serve([s[2] for s in slots])):
                    slot[3] = reply
            still_active = []
            for slot in active:
                try:
                    slot[2] = slot[1].send(slot[3])
                    slot[3] = None
                    still_active.append(slot)
                except StopIteration as stop:
                    # Slot residency, not solo attack cost: it includes time spent
                    # sharing a GPU call with co-tenants. Throughput is the wall-clock
                    # of the whole run over the number of pairs.
                    self.elapsed[slot[0]] = time.time() - admitted[slot[0]]
                    yield slot[0], stop.value
            active = still_active
