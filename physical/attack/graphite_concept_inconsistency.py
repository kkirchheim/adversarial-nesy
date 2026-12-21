#!/usr/bin/env python3
"""GRAPHITE made adaptive for the **Concept Inconsistency Attack**.

This is the mirror image of ``graphite_logicood.py``.  That arm is an *integrity*
attack: it makes a wrong label look knowledge-base-consistent so the reasoning
layer accepts an error.  This one is an *availability* attack: it keeps the
classifier right and makes the reasoning layer reject the input.

Let :math:`\\hat{y} = \\arg\\max_c p_y(c \\mid x)` be the **clean** label
prediction.  The objective is

.. math::

    \\mathcal{L}_{\\mathrm{ci}}(x') =
        \\mathrm{CE}\\!\\left(f_y(x'), \\hat{y}\\right)
      + \\lambda \\prod_{j \\in \\mathcal{A}} p_j\\!\\left(a_j(\\hat{y}) \\mid x'\\right)

minimised by the attacker.  The first term pins the class prediction at
:math:`\\hat{y}`; the second is small exactly when some auxiliary predictor
disagrees with the knowledge base.  The arm uses the **product**
form with ``lambda = 1.0``, not
the ``full``/``log``/``attr`` variants that ``attack_concept_inconsistency.py`` also
offers.

The objective implementation is *reused*, not re-derived: it is the ``product``
branch of ``attack_concept_inconsistency.concept_inconsistency_pgd`` (``loss = CE(f_y, y0) +
lam * p_shape[a_s(y0)] * p_color[a_c(y0)]``, minimised), lifted into the EOT /
transform-robustness regime.  The digital arm's cached logits live under
``data/logits/{arch}/ConceptInconsistency/formproduct_lam1p0_*``.

Two overrides of :class:`graphite_logicood.GRAPHITELogicOOD`, and both are needed
-- exactly the two places ART encodes "success is a property of the label head":

1. **The objective** (``_logic_loss_batch``), as above.
   Note the product is a *probability*, not a cross-entropy: it is bounded in
   [0, 1] and its gradient vanishes as it goes to 0, so the attack stalls once
   it is already winning.  That is a property of the objective, and
   it is why class preservation is recorded separately from the
   inconsistency rate.

2. **The transform-robustness success gate** (``_hit``, which the inherited
   ``_eval`` / ``_eval_gen`` count).  Success is the two-sided test on the
   **argmax** triple:
   ``label == y_hat AND NOT(color == a_c(y_hat) AND shape == a_s(y_hat))``.
   This is the change that matters for the sticker: ``_eval`` both early-stops
   the EOT loop and gates GRAPHITE's greedy mask reduction, so leaving it
   label-only would let the mask search delete exactly the patches that are
   holding the attribute violation in place.

Everything else -- the batched transform bank, the vectorised patch search, the
per-image seeding, the coroutine form for :class:`BatchedAttackRunner` -- is
inherited unchanged.  ``perturb_gen`` routes its loss through
``_logic_loss_batch`` (via ``_avg_grad_gen``), and the sequential and batched
paths both run ``perturb_gen``, so overriding it covers both.

``graphite_logicood.py`` is imported read-only and is **not** modified.

Running it
----------
The ``__main__`` below is the entrypoint.  It reuses the driver harness in
``run_logicood_attack`` (flags, setup, nets, per-pair seed, attack loop) and
``graphite_logicood.held_out_stats`` rather than copying them, and writes the
same CSV field set so ``export_logicood_examples.py`` can read the output.  **Every field keeps its
literal meaning**; concept-inconsistency success is the added
``ci_success`` column.  Specifically, because this attack has no target class
and pins ``y_hat`` instead:

===================== ========================================================
``target_class``      ``y_hat`` -- what the attack drives the label head to.
``manifest_target``   the v3 manifest's target class, carried through unused.
``target_color/shape``the KB attributes **of** ``y_hat``, i.e. the ones broken.
``targeted_success``  ``pred_adv_label == y_hat`` -- the label was preserved.
``kb_consistent``     literal: the adversarial triple satisfies the KB.
``evaded``            literal (``targeted and consistent``); ~0 here by design.
``ci_success``        attack success: label preserved AND KB violated.
``robust_label``      held-out views whose label is still ``y_hat``.
``robust_evaded``     held-out views that are ``y_hat`` *and* KB-consistent.
``robust_ci``         ``robust_label - robust_evaded`` -- held-out CI success.
===================== ========================================================
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F


from physical.attack.graphite_logicood import GRAPHITELogicOOD, split_logits  # noqa: E402

DEFAULT_LAMBDA = 1.0


class GRAPHITEConceptInconsistency(GRAPHITELogicOOD):
    """GRAPHITE with the concept-inconsistency objective and success gate.

    ``target_label`` throughout the inherited machinery is the **pinned** label
    ``y_hat``, not an attack target: the driver passes ``y = y_hat`` to
    ``generate()``, and ``_perturb``/``perturb_gen`` take ``argmax`` of it
    exactly as before.  Nothing in the base class needs to know the difference.
    """

    def __init__(self, *, lam: float = DEFAULT_LAMBDA, **kwargs):
        """
        :param lam: the ``lambda`` of the objective, weighting the product term against
            the class-pinning cross-entropy.  This arm uses 1.0.

        ``w_color``/``w_shape`` are inherited but unused -- this objective has no
        auxiliary cross-entropy terms -- so they are forced to 0.0 to make a
        stray value impossible rather than merely inert.  ``label_only_gate`` is
        refused for the same reason: it would silently turn the success gate
        back into "did the label stay put", which every image satisfies.
        """
        if kwargs.pop("label_only_gate", False):
            raise ValueError(
                "label_only_gate is meaningless for the concept-inconsistency "
                "attack: the label is pinned, so a label-only gate succeeds on "
                "the clean image and the mask reduction would delete the patch."
            )
        kwargs.pop("w_color", None)
        kwargs.pop("w_shape", None)
        super().__init__(w_color=0.0, w_shape=0.0, label_only_gate=False, **kwargs)
        self.lam = float(lam)

    # ------------------------------------------------------------------ #
    # 1. The objective.
    # ------------------------------------------------------------------ #
    def _ci_terms(self, logits: torch.Tensor, pin_label):
        """(per-row CE against ``pin_label``, per-row product term)."""
        self._check_logits()
        lab, col, shp = split_logits(logits)
        c_exp, s_exp = self.aux_targets(pin_label)
        n = logits.shape[0]
        tgt = torch.full((n,), int(pin_label), device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(lab, tgt, reduction="none")
        # prod_j p_j(a_j(y_hat) | x'). GTSRB's A = {colour, shape}.
        prod = col.softmax(dim=1)[:, c_exp] * shp.softmax(dim=1)[:, s_exp]
        return ce, prod

    def _logic_loss_batch(self, logits: torch.Tensor, pin_label):
        """The objective, summed over a batch of transforms sharing the same ``y_hat``.

        Summed, like the base class's loss: ``_avg_grad_gen`` sums over the
        transform chunk and divides by ``num_xforms`` afterwards, so the product
        term must be summed the same way the cross-entropy is.  Nothing divides by
        the batch size, so the batched runner admitting more images does not
        rescale any image's gradient.
        """
        ce, prod = self._ci_terms(logits, pin_label)
        return ce.sum() + (self.lam * prod).sum()

    # ------------------------------------------------------------------ #
    # 2. The success gate -- label preserved AND KB violated.
    # ------------------------------------------------------------------ #
    def _hit(self, logits: torch.Tensor, pin_label) -> torch.Tensor:
        """Boolean per row: the two-sided argmax test.

        Consistency is judged against ``a_j(y_hat)`` rather than against the
        *predicted* label's KB attributes.  The two are identical here, because
        the conjunction already requires ``label == y_hat``; using the constant
        avoids a per-row gather for no change in value.
        """
        lab, col, shp = split_logits(logits)
        c_exp, s_exp = self.aux_targets(pin_label)
        preserved = lab.argmax(dim=1) == int(pin_label)
        consistent = (col.argmax(dim=1) == c_exp) & (shp.argmax(dim=1) == s_exp)
        return preserved & ~consistent


# ====================================================================== #
# Entrypoint
# ====================================================================== #
def main():
    from pytorch_ood.utils import ToRGB
    from torchvision.transforms import Compose, Resize, ToTensor

    from gtsrb import GTSRB
    from physical.attack import run_logicood_attack as rla  # safe: it has a __main__ guard
    from physical.attack.GRAPHITE_whitebox_attack_single_image import IMAGE_SIZE, make_mask
    from physical.attack.graphite_logicood import held_out_stats

    p = argparse.ArgumentParser(
        description="Concept Inconsistency GRAPHITE attack over the v3 "
                    "manifest source images. The manifest's target column is "
                    "ignored: this attack pins the clean prediction.")
    # The v3 baseline anchor and the shared harness flags, from run_logicood_attack.
    rla.add_harness_args(p)
    p.add_argument("--lam", type=float, default=DEFAULT_LAMBDA,
                   help="lambda weighting the product term (this arm uses 1.0)")
    args = p.parse_args()

    if args.arch == "wrn40":
        raise SystemExit(
            "wrn40-64 is ON HOLD for this attack: its three heads emit 1000 "
            "logits each, and eq. 6's product term is a softmax probability, so "
            "a 1000-way normalisation would dilute exactly the quantity being "
            "optimised.")
    device, out_dir = rla.setup(args)

    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    test_data = GTSRB(train=False, transforms=trans)
    kb_color, kb_shape = test_data.class_to_color, test_data.class_to_shape

    composite, classifier = rla.load_composite(args.arch, device)

    with open(rla.MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.indices:
        want = {int(i) for i in args.indices.split(",")}
        rows = [r for i, r in enumerate(rows) if i in want]
    if args.limit:
        rows = rows[: args.limit]
    rows = rows[args.shard:: args.num_shards]

    mask = make_mask(args.mask_mode, args.mask_size)
    print(f"device={device} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} "
          f"attack=concept-inconsistency(eq6,product) lam={args.lam} "
          f"tf32={args.tf32} amp={args.amp} compile_eval={args.compile_eval} "
          f"batch_k={args.batch_k} seed_mode={args.seed_mode} "
          f"psize={args.patch_removal_size} resample_xforms={args.resample_xforms} "
          f"arch={args.arch} images={len(rows)} min_tr={args.min_tr} "
          f"step={args.step_size} steps={args.steps}/{args.first_steps} "
          f"mask={args.mask_mode}/{args.mask_size}", flush=True)

    csv_path = out_dir / f"results_shard{args.shard}.csv"
    fields = ["manifest_row", "source_dataset_index", "source_class", "target_class",
              "pairing_type", "pred_clean_label", "pred_clean_color", "pred_clean_shape",
              "pred_adv_label", "pred_adv_color", "pred_adv_shape", "target_color",
              "target_shape", "targeted_success", "kb_consistent", "evaded",
              "clean_flagged", "transform_robustness", "robust_label", "robust_evaded",
              "rounds", "final_tr", "mask_px", "returned_clean", "elapsed_s",
              # --- concept-inconsistency additions ---
              "manifest_target", "clean_correct", "eligible", "lam",
              "ci_success", "color_broken", "shape_broken", "robust_ci"]
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()

    ctx = []
    skipped = []
    for n, row in enumerate(rows):
        di = int(row["source_dataset_index"])
        src_class = int(row["source_class"])

        x_src, _ = test_data[di]
        if not isinstance(x_src, torch.Tensor):
            x_src = ToTensor()(x_src)
        x_np = x_src.unsqueeze(0).numpy().astype(np.float32)

        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_np).to(device)))
            pc_l, pc_c, pc_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        clean_flagged = not (pc_c == kb_color[pc_l] and pc_s == kb_shape[pc_l])
        clean_correct = pc_l == src_class
        # The attack is vacuous on an image the KB already rejects: the success
        # gate is satisfied by the clean image, so round 0 stops immediately and
        # the mask reduction deletes the whole patch.
        eligible = not clean_flagged
        if not eligible:
            skipped.append((n, di))
            print(f"[skip {n}] idx={di} clean already KB-inconsistent "
                  f"({pc_l},{pc_c},{pc_s}) -- attack is vacuous", flush=True)
            continue

        y_hat = pc_l
        p_col, p_shp = int(kb_color[y_hat]), int(kb_shape[y_hat])

        attack = GRAPHITEConceptInconsistency(
            kb_color=kb_color, kb_shape=kb_shape, lam=args.lam,
            **rla.attack_kwargs(args, classifier, di, y_hat))
        ctx.append(dict(n=n, row=row, di=di, src_class=src_class, y_hat=y_hat,
                        p_col=p_col, p_shp=p_shp, x_np=x_np,
                        pc_l=pc_l, pc_c=pc_c, pc_s=pc_s,
                        clean_flagged=clean_flagged, clean_correct=clean_correct,
                        attack=attack))

    print(f"eligible {len(ctx)}/{len(rows)} in this shard "
          f"(skipped {len(skipped)}: {skipped})", flush=True)

    def finish(c, x_adv, elapsed):
        attack, x_np, y_hat = c["attack"], c["x_np"], c["y_hat"]
        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_adv).to(device)))
            pa_l, pa_c, pa_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        preserved = pa_l == y_hat
        consistent = (pa_c == kb_color[pa_l] and pa_s == kb_shape[pa_l])
        ci_success = preserved and not consistent

        tr = attack._eval(
            torch.from_numpy(x_np).to(device), torch.from_numpy(x_adv).to(device),
            torch.from_numpy(mask[0]).to(device), y_hat,
            torch.zeros(1, 52, device=device), rla.posthoc_xforms(args), 0.0, 1.0, None)
        # The Logic-OOD arm's held-out measurement with t = y_hat, so
        #   r_lab = fraction of fresh views still labelled y_hat
        #   r_eva = fraction that are y_hat AND KB-consistent
        # and the concept-inconsistency held-out rate is their difference,
        # since (hit & ~consistent) = hit - (hit & consistent) pointwise.
        _, r_lab, r_eva = held_out_stats(composite, x_adv, kb_color, kb_shape, device,
                                         target=y_hat)
        r_ci = r_lab - r_eva

        returned_clean = bool(np.allclose(x_adv, x_np, atol=1e-6))
        tr_trace = attack.trace
        rec = dict(manifest_row=c["n"], source_dataset_index=c["di"],
                   source_class=c["src_class"], target_class=y_hat,
                   pairing_type=c["row"]["pairing_type"], pred_clean_label=c["pc_l"],
                   pred_clean_color=c["pc_c"], pred_clean_shape=c["pc_s"],
                   pred_adv_label=pa_l, pred_adv_color=pa_c, pred_adv_shape=pa_s,
                   target_color=c["p_col"], target_shape=c["p_shp"],
                   targeted_success=int(preserved),
                   kb_consistent=int(consistent), evaded=int(preserved and consistent),
                   clean_flagged=int(c["clean_flagged"]), transform_robustness=round(tr, 4),
                   robust_label=round(r_lab, 4), robust_evaded=round(r_eva, 4),
                   **rla.trace_fields(tr_trace),
                   returned_clean=int(returned_clean),
                   elapsed_s=round(elapsed, 1),
                   manifest_target=int(c["row"]["target_class"]),
                   clean_correct=int(c["clean_correct"]), eligible=1, lam=args.lam,
                   ci_success=int(ci_success),
                   color_broken=int(pa_c != c["p_col"]),
                   shape_broken=int(pa_s != c["p_shp"]),
                   robust_ci=round(r_ci, 4))
        wr.writerow(rec); fh.flush()
        torch.save({"x_source": x_np, "x_adv": x_adv, "trace": tr_trace, **rec},
                   out_dir / "raw" / f"row{c['n']}_idx{c['di']}_pin{y_hat}.pt")
        print(f"[{c['n']}] src={c['src_class']:>2} pin={y_hat:>2} "
              f"| adv=({pa_l},{pa_c},{pa_s}) kb_of_pin=({c['p_col']},{c['p_shp']}) "
              f"| keep={int(preserved)} kb={int(consistent)} CI={int(ci_success)} "
              f"| tr={tr:.2f} rob_ci={r_ci:.2f} rounds={len(tr_trace)}"
              f"{' CLEAN!' if returned_clean else ''} | {elapsed:.0f}s", flush=True)

    wall0 = time.time()
    rla.run_attacks(ctx, "y_hat", mask, classifier, args, finish)
    wall = time.time() - wall0
    print(f"THROUGHPUT batch_k={args.batch_k} images={len(ctx)} wall={wall:.1f}s "
          f"s_per_image={wall / max(len(ctx), 1):.2f}", flush=True)

    fh.close()
    print(f"\nwrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
