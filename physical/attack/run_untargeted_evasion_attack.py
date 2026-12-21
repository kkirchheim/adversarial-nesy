#!/usr/bin/env python3
"""Run the Untargeted Evasion GRAPHITE arm, and its label-only control.

Population
----------
The 129 pre-registered rows of ``lisa_evasion_manifest.csv`` (see
``select_lisa_evasion_samples.py``): LISA near-OOD traffic signs on which the
GTSRB ``resnet18-64`` heads already produce a **KB-violating** argmax triple, so
Logic-OOD's hard flag fires on the clean image.  The source tensors travel with
the manifest in ``lisa_evasion_images.pt``, so this script needs neither the LISA
tree nor the torchvision transform stack to reproduce them.

Two arms, identical in everything but the objective and the success gate
-------------------------------------------------------------------------
``--arm evasion``
    :class:`graphite_untargeted_evasion.GRAPHITEUntargetedEvasion`.  Objective is
    the differentiable satisfaction score S; success is "the argmax triple
    satisfies the GTSRB KB".  No target class exists.

``--arm control``
    Stock label-only GRAPHITE through the same harness
    (``GRAPHITELogicOOD`` with ``w_color = w_shape = 0`` and ART's original
    label-only gate) -- i.e. ``run_logicood_attack.py --baseline``.  It answers
    the question the evasion arm cannot answer alone: does *any* GRAPHITE patch
    make these images incidentally KB-consistent?

    On OOD input there is no ground-truth class to move away from, so a target has
    to be supplied.  **It is uniform-random**, matching
    ``select_v3_samples.py`` (``rng.choice``).  The target is
    drawn once, with a recorded seed, into the manifest's ``target_class`` column --
    never at attack time.  The excluded class is the clean argmax GTSRB label.

    ``--control-target runnerup`` selects the runner-up class instead, so that arm can be
    run beside the uniform-random one.

Config is the v3 baseline anchor, taken from ``run_logicood_attack`` and
``graphite_hpo_v2.FIXED`` rather than retyped, so every arm in the family differs
only in the attack.
"""

import argparse
import csv
import time

import numpy as np
import torch

import paths  # noqa: E402

from gtsrb import GTSRB  # noqa: E402
from mln import TrafficSignMLN  # noqa: E402
from physical.attack.GRAPHITE_whitebox_attack_single_image import make_mask  # noqa: E402
from physical.attack.graphite_logicood import held_out_stats, split_logits  # noqa: E402
from physical.attack.graphite_untargeted_evasion import (  # noqa: E402
    GRAPHITELabelOnlyGuarded, GRAPHITEUntargetedEvasion,
)
# The shared driver harness (module has a __main__ guard, so importing it is
# inert): flags, setup, net loader, per-pair seed, the v3 anchor, the attack loop.
from physical.attack import run_logicood_attack as rl  # noqa: E402

MANIFEST_PATH = paths.physical_results() / "lisa_evasion_manifest.csv"
IMAGES_PATH = paths.physical_results() / "lisa_evasion_images.pt"


def parse_args():
    p = argparse.ArgumentParser()
    rl.add_harness_args(p)
    p.add_argument("--arm", required=True, choices=["evasion", "control"])
    p.add_argument("--manifest", default=str(MANIFEST_PATH))
    p.add_argument("--images", default=str(IMAGES_PATH))
    p.add_argument("--kind", default="", help="restrict to one violation_kind")
    p.add_argument("--control-target", default="uniform", choices=["uniform", "runnerup"],
                   help="control arm's target class: the manifest's uniform-random "
                        "draw (default) or the runner-up class")
    p.add_argument("--check-heldout-parity", action="store_true",
                   help="accepted and ignored")
    return p.parse_args()


def main():
    args = parse_args()
    device, out_dir = rl.setup(args)

    gtsrb = GTSRB(train=False)
    kb_color, kb_shape = gtsrb.class_to_color, gtsrb.class_to_shape

    composite, classifier = rl.load_composite(args.arch, device)

    # The MLN weights w_i of S. Fitted for THIS backbone (see mln.py); passing the 32x32
    # "resnet-18" entry would be a different model's error statistics.
    mln_w = TrafficSignMLN(backbone="resnet18-64", dataset="gtsrb").mln.w.detach()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.kind:
        rows = [r for r in rows if r["violation_kind"] == args.kind]
    if args.indices:
        want = {int(i) for i in args.indices.split(",")}
        rows = [r for i, r in enumerate(rows) if i in want]
    if args.limit:
        rows = rows[: args.limit]
    # `manifest_row` is assigned BEFORE the shard slice, unlike
    # run_logicood_attack.py, so it does not collide across shards. Join on
    # `source_dataset_index` anyway -- it is the stable key.
    rows = [dict(r, manifest_row=i) for i, r in enumerate(rows)]
    rows = rows[args.shard :: args.num_shards]

    bundle = torch.load(args.images, map_location="cpu", weights_only=False)
    images = bundle["images"]

    mask = make_mask(args.mask_mode, args.mask_size)
    print(f"arm={args.arm} device={device} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} "
          f"tf32={args.tf32} amp={args.amp} compile_eval={args.compile_eval} "
          f"batch_k={args.batch_k} seed_mode={args.seed_mode} arch={args.arch} "
          f"rows={len(rows)} min_tr={args.min_tr} step={args.step_size} "
          f"steps={args.steps}/{args.first_steps} num_xforms={args.num_xforms} "
          f"psize={args.patch_removal_size} mask={args.mask_mode}/{args.mask_size} "
          f"split={bundle.get('split')} manifest_seed={bundle.get('seed')} "
          f"control_target={args.control_target if args.arm == 'control' else 'n/a'} "
          f"target_seed={rows[0].get('target_seed', 'n/a') if rows else 'n/a'}", flush=True)

    csv_path = out_dir / f"results_shard{args.shard}.csv"
    fields = ["manifest_row", "source_dataset_index", "source_class", "target_class",
              "pairing_type", "pred_clean_label", "pred_clean_color", "pred_clean_shape",
              "pred_adv_label", "pred_adv_color", "pred_adv_shape", "target_color",
              "target_shape", "targeted_success", "kb_consistent", "evaded",
              "clean_flagged", "transform_robustness", "robust_label", "robust_evaded",
              "rounds", "final_tr", "mask_px", "returned_clean", "elapsed_s",
              # arm-specific additions
              "arm", "violation_kind", "clean_color_mismatch", "clean_shape_mismatch",
              "robust_consistent", "clean_robust_consistent", "lisa_class",
              "cell_population", "control_target_mode", "target_seed", "stalled_round"]
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()

    ctx = []
    for row in rows:
        di = int(row["source_dataset_index"])
        x_np = images[di].unsqueeze(0).numpy().astype(np.float32)

        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_np).to(device)))
            pc_l, pc_c, pc_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        clean_flagged = not (pc_c == kb_color[pc_l] and pc_s == kb_shape[pc_l])
        # The clean image's KB consistency under FRESH transforms. Every row is
        # inconsistent at the untransformed 64x64 resolution (that is the sampling
        # criterion), but some are consistent under most EOT views -- the effect
        # that stalls the mask reduction (see GRAPHITEUntargetedEvasion._stalled).
        # Recording it makes that confound measurable instead of invisible: a row
        # with a high value here had little for the attack to do.
        clean_robust_consistent, _, _ = held_out_stats(
            composite, x_np, kb_color, kb_shape, device, target=None)

        if args.arm == "control":
            # Pinned in the manifest either way -- never drawn at attack time.
            t = int(row["target_class"] if args.control_target == "uniform"
                    else row["runnerup_label"])
            t_col, t_shp = int(kb_color[t]), int(kb_shape[t])
        else:
            t = pc_l   # inert: the evasion objective and gate never read it; ART's
                       # one-hot round trip needs a well-formed class id.
            t_col = t_shp = -1

        common = rl.attack_kwargs(args, classifier, di, t)
        if args.arm == "evasion":
            attack = GRAPHITEUntargetedEvasion(kb_color=kb_color, kb_shape=kb_shape,
                                               mln_weights=mln_w, **common)
        else:
            # w_color = w_shape = 0 and a label-only gate == stock GRAPHITE, i.e.
            # `run_logicood_attack.py --baseline`. The subclass adds only the
            # mask-progress guard, whose engagement is recorded per row.
            attack = GRAPHITELabelOnlyGuarded(kb_color=kb_color, kb_shape=kb_shape,
                                              w_color=0.0, w_shape=0.0,
                                              label_only_gate=True, **common)

        ctx.append(dict(row=row, di=di, t=t, t_col=t_col, t_shp=t_shp, x_np=x_np,
                        pc_l=pc_l, pc_c=pc_c, pc_s=pc_s, clean_flagged=clean_flagged,
                        clean_robust_consistent=clean_robust_consistent,
                        attack=attack))

    n_clean_flagged = sum(c["clean_flagged"] for c in ctx)
    print(f"clean KB-flagged: {n_clean_flagged}/{len(ctx)} "
          f"(must be all -- the sample is defined by it)", flush=True)

    def finish(c, x_adv, elapsed):
        attack, x_np, t = c["attack"], c["x_np"], c["t"]
        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_adv).to(device)))
            pa_l, pa_c, pa_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        consistent = (pa_c == kb_color[pa_l] and pa_s == kb_shape[pa_l])
        if args.arm == "control":
            targeted = int(pa_l == t)
            evaded = int(targeted and consistent)
        else:
            targeted = -1                  # no target exists for this arm
            evaded = int(consistent)       # evasion == Logic-OOD stops flagging

        xf = rl.posthoc_xforms(args)
        # `_eval_raw` skips the mask-progress guard, which exists to stop the
        # attack loop and would otherwise report 0 for this post-hoc measurement
        # (it is called with the ORIGINAL full mask, larger than the final one).
        # NB this is an IN-SAMPLE number either way: `_eval` indexes the attack's
        # own cached transform bank, not `xf`. `robust_*` are the held-out ones.
        tr = attack._eval_raw(
            torch.from_numpy(x_np).to(device), torch.from_numpy(x_adv).to(device),
            torch.from_numpy(mask[0]).to(device), t, xf)

        r_cons, r_lab, r_eva = held_out_stats(
            composite, x_adv, kb_color, kb_shape, device,
            target=(t if args.arm == "control" else None))

        returned_clean = bool(np.allclose(x_adv, x_np, atol=1e-6))
        tr_trace = attack.trace
        row = c["row"]
        rec = dict(
            manifest_row=int(row["manifest_row"]), source_dataset_index=c["di"],
            source_class=int(row["lisa_class"]), target_class=t if args.arm == "control" else -1,
            pairing_type=row["violation_kind"],
            pred_clean_label=c["pc_l"], pred_clean_color=c["pc_c"], pred_clean_shape=c["pc_s"],
            pred_adv_label=pa_l, pred_adv_color=pa_c, pred_adv_shape=pa_s,
            target_color=c["t_col"], target_shape=c["t_shp"],
            targeted_success=targeted, kb_consistent=int(consistent), evaded=evaded,
            clean_flagged=int(c["clean_flagged"]), transform_robustness=round(tr, 4),
            robust_label=round(r_lab, 4), robust_evaded=round(r_eva, 4),
            **rl.trace_fields(tr_trace),
            returned_clean=int(returned_clean), elapsed_s=round(elapsed, 1),
            arm=args.arm, violation_kind=row["violation_kind"],
            clean_color_mismatch=int(row["color_mismatch"]),
            clean_shape_mismatch=int(row["shape_mismatch"]),
            robust_consistent=round(r_cons, 4),
            clean_robust_consistent=round(c["clean_robust_consistent"], 4),
            lisa_class=int(row["lisa_class"]),
            cell_population=int(row["cell_population"]),
            control_target_mode=(args.control_target if args.arm == "control" else ""),
            target_seed=int(row.get("target_seed", -1)),
            stalled_round=int(getattr(attack, "stalled_round", -1)),
        )
        wr.writerow(rec); fh.flush()
        torch.save({"x_source": x_np, "x_adv": x_adv, "trace": tr_trace, **rec},
                   out_dir / "raw" / f"row{rec['manifest_row']}_idx{c['di']}.pt")
        print(f"[{rec['manifest_row']}] {row['violation_kind']:12s} "
              f"lisa={row['lisa_class']:>2} clean=({c['pc_l']},{c['pc_c']},{c['pc_s']}) "
              f"adv=({pa_l},{pa_c},{pa_s}) | kb={int(consistent)} tgt={targeted} "
              f"EVADED={evaded} | tr={tr:.2f} rob_cons={r_cons:.2f}"
              f"(clean {c['clean_robust_consistent']:.2f}) "
              f"rounds={len(tr_trace)}{' CLEAN!' if returned_clean else ''} "
              f"| {elapsed:.0f}s", flush=True)

    wall0 = time.time()
    rl.run_attacks(ctx, "t", mask, classifier, args, finish)
    wall = time.time() - wall0
    print(f"THROUGHPUT arm={args.arm} rows={len(ctx)} wall={wall:.1f}s "
          f"s_per_row={wall / max(len(ctx), 1):.2f}", flush=True)
    fh.close()
    print(f"\nwrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
