#!/usr/bin/env python3
"""Run the Logic-OOD-adaptive GRAPHITE attack over the v3 manifest pairs.

Mirrors generate_v3_adversarials.py (same fixed config, same manifest, same
source images) so the numbers are directly comparable to the v3
results; the only difference is the attack, which optimises and gates on the
full KB triple instead of the label alone.  See graphite_logicood.py.

The success metric is `evaded`: the attack hit its target class AND the resulting
triple satisfies the KB, i.e. Logic-OOD does not flag it.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

# torch.compile writes executable kernels through this cache; the default lives under
# /tmp, which is mounted noexec here, so compilation dies with "failed to map segment
# from shared object". Set a usable default before torch decides.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                      os.path.expanduser("~/.cache/torchinductor_graphite"))
os.environ.setdefault("TRITON_CACHE_DIR",
                      os.path.expanduser("~/.cache/torchinductor_graphite/triton"))
import torch.nn as nn
import torch.optim as optim
from art.estimators.classification import PyTorchClassifier
from pytorch_ood.utils import ToRGB
from torchvision.transforms import Compose, Resize, ToTensor

import paths  # noqa: E402

from gtsrb import GTSRB
from physical.attack.GRAPHITE_whitebox_attack_single_image import IMAGE_SIZE, make_mask
# The v3 winning config (graphite_hpo_v2.py multi-image robustness sweep).
from physical.attack.graphite_hpo_v2 import (
    FIXED, MASK_MODE, MASK_SIZE, MIN_TR, STEP_SIZE, graphite_ctor_kwargs,
)
from physical.attack.graphite_logicood import (
    BatchedAttackRunner, GRAPHITELogicOOD, LogicOODComposite,
    held_out_stats, prepare_generate, split_logits, get_transform_params,
)

MANIFEST_PATH = paths.physical_results() / "physical_v3_manifest.csv"
# Resolved through paths.py. GRAPHITE_WEIGHTS overrides it; it names the directory
# holding one `<backbone>/{label,color,shape}-net.pt` subdirectory per backbone.
WEIGHTS = Path(os.environ.get("GRAPHITE_WEIGHTS", paths.WEIGHTS / "physical"))


def add_harness_args(p):
    """The flags all three GRAPHITE drivers share; each driver adds its own."""
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--limit", type=int, default=0, help="first N manifest rows (0 = all)")
    p.add_argument("--indices", default="", help="comma-separated manifest row numbers")
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "wrn40"])
    p.add_argument("--min-tr", type=float, default=MIN_TR)
    p.add_argument("--step-size", type=float, default=STEP_SIZE)
    p.add_argument("--steps", type=int, default=FIXED["steps"])
    p.add_argument("--first-steps", type=int, default=FIXED["first_steps"])
    p.add_argument("--num-xforms", type=int, default=FIXED["num_xforms"])
    p.add_argument("--patch-removal-size", type=float,
                   default=FIXED["patch_removal_size"],
                   help="edge of the square patch the mask reduction deletes per "
                        "removal. Finer (2.0) prunes less per step; the default is "
                        "graphite_hpo_v2.FIXED's 4.0.")
    p.add_argument("--resample-xforms", action="store_true",
                   help="redraw the 100-transform EOT bank at the top of every "
                        "mask-reduction round after the first, instead of optimising "
                        "all ~140 rounds against one bank. Off by default. Under"
                        " --batch-k the redraw is keyed "
                        "on (img_seed, round) and leaves the global NumPy stream "
                        "untouched, so it does not depend on batch composition.")
    p.add_argument("--mask-mode", default=MASK_MODE)
    p.add_argument("--mask-size", type=int, default=MASK_SIZE)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true", help="per-round trace")
    p.add_argument(
        "--tf32",
        default="on",
        choices=["on", "off"],
        help="cuDNN TF32 convolutions. PyTorch enables these BY DEFAULT on Ampere, so "
        "'on' is therefore not strict fp32: toggling this flips ~0.24%% of gradient "
        "signs, over half the ~0.42%% that fp16 caused and which measurably degraded "
        "the attack. It also makes results hardware-dependent, since TF32 kernel "
        "selection differs per GPU. Default 'on' is PyTorch's own default; "
        "use 'off' for portability across machines.",
    )
    p.add_argument("--amp", default="off", choices=["off", "fp16"],
                   help="mixed precision for the attack forward/backward")
    p.add_argument("--compile-eval", action="store_true",
                   help="torch.compile the success-gate forward (~30 s warmup)")
    p.add_argument(
        "--batch-k",
        type=int,
        default=0,
        help="0 (default) runs the sequential path, one image per "
        "attack.generate(). K>=1 runs K images concurrently as coroutines whose "
        "forward/backward passes are concatenated into one GPU call "
        "(graphite_logicood.BatchedAttackRunner). K=1 is the same batch size as the "
        "sequential path and separates the coroutine runner from the effect of batching.",
    )
    p.add_argument(
        "--seed-mode",
        default="global",
        choices=["global", "per-image"],
        help="'global' (default) draws the transform bank and random starts from the "
        "process-wide NumPy/torch streams in execution order. 'per-image' seeds them from the pair's "
        "own identity, so a pair's randomness does not depend on its position in "
        "the shard. Required by --batch-k > 1, since interleaving K images would "
        "otherwise reshuffle every draw.",
    )
    p.add_argument("--channels-last", action="store_true",
                   help="NHWC memory format for the batched forward. Opt-in: measured "
                        "worthless at batch 100 on every card tested, 1.90x on the "
                        "A100 forward at batch 800.")


def parse_args():
    p = argparse.ArgumentParser()
    add_harness_args(p)
    p.add_argument("--pairing", default="", help="restrict to one pairing_type")
    p.add_argument("--w-color", type=float, default=1.0)
    p.add_argument("--w-shape", type=float, default=1.0)
    p.add_argument("--baseline", action="store_true",
                   help="label-only objective (w_color=w_shape=0 AND label-only gate): "
                        "reproduces stock GRAPHITE through this harness")
    return p.parse_args()


def setup(args):
    """Check the flags, seed the global streams, and create the output directory.

    :return: ``(device, out_dir)``.
    """
    if args.batch_k > 1 and args.seed_mode != "per-image":
        raise SystemExit(
            "--batch-k > 1 requires --seed-mode per-image: with K images in "
            "flight the global streams are consumed in interleaved order, so "
            "each pair's transform bank would depend on K.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.tf32 == "off":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    return device, out_dir


def image_seed(base_seed: int, dataset_index: int, target: int) -> int:
    """A per-pair seed that is a function of the pair, not of the schedule."""
    return (base_seed * 1_000_003 + dataset_index * 1_009 + target * 7 + 1) % (2**31 - 1)


def load_nets(arch, device):
    backbone = paths.PHYSICAL_BACKBONES["resnet-18-64" if arch == "resnet18" else "wrn40-64"]
    nets = {}
    for head in ("label", "color", "shape"):
        n = torch.load(WEIGHTS / backbone / f"{head}-net.pt", map_location="cpu", weights_only=False)
        nets[head] = n.eval().to(device)
    return nets


def load_composite(arch, device):
    """The three heads as one model, and the ART classifier around it."""
    nets = load_nets(arch, device)
    composite = LogicOODComposite(nets["label"], nets["color"], nets["shape"]).eval().to(device)
    classifier = PyTorchClassifier(
        model=composite, clip_values=(0.0, 1.0), loss=nn.CrossEntropyLoss(),
        optimizer=optim.Adam(composite.parameters(), lr=0.01),
        input_shape=(3, IMAGE_SIZE, IMAGE_SIZE), nb_classes=43 + 4 + 5,
        device_type="gpu" if torch.cuda.is_available() else "cpu",
    )
    return composite, classifier


def attack_kwargs(args, classifier, dataset_index, target):
    """Constructor kwargs every GRAPHITELogicOOD subclass gets from the shared flags."""
    return graphite_ctor_kwargs(
        classifier=classifier, net_size=(IMAGE_SIZE, IMAGE_SIZE), min_tr=args.min_tr,
        num_xforms=args.num_xforms, step_size=args.step_size, steps=args.steps,
        first_steps=args.first_steps, patch_removal_size=args.patch_removal_size,
    ) | dict(
        verbose=args.verbose, amp=args.amp, compile_eval=args.compile_eval,
        img_seed=(None if args.seed_mode == "global"
                  else image_seed(args.seed, dataset_index, target)),
        resample_xforms=args.resample_xforms,
    )


def posthoc_xforms(args):
    """The transform list the post-hoc ``_eval`` call is given.

    ``_eval`` scores against the attack's cached bank and reads only the length
    of this list, so the draw looks dead.  It is not: under ``--seed-mode global``
    it advances the global NumPy stream between images, and every later image's
    transform bank depends on that.  Keep the call where it is.
    """
    return get_transform_params(
        args.num_xforms, FIXED["rotation_range"], FIXED["dist_range"],
        FIXED["gamma_range"], FIXED["crop_percent_range"], FIXED["off_x_range"],
        FIXED["off_y_range"], FIXED["blur_kernels"], FIXED["obj_width"],
        FIXED["focal"])


def trace_fields(trace):
    """The CSV columns summarising an attack's per-round trace."""
    return dict(rounds=len(trace),
                final_tr=round(trace[-1]["tr"], 4) if trace else -1.0,
                mask_px=trace[-1]["mask_px"] if trace else -1)


def run_attacks(ctx, target_key, mask, classifier, args, finish):
    """Attack every ``ctx`` entry and call ``finish(c, x_adv, elapsed)`` as each ends.

    ``--batch-k 0`` runs one ``attack.generate()`` per image, in order; K >= 1
    hands all of them to :class:`BatchedAttackRunner`.  ``c[target_key]`` is the
    class passed to GRAPHITE as its target.

    :return: the batched runner (for its call statistics), or ``None``.
    """
    if args.batch_k == 0:
        for c in ctx:
            start = time.time()
            x_adv = c["attack"].generate(
                x=c["x_np"], y=np.array([c[target_key]], dtype=np.int64), mask=mask,
                obj_width=FIXED["obj_width"], focal=FIXED["focal"]).astype(np.float32)
            finish(c, x_adv, time.time() - start)
        return None
    clip_min, clip_max = classifier.clip_values
    jobs = []
    for c in ctx:
        x_i, y_i, mask_i = prepare_generate(c["attack"], c["x_np"], c[target_key], mask,
                                            float(clip_min), float(clip_max))
        jobs.append((c["attack"], dict(x=x_i, y=y_i, mask=mask_i,
                                       obj_width=float(FIXED["obj_width"]),
                                       focal=float(FIXED["focal"]),
                                       clip_min=float(clip_min),
                                       clip_max=float(clip_max), pts=None)))
    runner = BatchedAttackRunner(ctx[0]["attack"], max_active=args.batch_k,
                                 channels_last=args.channels_last)
    for ji, x_adv in runner.run(jobs):
        # perturb_gen keeps _perturb's per-image contract and returns (C, H, W);
        # ART's generate() writes that back into x_adv[i], so restore the leading
        # axis that the rest of the driver expects.
        finish(ctx[ji], x_adv[None].astype(np.float32), runner.elapsed[ji])
    return runner


def main():
    args = parse_args()
    device, out_dir = setup(args)

    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    test_data = GTSRB(train=False, transforms=trans)
    kb_color, kb_shape = test_data.class_to_color, test_data.class_to_shape

    composite, classifier = load_composite(args.arch, device)

    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.pairing:
        rows = [r for r in rows if r["pairing_type"] == args.pairing]
    if args.indices:
        want = {int(i) for i in args.indices.split(",")}
        rows = [r for i, r in enumerate(rows) if i in want]
    if args.limit:
        rows = rows[: args.limit]
    rows = rows[args.shard :: args.num_shards]

    w_color = 0.0 if args.baseline else args.w_color
    w_shape = 0.0 if args.baseline else args.w_shape
    mask = make_mask(args.mask_mode, args.mask_size)
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} "
          f"tf32={args.tf32} amp={args.amp} compile_eval={args.compile_eval} "
          f"batch_k={args.batch_k} seed_mode={args.seed_mode} "
          f"channels_last={args.channels_last} "
          f"psize={args.patch_removal_size} resample_xforms={args.resample_xforms} "
          f"arch={args.arch} pairs={len(rows)} "
          f"w_color={w_color} w_shape={w_shape} min_tr={args.min_tr} "
          f"step={args.step_size} steps={args.steps}/{args.first_steps} "
          f"baseline={args.baseline}", flush=True)

    csv_path = out_dir / f"results_shard{args.shard}.csv"
    fields = ["manifest_row", "source_dataset_index", "source_class", "target_class",
              "pairing_type", "pred_clean_label", "pred_clean_color", "pred_clean_shape",
              "pred_adv_label", "pred_adv_color", "pred_adv_shape", "target_color",
              "target_shape", "targeted_success", "kb_consistent", "evaded",
              "clean_flagged", "transform_robustness", "robust_label", "robust_evaded", "rounds", "final_tr", "mask_px",
              "returned_clean", "elapsed_s"]
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()

    ctx = []
    for n, row in enumerate(rows):
        di = int(row["source_dataset_index"])
        t = int(row["target_class"])
        t_col, t_shp = int(kb_color[t]), int(kb_shape[t])

        x_src, _ = test_data[di]
        if not isinstance(x_src, torch.Tensor):
            x_src = ToTensor()(x_src)
        x_np = x_src.unsqueeze(0).numpy().astype(np.float32)

        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_np).to(device)))
            pc_l, pc_c, pc_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        clean_flagged = not (pc_c == kb_color[pc_l] and pc_s == kb_shape[pc_l])

        attack = GRAPHITELogicOOD(
            kb_color=kb_color, kb_shape=kb_shape, w_color=w_color, w_shape=w_shape,
            label_only_gate=args.baseline, **attack_kwargs(args, classifier, di, t))
        ctx.append(dict(n=n, row=row, di=di, t=t, t_col=t_col, t_shp=t_shp, x_np=x_np,
                        pc_l=pc_l, pc_c=pc_c, pc_s=pc_s, clean_flagged=clean_flagged,
                        attack=attack))

    def finish(c, x_adv, elapsed):
        """Score one finished adversarial and write its row. Identical in both modes."""
        attack, x_np, t = c["attack"], c["x_np"], c["t"]
        with torch.no_grad():
            lab, col, shp = split_logits(composite(torch.from_numpy(x_adv).to(device)))
            pa_l, pa_c, pa_s = int(lab.argmax()), int(col.argmax()), int(shp.argmax())
        targeted = pa_l == t
        consistent = (pa_c == kb_color[pa_l] and pa_s == kb_shape[pa_l])
        evaded = targeted and consistent

        tr = attack._eval(
            torch.from_numpy(x_np).to(device), torch.from_numpy(x_adv).to(device),
            torch.from_numpy(mask[0]).to(device), t,
            torch.zeros(1, 52, device=device), posthoc_xforms(args), 0.0, 1.0, None)
        # Fresh views, not the ones GRAPHITE optimised against: the fraction that
        # hit the target, and that additionally are KB-consistent.
        _, r_lab, r_eva = held_out_stats(composite, x_adv, kb_color, kb_shape, device,
                                         target=t)

        # ART returns the ORIGINAL image when round 0 never reaches min_tr --
        # a silent no-attack that would otherwise look like a failed attack.
        returned_clean = bool(np.allclose(x_adv, x_np, atol=1e-6))
        tr_trace = attack.trace
        rec = dict(manifest_row=c["n"], source_dataset_index=c["di"],
                   source_class=int(c["row"]["source_class"]), target_class=t,
                   pairing_type=c["row"]["pairing_type"], pred_clean_label=c["pc_l"],
                   pred_clean_color=c["pc_c"], pred_clean_shape=c["pc_s"],
                   pred_adv_label=pa_l, pred_adv_color=pa_c, pred_adv_shape=pa_s,
                   target_color=c["t_col"], target_shape=c["t_shp"],
                   targeted_success=int(targeted),
                   kb_consistent=int(consistent), evaded=int(evaded),
                   clean_flagged=int(c["clean_flagged"]), transform_robustness=round(tr, 4),
                   robust_label=round(r_lab, 4), robust_evaded=round(r_eva, 4),
                   **trace_fields(tr_trace),
                   returned_clean=int(returned_clean),
                   elapsed_s=round(elapsed, 1))
        wr.writerow(rec); fh.flush()
        torch.save({"x_source": x_np, "x_adv": x_adv, "trace": tr_trace, **rec},
                   out_dir / "raw" / f"row{c['n']}_idx{c['di']}_tgt{t}.pt")
        print(f"[{c['n']+1}/{len(rows)}] {c['row']['pairing_type']:22s} "
              f"src={c['row']['source_class']:>2} "
              f"tgt={t:>2} | adv=({pa_l},{pa_c},{pa_s}) want=({t},{c['t_col']},{c['t_shp']}) "
              f"| tgt={int(targeted)} kb={int(consistent)} EVADED={int(evaded)} "
              f"| tr={tr:.2f} rob_ev={r_eva:.2f} rounds={len(tr_trace)}"
              f"{' CLEAN!' if returned_clean else ''} | {elapsed:.0f}s", flush=True)

    wall0 = time.time()
    runner = run_attacks(ctx, "t", mask, classifier, args, finish)
    if runner is not None:
        print(f"batched: grad {runner.stats['grad_calls']} calls / "
              f"{runner.stats['grad_rows']} rows "
              f"(mean {runner.stats['grad_rows'] / max(runner.stats['grad_calls'], 1):.1f}), "
              f"eval {runner.stats['eval_calls']} calls / {runner.stats['eval_rows']} rows "
              f"(mean {runner.stats['eval_rows'] / max(runner.stats['eval_calls'], 1):.1f})",
              flush=True)
    wall = time.time() - wall0
    print(f"THROUGHPUT batch_k={args.batch_k} channels_last={args.channels_last} "
          f"pairs={len(ctx)} wall={wall:.1f}s s_per_pair={wall / max(len(ctx), 1):.2f}",
          flush=True)

    fh.close()
    print(f"\nwrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
