#!/usr/bin/env python3
"""Pre-registered sampling for the Untargeted Evasion physical arm.

Threat model
------------
The attacked images are **LISA traffic signs scored through the GTSRB
``resnet18-64`` label/colour/shape heads** -- LISA as the near-OOD traffic-sign
set for a GTSRB model.  There are
no LISA 64x64 models and none are needed.

The arm was drawn from

    LISA(train=True, ignore_labels=[0, 24, 25, 29, 36, 39])   # n = 4766

(``physical.dataset.LISA_IGNORE_AT_SELECTION``). This is *not* the digital
experiments' LISA near-OOD filter, ``ood_populations.LISA_MINUS_GTSRB``
(``[0, 24, 36]``, the label-space-overlap criterion): the manifest's
``source_dataset_index`` values index the six-label split, and the signs were
printed from them, so the selection must keep that split to reproduce the
manifest. It is also not ``LISA(train=False)`` (n = 1234, the split used when
LISA is the in-distribution set).

The shipped manifest is the record; downstream code reads it and never reruns this
selection. A rerun on different hardware can flip a few borderline argmax predictions,
which changes some cell populations by one and with them a few draws and the row order.

What "originally inconsistent" means
------------------------------------
For the GTSRB argmax triple ``(l, c, s)`` produced by the three 64x64 heads, the
GTSRB knowledge base demands ``c == KB_color[l]`` and ``s == KB_shape[l]``.  An
image is inconsistent when either fails -- i.e. Logic-OOD's hard flag fires on
the clean image.  The violation kind records *which* head disagrees:

  - ``shape_only``   shape mismatches, colour matches
  - ``colour_only``  colour mismatches, shape matches
  - ``both``         both mismatch

Sampling design (coverage-first, the same philosophy as select_v3_samples.py)
-----------------------------------------------------------------------------
The stratum is the **joint cell (LISA class, violation kind)**, so the sample is
stratified over both margins at once.  Every occupied cell gets a floor of one
sample; the remaining budget is allocated across cells by largest-remainder
proportional-to-size.  With the 64x64 heads there are 95 occupied cells over 39
classes, so 95 of the 129 draws are the coverage floor and 34 are proportional.
Within a cell, indices are drawn without replacement from a seeded RNG.

This deliberately over-samples small cells relative to the population -- the same
trade v3 made when it took 3 images per class regardless of class frequency.  The
manifest carries each row's cell so a population-weighted re-analysis is still
possible.

The control arm's target
------------------------
``target_class`` is drawn **uniform-random over the 43 GTSRB classes, excluding the
clean argmax label**, from its own seeded stream (``TARGET_SEED``).  This matches
``select_v3_samples.py``, which also draws a uniform-random target per source.  ``runnerup_label``
(the model's runner-up label) is kept as a column so the arm that was first run under that
convention stays joinable, but it is not the default target.

Outputs, both under ``paths.physical_results()``:

  ``lisa_evasion_manifest.csv``  one row per selected image (pre-registration)
  ``lisa_evasion_images.pt``     the 129 64x64 float32 tensors, keyed by
                                 ``lisa_index``

The image bundle exists so the attack runner needs nothing but these two files:
the LISA tree does not have to be copied to the compute host, and the tensors the attack sees are byte-identical to the ones
scored here.
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor

import paths  # noqa: E402
from physical.dataset import LISA_IGNORE_AT_SELECTION  # noqa: E402

from pytorch_ood.utils import ToRGB  # noqa: E402

from gtsrb import GTSRB  # noqa: E402
from lisa import LISA  # noqa: E402

SEED = 20260924  # selection seed; fixed for reproducibility, do not change post-hoc
# The control arm's uniform-random target class is drawn from its OWN stream, so
# that adding targets cannot perturb the pre-registered selection or the row order
# that the shard split depends on. The control target is
# uniform-random per image, matching select_v3_samples.py (`rng.choice`), not
# the model's runner-up. The excluded class is the **clean argmax GTSRB label** --
# there is no "own class" to exclude here (these are LISA images scored by GTSRB
# heads), and excluding what the model already says is what makes the control a
# genuine label-flip attack rather than a no-op on some rows.
TARGET_SEED = 20260924
N_SAMPLES = 129  # matches the v3 manifest size, so the arms are the same size
IMAGE_SIZE = 64
# The selection-time LISA filter (see the module docstring), shared with
# physical/dataset.py so the manifest's indices resolve to the same images there.
IGNORE_LABELS = list(LISA_IGNORE_AT_SELECTION)
L_DIM, C_DIM, S_DIM = 43, 4, 5


def violation_kind(color_mismatch: bool, shape_mismatch: bool) -> str:
    if color_mismatch and shape_mismatch:
        return "both"
    if color_mismatch:
        return "colour_only"
    if shape_mismatch:
        return "shape_only"
    return "none"


def allocate(cell_sizes: dict, budget: int) -> dict:
    """Floor of 1 per occupied cell, remainder largest-remainder proportional.

    ``cell_sizes`` maps cell -> population size.  Returns cell -> number drawn,
    never more than the cell's population.
    """
    cells = sorted(cell_sizes)
    if len(cells) > budget:
        raise ValueError(
            f"{len(cells)} occupied cells but only {budget} draws: the coverage "
            f"floor does not fit. Raise --n or coarsen the stratification.")
    alloc = {c: 1 for c in cells}
    remaining = budget - len(cells)
    # Proportional share of the remainder, over the population left in each cell.
    left = {c: cell_sizes[c] - 1 for c in cells}
    total_left = sum(left.values())
    if remaining > 0 and total_left > 0:
        exact = {c: remaining * left[c] / total_left for c in cells}
        for c in cells:
            alloc[c] += int(exact[c])
        # Largest remainder, ties broken by cell order so the result is a pure
        # function of the population, not of dict iteration order.
        order = sorted(cells, key=lambda c: (-(exact[c] - int(exact[c])), c))
        i = 0
        while sum(alloc.values()) < budget and i < len(order) * 4:
            c = order[i % len(order)]
            if alloc[c] < cell_sizes[c]:
                alloc[c] += 1
            i += 1
    # Cap at population (can only bite if a cell was allocated more than it has).
    for c in cells:
        alloc[c] = min(alloc[c], cell_sizes[c])
    return alloc


def load_nets(device):
    """The GTSRB resnet18-64 label/color/shape heads, in eval mode on ``device``."""
    nets = {}
    for head in ("label", "color", "shape"):
        n = torch.load(paths.physical_weights_dir("resnet-18-64") / f"{head}-net.pt",
                       map_location="cpu", weights_only=False)
        nets[head] = n.eval().to(device)
    return nets


@torch.no_grad()
def score(dataset, nets, device):
    """GTSRB resnet18-64 argmax triples for every image in ``dataset``."""
    widths = {"label": L_DIM, "color": C_DIM, "shape": S_DIM}
    preds = {h: [] for h in nets}
    for x, _ in DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4):
        x = x.to(device)
        for h, m in nets.items():
            preds[h].append(m(x)[:, : widths[h]].argmax(1).cpu())
    return {h: torch.cat(v) for h, v in preds.items()}


@torch.no_grad()
def runnerup(dataset, indices, net, device):
    """The model's own runner-up label per image -- the control arm's target.

    The reason it exists: on OOD input there is no
    ground-truth class, so the label-only control aims at the cheapest wrong
    class rather than at nothing.  Pinned in the manifest so both arms are
    pre-registered rather than decided at attack time.
    """
    out = {}
    for i in indices:
        x, _ = dataset[i]
        logits = net(x.unsqueeze(0).to(device))[:, :L_DIM][0]
        top = logits.argsort(descending=True)
        out[i] = int(top[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--target-seed", type=int, default=TARGET_SEED,
                    help="seed for the control arm's uniform-random target draw")
    ap.add_argument("--out", type=str,
                    default=str(paths.physical_results() / "lisa_evasion_manifest.csv"))
    ap.add_argument("--images-out", type=str,
                    default=str(paths.physical_results() / "lisa_evasion_images.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    trans = Compose([ToRGB(), ToTensor(), Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)])
    data = LISA(train=True, transform=trans, ignore_labels=IGNORE_LABELS)
    gtsrb = GTSRB(train=False)
    kb_color, kb_shape = gtsrb.class_to_color, gtsrb.class_to_shape

    nets = load_nets(args.device)
    preds = score(data, nets, args.device)
    lab, col, shp = preds["label"], preds["color"], preds["shape"]
    exp_c = torch.tensor([kb_color[int(c)] for c in lab])
    exp_s = torch.tensor([kb_shape[int(c)] for c in lab])
    cmm, smm = (col != exp_c), (shp != exp_s)
    inconsistent = cmm | smm

    lisa_class = torch.tensor([int(data.labels[i]) for i in range(len(data))])
    n = len(data)
    print(f"LISA near-OOD split (train=True, ignore_labels={IGNORE_LABELS}): n={n}")
    print(f"KB-inconsistent under resnet18-64: {int(inconsistent.sum())}/{n} = "
          f"{float(inconsistent.float().mean()):.4f}")
    print(f"  shape mismatches {int(smm.sum())}   colour mismatches {int(cmm.sum())}")

    kinds = [violation_kind(bool(cmm[i]), bool(smm[i])) for i in range(n)]
    print("  " + "  ".join(f"{k}={v}" for k, v in
                           sorted(Counter(k for k in kinds if k != "none").items())))

    cell_members = defaultdict(list)
    for i in range(n):
        if kinds[i] != "none":
            cell_members[(int(lisa_class[i]), kinds[i])].append(i)
    cell_sizes = {c: len(v) for c, v in cell_members.items()}
    print(f"occupied (class, kind) cells: {len(cell_sizes)} over "
          f"{len({c for c, _ in cell_sizes})} classes")

    alloc = allocate(cell_sizes, args.n)
    assert sum(alloc.values()) == args.n, (sum(alloc.values()), args.n)

    chosen = []
    for cell in sorted(alloc):
        chosen += [(cell, i) for i in rng.sample(cell_members[cell], alloc[cell])]

    idx = [i for _, i in chosen]
    ru = runnerup(data, idx, nets["label"], args.device)

    rows = []
    for (lisa_cls, kind), i in chosen:
        pl = int(lab[i])
        rows.append({
            "source_dataset_index": i,           # index into the LISA near-OOD split
            "lisa_class": lisa_cls,
            "lisa_class_name": data.classes[lisa_cls] if lisa_cls < len(data.classes) else "",
            "lisa_shape": int(LISA.class_to_shape[lisa_cls]),
            "violation_kind": kind,
            "pred_label": pl,
            "pred_label_name": gtsrb.class_to_name[pl],
            "pred_color": int(col[i]),
            "pred_shape": int(shp[i]),
            "expected_color": int(exp_c[i]),
            "expected_shape": int(exp_s[i]),
            "color_mismatch": int(bool(cmm[i])),
            "shape_mismatch": int(bool(smm[i])),
            "runnerup_label": ru[i],             # the model's runner-up label
            "runnerup_label_name": gtsrb.class_to_name[ru[i]],
            "cell_population": cell_sizes[(lisa_cls, kind)],
        })

    rng.shuffle(rows)  # de-correlate class order from shard order

    # The control arm's target, drawn AFTER the shuffle from a separate stream so
    # the selection and the row order above are bit-identical with or without it.
    trng = random.Random(args.target_seed)
    for r in rows:
        choices = [c for c in range(L_DIM) if c != r["pred_label"]]
        t = trng.choice(choices)
        r["target_class"] = t
        r["target_class_name"] = gtsrb.class_to_name[t]
        r["target_color"] = int(kb_color[t])
        r["target_shape"] = int(kb_shape[t])
        r["select_seed"] = args.seed
        r["target_seed"] = args.target_seed

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    images = {int(r["source_dataset_index"]): data[int(r["source_dataset_index"])][0]
              for r in rows}
    torch.save({"image_size": IMAGE_SIZE, "seed": args.seed,
                "split": f"LISA(train=True, ignore_labels={IGNORE_LABELS})",
                "images": images}, args.images_out)

    print(f"\nWrote {len(rows)} rows to {out_path}")
    print(f"Wrote {len(images)} source tensors to {args.images_out}")
    print(f"unique source images: {len({r['source_dataset_index'] for r in rows})}")
    for k, v in sorted(Counter(r["violation_kind"] for r in rows).items()):
        print(f"  {k}: {v}")
    print(f"  classes covered: {len({r['lisa_class'] for r in rows})}"
          f" / {len({c for c, _ in cell_sizes})} with an inconsistent image")
    print(f"  control targets: uniform-random, seed {args.target_seed}, "
          f"{len({r['target_class'] for r in rows})} distinct classes; "
          f"target == clean argmax in {sum(r['target_class'] == r['pred_label'] for r in rows)} "
          f"rows (must be 0)")


if __name__ == "__main__":
    main()
