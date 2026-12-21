"""Per-photograph concept predictions for the five physical arms.

This writes the predictions for *every* photographed crop, so the same CSV
gives both the values for one sign and the population rates.

Five arms, all read from the released photo dataset (through physical/dataset.py) -- clean, graphite, concept_inconsistency,
detection_evasion (the dataset's targeted_evasion) and untargeted_evasion (LISA).
`image_path` is the photo's `name` (its 64x64 crop) and `root` is ``physical_dataset``.

One further row per backbone is a far-OOD example: a single digital
iNaturalist image (``FAR_OOD_IMAGE``), read from the iNaturalist download under
``data/ood/`` like every other OOD set, and downloaded there (4 GB, through pytorch-ood) if
it is missing. Nothing was printed from the OOD sets,
so it is not a recapture; its `root` is ``ood``.

`untargeted_evasion` is LISA-sourced, so `true_class` is not a GTSRB class and
`correct` is False by construction -- a LISA sign has no correct GTSRB label.
The column is written as False rather than left null so the arm aggregates the
same way as the others; see eval_batch1_photos.py for the same convention.

Output:
    out/tables/physical_examples.csv   one row per (arch, arm, source_index, shot)
"""

from __future__ import annotations

import argparse
import sys
from os.path import join

import pandas as pd

import paths
from physical.dataset import ATTACK_TO_ARM, Photo, load_photos
from physical.eval import common as C

OUT = paths.TABLES / "physical_examples.csv"
FAR_OOD_IMAGE = "iNaturalist/images/66d73db782b2888349339aded9a94195.jpg"

SHAPE_NAME = {0: "triangle", 1: "circle", 2: "diamond", 3: "octagon",
              4: "inverted triangle"}
COLOR_NAME = {0: "red", 1: "blue", 2: "yellow", 3: "white"}


def _gtsrb_attributes() -> tuple[dict, dict, dict]:
    """(class -> shape, class -> colour, class -> name), read as data.

    Meta.csv is the same source `gtsrb/dataset.py` builds `class_to_shape` from;
    read directly so this module instantiates no Dataset (and triggers no
    download) just to look up 43 rows.
    """
    meta = pd.read_csv(join(str(paths.GTSRB_ROOT), "GTSRB", "Meta.csv"))
    kb = pd.read_csv(paths.TABLES / "confusion" / "kb_GTSRB.csv")
    names = {int(r.true_class): r.true_name
             for _, r in kb.drop_duplicates("true_class").iterrows()}
    return (dict(zip(meta.ClassId, meta.ShapeId)),
            dict(zip(meta.ClassId, meta.ColorId)), names)


def _arms() -> list[tuple[str, list[Photo]]]:
    """(arm, photos) for the five photographed populations, in table vocabulary."""
    return [(ATTACK_TO_ARM[a], load_photos(a))
            for a in ("clean", "graphite", "concept_inconsistency",
                      "targeted_evasion", "untargeted_evasion")]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m physical.eval.export_examples").parse_args(argv)
    tshape, tcolor, names = _gtsrb_attributes()

    rows: list[dict] = []

    far = paths.OOD / FAR_OOD_IMAGE
    if not far.exists():
        from pytorch_ood.dataset.img import iNaturalist

        print("[export_examples] far-OOD image missing: downloading pytorch-ood's iNaturalist "
              f"OOD set (4 GB) to {paths.OOD}", flush=True)
        paths.OOD.mkdir(parents=True, exist_ok=True)
        iNaturalist(root=str(paths.OOD), download=True)
    if not far.exists():
        raise SystemExit(f"[export_examples] missing far-OOD image {far}")
    far_img = C.load_images([str(far)])
    for arch in C.ARCHS:
        ll, sl, cl = C.run_models(far_img, arch)
        li, si, ci = int(ll[0].argmax()), int(sl[0].argmax()), int(cl[0].argmax())
        rows.append(dict(
            arch=arch, arm="far_ood", population="far_ood",
            source_index=-1, shot=-1, true_class=-1, true_name="far-OOD",
            pred_class=li, pred_name=names[li],
            conf=round(float(ll[0].softmax(0).max()), 6),
            shape_class=si, shape_name=SHAPE_NAME[si],
            color_class=ci, color_name=COLOR_NAME[ci],
            correct=False, kb_ok=(tshape[li] == si and tcolor[li] == ci),
            image_path=FAR_OOD_IMAGE, root="ood"))

    for arm, d in _arms():
        imgs = C.load_images([r.png for r in d])
        lisa = arm == "untargeted_evasion"
        for arch in C.ARCHS:
            ll, sl, cl = C.run_models(imgs, arch)
            for r, l, s, c in zip(d, ll, sl, cl):
                li, si, ci = int(l.argmax()), int(s.argmax()), int(c.argmax())
                rows.append(dict(
                    arch=arch, arm=arm,
                    population="lisa" if lisa else "gtsrb",
                    source_index=r.source_index,
                    shot=r.shot_index,
                    true_class=-1 if lisa else r.class_id,
                    true_name=r.class_name if lisa else names[r.class_id],
                    pred_class=li, pred_name=names[li],
                    conf=round(float(l.softmax(0).max()), 6),
                    shape_class=si, shape_name=SHAPE_NAME[si],
                    color_class=ci, color_name=COLOR_NAME[ci],
                    # A LISA sign has no correct GTSRB label: False by
                    # construction, not by measurement.
                    correct=False if lisa else (li == r.class_id),
                    kb_ok=(tshape[li] == si and tcolor[li] == ci),
                    image_path=r.name, root="physical_dataset",
                ))

    df = pd.DataFrame(rows).sort_values(
        ["arch", "arm", "source_index", "shot"]).reset_index(drop=True)
    dup = df.duplicated(["arch", "arm", "source_index", "shot"]).sum()
    if dup:
        raise SystemExit(f"[export_examples] {dup} duplicate primary keys")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    agg = (df[df.arch == "resnet-18-64"].groupby("arm")
             .agg(n=("pred_class", "size"), correct=("correct", "mean"),
                  kb_accept=("kb_ok", "mean")))
    print(f"  {OUT.relative_to(paths.REPO_ROOT)}  ({len(df)} rows, "
          f"{df.arm.nunique()} arms x {len(C.ARCHS)} archs)")
    for arm, r in agg.iterrows():
        print(f"    {arm:24s} n={int(r.n):4d}  correct={r.correct:.3f}  "
              f"kb_accept={r.kb_accept:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
