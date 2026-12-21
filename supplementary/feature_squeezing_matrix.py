"""The attack cells behind the epsilon-sweep figures, as feature_squeezing_record commands.

One line per cell: the attack script's own arguments, to be run as
``python -m supplementary.feature_squeezing_record <out> <line>``. The cells are the ones the
figures read (detection relation, main attack variants), so the rerun can add Feature
Squeezing beside every stored curve:

    per backbone (GTSRB WRN-40-2 / ResNet-18, LISA WRN-40-2; standard and -adv):
      PGD, L2-PGD, AutoAttack       x  ID + 5 OOD sets
      Targeted Evasion  linf, l2    x  ID + 5 OOD sets
      Untargeted Evasion linf, l2   x  ID + 5 OOD sets
      Concept Inconsistency (product, KL pin)  linf, l2, ID only

Usage:  python -m supplementary.feature_squeezing_matrix [--no-auto] > matrix.txt
"""
from __future__ import annotations

import argparse

POPULATIONS = ["GTSRB", "LISA", "iNaturalist", "NINCO", "Places365", "Textures"]
BACKBONES = [("GTSRB", "wideresnet"), ("GTSRB", "wideresnet-adv"), ("GTSRB", "resnet-18"),
             ("GTSRB", "resnet-18-adv"), ("LISA", "wideresnet"), ("LISA", "wideresnet-adv")]


def commands(auto: bool = True) -> list[str]:
    out = []
    for bench, arch in BACKBONES:
        idf = f"--id-dataset {bench}"
        attacks = (["Auto"] if auto else []) + ["PGD", "L2PGD"]
        for atk in attacks:
            for ds in POPULATIONS:
                out.append(f"attack_standard {atk} label {arch} {ds} --batch-size 2048 {idf}")
        for objective in ("targeted", "mln-evasion"):
            for norm in ("linf", "l2"):
                for ds in POPULATIONS:
                    out.append(f"attack_evasion {arch} {ds} {idf} --objective {objective} "
                               f"--norm {norm} --batch-size 1024")
        for norm in ("linf", "l2"):
            out.append(f"attack_concept_inconsistency attack {arch} {bench} {idf} "
                       f"--loss-form product --pin kl --norm {norm} --batch-size 1024")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-auto", action="store_true", help="leave out AutoAttack (the slow cells)")
    print("\n".join(commands(auto=not ap.parse_args(argv).no_auto)))


if __name__ == "__main__":
    main()
