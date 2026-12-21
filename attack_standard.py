#!/usr/bin/env python3
"""
Untargeted adversarial attack on a single submodel (shape, color, or label);
extract logits for all heads under attack.

Possible calls are:

    python -m attack_standard PGD label wideresnet GTSRB
    python -m attack_standard L2PGD shape resnet-18 GTSRB
    python -m attack_standard Auto label wideresnet LISA --id-dataset LISA
"""

import argparse
import time

import foolbox as fb
import foolbox.attacks as fa
import torch
from autoattack import AutoAttack
from foolbox.criteria import Misclassification

import attack_common as sem

# The l_inf grid is the shared one; this l2 grid runs to 2.0, one step further than
# the custom attacks' (sem.EPS_L2), and the stored L2PGD logits use it.
EPS_L2 = [0.0, 0.5, 1.0, 1.5, 2.0]


def my_auto_attack_linf(model, inputs, y, epsilons, device="cuda", **kwargs):
    r = []
    x = inputs

    for eps in epsilons:
        attack = AutoAttack(model, norm='Linf', eps=eps, version='standard', device=device)
        x_hat, y_hat = attack.run_standard_evaluation(x, y, return_labels=True, bs=x.shape[0])
        r.append(x_hat)

    return None, r, None


def parse_args():
    """Select the attack, the attacked submodel, the architecture and the dataset."""
    parser = argparse.ArgumentParser(description="Run adversarial attack")

    parser.add_argument("attack", choices=["PGD", "L2PGD", "Auto"])
    parser.add_argument("submodel", choices=["shape", "label", "color"])
    parser.add_argument(
        "arch",
        choices=[
            "wideresnet",
            "resnet-18",
            "resnet-18-adv",
            "wideresnet-adv",
        ],
    )
    parser.add_argument(
        "dataset",
        choices=["GTSRB", "LISA", "Textures", "NINCO", "Places365", "iNaturalist"],
        help="Dataset to evaluate on",
    )
    parser.add_argument(
        "--id-dataset",
        choices=["GTSRB", "LISA"],
        default="GTSRB",
        help="Which ID dataset's models to load (default: GTSRB)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for the test DataLoader (default: 8)",
    )
    args = parser.parse_args()

    print()
    print("Experiment:")
    print(f"  Attack      : {args.attack}")
    print(f"  Submodel    : {args.submodel}")
    print(f"  Architecture: {args.arch}")
    print(f"  Eval dataset: {args.dataset}")
    print(f"  ID dataset  : {args.id_dataset}")
    print()

    return args


if __name__ == "__main__":
    sem.init_run()
    args = parse_args()

    if args.attack == "PGD":
        attack = fa.LinfPGD()
    elif args.attack == "L2PGD":
        attack = fa.L2PGD()
    else:
        attack = my_auto_attack_linf

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # id_dataset controls which models to load; dataset controls what data to evaluate on
    heads, trans, output_dir = sem.load_models(args.id_dataset, args.arch, args.attack)
    test_data, _, _ = sem.load_dataset(args.id_dataset, args.dataset, trans)
    test_loader = sem.make_loader(test_data, args.batch_size, device)

    for h in heads.values():
        h.to(device).eval()
    model = heads[args.submodel]

    epsilons = EPS_L2 if args.attack == "L2PGD" else sem.EPS_LINF

    fmodel = fb.models.pytorch.PyTorchModel(model, bounds=(0 - 5e-6, 1 + 5e-6))
    print(f"Attacking {model.name}")

    def attack_fn(x):
        # Untargeted away from the model's own clean prediction, not the dataset label.
        with torch.no_grad():
            attacked_labels = model(x).argmax(dim=1)
        if args.attack == "Auto":
            _, x_adv_all_eps, _ = attack(
                model=fmodel, inputs=x, epsilons=epsilons, y=attacked_labels
            )
        else:
            _, x_adv_all_eps, _ = attack(
                fmodel, x, criterion=Misclassification(attacked_labels), epsilons=epsilons
            )
        return x_adv_all_eps

    s = time.time()
    logits, features = sem.record(
        heads, test_loader, epsilons, attack_fn, device, amp=(device.type == "cuda")
    )
    t = time.strftime("%H:%M:%S", time.gmtime(time.time() - s))
    print(f"attacking {args.submodel} took {t}")

    sem.save(logits, features, f"{output_dir}/{args.dataset}_{args.submodel}_attacked_logits.pt")
