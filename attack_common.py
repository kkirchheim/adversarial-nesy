#!/usr/bin/env python3
"""Shared machinery for the attack-and-extract entry points.

Everything the three attack scripts (``attack_standard.py``, ``attack_evasion.py``,
``attack_concept_inconsistency.py``) do apart from their objective: run setup,
model and dataset loading, the PGD driver of the two custom attacks, the
per-batch recording of logits and features, and saving. Each script is left
with its argument parser and its loss.

The callers import this as ``sem``:

    import attack_common as sem

Both GTSRB-style three-head models (label, shape, color) and LISA-style
two-head models (label, shape) are supported; the dataset class's
``head_classes`` is what encodes the difference.
"""

import os

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor
from tqdm.auto import tqdm

from gtsrb import GTSRB
from lisa import LISA
from pytorch_ood.dataset.img import NINCO, Places365, Textures, iNaturalist
from pytorch_ood.utils import ToRGB, fix_random_seed

import paths
from models import load_head
import utils
from ood_populations import LISA_MINUS_GTSRB, GTSRB_MINUS_LISA

# Epsilon grids of the two custom attacks; they match figures/style.py (EPS_LINF,
# EPS_L2). attack_standard.py keeps its own, longer l2 grid.
EPS_LINF = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04]
EPS_L2 = [0.0, 0.5, 1.0, 1.5]

BENCHMARKS = {"GTSRB": GTSRB, "LISA": LISA}
_OOD = {"Textures": Textures, "Places365": Places365, "NINCO": NINCO, "iNaturalist": iNaturalist}


def init_run():
    """Fix the seed and make cudnn deterministic, so a run replays bit-identically.

    The seed covers the attacks' random-start draws (inside foolbox and in ``pgd``);
    cudnn's autotuned algorithm choice would otherwise desync runs on GPU even with
    the RNG seeded.
    """
    fix_random_seed(123)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


def format_param_token(value):
    """Render one attack parameter as a filename-safe token.

    ``-`` becomes ``m`` and ``.`` becomes ``p`` so that a token never
    introduces a path separator or a second extension: ``alpha=-0.5`` is
    ``alpham0p5``. ``None`` means "the script chose it", which is spelled
    ``auto`` rather than omitted -- an absent token would make two different
    runs share a filename.
    """
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value).replace("-", "m").replace(".", "p")


def load_models(id_dataset, arch, attack):
    """Load the label/shape[/color] heads and make this run's output directory.

    Returns ``(heads, trans, output_dir)``; ``heads`` is ordered label, shape[, color].
    """
    weights_dir = paths.weights_dir(id_dataset, arch)
    output_dir = str(paths.logits_dir(arch, attack, "lisa-" if id_dataset == "LISA" else ""))
    os.makedirs(output_dir, exist_ok=True)

    heads = {}
    for name in BENCHMARKS[id_dataset].head_classes:
        heads[name] = load_head(weights_dir / f"{name}-net.safetensors")
        heads[name].name = name

    # Every backbone runs at 32x32.
    trans = Compose([ToRGB(), ToTensor(), Resize((32, 32), antialias=True)])
    return heads, trans, output_dir


def load_dataset(id_dataset, dataset, trans):
    """Build the evaluation set and the class-to-attribute maps the KB needs.

    Returns ``(test_data, class_to_shape, class_to_color)``. The attribute maps
    come from the *ID* benchmark's metadata even when the images are OOD,
    because the knowledge base being attacked is the ID model's. OOD samples get
    one ``-1`` target per head, which is what ``pytorch_ood`` treats as unknown.
    """
    n_heads = len(BENCHMARKS[id_dataset].head_classes)
    ood_target = lambda x: torch.tensor([-1] * n_heads)

    if dataset == id_dataset == "GTSRB":
        test_data = GTSRB(train=False, transforms=trans)
    elif dataset == id_dataset == "LISA":
        test_data = LISA(train=False, download=True, transform=trans)
    elif dataset == "GTSRB":
        # GTSRB as OOD for LISA-trained models — drop classes that ARE LISA classes.
        test_data = GTSRB(train=False, transforms=trans, target_transform=ood_target,
                          ignore_labels=GTSRB_MINUS_LISA)
    elif dataset == "LISA":
        # LISA as OOD for GTSRB-trained models: the filtered train pool, see
        # ood_populations.
        test_data = LISA(
            root=str(paths.LISA_ROOT),
            download=True,
            train=True,
            transform=trans,
            target_transform=ood_target,
            ignore_labels=LISA_MINUS_GTSRB,
        )
    elif dataset in _OOD:
        test_data = _OOD[dataset](
            root=str(paths.OOD), transform=trans, target_transform=ood_target, download=True,
        )
        if dataset == "Places365":
            # Deterministic 10k subset (full set is 36.5k; seed=42 for reproducibility)
            g = torch.Generator().manual_seed(42)
            idx = torch.randperm(len(test_data), generator=g)[:10000].tolist()
            test_data = torch.utils.data.Subset(test_data, idx)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # LISA's map is a class attribute (constructing LISA downloads); GTSRB's is
    # read from Meta.csv.
    meta = LISA if id_dataset == "LISA" else GTSRB(train=False)
    return test_data, meta.class_to_shape, getattr(meta, "class_to_color", None)


def make_loader(test_data, batch_size, device):
    return DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=(torch.device(device).type == "cuda"),
        persistent_workers=True,
    )


def kb_index(table, n, device):
    """``table`` (class -> attribute) as a [n] long tensor, or None for a missing head."""
    if table is None:
        return None
    return torch.tensor([table[c] for c in range(n)], device=device, dtype=torch.long)


def pgd(inputs, epsilons, loss_fn, *, steps, alpha, random_start, norm):
    """PGD that *descends* ``loss_fn(x_adv)``; one adversarial batch per epsilon.

    The one driver of both custom attacks, so their geometry cannot diverge and
    their numbers stay budget-comparable: per-sample sign step (linf) or
    l2-normalised step (l2), projection onto the eps-ball and [0, 1], and a
    uniform random start inside the ball. ``eps == 0`` returns the clean input.
    """
    if norm not in ("linf", "l2"):
        raise ValueError(f"Unknown norm: {norm!r} (expected 'linf' or 'l2')")
    adv_per_eps = []
    for eps in epsilons:
        eps = float(eps)
        if eps == 0.0:
            adv_per_eps.append(inputs.detach().clone())
            continue

        step_size = alpha if alpha is not None else max(eps / 10.0, 1e-4)
        x_adv = inputs.detach().clone()

        if random_start:
            if norm == "l2":
                # Uniform inside the L2 ball: random direction * eps * U^(1/d),
                # with d the number of elements per sample.
                d = x_adv[0].numel()
                direction = torch.randn_like(x_adv)
                direction = direction / direction.flatten(1).norm(dim=1).clamp_min(1e-12).view(
                    -1, 1, 1, 1
                )
                radius = eps * torch.rand(
                    x_adv.size(0), device=x_adv.device, dtype=x_adv.dtype
                ).pow(1.0 / d).view(-1, 1, 1, 1)
                noise = direction * radius
            else:
                noise = torch.empty_like(x_adv).uniform_(-eps, eps)
            x_adv = torch.clamp(x_adv + noise, 0.0, 1.0)
            if norm == "l2":
                delta = x_adv - inputs
                delta_norm = delta.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                delta = delta * (eps / delta_norm).clamp(max=1.0)
            else:
                delta = torch.clamp(x_adv - inputs, min=-eps, max=eps)
            x_adv = torch.clamp(inputs + delta, 0.0, 1.0).detach()

        for _ in range(steps):
            x_adv = x_adv.detach().requires_grad_(True)
            grad = torch.autograd.grad(loss_fn(x_adv), x_adv)[0]
            if norm == "l2":
                grad_norm = grad.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                x_adv = x_adv - step_size * (grad / grad_norm)
                delta = x_adv - inputs
                delta_norm = delta.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                delta = delta * (eps / delta_norm).clamp(max=1.0)
            else:
                x_adv = x_adv - step_size * grad.sign()
                delta = torch.clamp(x_adv - inputs, min=-eps, max=eps)
            x_adv = torch.clamp(inputs + delta, 0.0, 1.0).detach()

        adv_per_eps.append(x_adv)

    return adv_per_eps


def record(heads, loader, epsilons, attack_fn, device, amp=False):
    """Attack every batch and keep every head's logits and features at every eps.

    ``attack_fn(x)`` returns one adversarial batch per epsilon. Returns
    ``(logits, features)``, each ``{eps: {head: [float32 CPU tensor per batch]}}``.
    ``amp`` evaluates the heads under CUDA autocast; only attack_standard.py does,
    and its stored logits depend on it.

    ``utils.extract_features`` is looked up at call time on purpose:
    supplementary/feature_squeezing_record.py replaces it to capture the
    adversarial images, and relies on this call order (per eps, per head).
    """
    logits = {eps: {h: [] for h in heads} for eps in epsilons}
    features = {eps: {h: [] for h in heads} for eps in epsilons}
    for x, _ in tqdm(loader):
        x = x.to(device, non_blocking=True)
        adv_all = attack_fn(x)
        with torch.inference_mode(), torch.autocast("cuda", enabled=amp):
            for eps, adv in zip(epsilons, adv_all):
                adv = adv.to(device, non_blocking=True)
                for name, model in heads.items():
                    logits[eps][name].append(
                        model(adv).detach().to(dtype=torch.float32, device="cpu")
                    )
                    features[eps][name].append(
                        utils.extract_features(model, adv).detach().to(dtype=torch.float32, device="cpu")
                    )
    return logits, features


def save(logits, features, path):
    """Write the logits to ``path`` and the features to its sibling under data/features/."""
    print(f"Writing result to {path}")
    torch.save(logits, path)
    features_path = paths.features_path(path)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing features to {features_path}")
    torch.save(features, features_path)
