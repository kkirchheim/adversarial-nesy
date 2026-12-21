"""Feature Squeezing (Xu et al., NDSS 2018) on the clean ID and OOD test sets.

The clean (epsilon = 0) setting. Each population is rebuilt
exactly as ``attack_standard.py`` builds it (same transforms, same class filters, the
seed-42 Places365 subset, ``shuffle=False``), so sample i here is sample i of the stored
PGD sweep. That is checked, not assumed: the label logits recomputed here must give the
same predictions as the stored epsilon = 0 logits (the stored run used fp16 autocast on a
GPU, so the logits agree only approximately: every logit within MAX_LOGIT_DIFF, and every
changed prediction a near-tie in the stored logits, top-2 margin below 2 x MAX_LOGIT_DIFF).

Score: max over the two squeezers (5-bit depth reduction, 2x2 median smoothing) of the L1
distance between softmax(x) and softmax(squeeze(x)), label network -- the implementation of
``physical/eval/common.feature_squeezing_score``.

Writes per-sample scores to ``data/supplementary/fs_clean/<benchmark>/<arch>/<pop>.pt``
(read by ``eval/clean_significance.py``) and AUROC rows, in the long format of
``kd.csv``, to ``out/tables/supplementary/feature_squeezing_clean.csv``.

Order. The ID test sets come out in the stored order. The stored OOD runs listed their image
files in a different order (and Places365's seed-42 subset is drawn by index into that
listing), so OOD populations are aligned by content: every stored sample is matched to the
recomputed sample with the nearest label-logit vector, the match must be one-to-one, and the
matched logits must agree to fp16 precision. Places365 is scored in full for that.
Populations shared by both benchmarks are read once; finished populations are skipped on a
rerun (delete data/supplementary/fs_clean/ to recompute).

CPU is enough (WideResNet-40-2 at 32x32). Usage:
    python -m supplementary.feature_squeezing_clean [--archs wideresnet ...]
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
from art.defences.preprocessor.feature_squeezing import FeatureSqueezing
from art.defences.preprocessor.spatial_smoothing_pytorch import SpatialSmoothingPyTorch
from pytorch_ood.dataset.img import NINCO, Places365, Textures, iNaturalist
from pytorch_ood.metrics import OODMetrics
from pytorch_ood.utils import ToRGB
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor

import paths
from eval_core import detectors, profiles
from models import load_head
from gtsrb import GTSRB
from lisa import LISA
from ood_populations import GTSRB_MINUS_LISA, LISA_MINUS_GTSRB

ARCHS = [(profiles.GTSRB_PROFILE, "wideresnet"), (profiles.GTSRB_PROFILE, "wideresnet-adv"),
         (profiles.LISA_PROFILE, "lisa-wideresnet"), (profiles.LISA_PROFILE, "lisa-wideresnet-adv")]
MIN_AGREEMENT = 0.999          # below this, index alignment is rejected and content is tried
MAX_LOGIT_DIFF = 0.25          # fp16 autocast vs fp32: ~0.03-0.05 observed


def population(dataset: str, id_dataset: str):
    """The test set attack_standard.py evaluates for (dataset, id_dataset)."""
    trans = Compose([ToRGB(), ToTensor(), Resize((32, 32), antialias=True)])
    ood_target = lambda x: torch.tensor([-1, -1, -1])  # noqa: E731
    if dataset == id_dataset:
        if dataset == "GTSRB":
            return GTSRB(train=False, transforms=trans)
        return LISA(train=False, download=True, transform=trans)
    if dataset == "GTSRB":
        return GTSRB(train=False, transforms=trans, target_transform=ood_target,
                     ignore_labels=GTSRB_MINUS_LISA)
    if dataset == "LISA":
        return LISA(root=str(paths.LISA_ROOT), download=True, train=True, transform=trans,
                    target_transform=ood_target, ignore_labels=LISA_MINUS_GTSRB)
    kw = dict(root=str(paths.OOD), transform=trans, target_transform=ood_target, download=True)
    if dataset == "Textures":
        return Textures(**kw)
    if dataset == "Places365":
        # attack_standard.py draws a seed-42 10k subset of this set, but by index into the
        # file listing, which is filesystem-dependent: the stored subset is not the one this
        # host would draw. Score the full set; _align picks the stored 10k by content.
        return Places365(**kw)
    if dataset == "NINCO":
        return NINCO(**kw)
    if dataset == "iNaturalist":
        return iNaturalist(**kw)
    raise ValueError(dataset)


_BIT = FeatureSqueezing(clip_values=(0.0, 1.0), bit_depth=5)
_SMOOTH = SpatialSmoothingPyTorch(window_size=2, channels_first=False, clip_values=(0.0, 1.0),
                                  device_type="cpu")


@torch.no_grad()
def squeeze_scores(net, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(label logits, FS score) for one batch in [0, 1], NCHW."""
    logits = net(x)
    p = torch.softmax(logits, 1)
    x_np = x.permute(0, 2, 3, 1).numpy()
    out = []
    for squeezed in (_BIT(x_np)[0], _SMOOTH(x_np)[0]):
        xs = torch.from_numpy(squeezed).permute(0, 3, 1, 2).float()
        out.append((p - torch.softmax(net(xs), 1)).abs().sum(1))
    return logits, torch.maximum(*out)


def match_by_logits(pool: torch.Tensor, stored: torch.Tensor, what: str, k: int = 8) -> torch.Tensor:
    """idx with pool[idx][j] ~ stored[j] (len(pool) >= len(stored)), one-to-one.

    Greedy: stored samples in order of their nearest-neighbour distance each take the nearest
    pool sample still free among their k nearest. Datasets with (near-)duplicate images
    (NINCO has dozens of pairs) give several stored samples the same nearest neighbour; any
    assignment among near-identical images is equivalent. Correctness is not assumed from
    the matching -- _align checks every matched logit afterwards."""
    n = len(stored)
    knn = torch.empty(n, k, dtype=torch.long)
    kd = torch.empty(n, k, dtype=torch.float64)
    for i in range(0, n, 1024):
        d = torch.cdist(stored[i:i + 1024].double(), pool.double())
        kd[i:i + 1024], knn[i:i + 1024] = d.topk(k, 1, largest=False)
    idx = torch.full((n,), -1, dtype=torch.long)
    taken = torch.zeros(len(pool), dtype=torch.bool)
    for j in kd[:, 0].argsort().tolist():
        free = (~taken[knn[j]]).nonzero()
        if len(free) == 0:
            raise AssertionError(f"{what}: stored sample {j} has no free match among its "
                                 f"{k} nearest -- not the same population")
        idx[j] = knn[j, free[0, 0]]
        taken[idx[j]] = True
    moved = int((idx != knn[:, 0]).sum())
    print(f"    {what}: content-aligned {n} of {len(pool)}, nearest-neighbour distance "
          f"median/max {kd[:, 0].median():.3g}/{kd[:, 0].max():.3g}, {moved} assigned "
          f"past a taken nearest neighbour (duplicates)", flush=True)
    return idx


def _stored(profile, arch: str, dataset: str | None) -> torch.Tensor:
    path = profile.logits_path(arch, profile.clean_spec, dataset)
    return profiles.head_logits(profile, torch.load(path, map_location="cpu"), 0.0)["Label"]


def _align(profile, arch: str, dataset: str | None, logits, scores):
    """Bring the recomputed scores into the stored sample order; check; save."""
    stored = _stored(profile, arch, dataset)
    how = "index"
    agree = 0.0
    if logits.shape[0] == stored.shape[0]:
        agree = (logits.argmax(1) == stored.argmax(1)).float().mean().item()
    if agree < MIN_AGREEMENT:
        idx = match_by_logits(logits, stored, f"{arch} {dataset}")
        logits, scores = logits[idx], scores[idx]
        agree = (logits.argmax(1) == stored.argmax(1)).float().mean().item()
        how = "content"
    diff = (logits - stored).abs().max().item()
    # A changed prediction is fine only where the stored top-2 logits are a near-tie, which
    # fp16 noise can flip; OOD inputs have many of those.
    top2 = stored.topk(2, 1).values
    flipped = logits.argmax(1) != stored.argmax(1)
    worst = (top2[:, 0] - top2[:, 1])[flipped].max().item() if flipped.any() else 0.0
    print(f"    {arch:20s} {dataset or 'ID':12s} n={len(scores):6d} aligned by {how}: "
          f"pred agreement={agree:.5f} max|dlogit|={diff:.3g} "
          f"largest flipped margin={worst:.3g}", flush=True)
    if diff > MAX_LOGIT_DIFF or worst > 2 * MAX_LOGIT_DIFF:
        raise AssertionError(f"{arch} {dataset}: max|dlogit| {diff:.3g}, a prediction with "
                             f"stored margin {worst:.3g} changed -- not the stored population")
    torch.save(scores, paths.fs_clean_path(profile.benchmark, arch, dataset or ""))


def run_population(pop: str, id_dataset: str, users: list) -> None:
    """Score one population (read once) with every (profile, arch, role) that uses it.

    role is None for the profile's ID test set, else the OOD dataset name. (pop, id_dataset)
    identifies the population as attack_standard.py builds it: GTSRB and LISA are the ID test
    set for their own benchmark and a class-filtered near-OOD set for the other."""
    todo = [(pr, a, role) for pr, a, role in users
            if not paths.fs_clean_path(pr.benchmark, a, role or "").exists()]
    if not todo:
        print(f"  {pop}: already done", flush=True)
        return
    t0 = time.time()
    # Raw (unaligned) outputs are cached, so a failed alignment check does not cost the
    # forward passes again.
    raw = paths.fs_clean_path("_raw", f"{pop}_{id_dataset}", "").parent
    raw.mkdir(parents=True, exist_ok=True)
    cached = {a: torch.load(raw / f"{a}.pt") for _, a, _ in todo if (raw / f"{a}.pt").exists()}
    if len(cached) == len({a for _, a, _ in todo}):
        for pr, a, role in todo:
            _align(pr, a, role, *cached[a])
        print(f"  {pop}: aligned from cache", flush=True)
        return
    data = population(pop, id_dataset)
    nets = {}
    for pr, a, _ in todo:
        nets[a] = load_head(paths.weights_dir(pr.benchmark, a.replace("lisa-", ""))
                            / "label-net.safetensors")
    acc = {a: ([], []) for a in nets}
    for x, _ in DataLoader(data, batch_size=512, shuffle=False, num_workers=6):
        for a, net in nets.items():
            lg, sc = squeeze_scores(net, x)
            acc[a][0].append(lg)
            acc[a][1].append(sc)
    for a in acc:
        torch.save((torch.cat(acc[a][0]), torch.cat(acc[a][1])), raw / f"{a}.pt")
    for pr, a, role in todo:
        _align(pr, a, role, torch.cat(acc[a][0]), torch.cat(acc[a][1]))
    print(f"  {pop} ({len(data)} images, {len(nets)} nets) done in {time.time() - t0:.0f}s",
          flush=True)


def _metrics(scores: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    return detectors.named_metrics(OODMetrics().update(scores, target))


def _base(profile, arch: str) -> dict:
    return dict(benchmark=profile.benchmark, arch=arch, attack="pgd", norm="linf", pin="",
                loss_form="", lam="", epsilon=0.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    torch.set_num_threads(8)
    users: dict[tuple[str, str], list] = {}
    for pr, a in ARCHS:
        users.setdefault((pr.benchmark, pr.benchmark), []).append((pr, a, None))
        for ds in pr.ood_datasets:
            key = (ds, pr.benchmark) if ds in ("GTSRB", "LISA") else (ds, "far-OOD")
            users.setdefault(key, []).append((pr, a, ds))
    for (pop, id_dataset), us in users.items():
        run_population(pop, id_dataset, us)
    rows = []
    for pr, a in ARCHS:
        id_s = torch.load(paths.fs_clean_path(pr.benchmark, a, ""))
        id_t = torch.where(_stored(pr, a, None).argmax(1) == pr.ground_truth["Label"], 1, -1)
        for k, v in _metrics(id_s, id_t).items():
            rows.append(_base(pr, a) | dict(eval_type="id", ood_dataset="", metric=k, value=v))
        for ds in pr.ood_datasets:
            s = torch.load(paths.fs_clean_path(pr.benchmark, a, ds))
            target = torch.cat([-torch.ones_like(s, dtype=torch.long), id_t])
            for k, v in _metrics(torch.cat([s, id_s]), target).items():
                rows.append(_base(pr, a) | dict(eval_type="ood", ood_dataset=ds, metric=k,
                                                value=v))
    out = paths.supplementary_dir() / "feature_squeezing_clean.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
