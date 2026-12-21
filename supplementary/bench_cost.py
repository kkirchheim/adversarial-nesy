"""Compute cost of the detectors' predictors and reasoning steps.

GPU. ``python -m supplementary.bench_cost <out.json>``. The JSON behind
``out/tables/supplementary/cost.json`` was measured on one A100-PCIE-40GB; the device name
and torch version are recorded in the JSON itself. Its ``reasoning.mln_fit_s_cpu`` is
measured with ``bench_mln_fit()`` on the same host's CPU, as one full-batch fit.
Times, on one GPU:
  * standard training step and adversarial training step (the recipe in gtsrb/train.py),
    synthetic tensors, batch 64 -> images/s; epoch and full-run times extrapolated
  * data loading with the real train transforms (GTSRB test images, CPU workers) -> images/s
  * inference, batched (512) and batch-1, for 1 vs 3 predictors
  * Logic-OOD knowledge-base check, MLN prob, Mahalanobis fit/score, MLN weight fit
Weights are random: timing does not depend on their values.
"""
from __future__ import annotations

import json
import sys
import time

import torch
import torch.nn as nn
from torchvision.models import resnet18

from wrn40 import make_wrn40_2
from gtsrb.train import AT_ALPHA, AT_EPS, AT_MIX_NATURAL, AT_STEPS, pgd_linf

DEV = "cuda"
N_TRAIN, N_VAL = 35_000, 4_209          # GTSRB split, as gtsrb/train.py SPLIT
HEADS = {"label": 43, "shape": 5, "color": 4}
OUT: dict = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
             "tf32_conv": torch.backends.cudnn.allow_tf32,
             "tf32_matmul": torch.backends.cuda.matmul.allow_tf32}


def timed(fn, warmup: int, reps: int) -> float:
    """Seconds per call, GPU-synchronized, median of 3 blocks."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    blocks = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        blocks.append((time.perf_counter() - t) / reps)
    return sorted(blocks)[1]


def build(arch: str, n: int) -> nn.Module:
    if arch == "wrn40-2":
        return make_wrn40_2(n, pretrained=False)
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


def bench_arch(arch: str, px: int) -> dict:
    r: dict = {"px": px}
    bs = 64
    x = torch.rand(bs, 3, px, px, device=DEV)
    y = torch.randint(0, 43, (bs,), device=DEV)
    ce = nn.CrossEntropyLoss()

    m = build(arch, 43).to(DEV)
    r["params_M"] = sum(p.numel() for p in m.parameters()) / 1e6
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4)

    def std_step():
        m.train()
        opt.zero_grad(set_to_none=True)
        ce(m(x), y).backward()
        opt.step()

    def adv_step():
        m.train()   # gtsrb/train.py runs PGD in train mode (no eval() around it)
        xa = pgd_linf(m, x, y, AT_EPS, AT_ALPHA, AT_STEPS)
        opt.zero_grad(set_to_none=True)
        (AT_MIX_NATURAL * ce(m(x), y) + (1 - AT_MIX_NATURAL) * ce(m(xa), y)).backward()
        opt.step()

    s_std = timed(std_step, 20, 50)
    s_adv = timed(adv_step, 5, 15)
    r["train_std_img_s"] = bs / s_std
    r["train_adv_img_s"] = bs / s_adv
    r["train_std_10ep_min_per_predictor"] = N_TRAIN * 10 / r["train_std_img_s"] / 60
    r["train_adv_50ep_min_per_predictor"] = N_TRAIN * 50 / r["train_adv_img_s"] / 60

    nets = [build(arch, n).to(DEV).eval() for n in HEADS.values()]
    with torch.no_grad():
        for b in (512, 1):
            xb = torch.rand(b, 3, px, px, device=DEV)
            s1 = timed(lambda: nets[0](xb), 10, 50 if b == 1 else 20)
            s3 = timed(lambda: [n(xb) for n in nets], 10, 50 if b == 1 else 20)
            if b == 1:
                r["infer_bs1_ms_1net"], r["infer_bs1_ms_3nets"] = s1 * 1e3, s3 * 1e3
            else:
                r["infer_bs512_img_s_1net"], r["infer_bs512_img_s_3nets"] = b / s1, b / s3
    return r


def bench_mln_fit(reps: int = 5) -> float:
    """Seconds for one MLN weight fit on CPU, median over `reps` fresh fits.

    As the GTSRB weights in mln.py were fitted: one full-batch LBFGS step (lr=0.1,
    max_iter=20, 1 epoch) over random tuples of the validation-split size.
    """
    from mln import MLN, get_gtsrb_constraints
    times = []
    for _ in range(reps):
        fit = MLN(get_gtsrb_constraints(), domain=[range(43), range(4), range(5)])
        opt = torch.optim.LBFGS(fit.parameters(), lr=0.1, max_iter=20)
        val = torch.stack([torch.randint(0, 43, (N_VAL,)), torch.randint(0, 4, (N_VAL,)),
                           torch.randint(0, 5, (N_VAL,))], 1)

        def closure():
            opt.zero_grad()
            loss = -fit.prob(val).log().mean()
            loss.backward()
            return loss
        t = time.perf_counter()
        opt.step(closure)
        times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2]


def bench_reasoning() -> dict:
    from logic_ood import LogicOOD
    from mln import TrafficSignMLN
    from gtsrb import GTSRB
    from pytorch_ood.detector import Mahalanobis

    r: dict = {}
    data = GTSRB(train=False)
    lo = LogicOOD(data.class_to_shape, data.class_to_color)
    b = 512
    logits = {"label": torch.randn(b, 43), "shape": torch.randn(b, 5), "color": torch.randn(b, 4)}
    t = time.perf_counter(); reps = 20
    for _ in range(reps):
        lo.consistent_logits(logits)
    r["logic_check_us_per_img_cpu_as_implemented"] = (time.perf_counter() - t) / reps / b * 1e6

    # The same check as a vectorised table lookup, for the cost of the operation itself.
    c2s = torch.tensor([data.class_to_shape[i] for i in range(43)], device=DEV)
    c2c = torch.tensor([data.class_to_color[i] for i in range(43)], device=DEV)
    lg = {k: v.to(DEV) for k, v in logits.items()}
    def vec():
        lab = lg["label"].argmax(1)
        return (c2s[lab] == lg["shape"].argmax(1)) & (c2c[lab] == lg["color"].argmax(1))
    r["logic_check_us_per_img_gpu_vectorised"] = timed(vec, 10, 100) / b * 1e6

    mln = TrafficSignMLN(backbone="wideresnet", dataset="gtsrb")
    tup = torch.stack([torch.randint(0, 43, (b,)), torch.randint(0, 4, (b,)),
                       torch.randint(0, 5, (b,))], 1)
    t = time.perf_counter(); reps = 5
    for _ in range(reps):
        mln.prob(tup)
    r["mln_prob_ms_per_batch512_cpu"] = (time.perf_counter() - t) / reps * 1e3

    r["mln_fit_s_cpu"] = bench_mln_fit()

    # Mahalanobis on WRN-40-2 penultimate features (128-d), 43 classes.
    feats, labels = torch.randn(N_TRAIN, 128), torch.randint(0, 43, (N_TRAIN,))
    md = Mahalanobis(None)  # positional: pytorch_ood 0.2.1 names it `model`, newer `encoder`
    t = time.perf_counter(); md.fit_features(feats.to(DEV), labels.to(DEV), device=DEV); torch.cuda.synchronize()
    r["mahalanobis_fit_s_gpu"] = time.perf_counter() - t
    fb = torch.randn(b, 128, device=DEV)
    r["mahalanobis_score_us_per_img_gpu"] = timed(lambda: md.predict_features(fb), 10, 50) / b * 1e6
    return r


def bench_loader(workers: int) -> float:
    from torch.utils.data import DataLoader
    from gtsrb.train import get_transforms
    from gtsrb import GTSRB
    tr, _ = get_transforms(32)
    ds = GTSRB(train=False, transforms=tr)   # train images are not on this host; same files/format
    dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=workers,
                    multiprocessing_context="spawn", persistent_workers=False)
    it = iter(dl); [next(it) for _ in range(5)]
    n, t = 0, time.perf_counter()
    for i, (xb, _) in enumerate(it):
        n += xb.shape[0]
        if i == 100:
            break
    return n / (time.perf_counter() - t)


if __name__ == "__main__":
    torch.manual_seed(0)
    OUT["wrn40-2@32"] = bench_arch("wrn40-2", 32)
    OUT["resnet18@64"] = bench_arch("resnet18", 64)
    OUT["reasoning"] = bench_reasoning()
    OUT["loader_img_s"] = {w: bench_loader(w) for w in (2, 8)}
    print(json.dumps(OUT, indent=2))
    json.dump(OUT, open(sys.argv[1], "w"), indent=2)
