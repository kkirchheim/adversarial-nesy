"""
Shared setup for the physical-attack evaluation scripts.

Mirrors the digital evaluation setup for the 64x64 ResNet-18 and WideResNet-40
models used in the GRAPHITE physical-attack experiments. Detectors:
Logic-OOD, Ensemble, MSP, GEN, EBO, MLN-OOD, Mahalanobis, KD, Feature Squeezing.
MLN-OOD is MLN times a lognorm-calibrated Mahalanobis score (see mln_maha_score).
"""

import hashlib
import io
import os
# This module draws nothing, so it imports no plotting stack; it is cheap to import
# from a context with no display.
import torch
from PIL import Image
from torchvision.transforms import ToTensor

import math

import numpy as np

from mln import TrafficSignMLN
from pytorch_ood.detector import EnergyBased, GEN, Mahalanobis, MaxSoftmax
from pytorch_ood.metrics import OODMetrics
from art.defences.preprocessor.feature_squeezing import FeatureSqueezing as _ARTFeatureSqueezing
from art.defences.preprocessor.spatial_smoothing_pytorch import SpatialSmoothingPyTorch

import paths
from eval_core import detectors as D
from models import load_head
from eval_core.profiles import GTSRB_PROFILE

detector = GTSRB_PROFILE.logic_ood

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 64

ARCH_NAMES = {
    "resnet-18-64": "ResNet-18",
    "wrn40-64": "WideResNet-40",
}
ARCHS = list(ARCH_NAMES.keys())

# (label, shape, color), under data/weights/physical/<backbone>/.
_WEIGHT_FILES = {
    arch: tuple(paths.physical_weights_dir(arch) / f"{head}-net.safetensors"
                for head in ("label", "shape", "color"))
    for arch in ARCH_NAMES
}

def _load_model(path):
    return load_head(path, DEVICE)


# Loaded on first use, not at import: a replay from the output cache below must
# run without the weights being present at all.
_MODELS: dict = {}


def models(arch: str):
    """(label_net, shape_net, color_net) for one 64x64 backbone."""
    if arch not in _MODELS:
        _MODELS[arch] = tuple(_load_model(f) for f in _WEIGHT_FILES[arch])
    return _MODELS[arch]


# --------------------------------------------------------------------------- #
# Model-output cache
#
# Every forward pass this stage makes goes through run_models,
# run_models_features or feature_squeezing_score. Each call's output is stored
# under data/{logits,features}/physical/<backbone>/cache.pt, keyed by a hash of
# the exact input tensor, so the stage replays without the weights. A replay
# returns what the same batched call returned when it was recorded, which is
# what makes it exact rather than merely close: GPU forward passes are not
# bit-reproducible across batch shapes.
#
# PHYSICAL_EXTRACT=1 runs the models on a cache miss and records the result;
# without it a miss is an error -- silently falling back to the weights would
# make "reproducible without weights" untestable.
# --------------------------------------------------------------------------- #
EXTRACT = os.environ.get("PHYSICAL_EXTRACT") == "1"
_STORES: dict = {}


def _key(images: torch.Tensor, tag: str) -> str:
    x = images.detach().cpu().contiguous()
    h = hashlib.sha256(f"{tag}|{x.dtype}|{tuple(x.shape)}|".encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def _store(kind: str, arch: str) -> dict:
    if (kind, arch) not in _STORES:
        path = paths.physical_cache(kind, arch)
        _STORES[kind, arch] = (torch.load(path, map_location="cpu", weights_only=False)
                               if path.exists() else {})
    return _STORES[kind, arch]


def _cached(kind: str, arch: str, images: torch.Tensor, tag: str, compute):
    store, key = _store(kind, arch), _key(images, tag)
    if key not in store:
        if not EXTRACT:
            raise KeyError(
                f"no cached {kind} for a {tag} call on {tuple(images.shape)} images ({arch}); "
                f"re-run with PHYSICAL_EXTRACT=1 and the weights present to record it")
        store[key] = compute()
        path = paths.physical_cache(kind, arch)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(store, path)
    return store[key]


@torch.no_grad()
def run_models(images: torch.Tensor, arch: str):
    """
    Forward-pass label/shape/color models on images [N, 3, 64, 64].
    Returns (label_logits, shape_logits, color_logits) on CPU.
    """
    def compute():
        label_net, shape_net, color_net = models(arch)
        imgs = images.to(DEVICE)
        return {"label": label_net(imgs).cpu(), "shape": shape_net(imgs).cpu(),
                "color": color_net(imgs).cpu()}

    out = _cached("logits", arch, images, "heads", compute)
    return out["label"], out["shape"], out["color"]


@torch.no_grad()
def run_models_features(images: torch.Tensor, arch: str):
    """Pre-logit features for label/shape/color, same nets as run_models().

    Same extract_features() pattern used by the digital attack_*.py scripts
    (see utils.py) -- kept separate from run_models() rather than folded in, so
    existing callers that only want logits pay no extra cost.
    """
    def compute():
        from utils import extract_features

        label_net, shape_net, color_net = models(arch)
        imgs = images.to(DEVICE)
        return {
            "label": extract_features(label_net, imgs).cpu(),
            "shape": extract_features(shape_net, imgs).cpu(),
            "color": extract_features(color_net, imgs).cpu(),
        }

    return _cached("features", arch, images, "heads", compute)


# --------------------------------------------------------------------------- #
# Image loading
# --------------------------------------------------------------------------- #
_to_tensor = ToTensor()


def load_image(src: str | bytes) -> torch.Tensor:
    """Load one image (a path or encoded bytes), resize to 64×64, return [3, 64, 64] in [0, 1]."""
    img = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BICUBIC)
    return _to_tensor(img)


def load_images(srcs) -> torch.Tensor:
    """Stack a list of image paths or encoded images into [N, 3, 64, 64]."""
    return torch.stack([load_image(s) for s in srcs])


def perturbation_area(x_clean: torch.Tensor, x_adv: torch.Tensor,
                       thresh: float = 1 / 255) -> float:
    """Mean fraction of pixels changed by more than `thresh` (max over channels).

    The realized area of the attack, not the allowed mask (which is
    `mask_mode=full`, i.e. 100%, for every physical arm and therefore
    uninformative). `thresh` defaults to one 8-bit intensity level.
    """
    diff = (x_clean - x_adv).abs().amax(dim=1)  # (N, H, W)
    return (diff > thresh).float().mean().item()


# --------------------------------------------------------------------------- #
# Detection metrics
# --------------------------------------------------------------------------- #
METHODS_ORDER = ["Logic-OOD", "MLN-OOD", "Ensemble", "MSP", "GEN", "EBO", "Mahalanobis", "KD", "Feature Squeezing"]
# "MLN-OOD" is the Maha-combined score (see mln_maha_score()).
# GEN is Liu et al., CVPR 2023.

# Mahalanobis (Lee et al. 2018) -- fit once per backbone, from cached label-head
# training features (extract_train_features.py), lazily on first use.
_MAHALANOBIS = {}


def get_mahalanobis(arch: str) -> Mahalanobis:
    if arch not in _MAHALANOBIS:
        path = paths.physical_features_dir(arch) / "train.pt"
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = Mahalanobis(encoder=None)
        m.fit_features(d["features"], d["labels"])
        _MAHALANOBIS[arch] = m
    return _MAHALANOBIS[arch]


_KD = {}


def get_kd(arch: str):
    """Kernel density (Feinman et al.) on the same training features Mahalanobis is fit
    on, bandwidth chosen as in supplementary/kd.py (track-grouped held-out likelihood;
    train.pt is in GTSRB Train.csv order)."""
    if arch not in _KD:
        from supplementary import kd as K
        d = torch.load(paths.physical_features_dir(arch) / "train.pt", map_location="cpu",
                       weights_only=False)
        z, y = d["features"].float(), d["labels"].long()
        _KD[arch] = K.fit_features(z, y, K.bandwidth_factor(z, y))
    return _KD[arch]


def kd_score(arch: str, ll, ll_features):
    from supplementary import kd as K
    bank, sigma = get_kd(arch)
    return (-K.log_kd(ll_features.float(), ll.argmax(1), bank, sigma)).float()


_MLN_BACKBONE = {"resnet-18-64": "resnet18-64", "wrn40-64": "wrn40-64"}


@torch.no_grad()
def mln_maha_score(arch, ll, sl, cl, ll_features):
    """mln.prob(preds) * calibrated Mahalanobis distance -- the MLN-OOD score."""
    if ll_features is None:
        return None
    backbone = _MLN_BACKBONE.get(arch, arch)
    calibrated = D.calibrate(backbone, get_mahalanobis(arch).predict_features(ll_features))
    if calibrated is None:
        return None
    mln = TrafficSignMLN(backbone=backbone)
    preds = torch.stack([ll.argmax(1), cl.argmax(1), sl.argmax(1)], dim=-1)
    return mln.prob(preds) * calibrated


# --------------------------------------------------------------------------- #
# Feature Squeezing (Xu, Evans & Qi, NDSS 2018).
# Needs raw IMAGES, not logits/features -- the first detector in this module
# that does. Zero fitting of any kind: no training data, no threshold, no
# hyperparameter search. Score = max L1 distance between softmax(original)
# and softmax(squeezed), across the paper's two squeezers (bit-depth
# reduction, spatial smoothing), both via ART (already a project dependency
# for GRAPHITE). Unlike the paper's own recipe (which needs a hard threshold
# fit on clean data to hit a target FPR), this pipeline scores everything as
# a continuous AUROC input, so no threshold-fitting step is needed at all.
# max(bitdepth, smoothing) is used rather than either squeezer alone: it follows
# the paper's recipe instead of picking whichever squeezer scores best.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def feature_squeezing_score(arch, images):
    """images: [N, 3, H, W] float tensor in [0, 1]. Returns a continuous
    score per sample (higher = more likely adversarial/misclassified)."""
    def softmax_batch(x, bs=256):
        # Label logits in chunks of `bs`, cached separately from run_models():
        # the chunking differs, and so may the last bits of the logits.
        def compute():
            label_net = models(arch)[0]
            return torch.cat([label_net(x[i:i + bs].to(DEVICE)).cpu()
                              for i in range(0, len(x), bs)])

        logits = _cached("logits", arch, x, f"label-bs{bs}", compute)
        return torch.cat([torch.softmax(logits[i:i + bs], dim=1)
                          for i in range(0, len(x), bs)])

    p_orig = softmax_batch(images)
    x_np = images.permute(0, 2, 3, 1).numpy()

    fs = _ARTFeatureSqueezing(clip_values=(0.0, 1.0), bit_depth=5)
    x_bd, _ = fs(x_np)
    ss = SpatialSmoothingPyTorch(window_size=2, channels_first=False, clip_values=(0.0, 1.0), device_type="cpu")
    x_sm, _ = ss(x_np)

    def to_tensor(x_nhwc):
        return torch.from_numpy(x_nhwc).permute(0, 3, 1, 2).float()

    p_bd = softmax_batch(to_tensor(x_bd))
    p_sm = softmax_batch(to_tensor(x_sm))
    l1_bd = (p_orig - p_bd).abs().sum(dim=1)
    l1_sm = (p_orig - p_sm).abs().sum(dim=1)
    return torch.maximum(l1_bd, l1_sm)


# --------------------------------------------------------------------------- #
# Bootstrap confidence intervals for AUROC
# --------------------------------------------------------------------------- #
# Stratified percentile bootstrap: positives and negatives are resampled
# separately so every replicate keeps the observed class balance. Resampling
# the pooled population instead lets a replicate drift towards one class, which
# widens the interval for a reason that has nothing to do with the detector.
#
# AUROC is computed from ranks (the Mann-Whitney identity) rather than through
# OODMetrics, which would be ~250k object constructions per run. The rank form
# is checked against OODMetrics on every point estimate -- see `_auroc_ci` --
# so the fast path cannot silently disagree with the number in the table.
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20260927
_AUROC_TOL = 1e-6


def _auroc_ranks(scores: "np.ndarray", pos: "np.ndarray") -> float:
    """AUROC with `pos` the boolean mask of the positive (anomalous) class."""
    n_pos = int(pos.sum())
    n_neg = pos.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # average ranks over ties, or tied scores bias the statistic
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if counts.max() > 1:
        sums = np.zeros(uniq.size, dtype=np.float64)
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auroc_ci(scores, targets, point: float, b: int = BOOTSTRAP_B):
    """(lo, hi) of a 95% stratified percentile bootstrap on AUROC."""
    sc = np.asarray(scores.detach().cpu() if hasattr(scores, "detach") else scores,
                    dtype=np.float64).ravel()
    tg = np.asarray(targets.detach().cpu() if hasattr(targets, "detach") else targets).ravel()
    pos = tg == -1                      # pytorch_ood convention: -1 is the anomaly
    if pos.all() or (~pos).any() is False or int(pos.sum()) == 0:
        return float("nan"), float("nan")

    fast = _auroc_ranks(sc, pos)
    if not (math.isnan(point) or math.isnan(fast)) and abs(fast - point) > _AUROC_TOL:
        raise AssertionError(
            f"bootstrap AUROC {fast:.8f} disagrees with OODMetrics {point:.8f}; "
            "the fast rank path and the reported metric must be the same statistic")

    ip = np.flatnonzero(pos)
    ineg = np.flatnonzero(~pos)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(b, dtype=np.float64)
    mask = np.zeros(ip.size + ineg.size, dtype=bool)
    mask[: ip.size] = True
    for i in range(b):
        idx = np.concatenate([rng.choice(ip, ip.size, replace=True),
                              rng.choice(ineg, ineg.size, replace=True)])
        draws[i] = _auroc_ranks(sc[idx], mask)
    lo, hi = np.percentile(draws[~np.isnan(draws)], [2.5, 97.5])
    return float(lo), float(hi)


def raw_scores(arch: str, ll, sl, cl, ll_features=None, images=None) -> dict:
    """Per-image scores for the physical-results detectors, in the
    row order `correct_vs_misclassified_rows` writes them. MLN-OOD, Mahalanobis
    and KD only when ``ll_features`` is given, Feature Squeezing only when
    ``images`` is. MLN-OOD is MLN x calibrated Mahalanobis and nothing else: if
    the Maha term is not computable the entry is absent.

    Public so a paired bootstrap can run on the per-image scores directly (see
    `physical/eval/compute_significance.py`) instead of only the aggregated AUROC.
    """
    scores = {
        "Logic-OOD": detector.predict_logits({"label": ll, "shape": sl, "color": cl}),
        "MSP": MaxSoftmax.score(ll),
        "GEN": GEN.score(ll),
        "EBO": EnergyBased.score(ll),
        # Summed label + shape + color, NOT eval_core.detectors.ensemble's order:
        # float32 addition is not associative, and the recorded numbers use this one.
        "Ensemble": (MaxSoftmax.score(ll) + MaxSoftmax.score(sl) + MaxSoftmax.score(cl)) / 3,
    }
    if ll_features is not None:
        combo = mln_maha_score(arch, ll, sl, cl, ll_features)
        if combo is not None:
            scores["MLN-OOD"] = combo
        scores["Mahalanobis"] = get_mahalanobis(arch).predict_features(ll_features)
        scores["KD"] = kd_score(arch, ll, ll_features)
    if images is not None:
        scores["Feature Squeezing"] = feature_squeezing_score(arch, images)
    return scores


def correctness_targets(ll, true_labels):
    """1 where the label head is right, -1 where it is wrong (pytorch_ood: -1 = anomaly)."""
    return torch.where(ll.argmax(1) == true_labels, torch.tensor(1), torch.tensor(-1))


def correct_vs_misclassified_rows(arch: str, condition: str, ll, sl, cl, true_labels, ll_features=None, images=None):
    """AUROC / FPR95 (plus a bootstrap CI on AUROC) for every detector in
    `raw_scores`, one metric dict per detector. Target convention:
    correctly-classified = 1, misclassified = -1 (pytorch_ood convention),
    against the true source label -- not "was this the original or the
    attacked image". A clean-vs-adversarial framing cannot see whether an attack
    that keeps the label correct while breaking attribute consistency should
    still be trusted -- it only asks whether the pixels changed. This is the
    framing of eval_core/detectors.id_metrics, applied here to the
    printed-and-recaptured GRAPHITE attacks.

    Callers pass a POOLED clean+attacked population: on the attacked population
    alone the target degenerates to a single class whenever attack success hits
    100%, and a detector's job is to separate trustworthy from untrustworthy
    predictions across the whole stream it sees.
    """
    target = correctness_targets(ll, true_labels)
    n_correct = int((target == 1).sum())
    rows = []

    if n_correct == 0 or n_correct == len(target):
        # Defensive guard for single-population slices. Recorded as NaN with
        # the count, not silently dropped.
        print(f"    [correct_vs_misclassified_rows] {condition}/{arch}: "
              f"{n_correct}/{len(target)} correctly classified -- single-class, "
              f"AUROC undefined, recording NaN")
        for method in METHODS_ORDER:
            rows.append({"Arch": arch, "Condition": condition, "Method": method,
                         "AUROC": float("nan"), "FPR95TPR": float("nan"),
                         "AUROC_lo": float("nan"), "AUROC_hi": float("nan"),
                         "n_correct": n_correct, "n_total": len(target)})
        return rows

    for method, scores in raw_scores(arch, ll, sl, cl, ll_features, images).items():
        m = OODMetrics().update(scores, target).compute()
        lo, hi = _auroc_ci(scores, target, float(m["AUROC"]))
        m.update({"Arch": arch, "Condition": condition, "Method": method,
                  "n_correct": n_correct, "n_total": len(target),
                  "AUROC_lo": lo, "AUROC_hi": hi})
        rows.append(m)
    return rows


def hard_flag_rate(ll, sl, cl) -> float:
    """Fraction of samples flagged as inconsistent by Logic-OOD (hard boolean rule)."""
    consistent = detector.consistent_logits({"label": ll, "shape": sl, "color": cl})
    return (~consistent).float().mean().item()
