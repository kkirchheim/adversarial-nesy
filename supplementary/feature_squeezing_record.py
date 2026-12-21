"""Run one of the repo's attack scripts UNCHANGED and keep the adversarial images.

Every attack script evaluates each adversarial batch with ``extract_features(head, adv)``,
once per head, for every epsilon. We wrap that name in the attack module so the first call
on each new tensor stores a CPU copy. After ``main()`` returns, images are reassembled to
[eps][N, 3, H, W] (loop order: batch-major, eps-minor) and saved next to the logits.

Then Feature Squeezing (Xu et al., NDSS 2018) is scored on GPU with the label net:
max over squeezers of L1(softmax(x), softmax(squeeze(x))), squeezers = 5-bit depth reduction
and 2x2 median smoothing -- the same configuration as physical/eval/common.feature_squeezing_score
(ART FeatureSqueezing bit_depth=5, SpatialSmoothing window 2 = scipy median_filter reflect).
Finally the label logits recomputed from the saved images are compared with the script's own
stored logits (alignment check).

Works for any backbone and attack: the output file is found as the one logits file the
script created, and the benchmark/backbone are read from its path. The images are kept
only with FS_KEEP_IMAGES=1 (~1 GB per GTSRB cell). Outputs are named
<benchmark>_<arch>_<Attack>_<tag>_{logits,features,feature_squeezing}.pt.

GPU. Example invocations (run them on a copy of code/):

    python -m supplementary.feature_squeezing_record <out> attack_standard PGD label wideresnet GTSRB --batch-size 512
    python -m supplementary.feature_squeezing_record <out> attack_evasion wideresnet GTSRB --detector mln --batch-size 256
    python -m supplementary.feature_squeezing_record <out> attack_evasion wideresnet GTSRB --objective mln-evasion --batch-size 256
    python -m supplementary.feature_squeezing_record <out> attack_concept_inconsistency attack wideresnet GTSRB --loss-form product --pin kl --batch-size 256

Note: the attack script writes its logits into data/logits/ like any run; run this on a
copy of code/ so the stored inputs are not overwritten. Score with
supplementary.feature_squeezing_score.
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

import torch
from scipy.ndimage import median_filter

out_dir, modname, *script_args = sys.argv[1:]
os.makedirs(out_dir, exist_ok=True)
import runpy  # noqa: E402

import paths  # noqa: E402
from models import load_head  # noqa: E402
import utils  # noqa: E402

recorded: list[torch.Tensor] = []
_last = [None]
_orig = utils.extract_features


def _hook(model, x):
    if x is not _last[0]:
        recorded.append(x.detach().float().cpu())
        _last[0] = x
    return _orig(model, x)


# Patch the source module: each script does `from utils import extract_features` at
# import time, so it binds the hook. run_module executes the script as __main__ (attack_standard
# has no main(); its body lives under `if __name__ == "__main__"`).
def _logits_files() -> dict[str, float]:
    return {f: os.path.getmtime(f) for f in glob.glob(str(paths.LOGITS / "**" / "*attacked_logits*.pt"),
                                                         recursive=True)}


before = _logits_files()
utils.extract_features = _hook
sys.argv = [modname + ".py"] + script_args
runpy.run_module(modname, run_name="__main__", alter_sys=True)

# ---- locate the logits file the script just wrote: the one new or rewritten file.
# One process per code copy, so nothing else writes into this LOGITS tree meanwhile.
changed = [f for f, t in _logits_files().items() if before.get(f) != t]
assert len(changed) == 1, f"expected one new logits file, got {changed}"
logits_path = changed[0]
logits = torch.load(logits_path, weights_only=False)
# data/logits/<benchmark>/<standard|adv>/<backbone>/<Attack>/<file>
bench, regime, backbone, attack_dir = os.path.relpath(logits_path, paths.LOGITS).split(os.sep)[:4]
arch = backbone + ("-adv" if regime == "adv" else "")
eps_list = list(logits.keys())
n_eps = len(eps_list)
assert len(recorded) % n_eps == 0, (len(recorded), n_eps)
images = {e: torch.cat(recorded[i::n_eps]) for i, e in enumerate(eps_list)}
tag = os.path.basename(logits_path).replace("_label_attacked_logits", "").replace(".pt", "")
stem = f"{out_dir}/{bench}_{arch}_{attack_dir}_{tag}"
if os.environ.get("FS_KEEP_IMAGES", "0") == "1":
    torch.save(images, f"{stem}_images.pt")

# ---- Feature Squeezing + alignment check
dev = "cuda"
label_net = load_head(paths.weights_dir(bench, arch) / "label-net.safetensors", dev)


@torch.no_grad()
def probs(x, bs=1024):
    return torch.cat([label_net(x[i:i + bs].to(dev)).softmax(1).cpu() for i in range(0, len(x), bs)])


@torch.no_grad()
def raw_logits(x, bs=1024):
    return torch.cat([label_net(x[i:i + bs].to(dev)).cpu() for i in range(0, len(x), bs)])


fs = {}
for e, x in images.items():
    p = probs(x)
    bd = torch.round(x * 31) / 31                                   # 5 bit
    sm = torch.from_numpy(median_filter(x.numpy(), size=(1, 1, 2, 2), mode="reflect"))
    fs[e] = torch.maximum((p - probs(bd)).abs().sum(1), (p - probs(sm)).abs().sum(1))
    stored = torch.cat(logits[e]["label"])
    diff = (raw_logits(x) - stored).abs().max().item()
    agree = (raw_logits(x).argmax(1) == stored.argmax(1)).float().mean().item()
    print(f"eps {e}: n={len(x)} max|logit diff| {diff:.2e} argmax agree {agree:.4f}", flush=True)

torch.save(fs, f"{stem}_feature_squeezing.pt")
shutil.copy(logits_path, f"{stem}_logits.pt")
feat = str(paths.features_path(os.path.abspath(logits_path)))
shutil.copy(feat, f"{stem}_features.pt")
print("DONE", bench, arch, attack_dir, tag, flush=True)
