"""Dataset profiles and the attack inventory.

A profile captures the axes on which GTSRB and LISA actually differ -- chiefly
*three concept heads vs two* -- so the metrics scripts can be written once.
Physical is deliberately not a profile: photo conditions, attack arms and no
epsilon grid do not fit this shape, and forcing them in would cost more than
the duplication saves.

**Epsilon grids are not declared anywhere.** Each attack's epsilons are read
from the keys of its own logits file, so a hardcoded grid cannot disagree with
the data.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from functools import cached_property

import torch

import paths
from eval_core import tables

FAR_OOD: tuple[str, ...] = ("Places365", "iNaturalist", "NINCO", "Textures")


@dataclass(frozen=True)
class AttackSpec:
    """One attacked-logits family: canonical name, norm, and where it lives.

    `pin`, `loss_form` and `lam` are empty for every attack except the
    ConceptInconsistency family, which parameterises its objective and encodes the
    parameters in the filename.
    """
    attack: str
    norm: str
    folder: str
    fname: str          # format template with {ds}
    pin: str = ""
    loss_form: str = ""
    lam: str = ""


# FGSM (both norms) and L2CW are not evaluated.
_STANDARD: tuple[AttackSpec, ...] = (
    AttackSpec("pgd", "linf", "PGD", "{ds}_label_attacked_logits.pt"),
    AttackSpec("autoattack", "linf", "Auto", "{ds}_label_attacked_logits.pt"),
    AttackSpec("pgd", "l2", "L2PGD", "{ds}_label_attacked_logits.pt"),
)

_ADAPTIVE = "{ds}_label_attacked_logits_steps40_alphaauto_ls1p0_lc1p0_rstarton.pt"
_EVASION = "{ds}_label_attacked_logits_steps40_alphaauto_lmln1p0_rstarton_objmlnevasion.pt"


def _with_l2(fname: str) -> str:
    stem, ext = os.path.splitext(fname)
    return stem + "_l2" + ext


# Folder names are the attack names (TargetedEvasion,
# UntargetedEvasion, ConceptInconsistency, TargetedEvasionNoMLN). The FILENAMES
# inside these directories encode attack *parameters* (`objmlnevasion` is an
# --objective value), not names.
_DETECTOR_AWARE: tuple[AttackSpec, ...] = (
    AttackSpec("targeted_evasion", "linf", "TargetedEvasion", _ADAPTIVE),
    AttackSpec("targeted_evasion", "l2", "TargetedEvasion", _with_l2(_ADAPTIVE)),
    AttackSpec("untargeted_evasion", "linf", "UntargetedEvasion", _EVASION),
    AttackSpec("untargeted_evasion", "l2", "UntargetedEvasion", _with_l2(_EVASION)),
)


# The ConceptInconsistency family parameterises its attack objective and stamps the
# parameters into the filename, so it is *discovered* from disk rather than
# enumerated. Two naming conventions coexist -- attack_concept_inconsistency.py
# stamps `_pin<kind>_<norm>` unconditionally, while a name may also omit the
# pin token for "ce" and the norm token for "linf". Parsing both is what lets
# the table record what is actually there.
_FA_RE = re.compile(
    r"^(?P<ds>[A-Za-z0-9]+)_label_attacked_logits"
    r"_form(?P<loss>[a-z]+)_lam(?P<lam>\d+p\d+)"
    r"_steps\d+_alpha\w+?_rstart\w+?"
    r"(?:_pin(?P<pin>ce|kl))?"
    r"(?:_(?P<norm>linf|l2))?\.pt$"
)


def _parse_false_alarm(fname: str) -> AttackSpec | None:
    m = _FA_RE.match(fname)
    if m is None:
        return None
    return AttackSpec(
        # One canonical name for the whole logits family: which quantity a
        # figure plots from it is not data.
        attack="concept_inconsistency",
        norm=m["norm"] or "linf",           # absent norm token == linf
        folder="ConceptInconsistency",
        fname=fname.replace(m["ds"], "{ds}", 1),
        pin=m["pin"] or "ce",               # absent pin token == ce
        loss_form=m["loss"],
        lam=m["lam"].replace("p", "."),
    )


@dataclass(frozen=True)
class Profile:
    name: str                       # gtsrb | lisa
    benchmark: str                  # GTSRB | LISA
    archs: tuple[str, ...]
    heads: tuple[str, ...]          # the 3-vs-2 axis
    ensemble_order: tuple[str, ...]  # summation order -- see detectors.ensemble
    near_ood: str                   # the other benchmark
    mln_dataset: str | None         # TrafficSignMLN(dataset=...)
    attacks: tuple[AttackSpec, ...]

    @property
    def ood_datasets(self) -> tuple[str, ...]:
        return FAR_OOD + (self.near_ood,)

    def mln_backbone(self, arch: str) -> str:
        """Arch -> TrafficSignMLN backbone key.

        Identity for GTSRB. For LISA the `lisa-` prefix is stripped, but the
        `-adv` suffix is NOT: the MLN weights are a max-likelihood fit to one
        backbone's own error statistics, so substituting the non-robust
        backbone's weights for a robust one would be wrong.
        """
        return arch[len("lisa-"):] if arch.startswith("lisa-") else arch

    @cached_property
    def _dataset(self):
        if self.name == "gtsrb":
            from gtsrb import GTSRB
            return GTSRB(train=False)
        from lisa import LISA
        return LISA(train=False, download=True)

    @cached_property
    def ground_truth(self) -> dict[str, torch.Tensor]:
        data = self._dataset
        labels = torch.tensor(data.labels)
        gt = {"Label": labels,
              "Shape": labels.clone().apply_(data.class_to_shape.get)}
        if "Color" in self.heads:
            gt["Color"] = labels.clone().apply_(data.class_to_color.get)
        return gt

    @cached_property
    def logic_ood(self):
        from logic_ood import LogicOOD
        data = self._dataset
        return LogicOOD(data.class_to_shape,
                        data.class_to_color if "Color" in self.heads else None)

    def false_alarm_specs(self, arch: str) -> tuple[AttackSpec, ...]:
        """Discover this arch's ConceptInconsistency runs from the filenames on disk."""
        d = str(paths.LOGITS / paths.model_subdir(arch) / "ConceptInconsistency")
        found = []
        for path in sorted(glob.glob(os.path.join(d, "*_logits_*.pt"))):
            spec = _parse_false_alarm(os.path.basename(path))
            if spec is not None:
                found.append(spec)
        return tuple(found)

    def all_specs(self, arch: str) -> tuple[AttackSpec, ...]:
        return self.attacks + self.false_alarm_specs(arch)

    def logits_path(self, arch: str, spec: AttackSpec, dataset: str | None = None) -> str:
        ds = self.benchmark if dataset is None else dataset
        return str(paths.LOGITS / paths.model_subdir(arch) / spec.folder
                   / spec.fname.format(ds=ds))

    @property
    def clean_spec(self) -> AttackSpec:
        """The PGD/l_inf sweep, whose epsilon-0 entry is the clean operating point.

        Any sweep's epsilon 0 would do -- they are the same measurement, which is
        what make_tables' CLEAN_SPREAD_TOL asserts -- but one has to be named:
        pgd/linf is first in that module's CLEAN_ATTACK_PRIORITY, and PGD is the
        folder every backbone caches a clean-epsilon file under.
        """
        return next(s for s in self.attacks if s.attack == "pgd" and s.norm == "linf")


GTSRB_PROFILE = Profile(
    name="gtsrb",
    benchmark="GTSRB",
    archs=("resnet-18", "resnet-18-adv", "wideresnet", "wideresnet-adv"),
    heads=("Label", "Shape", "Color"),
    # label + color + shape, in that order. Not the head order: float32
    # addition is not associative, so reordering the sum changes Ensemble
    # values by ~1e-6.
    ensemble_order=("Label", "Color", "Shape"),
    near_ood="LISA",
    mln_dataset=None,
    attacks=_STANDARD + _DETECTOR_AWARE,
)

LISA_PROFILE = Profile(
    name="lisa",
    benchmark="LISA",
    archs=("lisa-resnet-18", "lisa-resnet-18-adv", "lisa-wideresnet",
           "lisa-wideresnet-adv"),
    heads=("Label", "Shape"),
    ensemble_order=("Label", "Shape"),
    near_ood="GTSRB",
    mln_dataset="lisa",
    attacks=_STANDARD + _DETECTOR_AWARE,
)

PROFILES: dict[str, Profile] = {"gtsrb": GTSRB_PROFILE, "lisa": LISA_PROFILE}

_HEAD_KEY = {"Label": "label", "Shape": "shape", "Color": "color"}


def lower_heads(logits: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Label/Shape/Color -> label/shape/color, the keys LogicOOD expects.

    Keeps the iteration order: LogicOOD averages confidences in that order, and
    float32 addition is order-sensitive.
    """
    return {_HEAD_KEY[h]: v for h, v in logits.items()}


def cell(eval_type: str, profile: Profile, arch: str, spec: AttackSpec,
         epsilon: float) -> dict[str, object]:
    """The cell-key fields every relation row starts with."""
    return {"eval_type": eval_type, "benchmark": profile.benchmark, "arch": arch,
            "attack": spec.attack, "norm": spec.norm, "epsilon": epsilon,
            "pin": spec.pin, "loss_form": spec.loss_form, "lam": spec.lam}


def load_logits(path: str, *, quiet: bool = False) -> dict | None:
    """A logits file, or None (with a `[skip]` line unless quiet) if it is absent."""
    if not os.path.exists(path):
        if not quiet:
            print(f"  [skip] missing logits: {tables.rel_source(path)}")
        return None
    return torch.load(path, map_location="cpu")


def load_features(logits_path: str) -> dict | None:
    """The features sibling of a logits file, whole, or None if absent.

    The feature name is derived from the logits file that was actually opened,
    so the two cannot disagree about the norm.
    """
    f = paths.features_path(logits_path)
    return torch.load(f, map_location="cpu") if f.exists() else None


def features_at(feats: dict | None, epsilon: float) -> torch.Tensor | None:
    """Label-head features at one epsilon, or None if genuinely absent.

    None means the Mahalanobis and MLN-OOD rows are simply missing for the
    cell: there is no fallback detector wearing the MLN-OOD label.
    """
    if feats is None or epsilon not in feats:
        return None
    return stack(feats, epsilon, "label")


def stack(data: dict, epsilon: float, key: str) -> torch.Tensor:
    """Concatenate the per-batch tensors stored for one epsilon/attribute."""
    return torch.cat([data[epsilon][key][i] for i in range(len(data[epsilon][key]))])


def epsilons(data: dict) -> list[float]:
    """The epsilons this file actually holds, ascending."""
    return sorted(float(e) for e in data if isinstance(e, (int, float)))


def head_logits(profile: Profile, data: dict, epsilon: float) -> dict[str, torch.Tensor]:
    return {h: stack(data, epsilon, _HEAD_KEY[h]) for h in profile.heads}
