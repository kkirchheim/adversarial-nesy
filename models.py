"""Save and load the classifier heads as safetensors.

Each head (``label``, ``shape``, ``color``) is one network in one file,
``<head>-net.safetensors``, holding its ``state_dict`` and, as metadata, the architecture
(``arch``) and the number of classes. :func:`load_head` rebuilds the architecture from that
metadata, so loading runs no pickled code.

    from models import load_head
    net = load_head(paths.weights_dir("gtsrb", "wideresnet") / "label-net.safetensors")
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, safe_open, save_file


def _resnet18(num_classes: int) -> nn.Module:
    from torchvision.models import resnet18
    return resnet18(num_classes=num_classes)


def _wideresnet(num_classes: int) -> nn.Module:
    from pytorch_ood.model.wrn import WideResNet
    return WideResNet(num_classes=num_classes, depth=40, widen_factor=2)


def _wrn40_2(num_classes: int) -> nn.Module:
    from wrn40 import WRN40_2
    return WRN40_2(num_classes=num_classes)


#: Architecture name -> constructor. ``wideresnet`` is the stock pytorch_ood WRN-40-2, which
#: expects normalized input; ``wrn40_2`` (``wrn40.WRN40_2``) takes raw [0, 1] input.
ARCHS: dict[str, Callable[[int], nn.Module]] = {
    "resnet18": _resnet18,
    "wideresnet": _wideresnet,
    "wrn40_2": _wrn40_2,
}

HEADS = ("label", "shape", "color")


def arch_of(model: nn.Module) -> str:
    """The :data:`ARCHS` name of a model instance."""
    from pytorch_ood.model.wrn import WideResNet
    from torchvision.models import ResNet

    from wrn40 import WRN40_2

    for cls, name in ((WRN40_2, "wrn40_2"), (WideResNet, "wideresnet"), (ResNet, "resnet18")):
        if type(model) is cls:
            return name
    raise TypeError(f"no saved architecture for {type(model).__module__}.{type(model).__name__}")


def save_head(model: nn.Module, path: Path) -> None:
    """Write `model` to `path` (``.safetensors``); refuses to overwrite."""
    if path.exists():
        raise FileExistsError(f"refusing to overwrite an existing checkpoint: {path}")
    arch = arch_of(model)
    num_classes = model.fc.out_features
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # The class alone does not pin the layout (torchvision builds every ResNet depth as
    # `ResNet`), so check that load_head would rebuild exactly these tensors.
    ref = ARCHS[arch](num_classes).state_dict()
    if {k: v.shape for k, v in ref.items()} != {k: v.shape for k, v in state.items()}:
        raise TypeError(f"{type(model).__name__} does not have the {arch!r} layout")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path), metadata={"arch": arch, "num_classes": str(num_classes)})


def load_head(path: Path | str, device: str | torch.device = "cpu") -> nn.Module:
    """The network stored at `path`, in eval mode, on `device`."""
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("arch") not in ARCHS:
        raise ValueError(f"{path}: unknown or missing arch {meta.get('arch')!r}")
    model = ARCHS[meta["arch"]](int(meta["num_classes"]))
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().to(device)
