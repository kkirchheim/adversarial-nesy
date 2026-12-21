"""WideResNet-40-2 factory for the traffic-sign sub-models.

``models.load_head`` rebuilds it from a checkpoint's ``arch`` metadata (``wrn40_2``).

Two things the stock ``pytorch_ood`` WideResNet gets wrong for this project, both of which
fail **silently** rather than raising:

1. ``forward`` ends in a hardcoded ``F.avg_pool2d(out, 8)`` followed by
   ``out.view(-1, self.nChannels)``. At 32 px the spatial map is 8x8, so the pool collapses
   it to 1x1 and the view is correct. At 64 px the map is 16x16, the pool leaves 2x2, and
   the view **reinterprets it as 4x the batch**: a ``(8, 3, 64, 64)`` input returns
   ``(32, 43)`` with no exception. Replaced with adaptive pooling, which is correct at both.

2. The ImageNet-32 checkpoint was trained under ``Normalize(mean=.5, std=.5)``, but every
   other model in this project -- and GRAPHITE/ART, which optimise in pixel space -- takes
   raw [0, 1]. The normalization is therefore folded into the module as its first operation
   so the **input contract stays [0, 1]**. It must not go in the dataloader: an attack that
   perturbs a [0,1] tensor would then be feeding the network the wrong thing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_ood.model.wrn import WideResNet

#: The ``pytorch_ood`` model zoo key for the ImageNet-32 pretrained WRN-40-2.
IMAGENET32_KEY = "wrn-40-2/imagenet32/crossentropy"

#: The normalization the ImageNet-32 checkpoint was trained under, i.e. what
#: ``load_transform(IMAGENET32_KEY)`` appends. Folded into the model, not the data.
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)


class WRN40_2(WideResNet):
    """WRN-40-2 that takes raw [0, 1] input and works at any input resolution.

    ``forward`` normalizes, then runs the stock blocks, then pools adaptively.
    """

    def __init__(self, num_classes: int, depth: int = 40, widen_factor: int = 2, **kwargs):
        super().__init__(num_classes=num_classes, depth=depth, widen_factor=widen_factor, **kwargs)
        # Buffers, not parameters: they move with .to(device) and survive the pickle,
        # but never receive gradient and are not touched by the optimiser.
        self.register_buffer("norm_mean", torch.tensor(NORM_MEAN).view(1, 3, 1, 1))
        self.register_buffer("norm_std", torch.tensor(NORM_STD).view(1, 3, 1, 1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """The folded-in first layer. Input [0, 1] -> what the backbone expects."""
        return (x - self.norm_mean) / self.norm_std

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.normalize(x))
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        # Adaptive, not avg_pool2d(8): correct at 32 px, 64 px and anything else.
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self._trunk(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self._trunk(x)


def make_wrn40_2(num_classes: int, pretrained: bool = True) -> WRN40_2:
    """Build a WRN-40-2 with an ImageNet-32 initialised trunk and a fresh head.

    Loads the pretrained trunk, then replaces ``fc`` with a freshly initialised head
    for ``num_classes``.
    """
    model = WRN40_2(num_classes=1000)
    if pretrained:
        # Imported lazily: this is the only place in the module that needs it, and
        # older pytorch_ood installs lack `load_model` entirely. A top-level import
        # would break unpickling an already-trained checkpoint -- which needs only
        # the WRN40_2 class definition, never this function -- on such installs.
        from pytorch_ood.model import load_model

        src = load_model(IMAGENET32_KEY)
        missing, unexpected = model.load_state_dict(src.state_dict(), strict=False)
        # The two normalization buffers are ours, so they are legitimately "missing"
        # from the source; anything else missing means the trunk did not transfer.
        unexpected_real = [k for k in unexpected]
        missing_real = [k for k in missing if k not in ("norm_mean", "norm_std")]
        if missing_real or unexpected_real:
            raise RuntimeError(
                f"ImageNet-32 trunk did not transfer cleanly: "
                f"missing={missing_real} unexpected={unexpected_real}"
            )
    model.fc = nn.Linear(model.nChannels, num_classes)
    return model
