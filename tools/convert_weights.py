"""Convert the whole-module checkpoints in ``data/weights/`` to safetensors.

Writes ``<head>-net.safetensors`` beside every ``<head>-net.pt`` and checks that the
reloaded network has the same state and gives bit-identical outputs on random input at
32x32 and 64x64. Existing ``.safetensors`` files are checked, not rewritten.

    python -m tools.convert_weights
"""

from __future__ import annotations

import torch

import paths
from models import load_head, save_head


def _same(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    if sa.keys() != sb.keys() or not all(torch.equal(sa[k], sb[k]) for k in sa):
        return False
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        return all(torch.equal(a(x), b(x))
                   for x in (torch.rand(8, 3, s, s, generator=g) for s in (32, 64)))


def main() -> int:
    failed = 0
    for pt in sorted(paths.WEIGHTS.rglob("*-net.pt")):
        st = pt.with_suffix(".safetensors")
        old = torch.load(pt, map_location="cpu", weights_only=False).eval()
        if not st.exists():
            save_head(old, st)
        ok = _same(old, load_head(st))
        failed += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {st.relative_to(paths.WEIGHTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
