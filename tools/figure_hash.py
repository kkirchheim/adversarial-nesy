"""Normalized content hash for generated figures.

Byte hashes are useless as a provenance oracle here: matplotlib stamps
``/CreationDate``, ``/Creator`` and ``/Producer`` into every PDF it writes, so
re-running an unchanged script yields different bytes for an identical plot.

``/MediaBox`` is stripped for a different reason. ``bbox_inches="tight"``
sizes the page by *measuring rendered text extents*, which are not bit-stable
across runs, so unchanged figures would otherwise be reported STALE.

Stripping it does **not** mask a real layout change, because a genuine change
in page size also moves the drawing and changes the content stream too, so it stays STALE with ``/MediaBox``
gone. What is dropped is only
the case where the page box jitters and nothing is drawn differently.

Stripping those fields before hashing makes "did this figure's content
change?" answerable. Used by the figure ledger (``tools/hash_figures.py``) and by the
paper's figure sync.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# Generator metadata that varies between runs without the plot changing.
_VOLATILE = (
    re.compile(rb"/(?:CreationDate|ModDate)\s*\(D:[^)]*\)"),
    re.compile(rb"/(?:Creator|Producer)\s*\([^)]*\)"),
    re.compile(rb"/ID\s*\[[^]]*\]"),
    # Page box measured from text extents under bbox_inches="tight"; jitters
    # in the low decimals between runs. See the module docstring.
    re.compile(rb"/MediaBox\s*\[[^]]*\]"),
)


def content_hash(path: str | Path) -> str:
    """SHA-1 of ``path`` with generator metadata stripped.

    Non-PDF files (the physical-attack JPEGs) are hashed as-is -- they are
    camera output, not generated, so they carry no volatile fields.
    """
    data = Path(path).read_bytes()
    if data[:5] == b"%PDF-":
        for pattern in _VOLATILE:
            data = pattern.sub(b"", data)
    return hashlib.sha1(data).hexdigest()
