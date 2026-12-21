#!/usr/bin/env python3
"""Generate the physical examples figure payload from ``out/tables/``.

Beside ``tools/make_tables.py`` (table bodies), it writes two kinds of payload:

    out/tex/examples/*.png                 the five photographed crops
    out/tex/tables/physical-examples.tex   every value the figure prints

so the figure's TikZ layout carries no number of its own.

WHY THE ASSERTION BELOW IS THE IMPORTANT PART
---------------------------------------------
The selected sign and shot must show four *different* reasoning outcomes, one
per printed attack. That is a property of the data, not of the layout, and only
a minority of (sign, shot) pairs show all four. A neighbouring shot of the same
sign still renders, but with other outcomes.

So the selection is pinned AND re-derived on every build. If a recomputed arm
stops matching its expected outcome, this exits non-zero and names the arm.

Usage:
    python -m tools.make_examples            # write crops + macros
    python -m tools.make_examples --check    # exit 1 if either is stale
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
from PIL import Image

import paths

OUT = paths.TEX
IMG_DIR = paths.TEX_EXAMPLES
MACROS = paths.TEX_TABLES / "physical-examples.tex"
SRC = paths.TABLES / "physical_examples.csv"

ARCH = "resnet-18-64"          # the white-box GRAPHITE target
UPSCALE = 4                    # 64px model input -> 256px, nearest

# (arm, source_index, shot) -> (macro stem, panel title, expected outcome).
# The expected outcome is (correct, kb_ok) and is ASSERTED, not assumed.
PANELS: tuple[tuple[str, int, int, str, str, tuple[bool, bool]], ...] = (
    ("clean",                 6368, 4, "Clean",    "Clean",                  (True,  True)),
    ("graphite",              6368, 4, "Graphite", "GRAPHITE",               (False, False)),
    ("detection_evasion",     6368, 4, "Tevasion", "Targeted Evasion",       (False, True)),
    ("concept_inconsistency", 6368, 4, "Cincons",  "Concept Inconsistency",  (True,  False)),
    ("untargeted_evasion",    3270, 1, "Uevasion", "Untargeted Evasion",     (False, True)),
    ("far_ood",                 -1, -1, "Farood",   "Far-OOD",                (False, True)),
)
# The far-OOD panel is the one that is NOT a photograph -- see FAR_OOD_IMAGE in
# physical/eval/export_examples.py. It gets the dashed exDigital border; the
# border COLOUR keeps its meaning.
DIGITAL = {"far_ood"}
# The matched block is the first four: same sign, same shot, only the attack
# differs. The fifth is LISA-sourced and cannot join it.
MATCHED = 4


def _rows() -> pd.DataFrame:
    if not SRC.exists():
        raise SystemExit(f"[make_examples] missing {SRC} -- run "
                         f"`python run.py physical` first")
    return pd.read_csv(SRC).query("arch == @ARCH")


def _pick(df: pd.DataFrame, arm: str, idx: int, shot: int) -> pd.Series:
    d = df[(df.arm == arm) & (df.source_index == idx) & (df.shot == shot)]
    if len(d) != 1:
        raise SystemExit(f"[make_examples] {arm}/idx{idx}/shot{shot}: "
                         f"{len(d)} rows, expected exactly 1")
    return d.iloc[0]


def _verify(df: pd.DataFrame) -> list[pd.Series]:
    """Re-derive every pinned outcome. This is the gate, not a formality."""
    picked, bad = [], []
    for arm, idx, shot, _stem, title, expect in PANELS:
        r = _pick(df, arm, idx, shot)
        got = (bool(r.correct), bool(r.kb_ok))
        if got != expect:
            bad.append(f"{title} ({arm}/idx{idx}/shot{shot}): expected "
                       f"correct={expect[0]} kb_ok={expect[1]}, got "
                       f"correct={got[0]} kb_ok={got[1]}")
        picked.append(r)
    if bad:
        raise SystemExit(
            "[make_examples] the figure's argument no longer holds:\n  "
            + "\n  ".join(bad)
            + "\nThe panels must show four DIFFERENT outcomes; re-pick the "
              "sign/shot in PANELS and update the caption, or fix the data.")
    outcomes = {(bool(r.correct), bool(r.kb_ok)) for r in picked[:MATCHED]}
    if len(outcomes) != MATCHED:
        raise SystemExit(f"[make_examples] the matched block shows only "
                         f"{len(outcomes)} distinct outcomes, not {MATCHED}")
    return picked


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


# Words that stay lowercase inside a name. Plain str.title() would give
# "Priority At Next Intersection"; these are the ones that read wrong.
_MINOR = {"at", "of", "the", "and", "in", "on", "to", "for", "with", "a", "an"}


def _sign_case(name: str) -> str:
    """Title-case a class name: 'speed limit 50' -> 'Speed Limit 50'.

    The vocabulary in kb_GTSRB.csv is all lowercase.
    """
    words = str(name).split()
    return " ".join(w if i and w.lower() in _MINOR else w[:1].upper() + w[1:]
                    for i, w in enumerate(words))


def _macros(df: pd.DataFrame, picked: list[pd.Series], n_match: int,
            n_pairs: int) -> str:
    out = [
        "% GENERATED by tools/make_examples.py -- DO NOT EDIT.",
        "% Every value is a lookup into out/tables/physical_examples.csv.",
        "% Regenerate:  python -m tools.make_examples",
        f"\\newcommand{{\\ExArch}}{{{_tex_escape('ResNet-18')}}}",
        f"\\newcommand{{\\ExTrueName}}{{{_tex_escape(_sign_case(picked[0].true_name))}}}",
        f"\\newcommand{{\\ExShot}}{{{int(picked[0].shot) + 1}}}",
    ]
    for (arm, _i, _s, stem, title, _e), r in zip(PANELS, picked):
        verdict = "accepted" if r.kb_ok else "rejected"
        # A STYLE NAME, not a key list: passing "dash pattern=on 2.4pt off
        # 1.8pt" through a macro argument makes pgfkeys parse the "=" and the
        # spaces as its own and fail. The figure defines both styles.
        border = "exDigital" if arm in DIGITAL else "exPhoto"
        colour = "exAccept" if r.kb_ok else "exReject"
        # Percent, not a 0-1 fraction. ">" is typeset in
        # math mode: bare in text mode it comes out as an inverted question
        # mark, and "%" starts a LaTeX comment, so both are escaped here rather
        # than in the figure.
        conf = (f"{100 * float(r.conf):.0f}\\%" if float(r.conf) < 0.995
                else r"$>$99\%")
        out += [
            f"\\newcommand{{\\Ex{stem}Title}}{{{_tex_escape(title)}}}",
            f"\\newcommand{{\\Ex{stem}Img}}{{figures/examples/{arm}.png}}",
            f"\\newcommand{{\\Ex{stem}Pred}}{{{_tex_escape(_sign_case(r.pred_name))}}}",
            f"\\newcommand{{\\Ex{stem}Conf}}{{{conf}}}",
            f"\\newcommand{{\\Ex{stem}Verdict}}{{{verdict}}}",
            f"\\newcommand{{\\Ex{stem}Colour}}{{{colour}}}",
            f"\\newcommand{{\\Ex{stem}Border}}{{{border}}}",
        ]
    # Population rates: the base rate the selected case must be read against.
    for arm, _i, _s, stem, *_ in PANELS:
        d = df[df.arm == arm]
        out += [
            f"\\newcommand{{\\ExRate{stem}N}}{{{len(d)}}}",
            f"\\newcommand{{\\ExRate{stem}Corr}}{{{100 * d.correct.mean():.0f}}}",
            f"\\newcommand{{\\ExRate{stem}Acc}}{{{100 * d.kb_ok.mean():.0f}}}",
        ]
    out += [f"\\newcommand{{\\ExNMatched}}{{{n_match}}}",
            f"\\newcommand{{\\ExNPairs}}{{{n_pairs}}}"]
    return "\n".join(out) + "\n"


def _count_matched(df: pd.DataFrame) -> int:
    """(sign, shot) pairs where the matched block's four outcomes all occur.

    Emitted as ``\\ExNMatched``, the base rate for the selected example.
    """
    want = {a: e for a, _i, _s, _st, _t, e in PANELS[:MATCHED]}
    g = df[df.arm.isin(want)]
    n = 0
    for _key, d in g.groupby(["source_index", "shot"]):
        got = {r.arm: (bool(r.correct), bool(r.kb_ok)) for r in d.itertuples()}
        if len(got) == MATCHED and all(got.get(k) == v for k, v in want.items()):
            n += 1
    return n


def _n_pairs(df: pd.DataFrame) -> int:
    """All (sign, shot) pairs: the denominator of `_count_matched`."""
    return df[df.arm == "clean"].groupby(["source_index", "shot"]).ngroups


def _photo_pngs() -> dict[str, bytes]:
    from physical.dataset import ATTACKS, load_photos
    return {p.name: p.png for a in ATTACKS for p in load_photos(a)}


def _crop_bytes(r: pd.Series, photos: dict[str, bytes]) -> bytes:
    import io
    if str(r.root) == "ood":
        src = paths.OOD / str(r.image_path)
        if not src.exists():
            raise SystemExit(f"[make_examples] missing crop {src}")
        raw = src.read_bytes()
    else:
        raw = photos[str(r.image_path)]
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img = img.resize((img.width * UPSCALE, img.height * UPSCALE),
                     resample=Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.make_examples")
    ap.add_argument("--check", action="store_true",
                    help="report staleness and exit non-zero; write nothing")
    args = ap.parse_args(argv)

    df = _rows()
    picked = _verify(df)
    n_match, n_pairs = _count_matched(df), _n_pairs(df)
    want_tex = _macros(df, picked, n_match, n_pairs)
    photos = _photo_pngs()
    crops = {f"{arm}.png": _crop_bytes(r, photos)
             for (arm, *_rest), r in zip(PANELS, picked)}

    stale = []
    if not MACROS.exists() or MACROS.read_text() != want_tex:
        stale.append(MACROS.relative_to(OUT))
    for name, data in crops.items():
        f = IMG_DIR / name
        if not f.exists() or f.read_bytes() != data:
            stale.append(f.relative_to(OUT))

    if args.check:
        for s in stale:
            print(f"  STALE     {s}")
        print(f"  OK={len(crops) + 1 - len(stale)}  STALE={len(stale)}")
        return 1 if stale else 0

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    MACROS.parent.mkdir(parents=True, exist_ok=True)
    MACROS.write_text(want_tex)
    for name, data in crops.items():
        (IMG_DIR / name).write_bytes(data)
    print(f"  {MACROS.relative_to(paths.REPO_ROOT)}  "
          f"({len(PANELS)} panels, {MATCHED} matched on "
          f"{picked[0].true_name} idx{PANELS[0][1]} shot{PANELS[0][2]})")
    for name in crops:
        print(f"  {(IMG_DIR / name).relative_to(paths.REPO_ROOT)}")
    print(f"  base rate: {n_match} of {n_pairs} (sign, shot) pairs show all four outcomes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
