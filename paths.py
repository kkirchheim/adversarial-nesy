"""Single source of truth for every path the experiment code reads or writes.

Three rules:

1. **Everything is anchored to this file**, never to the current working
   directory. A script that wrote ``logits/{arch}/...`` relative to CWD would
   silently create a second logits tree when launched from anywhere but
   ``code/``, instead of failing.

2. **Generated output goes under ``out/``, nowhere else.** There is one root,
   so "where did that number come from?" has one answer.

3. **Bulk data goes under ``data/``, nowhere else.** Two spellings of the same
   root (``"../data/"`` from CWD vs ``paths.DATA``) could otherwise resolve to
   different directories.

Bulk data is gitignored and not part of the repository.

The convention
--------------
A directory directly under ``data/`` is either a **dataset root** or an
**artifact directory**.

A *dataset root* is what gets passed as ``root=`` to a ``Dataset`` class, so the
names *inside* it are fixed by that class and must not be renamed:

* ``gtsrb.py`` does ``join(root, "GTSRB")``
* ``lisa.py`` sets ``base_folder = 'lisa-batches'``
* pytorch-ood's ``Textures``/``Places365``/``NINCO``/``iNaturalist`` append
  ``dtd``/``places365``/``NINCO``/``iNaturalist``

An *artifact directory* (``weights/``, ``logits/``, ``physical/``, ``logs/``) is
ours to organise.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# --- The one bulk-data root -------------------------------------------------
DATA = REPO_ROOT / "data"

# --- Dataset roots ----------------------------------------------------------
# What you pass as `root=`. The subdirectory below each is chosen by the
# Dataset class, not by us.
BENCHMARKS = DATA / "benchmarks"   # -> benchmarks/GTSRB, benchmarks/lisa-batches
OOD = DATA / "ood"                 # -> ood/dtd, ood/iNaturalist, ood/NINCO, ood/places365

# GTSRB and LISA share one dataset root.
GTSRB_ROOT = BENCHMARKS
LISA_ROOT = BENCHMARKS

# The GTSRB class names. The Kaggle release does not include them, so they ship
# with the code rather than under the dataset root.
GTSRB_LABELS = REPO_ROOT / "gtsrb" / "labels.txt"

# --- Artifact directories ---------------------------------------------------
WEIGHTS = DATA / "weights"
LOGITS = DATA / "logits"
FEATURES = DATA / "features"
PHYSICAL_DATA = DATA / "physical"   # GRAPHITE images, recaptures and results

# --- Outputs: the one generated-artifact root -------------------------------
OUT = REPO_ROOT / "out"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

# Generated LaTeX: table bodies, number macros and the example crops.
TEX = OUT / "tex"
TEX_TABLES = TEX / "tables"
TEX_EXAMPLES = TEX / "examples"


def figure_dir(name: str) -> Path:
    """Return ``out/figures/<name>/``, creating it if needed.

    ``name`` is the figure family: gtsrb, lisa, physical, combined.
    """
    d = FIGURES / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def table_dir() -> Path:
    """Return ``out/tables/``, creating it if needed."""
    TABLES.mkdir(parents=True, exist_ok=True)
    return TABLES


def supplementary_dir() -> Path:
    """Return ``out/tables/supplementary/``, creating it if needed.

    Results outside the four relations: the additional detectors (KD, Feature
    Squeezing), the knowledge-base ablation, and the compute-cost benchmark.
    Written by ``supplementary/*.py``; read by ``tools/make_tables.py``.
    """
    d = TABLES / "supplementary"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fs_clean_path(benchmark: str, arch: str, dataset: str = "") -> Path:
    """Per-sample clean Feature Squeezing scores (``data/supplementary/fs_clean/``).

    One file per (benchmark, arch, population); ``dataset`` empty = the ID test set.
    Written by ``supplementary/feature_squeezing_clean.py``, aligned with the stored
    epsilon = 0 logits of the PGD sweep (same samples, same order).
    """
    d = DATA / "supplementary" / "fs_clean" / benchmark / arch
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{dataset or 'ID'}.pt"


def fs_rerun_dir() -> Path:
    """Per-image outputs of the Feature Squeezing rerun (GTSRB, wideresnet).

    The ``*_logits.pt`` / ``*_features.pt`` / ``*_feature_squeezing.pt`` files. Read by
    ``supplementary/adv_detectors_significance.py``.
    """
    return DATA / "supplementary" / "fs_rerun_2026-12-04"


def model_subdir(arch: str) -> Path:
    """``<benchmark>/<standard|adv>/<backbone>`` for an eval arch name.

    The arch names are the identifiers the code and ``out/tables/`` use
    (``resnet-18``, ``wideresnet-adv``, ``lisa-wideresnet``, ...): a ``lisa-``
    prefix selects LISA, an ``-adv`` suffix the adversarially trained regime.
    Weights, logits and features share this layout.
    """
    if arch.startswith("lisa-"):
        bench, arch = "lisa", arch[len("lisa-"):]
    else:
        bench = "gtsrb"
    backbone, adv = (arch[: -len("-adv")], True) if arch.endswith("-adv") else (arch, False)
    return Path(bench) / ("adv" if adv else "standard") / backbone


def logits_dir(arch: str, attack: str, dataset_prefix: str = "") -> Path:
    """Return ``data/logits/<model_subdir>/<attack>/``, creating it.

    ``dataset_prefix`` is ``"lisa-"`` for LISA runs: the attack scripts take the
    bare backbone name plus a dataset flag. Their features go to the sibling
    tree, see :func:`features_path`.
    """
    d = LOGITS / model_subdir(f"{dataset_prefix}{arch}") / attack
    d.mkdir(parents=True, exist_ok=True)
    return d


def features_path(logits_path: str | Path) -> Path:
    """The features file paired with a logits file under ``data/logits/``.

    Same relative directory under ``data/features/``, ``_logits`` -> ``_features``
    in the filename. The two trees are split so the logits can be
    shipped without the features; only Mahalanobis and MLN-OOD need the
    latter.
    """
    rel = Path(logits_path).relative_to(LOGITS)
    return FEATURES / rel.parent / rel.name.replace("_logits", "_features", 1)


def train_features_path(arch: str) -> Path:
    """``data/features/<model_subdir>/train.pt``: the Mahalanobis fit population."""
    return FEATURES / model_subdir(arch) / "train.pt"


def weights_dir(benchmark: str, arch: str) -> Path:
    """Return ``data/weights/<benchmark>/<standard|adv>/<backbone>/``.

    ``arch`` is the name the attack and eval code use (``resnet-18``,
    ``wideresnet-adv``, ...); a ``-adv`` suffix selects the adversarially trained
    regime. ``benchmark`` is ``gtsrb`` or ``lisa``, case-insensitive. The
    directory holds one checkpoint per head, ``{label,shape,color}-net.safetensors``
    (no colour head for LISA), read with ``models.load_head``.
    """
    return WEIGHTS / model_subdir(("lisa-" if benchmark.lower() == "lisa" else "") + arch)


# The 64x64 physical-attack backbones, keyed by the arch names physical/ uses.
PHYSICAL_BACKBONES = {"resnet-18-64": "resnet-18", "wrn40-64": "wideresnet"}


def physical_weights_dir(arch: str) -> Path:
    """Return ``data/weights/physical/<backbone>/`` for ``resnet-18-64`` or ``wrn40-64``."""
    return WEIGHTS / "physical" / PHYSICAL_BACKBONES[arch]


def physical_features_dir(arch: str) -> Path:
    """Return ``data/features/physical/<backbone>/`` (holds ``train.pt``)."""
    return FEATURES / "physical" / PHYSICAL_BACKBONES[arch]


def physical_cache(kind: str, arch: str) -> Path:
    """Return ``data/{logits,features}/physical/<backbone>/cache.pt``.

    The physical stage's recorded model outputs, keyed by input-tensor hash --
    see ``physical/eval/common.py``. ``kind`` is ``logits`` or ``features``.
    """
    return {"logits": LOGITS, "features": FEATURES}[kind] / "physical" / PHYSICAL_BACKBONES[arch] / "cache.pt"


def physical_results() -> Path:
    """Return ``data/physical/results/``.

    The GRAPHITE generation side writes here (attack tensors, manifests,
    cropped recaptures) and ``physical/eval/`` reads from it. It is the one
    bridge between the two halves of the physical pipeline, so it has a name
    rather than being rebuilt from string parts at each end.
    """
    return PHYSICAL_DATA / "results"


def v3_photos() -> Path:
    """Return ``data/physical/results/physical_v3_photos/``: the clean + GRAPHITE recaptures."""
    return physical_results() / "physical_v3_photos"


def batch1_photos() -> Path:
    """Return ``data/physical/results/batch1_print_export/``: the other three attacks' recaptures."""
    return physical_results() / "batch1_print_export"


def raw_photos(campaign: Path) -> Path:
    """The raw camera photos of a campaign, :func:`v3_photos` or :func:`batch1_photos`."""
    return {v3_photos(): v3_photos() / "raw" / "batch-001-clean",
            batch1_photos(): batch1_photos() / "raw_photos"}[campaign]


def signs_dataset() -> Path:
    """Return ``data/adversarial-nesy-signs/``: the released dataset, as on the Hub.

    ``physical.parquet`` (the photos) and ``digital.parquet`` (the same signs before
    printing), written by ``physical/pack_dataset.py``; ``physical/restore_lisa_clean.py``
    adds ``digital_lisa_clean.parquet``. ``physical/dataset.py`` reads only these.
    """
    return DATA / "adversarial-nesy-signs"


def physical_dataset() -> Path:
    """Return ``data/physical_dataset/``: the folder build of the photo dataset.

    Built from ``physical_results()`` by ``physical/build_dataset.py`` -- one
    ``metadata.csv`` plus ``photos/`` (native-resolution crops) and
    ``photos_64/`` (the 64x64 model inputs). ``physical/pack_dataset.py`` packs it into
    :func:`signs_dataset`.
    """
    return DATA / "physical_dataset"


def digital_dataset() -> Path:
    """Return ``data/digital_dataset/``: the folder build of the digital dataset.

    The same batch-1 signs before printing, built by ``physical/build_digital_dataset.py``:
    one ``metadata.csv`` plus ``images/`` (8-bit PNG) and ``arrays/`` (the exact float32
    tensors the attacks produced, as ``.npy``).
    """
    return DATA / "digital_dataset"
