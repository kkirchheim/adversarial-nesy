"""Stage every upload of the artifact release.

    python -m tools.prepare_release [--out DIR] [--only TARGET ...] [--final]

Builds, under ``--out`` (default ``data/release/``), one directory per target:

| Target | Contents | Upload to |
|---|---|---|
| ``github`` | the committed tree at HEAD, without ``experiments/``, ``publish/`` and ``CLAUDE.md`` files | a new repository, as its single commit |
| ``hf-signs`` | ``publish/signs.md`` as ``README.md`` and the two Parquet files | ``kkirchheim/adversarial-nesy-signs`` (dataset) |
| ``hf-models`` | ``publish/models.md`` as ``README.md``, ``out/architecture.png`` (as ``docs/architecture.png``) and the 22 safetensors checkpoints | ``kkirchheim/adversarial-nesy-models`` |
| ``zenodo`` | one archive per component | the Zenodo record |

The Zenodo archives are built from the other targets and from ``data/``. Archives are
deterministic: members sorted, owner 0, mtime of the HEAD commit, gzip without a timestamp,
so a rebuild from the same commit and data gives the same bytes. ``--final`` refuses to
finish while a staged text file still holds a placeholder (``TBD``, ``<!-- owner``).

Each target is rebuilt from scratch; the release must be committed first.
"""

from __future__ import annotations

import argparse
import gzip
import io
import shutil
import subprocess
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path

import paths

TARGETS = ("github", "hf-signs", "hf-models", "zenodo")
EXCLUDE_DIRS = ("experiments", "publish")
EXCLUDE_NAMES = ("CLAUDE.md",)
PLACEHOLDERS = ("TBD", "<!-- owner")
N_CHECKPOINTS = 22
SIGNS_FILES = ("physical.parquet", "digital.parquet")
ZENODO_BULK = {  # archive -> directory under data/, unpacked under the same name
    "adversarial-nesy-logits.tar.zst": "logits",
    "adversarial-nesy-features.tar.zst": "features",
    "adversarial-nesy-feature-squeezing.tar.zst": "supplementary",
}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(paths.REPO_ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _files(root: Path) -> Iterator[Path]:
    """Every file under `root`, sorted, as paths relative to it."""
    return iter(sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file()))


#: Rewrites a file's bytes for the archive, or None to ship it unchanged.
Rewrite = Callable[[Path, Path], "bytes | None"]


def _tar(root: Path, prefix: str, fileobj, mtime: int, rewrite: Rewrite | None = None,
         suffix: str | None = None) -> None:
    """Write `root`'s files under `prefix/` to `fileobj` as a reproducible tar stream.

    With `suffix`, only files with that suffix are included.
    """
    with tarfile.open(fileobj=fileobj, mode="w|", format=tarfile.GNU_FORMAT) as tar:
        for rel in _files(root):
            if suffix is not None and rel.suffix != suffix:
                continue
            src = root / rel
            data = rewrite(rel, src) if rewrite else None
            info = tarfile.TarInfo(f"{prefix}/{rel.as_posix()}")
            info.size = len(data) if data is not None else src.stat().st_size
            info.mtime = mtime
            info.mode = 0o755 if src.stat().st_mode & 0o111 else 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if data is not None:
                tar.addfile(info, io.BytesIO(data))
            else:
                with open(src, "rb") as f:
                    tar.addfile(info, f)


def _label_features_only(rel: Path, src: Path) -> bytes | None:
    """An attacked-features file reduced to the label network's features.

    The detectors that use features (Mahalanobis, MLN-OOD, KD) read only the label
    network's; the shape and colour features would triple the archive.
    """
    if rel.parts[0] not in ("gtsrb", "lisa") or "_features" not in rel.name:
        return None
    import torch

    data = torch.load(src, map_location="cpu", weights_only=False)
    out = {}
    for eps, heads in data.items():
        if not isinstance(eps, (int, float)) or not isinstance(heads, dict) \
                or "label" not in heads or not set(heads) <= {"label", "shape", "color"}:
            raise SystemExit(f"[prepare_release] unexpected features layout in {rel}: {eps!r}")
        out[eps] = {"label": heads["label"]}
    buf = io.BytesIO()
    torch.save(out, buf)
    return buf.getvalue()


def _archive(root: Path, prefix: str, dest: Path, mtime: int, rewrite: Rewrite | None = None,
             suffix: str | None = None) -> None:
    tmp = dest.with_name(dest.name + ".part")
    if dest.name.endswith(".tar.gz"):
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            _tar(root, prefix, gz, mtime, rewrite, suffix)
    elif dest.name.endswith(".tar.zst"):
        # zstd's multithreaded output does not depend on the number of threads.
        with open(tmp, "wb") as out:
            z = subprocess.Popen(["zstd", "-q", "-3", "-T0", "-c"], stdin=subprocess.PIPE, stdout=out)
            _tar(root, prefix, z.stdin, mtime, rewrite, suffix)
            z.stdin.close()
            if z.wait():
                raise SystemExit(f"[prepare_release] zstd failed on {dest.name}")
    else:
        raise ValueError(dest.name)
    tmp.rename(dest)


def _fresh(d: Path) -> Path:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def build_github(out: Path) -> None:
    dest = _fresh(out / "github")
    tree = subprocess.run(["git", "-C", str(paths.REPO_ROOT), "archive", "--format=tar", "HEAD"],
                          check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tree)) as tar:
        keep = [m for m in tar.getmembers()
                if m.name.split("/")[0] not in EXCLUDE_DIRS
                and Path(m.name).name not in EXCLUDE_NAMES]
        tar.extractall(dest, members=keep, filter="data")
    print(f"  github     {sum(1 for _ in _files(dest))} files")


def _card(name: str, dest: Path, image: str | None = None) -> None:
    """The card as README.md, with the image it embeds, if any, at the same relative path."""
    shutil.copyfile(paths.REPO_ROOT / "publish" / name, dest / "README.md")
    if image is not None:
        (dest / "docs").mkdir()
        shutil.copyfile(paths.REPO_ROOT / "out" / image, dest / "docs" / image)


def build_hf_signs(out: Path) -> None:
    dest = _fresh(out / "hf-signs")
    _card("signs.md", dest)
    for name in SIGNS_FILES:
        shutil.copyfile(paths.signs_dataset() / name, dest / name)
    print(f"  hf-signs   {', '.join(SIGNS_FILES)}")


def build_hf_models(out: Path) -> None:
    dest = _fresh(out / "hf-models")
    _card("models.md", dest, "architecture.png")
    ckpts = sorted(paths.WEIGHTS.rglob("*-net.safetensors"))
    if len(ckpts) != N_CHECKPOINTS:
        raise SystemExit(f"[prepare_release] expected {N_CHECKPOINTS} checkpoints, found {len(ckpts)}")
    for src in ckpts:
        rel = src.relative_to(paths.WEIGHTS)
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / rel)
    print(f"  hf-models  {len(ckpts)} checkpoints")


def build_zenodo(out: Path, mtime: int) -> None:
    for t in ("github", "hf-signs", "hf-models"):
        if not (out / t).is_dir():
            raise SystemExit(f"[prepare_release] zenodo is built from {t}/; stage it first")
    dest = _fresh(out / "zenodo")
    jobs = [("adversarial-nesy.tar.gz", out / "github", "adversarial-nesy", None, None),
            ("adversarial-nesy-signs.tar.zst", out / "hf-signs", "adversarial-nesy-signs", None, None),
            ("adversarial-nesy-models.tar.zst", out / "hf-models", "weights", None, None)]
    # Under data/, only the .pt files are data; anything else there is a leftover.
    jobs += [(name, paths.DATA / d, d, _label_features_only if d == "features" else None, ".pt")
             for name, d in ZENODO_BULK.items()]
    for name, root, prefix, rewrite, suffix in jobs:
        _archive(root, prefix, dest / name, mtime, rewrite, suffix)
        print(f"  zenodo     {name}  {(dest / name).stat().st_size / 1e9:.2f} GB", flush=True)


def placeholders(out: Path) -> list[str]:
    """`path: marker` for every staged text file that still holds a placeholder."""
    found = []
    for t in ("github", "hf-signs", "hf-models"):
        root = out / t
        if not root.is_dir():
            continue
        for rel in _files(root):
            if rel.suffix not in (".md", ".cff"):
                continue
            text = (root / rel).read_text(errors="replace")
            found += [f"{t}/{rel}: {m}" for m in PLACEHOLDERS if m in text]
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.prepare_release")
    ap.add_argument("--out", type=Path, default=paths.DATA / "release")
    ap.add_argument("--only", nargs="+", choices=TARGETS, default=list(TARGETS))
    ap.add_argument("--final", action="store_true", help="fail while any placeholder remains")
    args = ap.parse_args(argv)

    if _git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("[prepare_release] uncommitted changes: the release is built from HEAD")
    mtime = int(_git("log", "-1", "--format=%ct"))
    print(f"[prepare_release] HEAD {_git('rev-parse', '--short', 'HEAD')} -> {args.out}")
    builders = {"github": build_github, "hf-signs": build_hf_signs, "hf-models": build_hf_models}
    for t in TARGETS:
        if t in args.only:
            builders[t](args.out) if t != "zenodo" else build_zenodo(args.out, mtime)

    left = placeholders(args.out)
    for line in left:
        print(f"  placeholder  {line}")
    if left and args.final:
        print(f"[prepare_release] {len(left)} placeholder(s) left; not final")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
