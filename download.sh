#!/usr/bin/env bash
# Download the released data from Zenodo, and GTSRB from the Hugging Face Hub, into data/.
#
#   ./download.sh                    everything (about 11 GB, plus 0.3 GB for GTSRB)
#   ./download.sh signs models       only the named parts
#
# Parts: signs models logits features feature-squeezing gtsrb (see the README's Downloads section).
# gtsrb runs `python -m gtsrb.download`, so it needs the Python environment from the README.
# The archives are kept in data/downloads/, so an interrupted run resumes; delete that
# directory afterwards to free the space.
# ZENODO_DIR=/some/dir ./download.sh  unpacks archives already present in /some/dir instead.
#
# Needs curl, tar and zstd.
set -euo pipefail

RECORD=25343696
PARTS=(signs models logits features feature-squeezing gtsrb)

cd "$(dirname "$0")"
if (($#)); then PARTS=("$@"); fi
for part in "${PARTS[@]}"; do
    case "$part" in
        signs | models | logits | features | feature-squeezing | gtsrb) ;;
        *) echo "unknown part: $part (expected one of: signs models logits features feature-squeezing gtsrb)" >&2; exit 2 ;;
    esac
done
mkdir -p data/downloads

for part in "${PARTS[@]}"; do
    if [[ "$part" == gtsrb ]]; then
        python -m gtsrb.download
        continue
    fi
    name="adversarial-nesy-$part.tar.zst"
    if [[ -n "${ZENODO_DIR:-}" ]]; then
        archive="$ZENODO_DIR/$name"
    else
        archive="data/downloads/$name"
        if [[ ! -e "$archive.complete" ]]; then
            echo "downloading $name"
            curl -fL --retry 5 -C - -o "$archive" "https://zenodo.org/records/$RECORD/files/$name?download=1"
            touch "$archive.complete"
        fi
    fi
    echo "unpacking $name"
    tar --zstd -xf "$archive" -C data
done

echo "done. Next: python -m physical.restore_lisa_clean (rebuilds the 31 clean LISA signs)."
