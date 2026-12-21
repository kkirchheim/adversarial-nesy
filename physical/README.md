# Physical experiments

This folder contains everything for the printed-sign experiments: generating the
attacked images, printing and photographing them, turning the photographs into datasets, and
scoring the detectors on them.

| Part | What it does |
|---|---|
| `attack/` | Generated the attacked images, the print files and the cropped photographs. It records how the data was made; you do not need to run it to reproduce the results. |
| `build_dataset.py`, `build_digital_dataset.py` | Built the two datasets, as folders, from the output of `attack/`. |
| `pack_dataset.py` | Packs the two folders into the released Parquet files. |
| `restore_lisa_clean.py` | Rebuilds the 31 clean LISA images, which are not redistributed, from the LISA download. |
| `dataset.py` | Loads the released dataset. |
| `eval/` | Scores the detectors. This is the `physical` stage of `run.py`. |

Run any module as `python -m physical.<part>.<name>` from the repository root.

## The released datasets

Both live in `data/adversarial-nesy-signs/`, as on the Hugging Face Hub, one Parquet file each
with the images embedded:

| File | Contents |
|---|---|
| `physical.parquet` | 1,015 photographs: `image` (the crop at camera resolution, PNG) and `image_64` (the 64×64 network input, PNG) |
| `digital.parquet` | 203 images, the ones that were printed: `image` (PNG) and `array` (the exact attack output, float32, shape 3×64×64) |
| `digital_lisa_clean.parquet` | the 31 clean LISA originals, which were not printed; not distributed, written by `python -m physical.restore_lisa_clean` |

Each image keeps its path from the folder build in the image's `path` field,
`<benchmark>/<attack>/<class_id>/<source>`; photographs add the shot, from `_s0` (farthest)
to `_s4` (closest).

What was printed:

| Benchmark | Signs | Versions | Photographs |
|---|---|---|---|
| GTSRB | 43, one per class | clean, GRAPHITE, Targeted Evasion, Concept Inconsistency | 43 × 4 × 5 = 860 |
| LISA | 31 | Untargeted Evasion | 31 × 5 = 155 |

All attacks were optimised against the 64×64 ResNet-18. The 64×64 WideResNet-40-2 is evaluated
on the same images to measure transfer.

Metadata columns:

| Column | Meaning |
|---|---|
| `benchmark`, `source_id` | The original image: its path in GTSRB's `Test.csv`, or its row in the LISA release |
| `class_id`, `class_name`, `shape`, `color` | The true class and its properties |
| `attack` | `clean`, `graphite`, `targeted_evasion`, `concept_inconsistency` or `untargeted_evasion` |
| `print_id` | One printed page; links photographs to their digital image |
| `shot_index`, `raw_photo_id` | Distance (0 = farthest) and the camera's file name (photographs only) |
| `target_class` … `target_color`, `pairing_type` | The class the attack aimed for, and whether it shares shape and colour with the true class (GRAPHITE and Targeted Evasion) |
| `pinned_class` | The class Concept Inconsistency keeps the prediction at |
| `clean_violation` | Which prediction already contradicted the rules on the clean LISA sign: `shape_only`, `colour_only` or `both` (Untargeted Evasion) |
| `attacked_model` | The network the attack was optimised against |
| `digital_success`, `digital_robust` | Whether the attack worked on screen (1/0), and the fraction of simulated printing and viewing conditions under which it still worked |

```python
from physical.dataset import load_photos, load_digital

photos = load_photos("concept_inconsistency")        # list of Photo, in the order taken
digital = load_digital("concept_inconsistency", "GTSRB")
x = digital[0].array()                                # torch.float32, (3, 64, 64)
```

## Evaluation

`python run.py physical` runs five steps. All of them read the released photo dataset. The
GTSRB attacks are made from the same 43 test images, and every attack is compared with the same
215 photos of the clean prints.

| Step | Writes to `out/tables/` |
|---|---|
| `eval/eval_v3_photos.py`: GRAPHITE, on screen and photographed | `physical_v3_results.csv` |
| `eval/eval_batch1_photos.py`: the three attacks from the paper, on screen and photographed | `physical_batch1_detectors.csv`, `physical_batch1_effectiveness.csv`, `physical_hard_outcomes.csv` |
| `eval/export_examples.py`: every photograph's predicted class, shape and colour | `physical_examples.csv` |
| `eval/bootstrap_compare.py`: paired bootstrap between detectors | nothing (prints) |
| `eval/compute_significance.py`: significance marks (best vs all, indistinguishable set) per table column | `physical_results_significance.csv` |

The stage does not need the network weights. Every network call goes through
`eval/common.py`, which looks the output up in `data/{logits,features}/physical/<backbone>/cache.pt`
by a hash of the exact input. If an input changes, the lookup fails with an error. To record
new outputs, place the weights in `data/weights/physical/` and run with `PHYSICAL_EXTRACT=1`.

In the result tables, Targeted Evasion is called `detection_evasion`.

## How the data was made

The steps below are a record, not something to rerun: the printed pages and photographs cannot
be recreated. They read and write `data/physical/results/` (not part of the downloads).

### GRAPHITE

GRAPHITE is an existing attack that adds small patches to a sign, optimised to survive
printing. We drew three source images per GTSRB class (129 in total, seed `20260910`) and a
random target class for each. The attack succeeded on screen for 117 of the 129.

One batch of 43 was printed, one image per class. It is chosen in code (`get_picked_samples()` in `attack/process_v3_photos.py`): one
image per class, preferring one where the attack succeeded. All 43 chosen attacks succeeded on
screen, so results on this batch are conditioned on digital success and the 117/129 rate does
not apply to them.

| Step | Script (`attack/`) | Output |
|---|---|---|
| 1. Choose the source images and targets | `select_v3_samples.py` | `physical_v3_manifest.csv` |
| 2. Attack on screen (GPU) | `generate_v3_adversarials.py --shard N --num-shards K` | `physical_v3_digital/` |
| 3. Make print pages (A3, one image each) | `generate_v3_print_pdfs.py` | `physical_v3_digital/print_pdfs/` |
| 4. Print, cut out, photograph at five distances | by hand | `physical_v3_photos/raw/batch-001-clean/` |
| 5. Group the shots, read the caption, crop | `process_v3_photos_grouped.py` (6 unreadable captions read by hand, in its `MANUAL_GROUPS`) | `physical_v3_photos/cropped_grouped/` |

### The three attacks from the paper

| Step | Script (`attack/`) | Output |
|---|---|---|
| 1. Attack on screen (GPU) | Targeted Evasion: `run_logicood_attack.py`. Untargeted Evasion: `select_lisa_evasion_samples.py`, then `run_untargeted_evasion_attack.py`. Concept Inconsistency: `graphite_concept_inconsistency.py` | one folder per attack |
| 2. Turn the results into images and a print list | `export_logicood_examples.py --arm-dir <folder>` | `<folder>/images/`, `<folder>/manifest.csv` |
| 3. Make print pages | `generate_v3_print_pdfs.py` | 125 A3 pages |
| 4. Print, cut out, photograph | by hand | `batch1_print_export/raw/` |
| 5. Record what was printed | `build_batch1_manifest.py` | `batch1_print_export/manifest.csv` |
| 6. Group, read the caption, crop | `process_batch1_print_export_photos.py` (10 unreadable captions read by hand, in its `MANUAL_GROUPS`) | `batch1_print_export/cropped_grouped/` |

39 LISA signs were printed for Untargeted Evasion; 31 of them were photographed.
Targeted Evasion and Concept Inconsistency attack the same GTSRB images, so a print is
identified by attack and image together, never by image alone.

### Building the datasets (both chains)

| Step | Script | Output |
|---|---|---|
| Re-crop 20 photos whose automatic crop was wrong, by matching the printed image | `attack/recrop_flagged.py` (uses `attack/locate_print.py`) | crops replaced in place; originals kept in `cropped_grouped_superseded/` |
| Find each crop's position in its photo, checked by regenerating the 64×64 input exactly | `attack/record_crop_boxes.py` | `crop_boxes.csv` per campaign |
| Build the photo dataset (crops cut again from the photos, losslessly) | `python -m physical.build_dataset` | `data/physical_dataset/` |
| Build the digital dataset | `python -m physical.build_digital_dataset` | `data/digital_dataset/` |
| Pack both into the release | `python -m physical.pack_dataset` | `data/adversarial-nesy-signs/` |

### Shared code in `attack/`

| File | Contents |
|---|---|
| `graphite_hpo_v2.py` | `FIXED`, the attack settings every run uses, and the v3 winning `MIN_TR`/`STEP_SIZE`/`MASK_MODE`/`MASK_SIZE`. Import them; do not copy the values. |
| `GRAPHITE_whitebox_attack_single_image.py` | Patch mask and blur helpers; the stock label net's loader and ART classifier |
| `graphite_logicood.py`, `graphite_untargeted_evasion.py`, `graphite_concept_inconsistency.py` | GRAPHITE extended with each new attack's objective; `graphite_logicood.py` also holds the held-out robustness views |
| `run_logicood_attack.py` | Besides the Targeted Evasion driver, the harness all three new-attack drivers share: flags, setup, attack loop |
| `_fast_tf.py` | A faster, batched version of GRAPHITE's simulated printing transformations |
| `process_v3_photos.py` | Sign detection, caption OCR, cropping and the selection of the 43 printed signs used by the cropping scripts; `slugify` |

### Environments and pitfalls

- Steps that run GRAPHITE need `adversarial-robustness-toolbox==1.20.1` and a GPU. The
  caption-reading steps need OpenCV and Tesseract; keep those in their own conda env, as
  installing Tesseract into the main env can replace its Python.
- On machines with mixed GPUs, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` (or select GPUs by UUID):
  CUDA's default order does not match `nvidia-smi`.
- Join sharded attack output on `source_dataset_index`, not `manifest_row`: every shard numbers
  its rows from 0.
- `generate_v3_adversarials.py` writes to the folder the evaluated images already live in; give
  a new run its own output folder.
