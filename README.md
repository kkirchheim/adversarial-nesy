<div align="center">

# Reasoning as Defense and Attack Surface:<br>Neuro-Symbolic OOD Detection for Traffic Signs

**Konstantin Kirchheim &nbsp;·&nbsp; Taneeshk Patel &nbsp;·&nbsp; Frank Ortmeier**

Otto-von-Guericke University Magdeburg

[![IEEE SaTML 2027](https://img.shields.io/badge/IEEE%20SaTML-2027-1f6feb.svg)](https://satml.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25343695.svg)](https://doi.org/10.5281/zenodo.25343695)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-adversarial--nesy--signs-ffd21e.svg)][hf-signs]
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-adversarial--nesy--models-ffd21e.svg)][hf-models]
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![pytorch-ood](https://img.shields.io/badge/built%20with-pytorch--ood-orange.svg)](https://github.com/kkirchheim/pytorch-ood)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="out/architecture.png" alt="Three networks predict a sign's shape, colour and class; a knowledge base checks whether the predictions agree. Shown on a printed, attacked stop sign read as Speed Limit 50, octagon, red." width="100%">

</div>

## What is this?

A stop sign is always a red octagon, and a speed limit sign is always a red circle.
Neuro-symbolic detectors use this: separate networks predict a sign's class, shape and colour,
and hand-written rules check whether the three predictions agree. **Logic-OOD** rejects any
input that breaks a rule. **MLN-OOD** gives each rule a weight, fitted to how often the
networks break it on validation data, and combines the violations into a score.

These detectors were built to catch out-of-distribution inputs. We ask whether they also catch
adversarial attacks, on two traffic sign benchmarks, under existing attacks and three new
attacks designed against the rules, both on screen and with signs printed and photographed.
The rules help when an attack makes the predictions contradict each other, which established
attacks often do. An attacker who knows the rules can avoid this, or turn the check against a
correctly classified sign.

## Setup

You need conda and a LaTeX installation (the figures use LaTeX for their text). Run every
command from the repository root.

```bash
conda env create -f environment.yml
conda activate adv-nesy
```

## Downloads

| Download | Contents | Size | Needed for |
|---|---|---|---|
| [`kkirchheim/adversarial-nesy-signs`][hf-signs] [![Hub][hf-badge]][hf-signs], `adversarial-nesy-signs.tar.zst` [![Zenodo][zenodo-badge]][zenodo] | The printed-sign dataset: 1,015 photographs and the 203 digital images that were printed | 0.6 GB | the physical results |
| [`kkirchheim/adversarial-nesy-models`][hf-models] [![Hub][hf-badge]][hf-models], `adversarial-nesy-models.tar.zst` [![Zenodo][zenodo-badge]][zenodo] | All trained networks, as safetensors | 0.5 GB | the knowledge-base ablation, and running new attacks |
| `adversarial-nesy-logits.tar.zst` [![Zenodo][zenodo-badge]][zenodo] | The model outputs on every clean and attacked image | 2 GB | all tables |
| `adversarial-nesy-features.tar.zst` [![Zenodo][zenodo-badge]][zenodo] | The class networks' internal features for the same images | 7 GB | the Mahalanobis and MLN-OOD scores |
| `adversarial-nesy-feature-squeezing.tar.zst` [![Zenodo][zenodo-badge]][zenodo] | Per-sample Feature Squeezing scores on the clean test sets and on four attacks | 0.5 GB | the significance tests of Feature Squeezing |

`download.sh` fetches everything from Zenodo, and GTSRB from the Hub, into `data/`; name parts
to fetch only those, e.g. `./download.sh signs models`. It needs `curl`, `tar` and `zstd`.
The 31 clean LISA signs are not redistributed; the second command rebuilds them from the LISA
download.

```bash
./download.sh
python -m physical.restore_lisa_clean
```

The dataset and the networks can also come from the Hub:

```bash
hf download kkirchheim/adversarial-nesy-signs  --repo-type dataset --local-dir data/adversarial-nesy-signs
hf download kkirchheim/adversarial-nesy-models --local-dir data/weights
```

GTSRB is not part of our release. `download.sh` fetches it (part `gtsrb`, 0.3 GB) from
[`bazyl/GTSRB`](https://huggingface.co/datasets/bazyl/GTSRB), a copy of the
[Kaggle release](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
with identical CSVs and images; unpacking the Kaggle archive into `data/benchmarks/GTSRB/`
works as well. LISA downloads itself on first use, and `pytorch-ood` downloads the non-sign
image sets into `data/ood/`: new attacks need them, and `run.py physical` fetches iNaturalist
(4 GB) for one example image.

## How the code fits together

| Stage | Reads | Command | Writes |
|---|---|---|---|
| Train (GPU) | GTSRB, LISA | `python -m gtsrb.train`, `python -m lisa.train` | `data/weights/` |
| Attack (GPU) | `data/weights/` | `./run_attacks.sh` | `data/logits/`, `data/features/` |
| Score (CPU) | `data/logits/`, `data/features/` | `python run.py tables` | `out/tables/**/*.csv` |
| Draw figures | `out/tables/` | `python run.py figures` | `out/figures/*.pdf` |
| Write LaTeX tables | `out/tables/` | `python -m tools.make_tables` | `out/tex/tables/*.tex` |

The detector scores are computed in `eval_core/detectors.py` (MSP, Energy, GEN, Ensemble,
Logic-OOD, Mahalanobis, MLN-OOD) and `supplementary/` (KD, Feature Squeezing).

## Reproducing the results

With the [downloads](#downloads) in place:

| Command | What it does | Needs | Time |
|---|---|---|---|
| `python run.py physical` | Scores the printed-sign photographs and their digital originals | the printed-sign dataset, logits, features, GTSRB, LISA | about a minute |
| `python run.py tables` | Computes every result table from the stored model outputs | logits, features, weights, Feature Squeezing scores, GTSRB, LISA | about an hour, CPU only |
| `python run.py figures` | Draws every figure from the result tables | nothing beyond this repository | a few minutes |
| `python -m tools.make_tables` | Writes the LaTeX tables | the result tables | seconds |

`python run.py all` runs the first three in order; `--dry-run` lists the steps. Outputs
overwrite ours in `out/`, so `git diff out/` shows any difference. Some detection scores can
differ from ours around 1e-11 with a different number of CPU threads (ours used 8).

## Reproducing from scratch

These steps rebuild the weights, logits and features from GTSRB and LISA, and need a GPU. Only
the photographs of the printed signs cannot be remade; they come from the printed-sign dataset.

<details>
<summary><strong>1. Train the networks</strong></summary>

<br>

One network per call (class, shape or colour), written to `data/weights/`. Our standard
GTSRB WRN-40-2 is the `WideResNet` class of `pytorch-ood`, which expects normalized input;
`--arch wrn40-2` trains the same architecture with the normalization built in.

```bash
for NET in label shape color; do
  python -m gtsrb.train --arch resnet-18 --submodel $NET --out-name gtsrb/standard/resnet-18/$NET-net.safetensors
  python -m gtsrb.train --arch resnet-18 --submodel $NET --adversarial --epochs 50 --out-name gtsrb/adv/resnet-18/$NET-net.safetensors
  python -m gtsrb.train --arch wrn40-2 --submodel $NET --out-name gtsrb/standard/wideresnet/$NET-net.safetensors
  python -m gtsrb.train --arch wrn40-2 --submodel $NET --adversarial --epochs 50 --out-name gtsrb/adv/wideresnet/$NET-net.safetensors
  python -m gtsrb.train --arch resnet-18 --submodel $NET --img-size 64 --out-name physical/resnet-18/$NET-net.safetensors
  python -m gtsrb.train --arch wrn40-2 --submodel $NET --img-size 64 --out-name physical/wideresnet/$NET-net.safetensors
done
for NET in label shape; do
  python -m lisa.train --arch wrn40-2 --submodel $NET
  python -m lisa.train --arch wrn40-2 --submodel $NET --adversarial --epochs 50
done
```

</details>

<details>
<summary><strong>2. Extract the training features</strong></summary>

<br>

Mahalanobis and MLN-OOD fit on these. The MLN rule weights are fixed in `mln.py` and the
Mahalanobis calibration in `eval_core/calibration.py`; the last two commands refit them and
compare.

```bash
python -m gtsrb.extract_train_features
python -m physical.eval.extract_train_features
python -m lisa.fit_mln --check
python -m gtsrb.fit_maha_calibration
```

</details>

<details>
<summary><strong>3. Run the attacks</strong></summary>

<br>

264 runs, each storing logits and features for every attack strength (strength 0 is the clean
input). The batch sizes suit a 32 GB GPU. `--no-auto` leaves out AutoAttack, by far the
slowest.

```bash
./run_attacks.sh
```

</details>

<details>
<summary><strong>4. Feature Squeezing and compute cost</strong></summary>

<br>

Feature Squeezing needs the attacked images, so four attacks are rerun with their images kept.
Run the reruns in a second copy of the repository: each also rewrites its file in
`data/logits/`.

```bash
python -m supplementary.feature_squeezing_clean

# in a second copy of the repository
OUT=/path/to/this/repository/data/supplementary/fs_rerun_2026-12-04
python -m supplementary.feature_squeezing_record $OUT attack_standard PGD label wideresnet GTSRB --batch-size 512
python -m supplementary.feature_squeezing_record $OUT attack_evasion wideresnet GTSRB --detector mln --batch-size 256
python -m supplementary.feature_squeezing_record $OUT attack_evasion wideresnet GTSRB --objective mln-evasion --batch-size 256
python -m supplementary.feature_squeezing_record $OUT attack_concept_inconsistency attack wideresnet GTSRB --loss-form product --pin kl --batch-size 256

# back in this repository
python -m supplementary.feature_squeezing_score data/supplementary/fs_rerun_2026-12-04
python -m supplementary.bench_cost out/tables/supplementary/cost.json
```

</details>

<details>
<summary><strong>5. Run the networks on the printed signs</strong></summary>

<br>

Needs the printed-sign dataset and the 64x64 networks from step 1. How the signs were attacked,
printed and photographed is in [`physical/README.md`](physical/README.md).

```bash
PHYSICAL_EXTRACT=1 python run.py physical
```

</details>

<details>
<summary><strong>6. Compute the results</strong></summary>

<br>

```bash
python run.py all
python -m tools.make_tables
```

</details>

## Repository layout

| Path | Contents |
|---|---|
| `run.py` | Runs the `physical`, `tables` and `figures` stages |
| `paths.py` | Every file location the code uses |
| `logic_ood.py`, `mln.py` | The two neuro-symbolic detectors |
| `attack_*.py` | The digital attacks; each stores the model outputs it produces |
| `gtsrb/`, `lisa/` | Dataset loading and training for each benchmark |
| `eval_core/`, `eval/` | Computing the result tables |
| `supplementary/` | Additional detectors (KD, Feature Squeezing), the knowledge-base ablation, simulated concept errors and compute cost |
| `figures/` | Drawing the figures |
| `physical/` | The printed-sign experiments: generating the attacks, building the datasets, and scoring the photographs ([details](physical/README.md)) |

## License

The code is released under the MIT license (`LICENSE`). The dataset and the trained networks
are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We do not
own the copyright of the traffic-sign images they derive from, which come from GTSRB and LISA
(see the paper for references); use of those images must abide by the terms of the original
datasets.

[hf-signs]: https://huggingface.co/datasets/kkirchheim/adversarial-nesy-signs
[hf-models]: https://huggingface.co/kkirchheim/adversarial-nesy-models
[zenodo]: https://doi.org/10.5281/zenodo.25343695
[hf-badge]: https://img.shields.io/badge/%F0%9F%A4%97-Hub-ffd21e.svg
[zenodo-badge]: https://img.shields.io/badge/Zenodo-archive-1682d4.svg
