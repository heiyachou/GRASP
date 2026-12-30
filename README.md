# GRASP

GRASP is a graph-based framework for supervised gene regulatory link prediction
from single-cell expression profiles.

The model combines an expression-guided graph augmentation, a graph attention
student, a momentum teacher, a learned hypergraph view, neighbor contrastive
learning, and a role-specific TF–target decoder.

## Installation

Use Python 3.12 and install dependencies in a fresh environment:

```bash
conda env create -f environment.yml
conda activate grasp
```

Alternatively, in an existing Python environment:

```bash
python -m pip install -r requirements.txt
```

The release was checked on Python 3.12.3 and PyTorch 2.7.0 (CPU). GPU runs require
a CUDA-compatible PyTorch installation; select the device with `-device cuda:0`.
This package does not require PyG, torch-scatter, or PyGCL.

## Quick start

Run from this directory using the included hESC Specific TFs+500 sample1 data.
This short CPU run uses the full split files with one warm-up and one training
epoch, then evaluates the validation-selected checkpoint on the test set.
It checks execution; its metrics are not full-training benchmark results.

```bash
python train.py --preset sp500 -cell_type hESC -sample sample1 -seed 42 -device cpu -pre_epochs 1 -epochs 1 -batch_size 100000 --evaluation-mode final_test --output-dir outputs/quick_start
```

The output includes `config.json`, `metrics.json`, a checkpoint in `model/`, and
epoch history and summary CSV files in `results/`. Existing nonempty output
directories are refused; use a new directory for a new run.

## Real-data example

The repository includes all benchmark settings. The following example uses
hESC, Specific, TFs+500, sample1 and its fixed train/validation/test files.

Run the archived configuration (20 warm-up epochs plus 240 training epochs):

```bash
python train.py --preset sp500 -cell_type hESC -sample sample1 -seed 42 -device cuda:0 --evaluation-mode final_test --output-dir outputs/sp500_hESC_s1_seed42
```

## All benchmark settings

All benchmark inputs and frozen splits are included in `Benchmark Datasets/`
and `Data/` (844 data files in total).

| Preset | Network | Scale |
|---|---|---|
| `sp500`, `sp1000` | Specific | TFs+500 / TFs+1000 |
| `ns500`, `ns1000` | Non-Specific | TFs+500 / TFs+1000 |
| `str500`, `str1000` | STRING | TFs+500 / TFs+1000 |

Cell types: `hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, `mHSC-L`.
Splits: `sample1`–`sample5`. The original evaluation matrix uses seeds 42–46.
The six presets use fixed hyperparameters selected on the validation set.

```bash
python train.py --preset ns1000 -cell_type mESC -sample sample2 -seed 43 -device cuda:0 --evaluation-mode final_test --output-dir outputs/ns1000_mESC_s2_seed43
```

All presets use the same architecture. After supervised warm-up, joint training
uses expression-guided edge dropout, an EMA teacher, a learned hypergraph view,
and symmetric neighborhood contrast. At inference, the student encodes the
clean graph and the role-specific decoder scores ordered TF-target pairs.

The default preset is sp1000. You can override the learning rate, batch size,
and the number of warm-up and joint training epochs. Both stages require at
least one epoch. Run `python train.py --help` for all options.
Data can also remain outside the project:

```bash
python train.py --preset sp500 --benchmark-root /path/to/benchmark --split-data-root /path/to/splits --output-dir outputs/external
```

## Evaluation protocol

- The default `--evaluation-mode val_only` never loads the test CSV.
- A checkpoint is selected using **validation average precision**.
- `final_test` preserves the experiment implementation: it evaluates the last
  checkpoint and the validation-best checkpoint after training. Main `test_*`
  fields refer to the validation-best checkpoint; `last_test_*` are diagnostics.
  No test score selects a checkpoint.
- `test_aupr` / `val_aupr` mean scikit-learn **average precision**, not trapezoidal
  PR-curve area. `*_aupr_norm` divides it by the positive-label fraction.
- In the saved checkpoint, load `checkpoint["val_best_state"]` for the selected
  model. Top-level weights and `last_state` correspond to the final epoch.

## Preparing data and generating new splits

To generate a new benchmark split:

```bash
python Train_Test_Split.py --net Specific --data hESC --num 500 --seed 42 --samples 5 --output-root generated_splits
```

Use `--split-data-root generated_splits` when training on those new files.
The generator isolates unordered gene pairs across splits. It is the existing
experiment generator. Regenerated
splits are not claimed to reproduce the archived files byte-for-byte: use the
supplied splits for replay. The generator's density presets support the seven
benchmark cell types; custom data should supply its own labelled split files.

## Layout

```text
train.py                     training/evaluation entry point
Train_Test_Split.py           reproducible new-split entry point
grasp/
  config.py                  command line configuration
  data.py                    normalization, graph construction, augmentation
  losses.py                  link and contrastive objectives
  trainer.py                 warm-up, training, selection, checkpoint export
  models/                    encoder, hypergraph, decoder, momentum teacher
configs/                     six benchmark presets
Benchmark Datasets/          complete benchmark expression and index files
Data/                        complete fixed train/validation/test splits
```

## Data source

[BEELINE](https://github.com/Murali-group/Beeline): gene regulatory network benchmark resources.
