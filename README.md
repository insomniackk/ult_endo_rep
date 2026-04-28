# ult_endo_rep

Supervised Multi-view Contrastive Learning (SMCL) training code for **endometrial ultrasound images** (binary classification).

## What this repo does

- Builds **two “views”** of each ultrasound image via different transforms/augmentations.
- Trains an **SMCL encoder** with a contrastive objective to learn representations.
- Trains a **classifier head** (SVM-hinge or CE) on top of the learned representations.

## Dataset layout

Put your images under `data/` like this:

```
data/
  train/
    BENIGN/
    CANCER/
  val/
    BENIGN/
    CANCER/
  test/
    BENIGN/
    CANCER/
```

Supported extensions: `.bmp`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`.

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notes:
- If you don’t have CUDA, the training script will automatically fall back to CPU.
- `mlflow` is optional; training runs without it (metrics just won’t be logged to MLflow).

## Quick dataset sanity check

```bash
python test.py
```

This prints the number of samples and the tensor shapes for the two views.

## Train SMCL

The main entrypoint is `MCL_train.py`. Example:

```bash
python MCL_train.py \
  --conf_path config/SMCL_conf.yaml \
  --data_base_folder data \
  --seed 1
```

Key config knobs live in `config/SMCL_conf.yaml`:
- `training_param.device`: `cuda` or `cpu` (auto-fallback to CPU if CUDA isn’t available)
- `training_param.batch_size`, `learning_rate`, `epochs`
- `method`: e.g. `SMCL_SVM` or `SMCL_CE` (controls classifier loss)

## Outputs

If `mlflow` is installed, training logs under:

```
ml_save/<method>/
```

Otherwise the training will still run, but it won’t write MLflow runs.

