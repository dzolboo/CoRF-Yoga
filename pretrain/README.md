# Pretraining

This directory contains the pretraining implementations used in CoRF-Yoga.
The implementations support cross-modal representation learning from synchronized RGB video and motion capture data.

## Overview

Two contrastive learning strategies are implemented:

* **SCL (Supervised Contrastive Learning)**: Uses pose labels to construct positive pairs across RGB and motion modalities.
* **Self-SCL (Self-Supervised Contrastive Learning)**: Learns cross-modal representations without using pose labels.

Directory structure:

```text
pretrain/
├── scl/
└── self_scl/
```

---

## Supervised Contrastive Learning (SCL)

The SCL framework aligns RGB and motion representations in a shared embedding space using supervised contrastive learning.

### Reference Training Configuration

The following configuration illustrates the reference pretraining setup used in this repository.

| Parameter                   | Value            |
| --------------------------- | ---------------- |
| Batch Size                  | 64               |
| Epochs                      | 200              |
| Scheduler                   | Cosine Annealing |
| RGB Learning Rate           | 4e-4             |
| Motion Learning Rate        | 3e-4             |
| Projection Learning Rate    | 1e-3             |
| Temperature                 | 0.07             |
| Clip Length                 | 16               |
| Projection Hidden Dimension | 128              |
| Projection Output Dimension | 128              |

### Example Training Command

```bash
python pretrain/scl/pretrain_rgbm_sup.py \
  --data <PATH_TO_DATASET> \
  --index_csv <PATH_TO_INDEX_CSV> \
  --batch 64 \
  --epochs 200 \
  --out runs/pretrain_rgbm_supcon \
  --scheduler cosine \
  --seed 42 \
  --num_workers 8 \
  --lr_rgb 4e-4 \
  --lr_mot 3e-4 \
  --lr_proj 1e-3 \
  --tau 0.07 \
  --clip_len 16 \
  --proj_hidden_dim 128 \
  --proj_out_dim 128 \
  --save_every 10
```

### Training Modes

| Mode         | Option         |
| ------------ | -------------- |
| RGB + Motion | Default        |
| RGB Only     | `--use_rgb`    |
| Motion Only  | `--use_motion` |

### Outputs

Training outputs are saved under:

```text
runs/
└── pretrain_rgbm_supcon/
```

including:

* Training logs
* Checkpoints
* Best encoder weights
* Best projection head weights
* Configuration files

---

## Self-Supervised Contrastive Learning (Self-SCL)

The Self-SCL implementation performs cross-modal contrastive learning without using pose labels during pretraining. The framework jointly optimizes RGB-motion cross-modal alignment and modality-specific self-contrastive objectives to learn shared representations from synchronized RGB video and motion data.

### Reference Training Configuration

The following configuration illustrates the reference pretraining setup used in this repository.

| Parameter                      | Value            |
| ------------------------------ | ---------------- |
| Batch Size                     | 64               |
| Epochs                         | 200              |
| Scheduler                      | Cosine Annealing |
| RGB Learning Rate              | 4e-4             |
| Motion Learning Rate           | 3e-4             |
| Projection Learning Rate       | 1e-3             |
| Temperature                    | 0.1              |
| Gradient Accumulation Steps    | 8                |
| Cross-Modal Loss Weight        | 1.0              |
| RGB Self-Contrastive Weight    | 1.0              |
| Motion Self-Contrastive Weight | 1.0              |
| Warmup Epochs                  | 10               |
| Minimum Learning Rate Scale    | 1e-3             |

### Example Training Command

```bash
python pretrain/self_scl/pretrain_rgbm.py \
  --data <PATH_TO_DATASET> \
  --manifest <PATH_TO_MANIFEST_CSV> \
  --batch 64 \
  --epochs 200 \
  --tau 0.1 \
  --accum_steps 8 \
  --out runs/pretrain_rgbm_self_scl \
  --scheduler cosine \
  --seed 42 \
  --num_workers 4 \
  --lr_rgb 4e-4 \
  --lr_mot 3e-4 \
  --lr_proj 1e-3 \
  --w_cross 1.0 \
  --w_self_rgb 1.0 \
  --w_self_mot 1.0 \
  --warmup_epochs 10 \
  --min_lr_scale 1e-3
```

### Outputs

Training outputs are saved under:

```text
runs/
└── pretrain_rgbm_self_scl/
```

including:

* Training logs
* Checkpoints
* Best RGB encoder weights
* Best motion encoder weights
* Best projection head weights
* Configuration files

---

## Notes

The paper experiments were conducted using the DSZ-Yoga dataset.
