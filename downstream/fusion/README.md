# Downstream Fusion Classification

This directory contains the downstream classification experiments used in CoRF-Yoga. The experiments evaluate frozen pretrained representations obtained from contrastive learning and perform pose classification using feature-level fusion of RGB and motion modalities.

## Overview

The downstream pipeline follows a linear evaluation protocol:

1. Load pretrained RGB and motion encoders.
2. Freeze encoder parameters.
3. Extract RGB and motion representations.
4. Concatenate modality features.
5. Train a fusion classification head for yoga pose recognition.

The implementation supports both:

* Supervised Contrastive Learning (SCL) pretrained encoders
* Self-Supervised Contrastive Learning (Self-SCL) pretrained encoders

using identical downstream evaluation settings.

---

## Fusion Architecture

Feature-level fusion is performed as:

```text
RGB Encoder (Frozen)     → 512-D Feature
Motion Encoder (Frozen)  → 512-D Feature

Concatenation
        ↓
1024-D Fusion Feature
        ↓
MLP Classification Head
        ↓
Pose Prediction
```

Only the classification head is updated during downstream training.

---

## Evaluation Protocol

The experiments use Leave-One-Subject-Out (LOSO) evaluation.

For each LOSO fold:

* One subject is used for testing.
* Remaining subjects are used for training.
* One training subject is randomly selected for validation.
* The process is repeated for all subjects.

---

## Label Fraction Evaluation

To evaluate label efficiency, training is performed using:

```text
10%
25%
50%
75%
100%
```

of the available LOSO training samples.

Validation and test sets remain unchanged.

---

## Reference Training Configuration

| Parameter           | Value            |
| ------------------- | ---------------- |
| Evaluation Protocol | LOSO             |
| Epochs              | 30               |
| Batch Size          | 32               |
| Learning Rate       | 1e-3             |
| Image Size          | 224              |
| Frame Index         | 8                |
| Clip Length         | 16               |
| Optimizer           | AdamW            |
| Weight Decay        | 0.01             |
| Scheduler           | Cosine Annealing |

---

## Example Usage

### Self-SCL Encoders

```bash
python downstream/fusion/fusion_selfssl_frozen_loso.py \
  --data_dir <PATH_TO_DATASET> \
  --manifest <PATH_TO_MANIFEST> \
  --rgb_enc <PATH_TO_RGB_ENCODER> \
  --motion_enc <PATH_TO_MOTION_ENCODER> \
  --out_dir results/self_scl_fusion
```

### SCL Encoders

```bash
python downstream/fusion/fusion_ssl_frozen_loso.py \
  --data_dir <PATH_TO_DATASET> \
  --manifest <PATH_TO_MANIFEST> \
  --rgb_enc <PATH_TO_RGB_ENCODER> \
  --motion_enc <PATH_TO_MOTION_ENCODER> \
  --out_dir results/scl_fusion
```

---

## Outputs

Each experiment produces:

```text
results/
├── Learning_Curve.png
├── experiment_metrics.csv
├── classification_report.csv
├── per_subject_results.csv
├── CM_3_Combined.png
└── checkpoints/
```

including:

* Learning curves
* Classification reports
* Confusion matrices
* Per-subject LOSO results
* Trained classification heads

---

## Notes

The pretrained encoders remain frozen during downstream training.

This directory contains the research code used in the CoRF-Yoga study. Some experiments may require modalities that are not included in the public DSZ-Yoga dataset release.
