# Motion-based Downstream Yoga Pose Recognition

This module evaluates frozen motion encoders pretrained using cross-modal contrastive learning.

The pretrained motion encoder is frozen and a lightweight MLP classifier is trained on top of the extracted motion representations.

## Supported Pretraining Methods

The downstream evaluation protocol is identical for both methods; only the pretrained motion encoder differs.

### Supervised Contrastive Learning (SCL)

```bash
motion_scl_frozen_loso.py
```

Uses a motion encoder pretrained with supervised cross-modal contrastive learning.

---

### Self-Supervised Contrastive Learning (Self-SCL)

```bash
motion_selfscl_frozen_loso.py
```

Uses a motion encoder pretrained with self-supervised cross-modal contrastive learning (InfoNCE).

---

## Evaluation Protocol

Leave-One-Subject-Out (LOSO) evaluation is used.

For each fold:

1. One subject is selected as the test subject.
2. One additional subject is randomly selected for validation.
3. Remaining subjects are used for training.
4. The motion encoder remains frozen.
5. Only the classifier head is optimized.

---

## Input Data

Each clip is stored as:

```python
motion (T, 32, 3)
```

where:

- T = temporal length
- 32 = Mocopi joints
- 3 = XYZ coordinates

Motion data are converted into the pretrained motion encoder input format using:

```python
augment_skeleton()
```

which performs:

- root-centering
- velocity feature construction
- temporal cropping/padding
- optional training-time augmentations

Resulting input:

```python
(192, T)
```

---

## Training

Example:

```bash
python motion_scl_frozen_loso.py \
  --data_dir data/training_ready_dsz12 \
  --manifest data/manifest_dsz12/global_index_dsz.csv \
  --encoder_path runs/pretrained_motion/encoder_best.pth \
  --out_dir results/motion_scl \
  --epochs 30 \
  --batch 32 \
  --lr 1e-3 \
  --subject_col session_id \
  --val_subjects 1
```

---

## Label-Efficient Evaluation

The scripts support reduced-label experiments:

```bash
--fractions 0.10 0.25 0.50 0.75 1.0
```

Fractions are applied only to the LOSO training set.

---

## Outputs

Each experiment generates:

```text
experiment_timestamp/
└── fraction_xx/
    ├── experiment_metrics.csv
    ├── classification_report.csv
    ├── per_subject_results.csv
    ├── Learning_Curve.png
    ├── CM_3_Combined.png
    └── *.pth
```

---

## Metrics

Reported metrics include:

- LOSO accuracy
- Macro F1-score
- Per-subject accuracy
- Training time
- Model size
- GPU memory usage
- Inference latency
- End-to-end latency

---

## Encoder Architecture

The downstream classifier uses:

```text
Frozen Motion Encoder
        ↓
Linear(512→256)
BatchNorm
ReLU
Dropout(0.5)
Linear(256→N_classes)
```

Only the classifier head is updated during downstream training.

---

## Dataset

The experiments were conducted on the DSZ-Yoga dataset. The downstream models use Mocopi motion data, while the pretrained encoders were learned from synchronized RGB video and motion capture data during contrastive pretraining.