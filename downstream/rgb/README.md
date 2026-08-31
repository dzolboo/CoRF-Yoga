# RGB-based Downstream Yoga Pose Recognition

This module evaluates frozen RGB encoders pretrained using cross-modal contrastive learning.

The pretrained RGB encoder is frozen and a lightweight MLP classifier is trained on top of the extracted RGB representations.

## Supported Pretraining Methods

The downstream evaluation protocol is identical for both methods; only the pretrained RGB encoder differs.

### Supervised Contrastive Learning (SCL)

```bash
rgb_scl_frozen_loso.py
```

Uses an RGB encoder pretrained with supervised cross-modal contrastive learning.

---

### Self-Supervised Contrastive Learning (Self-SCL)

```bash
rgb_selfscl_frozen_loso.py
```

Uses an RGB encoder pretrained with self-supervised cross-modal contrastive learning.

---

## Evaluation Protocol

Leave-One-Subject-Out (LOSO) evaluation is used.

For each fold:

1. One subject is selected as the test subject.
2. One additional subject is randomly selected for validation.
3. Remaining subjects are used for training.
4. The RGB encoder remains frozen.
5. Only the classifier head is optimized.

---

## Input Data

Each clip is stored as:

```python
rgb (T, H, W, 3)  # uint8
```

where:

* T = temporal length
* H = image height
* W = image width
* 3 = RGB channels

Only a single RGB frame is used during downstream evaluation. By default, frame index 8 is extracted from each synchronized clip and processed by the frozen RGB encoder.

```python
frame_idx = 8
```

The selected frame is converted to:

```python
(3, H, W)
```

and processed using:

* image resizing
* ImageNet normalization

before being passed to the pretrained RGB encoder.

---

## Training

Example:

```bash
python rgb_scl_frozen_loso.py \
  --data data/training_ready_dsz12 \
  --manifest data/manifest_dsz12/global_index_dsz.csv \
  --enc runs/pretrained_rgb/encoder_best.pth \
  --out results/rgb_scl \
  --epochs 30 \
  --batch 32 \
  --lr 1e-3 \
  --img_size 224 \
  --frame_idx 8 \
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

* LOSO accuracy
* Macro F1-score
* Per-subject accuracy
* Training time
* Model size
* GPU memory usage
* Inference latency
* End-to-end latency

---

## Encoder Architecture

The downstream classifier uses:

```text
Frozen RGB Encoder
        ↓
Linear(512→256)
BatchNorm1d
ReLU
Dropout(0.6)
Linear(256→N_classes)
```

Only the classifier head is updated during downstream training.

---

## Dataset

The experiments were conducted on the DSZ-Yoga dataset. The downstream models use RGB video data only. During pretraining, the RGB encoder was learned through cross-modal contrastive learning using synchronized RGB video and Mocopi motion data.
