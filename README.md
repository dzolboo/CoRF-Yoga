# CoRF-Yoga

This repository contains the implementation of the IEEE Access paper:

**CoRF-Yoga: Cross-Modal Contrastive Learning for Robust Yoga Pose Recognition**

CoRF-Yoga is a multimodal yoga pose recognition framework that leverages cross-modal contrastive learning to learn shared representations from synchronized RGB video and Mocopi motion capture data. The framework investigates both supervised and self-supervised contrastive learning strategies for robust and label-efficient yoga pose recognition.

## Repository Structure

```text
CoRF-Yoga/
├── pretrain/          # Cross-modal contrastive learning pretraining
├── downstream/        # Downstream evaluation pipelines
└── README.md
```

### Pretraining

The `pretrain/` directory contains:

* Supervised Contrastive Learning (SCL)
* Self-Supervised Contrastive Learning (Self-SCL)

for cross-modal representation learning using synchronized RGB and motion data.

### Downstream Evaluation

The `downstream/` directory contains evaluation pipelines for:

* Fusion-based pose recognition
* Motion-only pose recognition
* RGB-only pose recognition

using frozen pretrained encoders.

Refer to the README files within each subdirectory for detailed instructions.

## Dataset

Experiments were conducted using the **DSZ-Yoga** dataset:

https://zenodo.org/records/18297451

The public release includes motion data, metadata, and annotations. RGB data are not part of the public release due to participant privacy considerations. 

## Reproducibility

This repository contains the research code used in the CoRF-Yoga study.

The reported downstream results are based on encoders obtained through cross-modal pretraining using paired RGB and motion data. Both SCL and Self-SCL pretraining use the two modalities jointly. After pretraining, the corresponding RGB and motion encoders are frozen and used for RGB-only, motion-only, and fusion-based downstream evaluation.

Therefore, the reported motion-only downstream results use a motion encoder learned through cross-modal RGB–motion pretraining and should not be interpreted as results obtained from motion-only pretraining.

Since the public DSZ-Yoga release includes motion data but not RGB data due to privacy considerations, reproducing the reported downstream results from scratch, including the motion-only results, requires access to the paired RGB and motion data used during cross-modal pretraining.

Detailed instructions for pretraining and downstream evaluation are provided in the corresponding subdirectories.

## Citation

@ARTICLE{11586020,
  author={Damiran, Zolboo and Matsui, Tomokazu and Matsuda, Yuki and Suwa, Hirohiko and Yasumoto, Keiichi},
  journal={IEEE Access}, 
  title={CoRF-Yoga: Cross-Modal Contrastive Learning for Robust, Feasible Yoga Pose Recognition}, 
  year={2026},
  volume={14},
  number={},
  pages={102577-102599},
  keywords={Labeling;Contrastive learning;Modeling;Training;Annotations;Learning (artificial intelligence);Representation learning;Limiting;Visualization;Dogs;Cross-modal contrastive learning;human activity recognition;label efficiency;multimodal representation learning;supervised and self-supervised contrastive learning;wearable sensors;yoga pose recognition},
  doi={10.1109/ACCESS.2026.3708195}}
