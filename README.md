# Cross-Modal Knowledge Transfer for Robust Visual Recognition

Research code for RGB-D semantic segmentation under missing and corrupted
modalities. The primary task and dataset are indoor semantic segmentation on
NYU Depth V2; a manifest-compatible adapter is also provided for SUN RGB-D.
This repository contains implementation code and experiment definitions, not
benchmark results. No dataset or pretrained weights are included.

## Research problem and motivation

An RGB camera describes appearance—colour, texture, and visual boundaries.
Depth describes distance and scene geometry. Using both can provide a richer
scene representation, but real sensors may fail or produce degraded readings.
The research question is whether cross-modal feature transfer can help a
segmentation model remain useful when one source is missing or corrupted.

Research objectives include measuring complete-input performance, quantifying
the effect of missing and corrupted RGB/depth, comparing RGB-only and
depth-only baselines with RGB-D fusion, examining cross-modal transfer, and
recording the accuracy/robustness/computation trade-off.

Research questions:

1. How does removing RGB or depth affect pixel-level segmentation?
2. Can representations from one modality support the other under sensor failure?
3. How sensitive are RGB, depth, and fused representations to controlled noise?
4. How does cross-modal transfer affect segmentation performance and resource use?

## Implemented architecture

The model uses separate, lightweight four-stage convolutional encoders. The RGB
encoder accepts three channels; the depth encoder accepts one. Both produce
feature maps at 1/16 input resolution (256 channels at the default width of 32).
A gated, bidirectional residual
cross-modal feature-transfer block adds projected features from an available
sensor to the other stream. When a modality is missing, the available stream
can create a context-derived feature for that branch from its zeroed input.
Availability planes distinguish observed inputs from synthesized branch
features at fusion. This is an experimental mechanism, not a claim of novelty.
Unavailable tensor values are sanitized and zeroed before encoding. The decoder
upsamples class logits to the input resolution.

```mermaid
flowchart LR
    RGB[RGB image] --> RE[RGB encoder]
    DEP[Depth map] --> DE[Depth encoder]
    RE --> KT{Gated cross-modal transfer}
    DE --> KT
    KT --> F[Availability-aware fusion]
    RE -. masks when transfer disabled .-> F
    DE -. masks when transfer disabled .-> F
    F --> D[Segmentation decoder]
    D --> OUT[Per-pixel class logits]
```

The encoders are intentionally small and do not load torchvision backbones or
pretrained weights. This avoids hidden downloads and keeps the initial
implementation straightforward; backbone comparisons can be added as a
separately documented experiment.

### Supported experiments

- RGB-D, RGB-only, and depth-only configurations.
- Complete inputs, missing RGB, and missing depth during evaluation.
- Optional per-example modality dropout during training.
- Gaussian RGB/depth noise, RGB local-average or directional blur, random
  missing depth pixels, whole-sample depth dropout, and partial depth corruption.
- Ablations disabling feature transfer, distillation, or modality dropout
  through the individual YAML settings or `experiments.ablation.apply_ablation`.

Distillation is a separate configurable auxiliary loss and is disabled by
default. Feature alignment is not implemented. Corruption severities and
modality conditions are explicit command-line/configuration choices.

## Repository structure

```text
.
├── README.md
├── configs/             # RGB, depth, RGB-D, and experiment YAML settings
├── data/                 # Manifest-based datasets and aligned transforms
├── evaluation/           # Metrics, robustness measurements, prediction output
├── experiments/          # Missing-modality, corruption, and ablation helpers
├── losses/               # Segmentation and optional distillation losses
├── models/               # Encoders, transfer, fusion, and segmentation model
├── notebooks/            # Dataset exploration guidance; no notebook included
├── paper/                # Research framing and implementation notes
├── results/              # Local outputs (ignored by Git)
├── scripts/              # Training, evaluation, and prediction entry points
├── tests/                # Focused tests (written, not executed)
├── utils/                # Configuration, seeds, and device selection
├── .gitignore
├── .python-version
├── pyproject.toml
└── requirements.txt
```

## Technologies

Python 3.11+, PyTorch, NumPy, Pillow, PyYAML, tqdm, matplotlib,
pytest, and Ruff. OpenCV, pandas, scikit-learn, and experiment-tracking
services are not required by the current implementation.

## Datasets and local preparation

The project never downloads data. Obtain datasets manually from their official
sources and follow their terms:

- [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)
- [SUN RGB-D](https://rgbd.cs.princeton.edu/)

The adapters expect a CSV manifest with `rgb`, `depth`, and `label` columns.
Each row contains paths relative to `dataset.root`; RGB and label paths may
refer to ordinary image files, and depth should be readable by Pillow (such as
16-bit PNG). The configured `depth_scale` converts raw depth units to metres.
Masks must contain class IDs in `[0, num_classes - 1]`, with `ignore_index`
(default `255`) reserved for ignored pixels. Prepare any dataset-specific label
mapping yourself before generating the manifests.

Example local layout:

```text
data/nyu_depth_v2/
├── manifests/
│   ├── train.csv
│   └── validation.csv
├── images/
├── depth/
└── labels/
```

See [data/README.md](data/README.md). Local data paths and dataset files are
excluded from version control.

## Installation and configuration

The following are instructions for future use; **they have not been run as
part of preparing this repository**. Create a Python 3.11 environment and
install dependencies using your preferred package manager, then edit a
configuration under `configs/`. For example, after considering the download
size in your environment:

```bash
python3.11 -m venv .venv
python -m pip install -r requirements.txt
```

Set the dataset name, root, manifests,
class count, image dimensions, model modality, device, and output directory.
The supplied configurations use NYU Depth V2 roots as examples; they do not
imply that the dataset is present.

Training configuration controls batch size, epochs, learning rate, optimizer
weight decay, seed, worker count, and output directory. `model.modality` is
`rgb`, `depth`, or `rgbd`. In the RGB-D configuration, set
`training.modality_dropout` to a value from `0` to `1` to enable random
training-time modality removal. `loss.distillation_weight` controls the
optional auxiliary distillation objective.

## Future command examples

These commands are provided for use only after data and dependencies are
available and execution is explicitly authorized:

```bash
python -m scripts.train --config configs/rgbd.yaml
python -m scripts.evaluate --config configs/rgbd.yaml \
  --checkpoint results/rgbd/latest.pt --condition missing_depth
python -m scripts.evaluate --config configs/rgbd.yaml \
  --checkpoint results/rgbd/latest.pt --corruption depth_noise --severity 0.1
python -m scripts.predict --config configs/rgbd.yaml \
  --checkpoint results/rgbd/latest.pt --rgb path/to/image.jpg \
  --depth path/to/depth.png --output results/prediction.png
# After explicit authorization, run the focused unit suite:
python -m pytest
```

Evaluation supports complete, missing-RGB, and missing-depth conditions and
the corruption types listed above. Prediction accepts either or both sensor
paths subject to the checkpoint's configured modality. FLOPs are not currently
reported because no additional profiling dependency is introduced. Parameter
count, inference latency, and CUDA peak allocated memory helpers are available
in `evaluation/robustness.py`.

## Metrics and reproducibility

Evaluation reports the confusion matrix, pixel accuracy, per-class IoU, and
mean IoU. Classes absent from both target and prediction are represented by
NaN in the metric API (and `null` in JSON output) and excluded from mean IoU;
attempting to compute a metric with no valid labels raises an error.
Robustness comparisons can report absolute and
percentage score drops from a complete-input baseline.

Training seeds Python, NumPy, and PyTorch. Checkpoints include model and
optimizer states, epoch, configuration, and metrics. For a reproducible study,
record dataset preparation and label mapping, software/hardware versions,
configuration files, and all evaluation conditions alongside results.

## Research integrity and references

No performance claims or benchmark values are reported. The model and
experimental utilities are research scaffolding; their runtime behavior and
scientific effectiveness remain to be established through properly authorized
future experiments. Cite the datasets and methods used in any resulting work,
and report actual measured results without substituting illustrative values.

Dataset references:

- Silberman, N. et al. *Indoor Segmentation and Support Inference from RGBD
  Images*. ECCV 2012. [NYU Depth V2 project page](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)
- Song, S. et al. *SUN RGB-D: A RGB-D Scene Understanding Benchmark Suite*.
  CVPR 2015. [SUN RGB-D project page](https://rgbd.cs.princeton.edu/)
