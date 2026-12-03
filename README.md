# Cross-Modal Knowledge Transfer for Robust Visual Recognition

This repository contains an implementation baseline and research scaffold for
RGB-D semantic segmentation under missing and corrupted modalities. It is
designed for later use with datasets prepared locally. No dataset, pretrained
weights, or experiment results are included.

## Research problem

RGB and depth provide complementary appearance and geometry cues. A deployed
system may lose a sensor or receive unreliable measurements, so a model trained
only with complete inputs can become brittle. This project provides a small
framework to compare RGB-only, depth-only, and RGB-D semantic segmentation and
to measure the effect of controlled sensor corruptions. For example, an indoor
robot may continue to receive camera images after its depth sensor fails, but
lose direct geometric measurements.

The research question is whether information transferred between modality
representations can support segmentation when sensor inputs are incomplete or
corrupted. The code implements a simple baseline for investigation; it does not
establish novelty or demonstrate an improvement.

## Research objectives and questions

The implementation supports these planned investigations:

- Measure segmentation performance with RGB and depth together and separately.
- Evaluate missing-modality and selected input-corruption conditions.
- Compare per-class and aggregate segmentation metrics across conditions.
- Study whether pooled cross-modal feature context is useful.

Questions include how each unavailable modality affects mIoU, whether the
implemented transfer baseline changes that degradation, and how results vary
with controlled noise, blur, and missing depth pixels. Those are questions for
future experiments, not findings reported by this repository.

## Implemented architecture

1. **Modality encoders:** separate two-stage convolutional RGB (3-channel) and
   depth (1-channel) encoders produce feature maps at one-quarter input
   resolution. With the default `base_channels: 64`, both outputs have shape
   `[batch, 64, height/4, width/4]` up to convolutional rounding.
2. **Cross-modal transfer:** each stream receives a learned, pooled channel
   context from the other stream. When a modality is missing, the available
   stream can form a context-derived feature for the missing branch. Explicit
   availability indicators distinguish observed from synthesized features.
   This is a deliberately simple baseline, not a claim of scientific novelty.
3. **Availability-aware fusion:** encoded features and two explicit
   availability indicators are fused.
4. **Segmentation decoder:** feature refinement and bilinear upsampling produce
   full-input-resolution class logits.

The model accepts RGB-D, RGB-only, or depth-only inputs. A modality can also be
disabled per sample using the explicit availability mask. At least one modality
must be available for every sample. The only implemented training objective is
cross entropy with a configurable ignore index; no distillation or feature
alignment loss is currently used.

## Repository structure

```text
.
├── configs/                 # RGB, depth, RGB-D, and experiment YAML examples
├── data/                    # Manifest dataset, preprocessing, and format docs
├── evaluation/              # Confusion matrix, metrics, and prediction images
├── experiments/             # Missing-modality and corruption helpers
├── losses/                  # Segmentation cross-entropy
├── models/                  # Encoders, transfer, fusion, decoder, full model
├── notebooks/               # Notes; no notebook is currently included
├── paper/                   # Research status and outline (not a manuscript)
├── results/                 # Reserved for generated local outputs
├── scripts/                 # Training, evaluation, and prediction entry points
├── tests/                   # Unit tests (written, not executed in this audit)
├── utils/                   # Config, device, and random-seed helpers
├── .gitignore
├── .python-version
├── pyproject.toml
└── requirements.txt
```

## Datasets and local preparation

The intended primary dataset is [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html);
[SUN RGB-D](https://rgbd.cs.princeton.edu/) is a possible secondary dataset.
There is **no raw archive decoder or dataset-specific class remapping** in this
repository. The loader uses the same documented, locally prepared manifest
format for either dataset. Prepare paired images, depth maps, integer
class-index masks, and split CSVs yourself before training.

Expected example layout:

```text
/datasets/nyu_prepared/
├── train.csv
├── val.csv
├── test.csv
├── images/0001.jpg
├── depth/0001.png
└── labels/0001.png
```

Each split CSV must contain these required columns:

```csv
rgb,depth,label
images/0001.jpg,depth/0001.png,labels/0001.png
```

Paths are relative to `dataset.root` unless absolute. The CSV defines the
RGB/depth/label pairing; each listed RGB and depth input must already be
spatially registered. Resizing does not correct sensor calibration or alignment.
RGB is read as a colour image. Depth is a single
channel image (including 16-bit PNG) or a two-dimensional `.npy` array; values
are multiplied by `depth_scale` to convert to metres, then normalized by
`depth_max_m`. Zero, negative, non-finite, and over-range depth is set to zero.
Labels are single-channel integer class-index images, not colourized masks.
Resize uses bilinear interpolation for RGB and nearest-neighbour for depth and
labels. Training applies an aligned random horizontal flip.

Use the dataset-specific number of classes and class mapping when preparing
labels and configuring `dataset.num_classes`. The default configs show
40 classes and an ignore index of 255 as an example; confirm that these match
your prepared labels and chosen evaluation protocol. Missing manifests or
sample files produce an error with the missing path. No dataset download is
attempted.

## Installation

Python 3.11 is specified in `.python-version`. Install dependencies in an
environment you manage:

```bash
python -m pip install -r requirements.txt
```

The implementation uses PyTorch, NumPy, Pillow, and PyYAML. It does not
automatically download pretrained weights; encoders are initialized from
scratch.

## Technologies

- Python 3.11 and PyTorch for model, optimization, and tensor transforms.
- NumPy and Pillow for local image/depth/label input.
- PyYAML for configuration loading.
- `unittest`-style test cases are included, but running them requires separate
  explicit authorization.

## Configuration

Edit one of `configs/rgb.yaml`, `configs/depth.yaml`, or `configs/rgbd.yaml`:

- `dataset.root`, split CSV names, `image_size`, class count, ignore index,
  depth scale/range, and RGB normalization.
- `model.base_channels` and the selected input `modalities`.
- `model.cross_modal_transfer` enables or disables the transfer module; the
  single-modality configs disable it and the RGB-D config enables it.
- `training` batch size, epoch count, optimizer values, data-loader workers,
  optimizer (`adam` or `adamw`), aligned horizontal-flip probability, RGB-D
  modality dropout, and output directory.
- `device` (`auto`, `cpu`, or a supported PyTorch device string) and `seed`.

The experiment config `configs/experiment.yaml` specifies available modalities
and corruption type/severity for evaluation. Configuration is loaded with
PyYAML's safe loader; paths are interpreted relative to the process working
directory unless absolute.

## Future execution

The following commands are provided for future use after data preparation and
with explicit authorization to execute project code. They were **not run** for
this repository audit.

Train:

```bash
python -m scripts.train --config configs/rgbd.yaml
```

Checkpoints and JSON-lines epoch metrics are written under the configured
`training.output_dir`. Training saves `last.pt` each epoch. RGB-only and
depth-only training configurations are also provided. The RGB-D configuration
uses per-sample modality dropout during training.

Evaluate:

```bash
python -m scripts.evaluate --config configs/experiment.yaml \
  --checkpoint checkpoints/rgbd/last.pt \
  --output results/evaluation.json
```

The configured scenarios include complete modalities, each single modality,
depth Gaussian noise/dropout, RGB Gaussian noise, and RGB blur. Corruption
severity is interpreted by the selected operator. Results include pixel
accuracy, per-class IoU, mean IoU, confusion matrix, and mIoU degradation from
the `rgbd` scenario when it is present.

Predict one pair or one available modality:

```bash
python -m scripts.predict --config configs/rgbd.yaml \
  --checkpoint checkpoints/rgbd/last.pt \
  --rgb /path/to/image.jpg --depth /path/to/depth.png \
  --output results/prediction.png
```

Omit either input to predict using the remaining modality. Prediction output
is a palette-indexed class map, not an overlaid visualization.

## Experiments and metrics

Implemented missing-modality conditions are RGB-D, RGB-only, and depth-only.
Corruption helpers support additive Gaussian noise for RGB/depth, random depth
pixel dropout, a partial depth band, average RGB blur, and horizontal RGB
motion blur. They use PyTorch's random generator; set and record the seed for
reproducible runs. The evaluation CLI currently exposes the configured
scenario types but does not implement a full ablation runner or aggregate
multi-seed analysis.

The confusion-matrix metric implementation reports:

- Pixel accuracy.
- Per-class IoU; classes absent from both target and prediction are represented
  by JSON `null` and excluded from mean IoU.
- Mean IoU over classes with nonzero union.
- The confusion matrix and mIoU difference from the complete RGB-D scenario.

The code does not currently record parameter count, latency, or FLOPs.

## Reproducibility and research integrity

Python, NumPy, and PyTorch random seeds are initialized from the configuration.
This does not guarantee bitwise determinism across devices or kernels.
Document dataset release, local preparation and class mapping, split files,
hardware/software environment, config, seed, checkpoint, and exact evaluation
scenario for every result. Do not report outcomes until experiments have
actually been run. No experimental result, baseline comparison, or claim of
improved robustness is included here.

## References

- NYU Depth V2 dataset: https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html
- SUN RGB-D dataset: https://rgbd.cs.princeton.edu/
- PyTorch: https://pytorch.org/

## Current limitations

- Dataset-specific archive parsing, split generation, and label remapping are
  intentionally left to local preparation.
- Config defaults, class mapping, depth scale, and image size need confirmation
  against the prepared dataset.
- Cross-modal transfer is a baseline implementation and needs literature-based
  justification and empirical comparison.
- No training, evaluation, prediction, or test run has been performed here.
