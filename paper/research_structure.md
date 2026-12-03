# Research structure

## Problem

RGB-D semantic segmentation may degrade when either sensor is unavailable or
corrupted.

## Implemented baseline

Separate RGB and depth encoders produce aligned feature maps. A small
bidirectional module adds pooled context from the other available modality,
availability-aware fusion combines the features, and a decoder predicts
full-resolution class logits.

## Evaluation plan

Compare RGB-only, depth-only, and RGB-D availability conditions and controlled
input corruptions using mIoU, per-class IoU, pixel accuracy, and the change in
mIoU relative to the complete-modality baseline.

## Open research work

The dataset splits and class mapping must be defined for each dataset. The
transfer baseline needs literature-based justification and empirical
comparison. No results or claims of improvement are available until experiments
are run and independently reviewed.
