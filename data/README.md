# Dataset preparation

No dataset is downloaded by this project. The loader consumes a locally prepared
paired-image manifest and does not assume a particular archive extraction layout.

For NYU Depth V2 or SUN RGB-D, prepare one CSV per split with these required
columns:

```csv
rgb,depth,label
images/0001.jpg,depth/0001.png,labels/0001.png
images/0002.jpg,depth/0002.npy,labels/0002.png
```

Paths are relative to `dataset.root` unless absolute. The RGB image may be a
Pillow-readable image. Depth may be a single-channel image (including 16-bit
PNG) or a two-dimensional `.npy` array; values are multiplied by `depth_scale`
to convert them to metres, then scaled to `[0, 1]` using `depth_max_m`. Zero,
negative, non-finite, and over-range depths are represented by zero. Labels
must be single-channel integer class-index images, not colourized visualizations.
The configured `ignore_index` (default 255) is ignored by cross entropy and
metrics.

The CSV row is the pairing authority: RGB, depth, and label from each row are
loaded and resized together. Image and depth resizing use bilinear and nearest
neighbour interpolation respectively; labels always use nearest neighbour.
The loader uses the same explicit manifest contract for either dataset. Dataset
specific annotation conversion and split creation must be performed locally by
the researcher and documented with the experiment.

Example config values:

```yaml
dataset:
  root: /path/to/nyu_prepared
  train_csv: train.csv
  val_csv: val.csv
  test_csv: test.csv
```

If a manifest or sample path is missing, loading raises an error containing the
path to configure or repair.
