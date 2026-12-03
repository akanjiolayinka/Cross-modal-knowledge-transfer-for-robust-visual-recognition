# Dataset preparation

No datasets are downloaded by this project. Keep the data local and untracked.

Both `NYUDepthV2Dataset` and `SUNRGBDDataset` use a CSV manifest with a header
containing `rgb,depth,label`. Each row contains paths relative to the configured
dataset root. RGB and label files may be common image formats; depth should be
stored in a format Pillow can read (for example 16-bit PNG). The configured
`depth_scale` converts raw depth units to metres.

Example:

```csv
rgb,depth,label
images/0001.jpg,depth/0001.png,labels/0001.png
```

Set train and validation manifest paths in the YAML configuration. Do not commit
the dataset, manifests containing private paths, or generated data to Git.
