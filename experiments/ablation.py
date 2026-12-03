"""Named, explicit baseline settings for controlled ablation runs."""

ABLATIONS: dict[str, dict[str, object]] = {
    "rgb_only": {"modalities": ["rgb"], "cross_modal_transfer": False},
    "depth_only": {"modalities": ["depth"], "cross_modal_transfer": False},
    "rgbd_no_transfer": {
        "modalities": ["rgb", "depth"],
        "cross_modal_transfer": False,
    },
    "rgbd_transfer": {
        "modalities": ["rgb", "depth"],
        "cross_modal_transfer": True,
    },
}
