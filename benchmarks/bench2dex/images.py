"""Bench2Dex RGB view preparation shared by training and inference."""

import torch
import torch.nn.functional as F


def prepare_images(sample, view_keys, *, require_images=True, num_frames=32):
    """Stack the main view above the wrist pair with the training resize policy."""
    arrays = []
    for key in view_keys:
        name = key if key.startswith("observation.images.") else f"observation.images.{key}"
        if name not in sample:
            if require_images:
                raise KeyError(f"missing image key {name}")
            return torch.zeros((num_frames, 3, 384, 320), dtype=torch.float32)
        value = torch.as_tensor(sample[name])
        if value.ndim != 4 or value.shape[-1] != 3:
            raise ValueError(f"expected THWC RGB image array for {name}, got {tuple(value.shape)}")
        arrays.append(value)
    canvases = []
    for top, left, right in zip(*arrays):
        top = F.interpolate(top.permute(2, 0, 1)[None].float(), size=(256, 320), mode="bilinear", align_corners=False)[0]
        left = F.interpolate(left.permute(2, 0, 1)[None].float(), size=(128, 160), mode="bilinear", align_corners=False)[0]
        right = F.interpolate(right.permute(2, 0, 1)[None].float(), size=(128, 160), mode="bilinear", align_corners=False)[0]
        canvases.append(torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2))
    return torch.stack(canvases).div(127.5).sub(1.0)
