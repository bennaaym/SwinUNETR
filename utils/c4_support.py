"""Image support for corrected C4. Masks never receive intensity transforms."""

import torch
import torch.nn.functional as F
from monai.data import MetaTensor
from monai.transforms import Transform


SUPPORT_KEY = "c4_image_support"


def plain(tensor):
    return tensor.as_tensor() if isinstance(tensor, MetaTensor) else tensor


class C4ImageSupportd(Transform):
    """Build support inside the acquired FOV before cropping and augmentation.

    Channels are conservative signal bounding box, acquired FOV, and observed
    signal. The bounding box deliberately keeps interior zero-signal voxels.
    """

    def __call__(self, data):
        result = dict(data)
        signal = plain(data["image"]).ne(0).any(dim=0)
        support = torch.zeros_like(signal)
        if signal.any():
            extents = [
                signal.any(dim=tuple(d for d in range(3) if d != axis)).nonzero().flatten()
                for axis in range(3)
            ]
            support[tuple(slice(int(line[0]), int(line[-1]) + 1) for line in extents)] = True
        result[SUPPORT_KEY] = torch.stack((support, torch.ones_like(signal), signal)).to(torch.uint8)
        return result


def feature_support(mask, size, device):
    """Use the same floor-index nearest mapping as the C4 tissue labels."""
    mask = plain(mask).to(device=device)
    if mask.ndim != 5 or mask.shape[1] != 3:
        raise ValueError(f"{SUPPORT_KEY} must have shape [B,3,D,H,W]")
    support, fov, signal = F.interpolate(mask.float(), size=size, mode="nearest").bool().unbind(1)
    return support & fov, fov, signal
