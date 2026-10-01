"""Model construction shared by training and configurable evaluation."""

import torch
from torch import nn

from monai.networks.blocks import PatchEmbed
from monai.networks.nets import SwinUNETR


SWINUNETR = "swinunetr"
SWINUNETR_B2 = "swinunetr_b2"


class ModalitySpecificPatchEmbed(nn.Module):
    """Four independent MONAI patch embeddings followed by fixed concatenation."""

    def __init__(self, patch_size, feature_size, num_modalities=4, spatial_dims=3, norm_layer=None):
        super().__init__()
        if feature_size % num_modalities != 0:
            raise ValueError(
                f"feature_size ({feature_size}) must be divisible by num_modalities ({num_modalities})"
            )
        self.num_modalities = num_modalities
        self.per_modality_feature_size = feature_size // num_modalities
        self.patch_size = tuple(patch_size)
        self.embeddings = nn.ModuleList(
            [
                PatchEmbed(
                    patch_size=self.patch_size,
                    in_chans=1,
                    embed_dim=self.per_modality_feature_size,
                    norm_layer=norm_layer,
                    spatial_dims=spatial_dims,
                )
                for _ in range(num_modalities)
            ]
        )
        self._modality_mask = None

    def set_modality_mask(self, modality_mask):
        self._modality_mask = modality_mask

    def _broadcast_mask(self, x):
        if self._modality_mask is None:
            return x.new_ones((x.shape[0], self.num_modalities, *([1] * (x.ndim - 2))))
        mask = torch.as_tensor(self._modality_mask, device=x.device, dtype=x.dtype)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim > 2:
            mask = mask.reshape(mask.shape[0], mask.shape[1])
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"Expected modality mask [B, {self.num_modalities}], got {tuple(mask.shape)}"
            )
        if mask.shape[0] == 1 and x.shape[0] != 1:
            mask = mask.expand(x.shape[0], -1)
        if mask.shape[0] != x.shape[0]:
            raise ValueError(f"Modality mask batch size {mask.shape[0]} does not match input batch {x.shape[0]}")
        return mask.view(mask.shape[0], self.num_modalities, *([1] * (x.ndim - 2)))

    def forward(self, x):
        if x.ndim not in (4, 5) or x.shape[1] != self.num_modalities:
            raise ValueError(
                f"Expected input [B, {self.num_modalities}, ...], got {tuple(x.shape)}"
            )
        mask = self._broadcast_mask(x)
        features = []
        for index, embedding in enumerate(self.embeddings):
            feature = embedding(x[:, index : index + 1])
            feature = feature * mask[:, index : index + 1]
            features.append(feature)
        return torch.cat(features, dim=1)


class ModalitySpecificSwinUNETR(SwinUNETR):
    """B2 SwinUNETR with modality-specific input embeddings and fixed fusion."""

    supports_modality_mask = True

    def __init__(self, *args, **kwargs):
        in_channels = kwargs.get("in_channels")
        feature_size = kwargs.get("feature_size", 24)
        spatial_dims = kwargs.get("spatial_dims", 3)
        if in_channels != 4:
            raise ValueError("swinunetr_b2 requires in_channels=4")
        if feature_size % in_channels != 0:
            raise ValueError(f"feature_size ({feature_size}) must be divisible by in_channels ({in_channels})")
        super().__init__(*args, **kwargs)
        original = self.swinViT.patch_embed
        norm_layer = type(original.norm) if original.norm is not None else None
        self.swinViT.patch_embed = ModalitySpecificPatchEmbed(
            patch_size=original.patch_size,
            feature_size=feature_size,
            num_modalities=in_channels,
            spatial_dims=spatial_dims,
            norm_layer=norm_layer,
        )

    def forward(self, x_in, modality_mask=None):
        patch_embed = self.swinViT.patch_embed
        patch_embed.set_modality_mask(modality_mask)
        try:
            return super().forward(x_in)
        finally:
            patch_embed.set_modality_mask(None)


def build_model(args):
    """Build the configured architecture without changing the stock default."""
    architecture = getattr(args, "architecture", SWINUNETR)
    model_class = {
        SWINUNETR: SwinUNETR,
        SWINUNETR_B2: ModalitySpecificSwinUNETR,
    }.get(architecture)
    if model_class is None:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    return model_class(
        img_size=(args.roi_x, args.roi_y, args.roi_z),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        use_checkpoint=args.use_checkpoint,
    )


def supports_modality_mask(model):
    """Return whether a possibly DDP-wrapped model accepts an availability mask."""
    unwrapped = model.module if hasattr(model, "module") else model
    return bool(getattr(unwrapped, "supports_modality_mask", False))
