"""Small tensor helpers for B1 missing-modality masking."""

from collections import Counter

import torch


def apply_fixed_modality_mask(data, mask):
    """Apply one deterministic channel mask to every sample without mutating input."""
    if data.ndim != 5 or data.shape[1] != len(mask):
        raise ValueError(f"Expected input [B, {len(mask)}, H, W, D], got {tuple(data.shape)}")
    tensor_mask = data.new_tensor(mask).view(1, len(mask), 1, 1, 1)
    return data * tensor_mask


def apply_random_modality_mask(data, missing_modality, return_mask=False):
    """Sample and apply one configured mask independently for every batch sample."""
    if not missing_modality.get("enabled", False):
        if return_mask:
            mask = data.new_ones((data.shape[0], data.shape[1]))
            return data, Counter(), mask
        return data, Counter()
    masks = missing_modality["training_masks"]
    if data.ndim != 5 or data.shape[1] != 4:
        raise ValueError(f"B1 expects input [B, 4, H, W, D], got {tuple(data.shape)}")
    probabilities = data.new_tensor([mask["probability"] for mask in masks])
    selected = torch.multinomial(probabilities, data.shape[0], replacement=True)
    mask_values = data.new_tensor([mask["values"] for mask in masks])
    sample_masks = mask_values.index_select(0, selected)
    counts = torch.bincount(selected, minlength=len(masks)).cpu().tolist()
    masked = data * sample_masks.view(data.shape[0], 4, 1, 1, 1)
    mask_counts = Counter({mask["name"]: count for mask, count in zip(masks, counts)})
    if return_mask:
        return masked, mask_counts, sample_masks
    return masked, mask_counts
