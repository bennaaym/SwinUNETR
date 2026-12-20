"""CPU-testable losses and sampled SupCon used by E3 and E5."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from c4 import ProjectionHead3d, SampledSupConLoss, exclusive_tissue_labels, gather_spatial


class TverskyLoss(nn.Module):
    """Independent sigmoid Tversky for [TC,WT,ET]. Empty refs penalize FP."""

    def __init__(self, alpha=.7, beta=.3, weights=(1, 1, 1), smooth=1e-5):
        super().__init__()
        if alpha <= 0 or beta <= 0 or smooth <= 0 or len(weights) != 3 or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Invalid Tversky parameters")
        self.alpha, self.beta, self.smooth = float(alpha), float(beta), float(smooth)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits, target, return_regions=False):
        probs = torch.sigmoid(logits.float())
        truth = target.float()
        dims = tuple(range(2, probs.ndim))
        tp = (probs * truth).sum(dims)
        fp = (probs * (1 - truth)).sum(dims)
        fn = ((1 - probs) * truth).sum(dims)
        # A true empty prediction on an empty target receives zero loss;
        # nonempty predictions receive a continuous FP penalty.
        region = 1 - (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        per_region = region.mean(0)
        weights = self.weights.to(per_region.device)
        total = (per_region * weights).sum() / weights.sum()
        return (total, {"TC": per_region[0], "WT": per_region[1], "ET": per_region[2]}) if return_regions else total


def balanced_positions(labels, valid, max_samples, generator=None):
    """Sample at most max_samples positions, nearly evenly among present classes."""
    # MONAI MetaTensor's advanced-indexing wrapper interprets a vector index
    # as a batch metadata index. Tissue labels no longer need spatial metadata.
    if hasattr(labels, "as_tensor"):
        labels = labels.as_tensor()
    if hasattr(valid, "as_tensor"):
        valid = valid.as_tensor()
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2")
    flat, keep = labels.reshape(-1), valid.reshape(-1)
    groups = [((flat == c) & keep).nonzero().flatten() for c in range(4)]
    present = [c for c, group in enumerate(groups) if group.numel()]
    if not present:
        return flat.new_empty((0,), dtype=torch.long)
    per_class = max_samples // len(present)
    selected = []
    for c in present:
        group = groups[c]
        order = torch.randperm(group.numel(), device=group.device, generator=generator)
        selected.append(group[order[:per_class]])
    return torch.cat(selected) if selected else flat.new_empty((0,), dtype=torch.long)


class E5Auxiliary(nn.Module):
    """Projection head outside the segmentation model; inference stays stock."""

    def __init__(self, channels=48, dimension=64, temperature=.1, samples=256):
        super().__init__()
        if samples < 4:
            raise ValueError("E5 needs at least four sampled features")
        self.projection = ProjectionHead3d(channels, dimension)
        self.supcon = SampledSupConLoss(temperature=temperature, prototype_aware_positives=False, class_balanced_anchors=True)
        self.samples = samples

    def forward(self, features, target):
        if hasattr(features, "as_tensor"):
            features = features.as_tensor()
        if hasattr(target, "as_tensor"):
            target = target.as_tensor()
        embeddings = self.projection(features)
        labels, valid = exclusive_tissue_labels(target, output_size=features.shape[2:], exclude_ambiguous_boundaries=True)
        positions = balanced_positions(labels, valid, self.samples)
        sampled_labels = labels.reshape(-1).index_select(0, positions)
        sampled_embeddings = gather_spatial(embeddings, positions)
        loss, stats = self.supcon(sampled_embeddings, sampled_labels)
        stats["class_counts"] = {name: int((sampled_labels == i).sum()) for i, name in enumerate(("background", "wt_only", "tc_only", "et"))}
        with torch.no_grad():
            z = F.normalize(sampled_embeddings.float(), dim=1)
            matrix = z @ z.T
            stats["cosine_matrix"] = [
                [float(matrix[(sampled_labels == i)[:, None] & (sampled_labels == j)[None, :]].mean())
                 if bool((sampled_labels == i).any()) and bool((sampled_labels == j).any()) else None
                 for j in range(4)] for i in range(4)
            ]
        return loss, stats
