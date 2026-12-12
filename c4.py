"""C4 tumor-aware prototype and supervised-contrastive components.

The module is intentionally independent of the training entry point so its
losses, label conversion and miner can be tested without constructing MONAI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


TISSUE_NAMES = ("background", "edema", "non_enhancing_core", "enhancing_tumor")


def exclusive_tissue_labels(
    region_target: torch.Tensor,
    output_size: Optional[Tuple[int, int, int]] = None,
    valid_mask: Optional[torch.Tensor] = None,
    exclude_ambiguous_boundaries: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert repository channels ``[TC, WT, ET]`` to exclusive tissue IDs.

    Returns integer labels and a boolean validity mask.  Inconsistent nesting
    and (optionally) downsampled mixed-class boundary cells are excluded.
    Nearest-neighbour interpolation is always used for the returned labels.
    """
    if region_target.ndim != 5 or region_target.shape[1] != 3:
        raise ValueError("region_target must have shape [B,3,D,H,W] in [TC,WT,ET] order")
    target = region_target > 0.5
    tc, wt, et = target[:, 0], target[:, 1], target[:, 2]
    nested = (~tc | wt) & (~et | tc)
    labels = torch.zeros_like(tc, dtype=torch.long)
    labels[(wt & ~tc)] = 1
    labels[(tc & ~et)] = 2
    labels[et] = 3
    valid = nested
    if valid_mask is not None:
        if valid_mask.ndim == 5:
            valid_mask = valid_mask[:, 0]
        if valid_mask.shape != valid.shape:
            raise ValueError("valid_mask must match target spatial shape")
        valid = valid & valid_mask.bool()

    if output_size is not None and tuple(labels.shape[1:]) != tuple(output_size):
        one_hot = F.one_hot(labels.clamp_min(0), 4).movedim(-1, 1).float()
        resized_labels = F.interpolate(
            labels[:, None].float(), size=output_size, mode="nearest"
        )[:, 0].long()
        resized_valid = F.interpolate(valid[:, None].float(), size=output_size, mode="nearest")[:, 0] > 0.5
        if exclude_ambiguous_boundaries:
            occupancy = F.adaptive_avg_pool3d(one_hot, output_size)
            # A cell is usable only when one tissue occupies nearly all of it.
            resized_valid &= occupancy.amax(dim=1) >= 0.90
        labels, valid = resized_labels, resized_valid
    return labels, valid


class ProjectionHead3d(nn.Module):
    """Two independent 1x1x1 projections are used by C4."""

    def __init__(self, in_channels: int, embedding_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, embedding_dim, 1),
            nn.GELU(),
            nn.Conv3d(embedding_dim, embedding_dim, 1),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(feature).float(), dim=1).to(feature.dtype)


class MultiPrototypeLoss(nn.Module):
    """Class-level NCA loss with multiple trainable prototypes per class."""

    def __init__(self, embedding_dim=64, classes=4, prototypes_per_class=2, temperature=0.1):
        super().__init__()
        if classes < 2 or prototypes_per_class < 1 or temperature <= 0:
            raise ValueError("invalid prototype configuration")
        self.classes = int(classes)
        self.prototypes_per_class = int(prototypes_per_class)
        self.temperature = float(temperature)
        self.prototypes = nn.Parameter(torch.empty(classes, prototypes_per_class, embedding_dim))
        nn.init.normal_(self.prototypes, std=embedding_dim ** -0.5)

    def normalized_prototypes(self):
        return F.normalize(self.prototypes.float(), dim=-1)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        if embeddings.ndim != 2 or labels.ndim != 1 or embeddings.shape[0] != labels.shape[0]:
            raise ValueError("embeddings [N,E] and labels [N] are required")
        if embeddings.shape[0] == 0:
            zero = self.prototypes.sum() * 0.0
            occupancy = torch.zeros(
                self.classes, self.prototypes_per_class, device=self.prototypes.device
            )
            return zero, zero, occupancy, labels.new_empty((0,))
        z = F.normalize(embeddings.float(), dim=-1)
        similarities = z @ self.normalized_prototypes().flatten(0, 1).t()
        logits = similarities / self.temperature
        class_logits = torch.logsumexp(
            logits.view(-1, self.classes, self.prototypes_per_class), dim=-1
        ) - math.log(self.prototypes_per_class)
        loss = F.cross_entropy(class_logits, labels.long())

        same_class = similarities.view(-1, self.classes, self.prototypes_per_class)
        row = torch.arange(labels.numel(), device=labels.device)
        assignments = same_class[row, labels.long()].argmax(dim=-1)
        occupancy = torch.zeros(
            self.classes, self.prototypes_per_class, device=embeddings.device
        )
        occupancy.index_put_((labels.long(), assignments), torch.ones_like(assignments, dtype=occupancy.dtype), accumulate=True)

        # Penalize only highly similar prototypes within a class; unlike an
        # equal-occupancy penalty this permits biologically unequal subtypes.
        p = self.normalized_prototypes()
        if self.prototypes_per_class > 1:
            cosine = p @ p.transpose(1, 2)
            mask = ~torch.eye(self.prototypes_per_class, dtype=torch.bool, device=p.device)[None]
            diversity = F.relu(cosine[mask.expand_as(cosine)] - 0.2).square().mean()
        else:
            diversity = self.prototypes.sum() * 0.0
        return loss.to(embeddings.dtype), diversity.to(embeddings.dtype), occupancy.detach(), assignments.detach()


class SampledSupConLoss(nn.Module):
    """Numerically stable supervised contrastive loss over mined positions."""

    def __init__(self, temperature=0.1, prototype_aware_positives=True, class_balanced_anchors=False):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.prototype_aware_positives = bool(prototype_aware_positives)
        self.class_balanced_anchors = bool(class_balanced_anchors)

    def forward(self, embeddings, labels, subgroups=None, return_details=False):
        if embeddings.shape[0] < 2:
            stats = {
                "valid_anchors": 0, "valid_positive_pairs": 0, "valid_negative_pairs": 0,
            }
            if return_details:
                stats["details"] = self.details(labels)
            return embeddings.sum() * 0.0, stats
        z = F.normalize(embeddings.float(), dim=-1)
        logits = z @ z.t() / self.temperature
        eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
        same_class = labels[:, None].eq(labels[None, :]) & ~eye
        positives = same_class
        if self.prototype_aware_positives and subgroups is not None:
            same_subgroup = subgroups[:, None].eq(subgroups[None, :])
            preferred = same_class & same_subgroup
            has_preferred = preferred.any(dim=1, keepdim=True)
            positives = torch.where(has_preferred, preferred, same_class)
        negatives = ~labels[:, None].eq(labels[None, :]) & ~eye
        valid = positives.any(dim=1) & negatives.any(dim=1)
        if not valid.any():
            stats = {
                "valid_anchors": 0, "valid_positive_pairs": 0, "valid_negative_pairs": 0,
            }
            if return_details:
                stats["details"] = self.details(labels)
            return embeddings.sum() * 0.0, stats
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        log_denominator = torch.logsumexp(logits.masked_fill(eye, -torch.inf), dim=1)
        log_probability = logits - log_denominator[:, None]
        per_anchor = -(log_probability.masked_fill(~positives, 0).sum(dim=1) / positives.sum(dim=1).clamp_min(1))
        valid_losses = per_anchor[valid]
        if self.class_balanced_anchors:
            _, classes, class_sizes = labels[valid].unique(return_inverse=True, return_counts=True)
            loss = (valid_losses / class_sizes[classes]).sum() / class_sizes.numel()
        else:
            loss = valid_losses.mean()
        loss = loss.to(embeddings.dtype)
        stats = {
            "valid_anchors": int(valid.sum().item()),
            "valid_positive_pairs": int(positives[valid].sum().item()),
            "valid_negative_pairs": int(negatives[valid].sum().item()),
            "hard_positive_similarity": float((z @ z.t())[positives].mean().detach().item()),
            "hard_negative_similarity": float((z @ z.t())[negatives].max().detach().item()),
            "intra_class_similarity": float((z @ z.t())[same_class].mean().detach().item()),
            "inter_class_similarity": float((z @ z.t())[negatives].mean().detach().item()),
        }
        tissue_pair = (
            ((labels[:, None] == 3) & (labels[None, :] == 2))
            | ((labels[:, None] == 2) & (labels[None, :] == 3))
        )
        if tissue_pair.any():
            stats["et_core_similarity"] = float((z @ z.t())[tissue_pair].mean().detach().item())
        if return_details:
            stats["details"] = self.details(labels, valid, negatives, z.detach() @ z.detach().t(), tissue_pair, per_anchor)
        return loss, stats

    @staticmethod
    @torch.no_grad()
    def details(labels, valid=None, negatives=None, similarity=None, tissue_pair=None, per_anchor=None):
        counts = torch.bincount(labels[valid], minlength=4).tolist() if valid is not None else [0] * 4
        out = {}
        for i, name in enumerate(TISSUE_NAMES):
            out[f"anchors_{name}"] = counts[i]
            out[f"supcon_loss_{name}"] = float(per_anchor[valid & (labels == i)].mean()) if counts[i] else None
        pairs = similarity[tissue_pair & negatives & valid[:, None]] if similarity is not None else None
        hardest = similarity[valid].masked_fill(~negatives[valid], -torch.inf).amax(1) if similarity is not None else None
        out["et_core_negative_pairs"] = pairs.numel() if pairs is not None else 0
        for prefix, values in (("et_core_cosine", pairs), ("hardest_negative_cosine", hardest)):
            levels = (50, 90, 95, 99)
            quantiles = ([None] * 4 if values is None or not values.numel() else
                         torch.quantile(values.float(), values.new_tensor(levels, dtype=torch.float32) / 100).tolist())
            out.update({f"{prefix}_p{q}": value for q, value in zip(levels, quantiles)})
        return out


@dataclass
class MiningResult:
    indices: torch.Tensor
    class_counts: Dict[int, int]
    skipped_pairs: int
    random_selected: int = 0
    general_selected: int = 0
    focused_selected: int = 0
    focused_budget: int = 0


class OnlineHardMiner:
    """Unique class-balanced random + detached hard position sampler."""

    def __init__(self, samples_per_crop=1024, random_fraction=0.5, hard_fraction=0.5,
                 et_core_hard_fraction=0.0, fair_random_allocation=False):
        if samples_per_crop < 1 or random_fraction < 0 or hard_fraction < 0:
            raise ValueError("invalid mining configuration")
        if not math.isclose(random_fraction + hard_fraction, 1.0, abs_tol=1e-6):
            raise ValueError("random_fraction and hard_fraction must sum to one")
        self.samples_per_crop = int(samples_per_crop)
        self.random_fraction = float(random_fraction)
        self.hard_fraction = float(hard_fraction)
        if not 0 <= et_core_hard_fraction <= 1:
            raise ValueError("et_core_hard_fraction must be between zero and one")
        self.et_core_hard_fraction = float(et_core_hard_fraction)
        self.fair_random_allocation = fair_random_allocation

    @staticmethod
    def random_quotas(capacities, budget):
        counts = [0] * len(capacities)
        for _ in range(budget):
            eligible = [i for i, size in enumerate(capacities) if counts[i] < size]
            if not eligible:
                break
            counts[min(eligible, key=counts.__getitem__)] += 1
        return counts

    @staticmethod
    @torch.no_grad()
    def _focused_et_core(embedding, labels, candidates, remaining, budget):
        """Rank ET/core candidates against a bounded reference pool of the other tissue."""
        selected = []
        for tissue, peer in ((3, 2), (2, 3)):
            positions = remaining[labels[remaining] == tissue]
            opposite = candidates[labels[candidates] == peer]
            quota = min(budget // 2, positions.numel())
            if not quota or not opposite.numel():
                continue
            pool_limit = max(quota, 512)
            positions = positions[torch.randperm(positions.numel(), device=labels.device)[:pool_limit]]
            opposite = opposite[torch.randperm(opposite.numel(), device=labels.device)[:512]]
            z = F.normalize(gather_spatial(embedding, positions).float(), dim=-1)
            reference = F.normalize(gather_spatial(embedding, opposite).float(), dim=-1)
            scores = (z @ reference.T).amax(dim=1)
            selected.append(positions[scores.topk(quota).indices])
        return torch.cat(selected) if selected else remaining[:0]

    def __call__(self, labels, valid, embeddings=None, segmentation_logits=None):
        flat_labels, flat_valid = labels.reshape(-1), valid.reshape(-1)
        candidates = flat_valid.nonzero(as_tuple=False).flatten()
        if candidates.numel() == 0:
            return MiningResult(candidates, {}, 1)
        budget = min(self.samples_per_crop, candidates.numel())
        random_budget = min(round(budget * self.random_fraction), budget)
        selected = []
        per_class = max(1, random_budget // 4)
        classes = [candidates[flat_labels[candidates] == cls] for cls in range(4)]
        quotas = (self.random_quotas([len(positions) for positions in classes], random_budget)
                  if self.fair_random_allocation else [per_class] * 4)
        for cls_indices, quota in zip(classes, quotas):
            if cls_indices.numel() and quota:
                order = torch.randperm(cls_indices.numel(), device=labels.device)
                selected.append(cls_indices[order[:quota]])
        chosen = torch.cat(selected) if selected else candidates[:0]
        if chosen.numel() < random_budget:
            remaining_mask = ~torch.isin(candidates, chosen)
            remainder = candidates[remaining_mask]
            order = torch.randperm(remainder.numel(), device=labels.device)
            chosen = torch.cat((chosen, remainder[order[: random_budget - chosen.numel()]]))

        random_selected = len(chosen)
        remaining = candidates[~torch.isin(candidates, chosen)]
        hard_budget = min(budget - chosen.numel(), remaining.numel())
        focused_budget = round(hard_budget * self.et_core_hard_fraction)
        focused = chosen[:0]
        if focused_budget >= 2 and embeddings is not None:
            focused = self._focused_et_core(embeddings, flat_labels, candidates, remaining, focused_budget)
            chosen = torch.cat((chosen, focused))
            remaining = remaining[~torch.isin(remaining, focused)]
            hard_budget -= focused.numel()
        if hard_budget:
            # Bound the hard candidate pool: never form an all-voxel 3-D
            # similarity matrix.  A 2,048 pool is at most ~16 MiB in fp32.
            pool_size = min(remaining.numel(), max(hard_budget * 4, 2048))
            pool_order = torch.randperm(remaining.numel(), device=labels.device)[:pool_size]
            hard_pool = remaining[pool_order]
            scores = torch.zeros(hard_pool.numel(), device=labels.device)
            with torch.no_grad():
                if segmentation_logits is not None:
                    probs = torch.sigmoid(segmentation_logits.float())
                    tissue_probs = torch.stack(
                        ((1 - probs[:, 1]), probs[:, 1] * (1 - probs[:, 0]),
                         probs[:, 0] * (1 - probs[:, 2]), probs[:, 2]), dim=1
                    ).movedim(1, -1).reshape(-1, 4)
                    true_prob = tissue_probs[hard_pool, flat_labels[hard_pool]].clamp(0, 1)
                    scores += 1 - true_prob
                    predicted = tissue_probs[hard_pool].argmax(dim=1)
                    truth = flat_labels[hard_pool]
                    adjacent_confusion = (
                        ((truth == 3) & (predicted == 2))
                        | ((truth == 2) & ((predicted == 3) | (predicted == 1)))
                        | ((truth == 1) & (predicted == 2))
                    )
                    # A modest bonus prioritizes ET<->core and core<->edema
                    # only when the detached segmentation is actually confused.
                    scores += 0.25 * adjacent_confusion.float()
                if embeddings is not None and hard_pool.numel() > 1:
                    z = F.normalize(embeddings.detach().float().movedim(1, -1).reshape(-1, embeddings.shape[1]), dim=-1)
                    probe = z[hard_pool]
                    sim = probe @ probe.t()
                    different = flat_labels[hard_pool, None] != flat_labels[hard_pool][None, :]
                    scores += sim.masked_fill(~different, -1).max(dim=1).values.clamp_min(0)
            hard = hard_pool[scores.topk(hard_budget, largest=True).indices]
            chosen = torch.cat((chosen, hard))
        counts = {cls: int((flat_labels[chosen] == cls).sum().item()) for cls in range(4)}
        represented = sum(count > 0 for count in counts.values())
        return MiningResult(chosen, counts, int(represented < 2), random_selected,
                            hard_budget, len(focused), focused_budget)


def gather_spatial(embedding: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather flattened spatial positions from a channel-first 3-D embedding."""
    return embedding.movedim(1, -1).reshape(-1, embedding.shape[1]).index_select(0, indices)


def auxiliary_warmup(epoch: int, epochs: int) -> float:
    return 1.0 if epochs <= 0 else min(1.0, max(0.0, (epoch + 1) / float(epochs)))
