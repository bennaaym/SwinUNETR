"""Scalar diagnostics for corrected C4. Values do not enter the objectives."""

import torch
import torch.nn.functional as F

from c4 import TISSUE_NAMES


GRADIENT_TASKS = ("dice", "prototype", "supcon", "diversity", "aux_combined")


def feature_gradient_metrics(feature, objectives):
    vectors = []
    for objective in objectives:
        vector = torch.autograd.grad(objective, feature, retain_graph=True, allow_unused=True)[0]
        vectors.append(torch.zeros_like(feature, dtype=torch.float32) if vector is None else vector.detach().float())
    vectors.append(sum(vectors[1:]))
    norms = [vector.norm() for vector in vectors]
    dice_norm = norms[0]
    result = {}
    for name, vector, norm in zip(GRADIENT_TASKS, vectors, norms):
        result[f"weighted_feature_{name}_grad_norm"] = float(norm)
        if name != "dice":
            result[f"weighted_feature_{name}_dice_ratio"] = float(norm / dice_norm) if dice_norm else None
            result[f"weighted_feature_{name}_dice_cosine"] = (
                float(F.cosine_similarity(vector.flatten(), vectors[0].flatten(), dim=0))
                if dice_norm and norm else None
            )
    return result


def empty_gradient_metrics(proto):
    result = {f"weighted_feature_{name}_grad_norm": None for name in GRADIENT_TASKS}
    for name in GRADIENT_TASKS[1:]:
        result[f"weighted_feature_{name}_dice_ratio"] = None
        result[f"weighted_feature_{name}_dice_cosine"] = None
    result.update(prototype_gradient_metrics(proto, None))
    return result


def prototype_gradient_metrics(proto, scale):
    grad = proto.prototypes.grad
    norms = (grad.detach().float().norm(dim=-1) / scale).tolist() if scale is not None and grad is not None else None
    return {
        f"prototype_{name}_{slot}_weighted_grad_norm": norms[i][slot] if norms is not None else None
        for i, name in enumerate(TISSUE_NAMES) for slot in range(proto.prototypes_per_class)
    }


@torch.no_grad()
def crop_aux_metrics(support, fov, signal, eligible, selected, labels, mined, proto, embeddings, occupancy):
    result = {
        "image_support_fraction": float(support.float().mean()),
        "selected_outside_support": int((~support.flatten()[selected]).sum()),
        "selected_outside_acquired_fov": int((~fov.flatten()[selected]).sum()),
        "selected_pre_intensity_zero": int((~signal.flatten()[selected]).sum()),
        "selected_duplicates": len(selected) - len(selected.unique()),
        "mined_random": mined.random_selected,
        "mined_general": mined.general_selected,
        "mined_et_core_focused": mined.focused_selected,
        "mining_focus_reserved": mined.focused_budget,
        "mining_focus_redistributed": mined.focused_budget - mined.focused_selected,
    }
    sampled = labels.flatten()[selected]
    vectors = proto.normalized_prototypes()
    if len(sampled):
        scores = torch.einsum("nd,nkd->nk", F.normalize(embeddings.float(), dim=1), vectors[sampled])
        soft = torch.zeros_like(occupancy).index_add_(
            0, sampled, (scores.float() / proto.temperature).softmax(dim=1)
        )
    else:
        soft = torch.zeros_like(occupancy)
    eligible_counts = torch.bincount(labels[eligible], minlength=4).tolist()
    for tissue, name in enumerate(TISSUE_NAMES):
        hard, soft_counts = occupancy[tissue].tolist(), soft[tissue].tolist()
        count = eligible_counts[tissue]
        result[f"eligible_{name}"] = count
        result[f"prototype_examples_{name}"] = int(sum(hard))
        result[f"sampled_fraction_{name}"] = sum(hard) / count if count else None
        for kind, counts in (("hard", hard), ("soft", soft_counts)):
            result.update({f"prototype_{name}_{slot}_{kind}": val for slot, val in enumerate(counts)})
            fraction = torch.tensor(counts, dtype=torch.float32)
            fraction /= fraction.sum().clamp_min(1)
            result[f"prototype_{name}_{kind}_entropy"] = float(-torch.special.xlogy(fraction, fraction).sum())
            result[f"prototype_{name}_{kind}_rare_fraction"] = float(fraction.min()) if sum(counts) else None
        result[f"prototype_{name}_within_class_cosine"] = float(vectors[tissue, 0] @ vectors[tissue, 1])
        for other in range(tissue + 1, len(TISSUE_NAMES)):
            result[f"prototype_{name}_{TISSUE_NAMES[other]}_between_class_cosine"] = float(
                (vectors[tissue] @ vectors[other].T).mean()
            )
    return result
