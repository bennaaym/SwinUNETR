"""Probe a saved C4 checkpoint without an optimizer or writes to its run directory."""

import argparse
import csv
import json
import random
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from monai.losses import DiceLoss

from c4 import TISSUE_NAMES, auxiliary_warmup, exclusive_tissue_labels, gather_spatial
from models import build_model
from utils.checkpoint import load_model_weights
from utils.data_utils import get_loader
from utils.c4_support import SUPPORT_KEY, feature_support


def tissue_counts(labels):
    return torch.bincount(labels, minlength=4).tolist()


@torch.no_grad()
def pair_diagnostics(embeddings, labels, temperature):
    # In the current loss every anchor with a same-tissue partner has a
    # positive, including when prototype subgroup matching falls back.
    counts = torch.bincount(labels, minlength=4)
    class_size = counts[labels]
    valid = (class_size > 1) & (class_size < len(labels))
    result = {}
    for tissue, name in enumerate(TISSUE_NAMES):
        result[f"anchors_{name}"] = int((valid & (labels == tissue)).sum())
    negatives = labels[:, None] != labels
    z = F.normalize(embeddings.float(), dim=1)
    cosine = z @ z.T
    for source, peer in ((3, 2), (2, 3)):
        direction = "et_to_core" if source == 3 else "core_to_et"
        anchors = valid & (labels == source)
        partner = labels == peer
        result[f"{direction}_pairs"] = int(anchors.sum()) * int(partner.sum())
        result[f"{direction}_hardest_count"] = 0
        result[f"{direction}_cosine_mean"] = None
        result[f"{direction}_negative_mass_mean"] = None
        if anchors.any() and partner.any():
            similarity = cosine[anchors]
            negative_mask = negatives[anchors]
            hardest = similarity.masked_fill(~negative_mask, -torch.inf).argmax(dim=1)
            result[f"{direction}_hardest_count"] = int(partner[hardest].sum())
            result[f"{direction}_cosine_mean"] = float(similarity[:, partner].mean())
            # Fraction of the negative-only softmax mass at the loss temperature.
            weights = (similarity / temperature).masked_fill(~negative_mask, -torch.inf).softmax(dim=1)
            result[f"{direction}_negative_mass_mean"] = float(weights[:, partner].sum(dim=1).mean())
    return result


def feature_labels(output, image, target, exclude_boundaries):
    return exclusive_tissue_labels(
        target, output_size=output["feature"].shape[2:],
        valid_mask=image.abs().sum(1, keepdim=True) > 0,
        exclude_ambiguous_boundaries=exclude_boundaries,
    )


def gradient_summary(objectives, inputs, weights):
    vectors = {}
    for index, (name, objective) in enumerate(objectives.items()):
        vectors[name] = torch.autograd.grad(
            objective, inputs, allow_unused=True, retain_graph=index < len(objectives) - 1
        )
    result = {}
    for group, indices in (("feature", (0,)), ("encoder2", range(1, len(inputs)))):
        for name, gradients in vectors.items():
            norm = sum(float(gradients[i].float().square().sum())
                       for i in indices if gradients[i] is not None) ** .5
            result[f"{group}_{name}_norm"] = norm
            result[f"{group}_{name}_weighted_norm"] = weights[name] * norm
        left = vectors["segmentation"]
        for name in ("prototype", "supcon"):
            right = vectors[name]
            dot = sum(float((left[i].float() * right[i].float()).sum()) for i in indices
                      if left[i] is not None and right[i] is not None)
            denominator = result[f"{group}_segmentation_norm"] * result[f"{group}_{name}_norm"]
            result[f"{group}_segmentation_{name}_cosine"] = dot / denominator if denominator else None
    return result


def probe_crop(model, batch, loss_fn, options, weights, index, measure_gradients):
    device = next(model.parameters()).device
    image = batch["image"].as_tensor().to(device)
    target = batch["label"].as_tensor().to(device)
    with torch.set_grad_enabled(measure_gradients):
        output = model(image, return_c4=True)
        if SUPPORT_KEY in batch:
            size = output["feature"].shape[2:]
            support, _, _ = feature_support(batch[SUPPORT_KEY], size, device)
            labels, valid = exclusive_tissue_labels(
                target, size, exclude_ambiguous_boundaries=options["exclude_ambiguous_boundaries"]
            )
            valid &= support
        else:
            labels, valid = feature_labels(output, image, target, options["exclude_ambiguous_boundaries"])
        logits = F.interpolate(
            output["logits"].detach(), size=labels.shape[1:], mode="trilinear", align_corners=False
        )
        mining = model.c4_miner(labels, valid, output["supcon_embedding"], logits)
        sampled = labels.reshape(-1)[mining.indices]
        supcon_embeddings = gather_spatial(output["supcon_embedding"], mining.indices)
        prototype_loss, _, occupancy, assignments = model.prototype_loss(
            gather_spatial(output["prototype_embedding"], mining.indices), sampled
        )
        supcon_loss, stats = model.supcon_loss(supcon_embeddings, sampled, assignments)
        seg_loss = loss_fn(output["logits"], target)
        row = {
            "batch": index,
            "patient": Path(batch["patient"][0]).name,
            "timepoint": Path(batch["timepoint"][0]).name,
            "center": batch["crop_category"][0],
            "crop_et_voxels": int(target[:, 2].sum()),
            "crop_core_voxels": int((target[:, 0] - target[:, 2]).sum()),
            "seg_loss": float(seg_loss.detach()),
            "prototype_loss": float(prototype_loss.detach()),
            "supcon_loss": float(supcon_loss.detach()),
            **stats_for_csv(stats),
            **pair_diagnostics(supcon_embeddings, sampled, model.supcon_loss.temperature),
        }
        for prefix, counts in (("eligible", tissue_counts(labels[valid])), ("sampled", tissue_counts(sampled))):
            row.update({f"{prefix}_{name}": count for name, count in zip(TISSUE_NAMES, counts)})
        for name, slots in zip(TISSUE_NAMES, occupancy.tolist()):
            row.update({f"prototype_{name}_{slot}": int(value) for slot, value in enumerate(slots)})
        gradients = None
        if measure_gradients:
            objectives = {"segmentation": seg_loss, "prototype": prototype_loss, "supcon": supcon_loss}
            inputs = (output["feature"], *model.encoder2.parameters())
            gradients = {"batch": index, **gradient_summary(objectives, inputs, weights)}
    return row, gradients


def stats_for_csv(stats):
    return {name: stats[name] for name in ("valid_anchors", "valid_positive_pairs", "valid_negative_pairs")}


@torch.no_grad()
def plot_stratified(model, loader, output_dir, roi, per_class, exclude_boundaries,
                    reference_dir=None, fixed_seed=12345):
    from matplotlib.figure import Figure
    from utils.c4_visualization import CLASS_COLORS, _reference_pca

    model.eval()
    generator = torch.Generator().manual_seed(fixed_seed)
    reference_dir = reference_dir or output_dir
    heads = ("prototype_embedding", "supcon_embedding")
    samples = [{key: [] for key in heads} for _ in TISSUE_NAMES]
    available = [0] * len(TISSUE_NAMES)
    seen = []
    device = next(model.parameters()).device
    for batch in islice(loader, 8):
        image, target = batch["image"].as_tensor().to(device), batch["label"].as_tensor().to(device)
        # A validation-only crop centered on the labeled WT bounding box.
        foreground = target[0, 1].nonzero()
        center = ((foreground.amin(0) + foreground.amax(0)) // 2).tolist() if len(foreground) else [
            size // 2 for size in image.shape[2:]
        ]
        starts = [max(0, min(c - r // 2, size - r)) for c, size, r in zip(center, image.shape[2:], roi)]
        region = (slice(None), slice(None), *(slice(s, s + r) for s, r in zip(starts, roi)))
        image, target = image[region], target[region]
        output = model(image, return_c4=True)
        labels, valid = feature_labels(output, image, target, exclude_boundaries)
        labels, valid = labels.flatten(), valid.flatten()
        for tissue in range(len(TISSUE_NAMES)):
            candidates = (valid & (labels == tissue)).nonzero().flatten()
            available[tissue] += len(candidates)
            obtained = sum(len(chunk) for chunk in samples[tissue][heads[0]])
            quota = min(per_class - obtained, len(candidates))
            if quota:
                indices = candidates[torch.randperm(len(candidates), generator=generator)[:quota].to(device)]
                for head in heads:
                    samples[tissue][head].append(gather_spatial(output[head], indices).float().cpu())
        seen.append({"case": Path(batch["patient"][0]).name, "timepoint": Path(batch["timepoint"][0]).name,
                     "roi_start": starts})
        if all(sum(len(chunk) for chunk in chunks[heads[0]]) >= per_class for chunks in samples):
            break
    counts = [sum(len(chunk) for chunk in chunks[heads[0]]) for chunks in samples]
    for head in heads:
        if not sum(counts):
            break
        points = torch.cat([chunk for tissue in samples for chunk in tissue[head]])
        projected = _reference_pca(points, str(reference_dir / f"{head}_pca.pt"))
        fig = Figure(figsize=(8, 6), layout="constrained")
        ax = fig.subplots()
        offset = 0
        for name, color, count, offered in zip(TISSUE_NAMES, CLASS_COLORS, counts, available):
            xy = projected[offset:offset + count]
            ax.scatter(xy[:, 0], xy[:, 1], s=10, alpha=.5, color=color, label=f"{name} ({count}/{offered})")
            offset += count
        if head == "prototype_embedding":
            p = model.prototype_loss.normalized_prototypes().flatten(0, 1).cpu()
            p_xy = _reference_pca(p, str(reference_dir / f"{head}_pca.pt"))
            ax.scatter(*p_xy.T, marker="X", s=110, edgecolor="black",
                       color=[color for color in CLASS_COLORS for _ in range(model.prototype_loss.prototypes_per_class)])
        ax.set(title=f"{head.replace('_', ' ').capitalize()} · stratified validation PCA", xlabel="PC 1", ylabel="PC 2")
        ax.legend()
        fig.savefig(output_dir / f"{head}.png", dpi=150)
    return {"class_counts": dict(zip(TISSUE_NAMES, counts)),
            "available_class_counts": dict(zip(TISSUE_NAMES, available)), "validation_cases": seen,
            "sampling_seed": fixed_seed}


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to checkpoint_latest.pt in --run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crops", type=int, default=32)
    parser.add_argument("--gradient-every", type=int, default=2)
    parser.add_argument("--plot-per-class", type=int, default=256)
    parser.add_argument("--seed", type=int, default=705)
    parser.add_argument("--device", default="cpu")
    cli = parser.parse_args()
    if min(cli.crops, cli.gradient_every, cli.plot_per_class) < 1:
        parser.error("crop, gradient interval and plot sample counts must be positive")
    if cli.output.resolve().is_relative_to(cli.run.resolve()):
        parser.error("diagnostic output must be outside the training run")
    cli.output.mkdir(parents=True, exist_ok=False)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    with (cli.run / "config.yaml").open(encoding="utf-8") as file:
        args = SimpleNamespace(**yaml.safe_load(file))
    if args.batch_size != 1 or not args.contrastive.get("enabled"):
        parser.error("The probe requires a batch-size-one C4 training run")
    args.workers, args.distributed, args.test_mode, args.rank = 0, False, False, 0
    model = build_model(args, use_checkpoint=False).to(cli.device)
    checkpoint_path = cli.checkpoint or cli.run / "checkpoint_latest.pt"
    checkpoint = load_model_weights(str(checkpoint_path), model, fold=args.fold, role="Read-only C4 probe")
    loss_options = args.contrastive["loss"]
    warmup = auxiliary_warmup(checkpoint["epoch"], loss_options["auxiliary_warmup_epochs"])
    weights = {"segmentation": 1.0, **{key: warmup * loss_options[f"{key}_weight"]
                                      for key in ("supcon", "prototype")}}
    provenance = {"checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint["epoch"],
                  "device": cli.device, "seed": cli.seed, "objective_weights": weights}
    print(json.dumps(provenance), flush=True)
    del checkpoint
    train, val = get_loader(args)
    loss_fn = DiceLoss(sigmoid=True, squared_pred=args.squared_dice,
                       smooth_nr=args.smooth_nr, smooth_dr=args.smooth_dr)
    rows, gradients = [], []
    model.train()
    mining = args.contrastive["mining"]
    for index, batch in enumerate(islice(train, cli.crops)):
        row, norms = probe_crop(model, batch, loss_fn, mining, weights, index, index % cli.gradient_every == 0)
        rows.append(row)
        if norms is not None:
            gradients.append(norms)
        print(f"Probe {index + 1}/{cli.crops}, ET→core={row['et_to_core_pairs']}, core→ET={row['core_to_et_pairs']}",
              flush=True)
    write_csv(cli.output / "crop_pairs.csv", rows)
    write_csv(cli.output / "gradients.csv", gradients)
    provenance["plot"] = plot_stratified(model, val, cli.output, (args.roi_x, args.roi_y, args.roi_z),
                                         cli.plot_per_class, mining["exclude_ambiguous_boundaries"])
    (cli.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
