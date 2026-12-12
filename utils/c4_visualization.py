"""Lightweight, reproducible C4 CSV and PNG exports."""

import csv
import copy
import os
import warnings

import numpy as np
import torch
from monai.data import MetaTensor

from c4 import TISSUE_NAMES, exclusive_tissue_labels


CLASS_COLORS = ("#4c4c4c", "#55a868", "#4c72b0", "#c44e52")


def prepare_c4_directories(logdir):
    paths = {}
    for name in (
        "loss_curves", "dice_curves", "prototype_space", "supcon_space",
        "prototype_occupancy", "hard_mining", "segmentation",
    ):
        path = os.path.join(logdir, "visualizations", name)
        os.makedirs(path, exist_ok=True)
        paths[name] = path
    os.makedirs(os.path.join(logdir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(logdir, "checkpoints"), exist_ok=True)
    return paths


def _append_csv(path, row):
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def export_loss_one_crop(logdir, epoch, batch_index, batch, image, truth, prediction, loss):
    """Save the observed training crop and region counts for a logged 1.0000."""
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap

    directory = os.path.join(logdir, "visualizations", "seg_loss_1")
    os.makedirs(directory, exist_ok=True)
    patient = os.path.basename(batch.get("patient", ["unknown"])[0])
    timepoint = os.path.basename(batch.get("timepoint", ["unknown"])[0])
    stem = f"epoch_{epoch:04d}_batch_{batch_index:05d}"
    t2f = image[0, 2].detach().float().cpu().numpy()
    truth = truth[0].detach().cpu().numpy()
    prediction = prediction[0].detach().cpu().numpy()
    errors = (truth != prediction).any(axis=0)
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(3, 4)
    for axis, view in enumerate(("sagittal", "coronal", "axial")):
        counts = errors.sum(axis=tuple(dim for dim in range(3) if dim != axis))
        index = int(counts.argmax()) if counts.any() else len(counts) // 2
        image_slice = np.take(t2f, index, axis=axis).T
        for column, title in enumerate(("T2f", "Target", "Prediction", "Error")):
            ax = axes[axis, column]
            ax.imshow(image_slice, cmap="gray", origin="lower")
            if column in (1, 2):
                masks = truth if column == 1 else prediction
                tissue = masks[1].astype(np.uint8)
                tissue[masks[0]] = 2
                tissue[masks[2]] = 3
                plane = np.take(tissue, index, axis=axis).T
                ax.imshow(np.ma.masked_equal(plane, 0), cmap=ListedColormap(CLASS_COLORS),
                          vmin=0, vmax=3, alpha=.7, origin="lower")
            elif column == 3:
                plane = np.take(errors, index, axis=axis).T
                ax.imshow(np.ma.masked_equal(plane, 0), cmap=ListedColormap(["#ffb000"]),
                          alpha=.7, origin="lower")
            ax.set_title(f"{title} · {view} {index}")
            ax.set_axis_off()
    fig.suptitle(f"{patient} {timepoint} | epoch {epoch}, batch {batch_index} | Dice loss {loss:.8f}")
    fig.savefig(os.path.join(directory, stem + ".png"), dpi=120)
    row = {"epoch": epoch, "batch": batch_index, "patient": patient,
           "timepoint": timepoint, "seg_loss": loss, "panel": stem + ".png"}
    affine = getattr(batch["image"], "affine", None)
    if affine is not None:
        row["crop_affine"] = affine[0].tolist()
    else:
        row["crop_affine"] = ""
    for channel, region in enumerate(("TC", "WT", "ET")):
        row[f"target_{region}_voxels"] = int(truth[channel].sum())
        row[f"predicted_{region}_voxels"] = int(prediction[channel].sum())
    _append_csv(os.path.join(directory, "samples.csv"), row)


def record_c4_epoch(logdir, epoch, train_metrics, validation_values=None, learning_rate=None):
    """Append machine-readable metrics and refresh scale-separated curves."""
    paths = prepare_c4_directories(logdir)
    train_row = {
        "epoch": epoch,
        "segmentation_loss": train_metrics.get("segmentation_loss"),
        "prototype_loss": train_metrics.get("prototype_loss"),
        "supcon_loss": train_metrics.get("supcon_loss"),
        "diversity_loss": train_metrics.get("diversity_loss"),
        "weighted_prototype_loss": train_metrics.get("weighted_prototype_loss"),
        "weighted_supcon_loss": train_metrics.get("weighted_supcon_loss"),
        "weighted_diversity_loss": train_metrics.get("weighted_diversity_loss"),
        "total_loss": train_metrics.get("total_loss"),
        "learning_rate": learning_rate,
        "ET": train_metrics.get("train_ET"),
        "TC": train_metrics.get("train_TC"),
        "WT": train_metrics.get("train_WT"),
        "ET_TC_mean": train_metrics.get("train_ET_TC_mean"),
        "hard_positive_similarity": train_metrics.get("hard_positive_similarity"),
        "hard_negative_similarity": train_metrics.get("hard_negative_similarity"),
        "valid_anchors": train_metrics.get("valid_anchors"),
        "valid_positive_pairs": train_metrics.get("valid_positive_pairs"),
        "mining_skipped_pairs": train_metrics.get("mining_skipped_pairs"),
        "intra_class_similarity": train_metrics.get("intra_class_similarity"),
        "inter_class_similarity": train_metrics.get("inter_class_similarity"),
        "et_core_similarity": train_metrics.get("et_core_similarity"),
    }
    for tissue, values in enumerate(train_metrics.get("prototype_occupancy") or []):
        for prototype, value in enumerate(values):
            train_row[f"occupancy_{tissue}_{prototype}"] = value
    _append_csv(os.path.join(logdir, "metrics", "train_metrics.csv"), train_row)
    if validation_values is not None:
        tc, wt, et = (float(value) for value in validation_values)
        _append_csv(
            os.path.join(logdir, "metrics", "val_metrics.csv"),
            {"epoch": epoch, "segmentation_loss": train_metrics.get("validation_segmentation_loss"), "ET": et, "TC": tc, "WT": wt,
             "ET_TC_mean": (et + tc) / 2.0, "mean_dice": (et + tc + wt) / 3.0},
        )
    try:
        cache = os.path.join(logdir, ".matplotlib")
        os.makedirs(cache, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib is unavailable; C4 CSV metrics were saved but PNG curves were skipped")
        return
    data = np.genfromtxt(
        os.path.join(logdir, "metrics", "train_metrics.csv"), delimiter=",", names=True
    )
    data = np.atleast_1d(data)
    groups = {
        "segmentation_loss.png": ("segmentation_loss",),
        "auxiliary_losses.png": ("prototype_loss", "supcon_loss", "diversity_loss"),
        "weighted_auxiliary.png": ("weighted_prototype_loss", "weighted_supcon_loss", "weighted_diversity_loss"),
        "total_loss.png": ("total_loss",),
        "learning_rate.png": ("learning_rate",),
    }
    for filename, fields in groups.items():
        fig, axis = plt.subplots(figsize=(7, 4))
        for field in fields:
            axis.plot(data["epoch"], data[field], label=field)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(paths["loss_curves"], filename), dpi=150)
        plt.close(fig)
    val_path = os.path.join(logdir, "metrics", "val_metrics.csv")
    if os.path.isfile(val_path):
        values = np.atleast_1d(np.genfromtxt(val_path, delimiter=",", names=True))
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot(values["epoch"], values["segmentation_loss"], label="validation_segmentation_loss")
        axis.set_xlabel("epoch")
        axis.grid(alpha=.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(paths["loss_curves"], "validation_segmentation_loss.png"), dpi=150)
        plt.close(fig)
        fig, axis = plt.subplots(figsize=(7, 4))
        for field in ("ET", "TC", "WT", "ET_TC_mean"):
            axis.plot(values["epoch"], values[field], label=field)
        axis.set_xlabel("epoch")
        axis.set_ylabel("Dice")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(paths["dice_curves"], "validation_dice.png"), dpi=150)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4))
    for field in ("ET", "TC", "WT", "ET_TC_mean"):
        axis.plot(data["epoch"], data[field], label=field)
    axis.set_xlabel("epoch")
    axis.set_ylabel("training Dice")
    axis.set_ylim(0, 1)
    axis.grid(alpha=.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(paths["dice_curves"], "training_dice.png"), dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for field in (
        "hard_positive_similarity", "hard_negative_similarity",
        "intra_class_similarity", "inter_class_similarity", "et_core_similarity",
    ):
        axes[0].plot(data["epoch"], data[field], label=field)
    for field in ("valid_anchors", "valid_positive_pairs", "mining_skipped_pairs"):
        axes[1].plot(data["epoch"], data[field], label=field)
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(paths["hard_mining"], "mining_diagnostics.png"), dpi=150)
    plt.close(fig)
    occupancy_fields = [name for name in data.dtype.names if name.startswith("occupancy_")]
    if occupancy_fields:
        fig, axis = plt.subplots(figsize=(8, 4))
        for field in occupancy_fields:
            axis.plot(data["epoch"], data[field], label=field)
        axis.set_xlabel("epoch")
        axis.set_ylabel("assignments")
        axis.grid(alpha=.25)
        axis.legend(ncol=2, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(paths["prototype_occupancy"], "occupancy.png"), dpi=150)
        plt.close(fig)


def _reference_pca(points, reference_path):
    points = points.detach()
    if os.path.isfile(reference_path):
        state = torch.load(reference_path, map_location="cpu", weights_only=True)
        mean, basis = state["mean"], state["basis"]
    else:
        points = points.float().cpu()
        mean = points.mean(0)
        rank = min(2, *points.shape)
        _u, _s, basis = torch.pca_lowrank(points - mean, q=rank, center=False)
        if rank == 1:
            basis = torch.cat((basis, torch.zeros_like(basis)), dim=1)
        torch.save({"mean": mean, "basis": basis}, reference_path)
    return (points.float().cpu() - mean) @ basis


@torch.no_grad()
def export_embedding_snapshot(model, batch, args, epoch):
    """Export fixed-subset PCA, prototype similarity and segmentation panels."""
    paths = prepare_c4_directories(args.logdir)
    unwrapped = model.module if hasattr(model, "module") else model
    device = next(unwrapped.parameters()).device
    data, target = batch["image"], batch["label"]
    # Flattening spatial positions has no batch-axis metadata. Unwrap before
    # MONAI can interpret voxel indices as indices into the input batch.
    data = (data.as_tensor() if isinstance(data, MetaTensor) else data).to(device)
    target = (target.as_tensor() if isinstance(target, MetaTensor) else target).to(device)
    roi = (args.roi_x, args.roi_y, args.roi_z)
    slices = tuple(slice(max(0, (size - wanted) // 2), max(0, (size - wanted) // 2) + wanted)
                   for size, wanted in zip(data.shape[2:], roi))
    data, target = data[(slice(None), slice(None), *slices)], target[(slice(None), slice(None), *slices)]
    was_training = model.training
    model.eval()
    try:
        outputs = model(data, return_c4=True)
    finally:
        model.train(was_training)
    labels, valid = exclusive_tissue_labels(
        target, output_size=tuple(outputs["feature"].shape[2:]),
        valid_mask=data.abs().sum(1, keepdim=True) > 0,
        exclude_ambiguous_boundaries=True,
    )
    candidates = valid.reshape(-1).nonzero(as_tuple=False).flatten()
    generator = torch.Generator(device=candidates.device).manual_seed(
        int(args.contrastive.get("visualization", {}).get("fixed_seed", 12345))
    )
    maximum = int(args.contrastive.get("visualization", {}).get("max_embeddings", 2000))
    if candidates.numel() > maximum:
        candidates = candidates[torch.randperm(candidates.numel(), generator=generator, device=candidates.device)[:maximum]]
    sampled_labels = labels.reshape(-1)[candidates].cpu()
    try:
        cache = os.path.join(args.logdir, ".matplotlib")
        os.makedirs(cache, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for key, directory in (("prototype_embedding", "prototype_space"), ("supcon_embedding", "supcon_space")):
        embeddings = outputs[key].movedim(1, -1).reshape(-1, outputs[key].shape[1])[candidates].float().cpu()
        extra = unwrapped.prototype_loss.normalized_prototypes().flatten(0, 1).cpu() if key == "prototype_embedding" else None
        if not len(embeddings) and extra is None:
            continue
        points = torch.cat((embeddings, extra), 0) if extra is not None else embeddings
        projected = _reference_pca(points, os.path.join(paths[directory], "reference_pca.pt"))
        fig, axis = plt.subplots(figsize=(7, 6))
        for tissue, name in enumerate(TISSUE_NAMES):
            mask = sampled_labels == tissue
            axis.scatter(projected[:len(embeddings)][mask, 0], projected[:len(embeddings)][mask, 1], s=5, alpha=.35, c=CLASS_COLORS[tissue], label=name)
        if extra is not None:
            proto_xy = projected[len(embeddings):]
            for tissue in range(4):
                start = tissue * unwrapped.prototype_loss.prototypes_per_class
                stop = start + unwrapped.prototype_loss.prototypes_per_class
                axis.scatter(proto_xy[start:stop, 0], proto_xy[start:stop, 1], marker="X", s=130, edgecolors="black", c=CLASS_COLORS[tissue])
        elif len(embeddings) > 2:
            normalized = torch.nn.functional.normalize(embeddings, dim=1)
            similarity = normalized @ normalized.t()
            similarity.fill_diagonal_(-2)
            drawn = 0
            for anchor in range(min(len(embeddings), 40)):
                same = sampled_labels == sampled_labels[anchor]
                different = ~same
                same[anchor] = False
                if same.any() and different.any():
                    positive = similarity[anchor].masked_fill(~same, -2).argmax().item()
                    negative = similarity[anchor].masked_fill(~different, -2).argmax().item()
                    for peer, color, style in ((positive, "#55a868", "-"), (negative, "#c44e52", "--")):
                        axis.plot(
                            [projected[anchor, 0], projected[peer, 0]],
                            [projected[anchor, 1], projected[peer, 1]],
                            color=color, linestyle=style, alpha=.45, linewidth=.7,
                        )
                    drawn += 1
                    if drawn >= 12:
                        break
        axis.legend(markerscale=2, fontsize=8)
        axis.set_title(f"{key} epoch {epoch}")
        fig.tight_layout()
        fig.savefig(os.path.join(paths[directory], f"epoch_{epoch:04d}.png"), dpi=160)
        plt.close(fig)
    prototypes = unwrapped.prototype_loss.normalized_prototypes().flatten(0, 1).detach().cpu()
    cosine = prototypes @ prototypes.t()
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(cosine.numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    fig.colorbar(image, ax=axis, label="cosine similarity")
    axis.set_title("Prototype cosine similarity")
    fig.tight_layout()
    fig.savefig(os.path.join(paths["prototype_occupancy"], f"cosine_epoch_{epoch:04d}.png"), dpi=160)
    plt.close(fig)

    baseline_cache = os.path.join(paths["segmentation"], "fixed_baseline_prediction.pt")
    if os.path.isfile(baseline_cache):
        baseline_prediction = torch.load(baseline_cache, map_location="cpu", weights_only=True)
    else:
        from utils.checkpoint import load_model_weights
        baseline = copy.deepcopy(unwrapped)
        load_model_weights(
            args.finetune["checkpoint"], baseline, fold=args.fold,
            role="C4 visualization baseline specialist",
        )
        baseline.eval()
        with torch.no_grad():
            baseline_prediction = (torch.sigmoid(baseline(data)) > .5).cpu()
        torch.save(baseline_prediction, baseline_cache)
        del baseline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tissue_gt, _ = exclusive_tissue_labels(target)
    tissue_pred, _ = exclusive_tissue_labels((torch.sigmoid(outputs["logits"]) > .5).float())
    tissue_baseline, _ = exclusive_tissue_labels(baseline_prediction.float())
    tumor_per_slice = (tissue_gt[0] > 0).sum(dim=(0, 1))
    z = int(tumor_per_slice.argmax().item()) if tumor_per_slice.numel() else target.shape[-1] // 2
    panels = (data[0, 2, :, :, z].cpu(), tissue_gt[0, :, :, z].cpu(), tissue_baseline[0, :, :, z].cpu(), tissue_pred[0, :, :, z].cpu(), (tissue_gt[0, :, :, z] != tissue_pred[0, :, :, z]).cpu())
    titles = ("T2f", "ground truth", "original specialist", "C4 prediction", "error")
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    for axis, panel, title in zip(axes, panels, titles):
        axis.imshow(panel, cmap="gray" if title == "T2f" else "viridis")
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(paths["segmentation"], f"epoch_{epoch:04d}.png"), dpi=160)
    plt.close(fig)
