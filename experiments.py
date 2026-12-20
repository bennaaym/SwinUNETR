#!/usr/bin/env python3
"""E2/E3/E5 train, evaluate, and compare entry point (no action on import)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss

from experiment_components import E5Auxiliary, TverskyLoss
from models import build_model
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from shared_evaluation import scan_metrics, save_results, compare
from utils.checkpoint import load_model_weights
from utils.data_utils import datafold_read, get_loader

BASELINE = Path("runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt")
CONFIGS = {name: Path(f"configs/{name.lower()}_fold2.yaml") for name in ("E2", "E3", "E5")}
REFINEMENT_CONFIGS = {"E5-LowSupCon": Path("configs/e5_low_supcon_fold2.yaml")}
ALL_CONFIGS = {**CONFIGS, **REFINEMENT_CONFIGS}
SUPCON_EXPERIMENTS = ("E5", "E5-LowSupCon")


def read_config(path):
    with open(path) as stream:
        cfg = yaml.safe_load(stream)
    if cfg["experiment"]["name"] not in ALL_CONFIGS or cfg["experiment"]["fold"] != 2:
        raise ValueError("Only configured E2/E3/E5 Fold 2 experiments are supported")
    if cfg["specialist"]["input_modalities"] != ["t1n", "t2w", "t2f"]:
        raise ValueError("Experiments require only T1n, T2w and T2f")
    if cfg["model"] != {"architecture": "swinunetr", "in_channels": 3, "out_channels": 3,
                         "feature_size": 48, "roi_x": 96, "roi_y": 96, "roi_z": 96, "use_checkpoint": True}:
        raise ValueError("Model must match the missing-T1c specialist")
    if cfg["initialization"]["checkpoint"] != str(BASELINE):
        raise ValueError("All experiments must initialize from the same specialist checkpoint")
    if cfg["training"]["max_epochs"] != 100 or cfg["training"]["val_every"] != 5:
        raise ValueError("Expected the common 100-epoch, 5-epoch validation schedule")
    if cfg["training"]["warmup_epochs"] != 5:
        raise ValueError("Expected five warmup epochs for the common 100-epoch cosine schedule")
    if cfg["training"]["batch_size"] != 1 or cfg["validation"] != {"sw_batch_size": 4, "infer_overlap": 0.5, "threshold": 0.5}:
        raise ValueError("Training batch and validation settings must match the specialist")
    if cfg["experiment"]["name"] == "E2":
        sampling = cfg["crop_sampling"]
        probabilities = sampling["probabilities"]
        if sampling.get("strategy") != "e2" or set(probabilities) != {"et", "tc_non_et", "non_target"} or any(v < 0 for v in probabilities.values()) or abs(sum(probabilities.values()) - 1) > 1e-8:
            raise ValueError("E2 needs valid exclusive crop-center probabilities")
    elif cfg.get("crop_sampling", {}).get("enabled", False):
        raise ValueError("E3/E5 must retain original specialist crop sampling")
    if cfg["experiment"]["name"] == "E5-LowSupCon":
        baseline = yaml.safe_load(Path(CONFIGS["E5"]).read_text())
        expected = json.loads(json.dumps(baseline))
        expected["experiment"]["name"] = "E5-LowSupCon"
        expected["output"]["directory"] = "runs/e5_low_supcon_100ep_fold2"
        expected["supcon"]["weight"] = 0.01
        if cfg != expected:
            raise ValueError("E5-LowSupCon must differ from E5 only in name, output and SupCon weight")
    if cfg["output"]["directory"] in ["runs/t1c_missing_3ch_specialist/fold_2"]:
        raise ValueError("Cannot write to the baseline directory")
    return cfg


def runtime_args(cfg, test_mode=False):
    merged = dict(cfg["model"])
    merged.update(cfg["data"])
    merged.update({"fold": 2, "seed": cfg["experiment"]["seed"], "experiment_name": cfg["experiment"]["name"],
                   "specialist": {"enabled": True, "input_modalities": ["t1n", "t2w", "t2f"],
                                  "excluded_modality": "t1c", "initialize_from_scratch": False},
                   "missing_modality": {"enabled": False}, "crop_sampling": cfg.get("crop_sampling", {"enabled": False}),
                   "contrastive": {"enabled": False}, "rank": 0, "distributed": False, "test_mode": test_mode,
                   "batch_size": 1, "workers": cfg["data"].get("workers", 4)})
    merged["sw_batch_size"] = cfg["validation"]["sw_batch_size"]
    merged["infer_overlap"] = cfg["validation"]["infer_overlap"]
    return SimpleNamespace(**merged)


def capture_encoder2(model, image):
    captured = []
    handle = model.encoder2.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    try:
        logits = model(image)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("E5 encoder2 hook did not capture exactly one feature tensor")
    return logits, captured[0]


def loss_for(cfg):
    if cfg["experiment"]["name"] == "E3":
        settings = cfg["tversky"]
        return TverskyLoss(settings["alpha"], settings["beta"], settings["region_weights"])
    return DiceLoss(to_onehot_y=False, sigmoid=True, squared_pred=True)


def evaluate_model(model, cfg, device, save_dir=None, baseline=None):
    args = runtime_args(cfg, test_mode=True)
    loader = get_loader(args)
    _, cases = datafold_read(args.json_list, args.data_dir, fold=2)
    model.eval()
    rows = []
    overlay = None
    baseline_case = max(baseline, key=lambda row: row["ET"]["fp"])["case_id"] if baseline else None
    highest_fp = -1
    with torch.inference_mode():
        for batch, case in zip(loader, cases):
            image = batch["image"].to(device)
            truth = batch["label"]
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = sliding_window_inference(image, (96, 96, 96), cfg["validation"]["sw_batch_size"],
                                                  model, overlap=cfg["validation"]["infer_overlap"])
            pred = torch.sigmoid(logits.float()).cpu()[0] >= 0.5
            case_id = Path(case["label"]).name.removesuffix("-seg.nii.gz")
            row = scan_metrics(pred, truth[0], case_id)
            rows.append(row)
            if save_dir and ((baseline_case and case_id == baseline_case) or
                             (baseline_case is None and row["ET"]["fp"] > highest_fp)):
                highest_fp = row["ET"]["fp"]
                region = (pred[2] | truth[0, 2].bool()).nonzero()
                z = int(region[:, 2].float().median()) if len(region) else image.shape[-1] // 2
                overlay = (case_id, image[0, 0, :, :, z].float().cpu().numpy(),
                           pred[2, :, :, z].numpy(), truth[0, 2, :, :, z].bool().numpy())
    if len(rows) != len(cases):
        raise RuntimeError("Evaluation did not cover every validation scan")
    if save_dir:
        summary = save_results(save_dir, rows, baseline)
        if overlay:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            case_id, image_slice, prediction_slice, reference_slice = overlay
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(image_slice.T, cmap="gray", origin="lower")
            ax.contour(reference_slice.T, levels=[.5], colors=["#009E73"], linewidths=1)
            ax.contour(prediction_slice.T, levels=[.5], colors=["#D55E00"], linewidths=1)
            ax.set_title(f"{case_id}: ET reference green, prediction orange")
            fig.tight_layout()
            fig.savefig(Path(save_dir) / "overlay.png", dpi=150)
            plt.close(fig)
        return summary
    return __import__("shared_evaluation").summarize(rows)


def _atomic_save(obj, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


class _Tee:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile

    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.console.flush()
        self.logfile.flush()


def _validate_failed_start_retry(output, cfg):
    if not output.is_dir():
        raise FileNotFoundError(f"No failed-start directory: {output}")
    if (output / "checkpoint_latest.pt").exists() or (output / "training.jsonl").exists():
        raise ValueError("A completed epoch exists; use --resume with checkpoint_latest.pt")
    saved_config = output / "config.yaml"
    if not saved_config.exists() or yaml.safe_load(saved_config.read_text()) != cfg:
        raise ValueError("Failed-start directory has a different or missing config")
    if not (output / "training.log").exists():
        raise ValueError("Failed-start directory has no training log")


def train(cfg, resume=None, retry_failed_start=False, stop_after_epoch=None):
    output = Path(cfg["output"]["directory"])
    if retry_failed_start:
        if resume is not None:
            raise ValueError("--retry-failed-start cannot be combined with --resume")
        _validate_failed_start_retry(output, cfg)
    elif resume is None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is nonempty: {output}; use --resume")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.log").open("a" if resume or retry_failed_start else "w", buffering=1) as logfile:
        with redirect_stdout(_Tee(sys.stdout, logfile)), redirect_stderr(_Tee(sys.stderr, logfile)):
            status = "resuming " + resume if resume else ("retry after failed start" if retry_failed_start else "new run")
            print(f"Experiment {cfg['experiment']['name']}; {status}", flush=True)
            try:
                return _train_impl(cfg, resume, stop_after_epoch)
            except Exception:
                traceback.print_exc()
                raise


def _train_impl(cfg, resume=None, stop_after_epoch=None):
    output = Path(cfg["output"]["directory"])
    seed = cfg["experiment"]["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    args = runtime_args(cfg)
    loader, validation_loader = get_loader(args)  # Includes patient split checks.
    del validation_loader
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    aux = None
    if cfg["experiment"]["name"] in SUPCON_EXPERIMENTS:
        settings = cfg["supcon"]
        aux = E5Auxiliary(48, settings["projection_dim"], settings["temperature"], settings["samples_per_crop"]).to(device)
    parameters = list(model.parameters()) + (list(aux.parameters()) if aux else [])
    optimizer = torch.optim.AdamW(parameters, lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"])
    max_epochs = cfg["training"]["max_epochs"]
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=cfg["training"]["warmup_epochs"], max_epochs=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_score, best_epoch = 0, -float("inf"), -1
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["config"] != cfg or state["epoch"] >= max_epochs - 1:
            raise ValueError("Resume config mismatch or training already complete")
        saved_scheduler = state["scheduler"]
        if (saved_scheduler.get("max_epochs") != max_epochs or
                saved_scheduler.get("warmup_epochs") != cfg["training"]["warmup_epochs"]):
            raise ValueError("Resume scheduler length or warmup differs from this configuration")
        model.load_state_dict(state["model"])
        if aux:
            aux.load_state_dict(state["aux"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(saved_scheduler)
        scaler.load_state_dict(state["scaler"])
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"]); torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        loader.generator.set_state(state["loader_rng"])
        start_epoch, best_score, best_epoch = state["epoch"] + 1, state["best_score"], state["best_epoch"]
    else:
        checkpoint = load_model_weights(cfg["initialization"]["checkpoint"], model, fold=2, role="epoch-279 specialist")
        if checkpoint.get("epoch") != 279:
            raise ValueError("Initialization checkpoint must be from epoch 279")
        (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (output / "metadata.json").write_text(json.dumps({"initialization": cfg["initialization"]["checkpoint"], "seed": seed, "checkpoint_epoch": 279}, indent=2))
    if stop_after_epoch is not None and not start_epoch < stop_after_epoch <= max_epochs:
        raise ValueError("--stop-after-epoch must exceed the completed epoch and be at most max_epochs")
    objective = loss_for(cfg)
    example_categories = set()
    for epoch in range(start_epoch, stop_after_epoch or max_epochs):
        model.train()
        if aux: aux.train()
        epoch_learning_rate = optimizer.param_groups[0]["lr"]
        totals = {"loss": 0., "segmentation": 0., "contrastive": 0., "valid_anchors": 0, "valid_positive_pairs": 0}
        crop_stats = {"requested": {}, "actual": {}, "contains": {n: 0 for n in ("ET", "TC", "WT")}, "empty": {n: 0 for n in ("ET", "TC", "WT")}, "voxels": {n: 0 for n in ("ET", "TC")}, "total_voxels": 0}
        for batch_index, batch in enumerate(loader, start=1):
            image, target = batch["image"].to(device), batch["label"].to(device)
            # MONAI metadata is no longer needed after augmentation. In E5 it
            # can corrupt advanced indexing of sampled tissue positions.
            if hasattr(image, "as_tensor"):
                image = image.as_tensor()
            if hasattr(target, "as_tensor"):
                target = target.as_tensor()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                if aux:
                    logits, features = capture_encoder2(model, image)
                else:
                    logits = model(image)
                if cfg["experiment"]["name"] == "E3":
                    seg, regions = objective(logits, target, return_regions=True)
                    for name, value in regions.items(): totals[f"tversky_{name}"] = totals.get(f"tversky_{name}", 0.) + float(value.detach())
                else:
                    seg = objective(logits, target)
                con, stats = aux(features, target) if aux else (seg.new_zeros(()), {})
                loss = seg + cfg.get("supcon", {}).get("weight", 0.) * con
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            totals["loss"] += float(loss.detach()); totals["segmentation"] += float(seg.detach()); totals["contrastive"] += float(con.detach())
            for key in ("valid_anchors", "valid_positive_pairs"):
                totals[key] += stats.get(key, 0)
            if aux:
                for key in ("intra_class_similarity", "inter_class_similarity"):
                    if key in stats:
                        totals[key] = totals.get(key, 0.) + stats[key]
                for name, count in stats.get("class_counts", {}).items():
                    totals[f"samples_{name}"] = totals.get(f"samples_{name}", 0) + count
                for i, line in enumerate(stats.get("cosine_matrix", [])):
                    for j, value in enumerate(line):
                        if value is not None:
                            key = f"cosine_{i}_{j}"
                            totals[key] = totals.get(key, 0.) + value
                            totals[f"{key}_count"] = totals.get(f"{key}_count", 0) + 1
            if cfg["experiment"]["name"] == "E2":
                requested, actual = batch["crop_requested_category"][0], batch["crop_category"][0]
                for field, value in (("requested", requested), ("actual", actual)):
                    crop_stats[field][value] = crop_stats[field].get(value, 0) + 1
                for name, channel in (("ET", 2), ("TC", 0), ("WT", 1)):
                    present = bool(target[:, channel].any())
                    crop_stats["contains"][name] += int(present); crop_stats["empty"][name] += int(not present)
                    if name in crop_stats["voxels"]: crop_stats["voxels"][name] += int(target[:, channel].sum())
                crop_stats["total_voxels"] += int(target[:, 0].numel())
                diagnostic = {"epoch": epoch, "requested": requested, "actual": actual,
                              "source_et_voxels": int(batch["source_et_voxels"][0]),
                              "source_tc_voxels": int(batch["source_tc_voxels"][0]),
                              "source_wt_voxels": int(batch["source_wt_voxels"][0]),
                              "crop_et_voxels": int(target[:, 2].sum()),
                              "crop_tc_voxels": int(target[:, 0].sum()),
                              "crop_wt_voxels": int(target[:, 1].sum()),
                              "crop_voxels": int(target[:, 0].numel())}
                with (output / "crop_samples.jsonl").open("a") as stream:
                    stream.write(json.dumps(diagnostic) + "\n")
                if actual not in example_categories:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    coordinate = batch["crop_selected_voxel_in_roi"]
                    slice_z = int(coordinate[0, 2])
                    image_slice = image[0, 0, :, :, slice_z].detach().cpu().numpy()
                    label_slice = target[0, :, :, :, slice_z].detach().cpu().numpy()
                    center_x = int(coordinate[0, 0])
                    center_y = int(coordinate[0, 1])
                    fig, ax = plt.subplots(figsize=(5, 5))
                    ax.imshow(image_slice.T, cmap="gray", origin="lower")
                    for channel, color in ((1, "#009E73"), (0, "#0072B2"), (2, "#D55E00")):
                        ax.contour(label_slice[channel].T, levels=[.5], colors=[color], linewidths=1)
                    ax.scatter([center_x], [center_y], marker="+", c="white", s=80)
                    ax.set_title(f"{actual} crop; ET orange, TC blue, WT green")
                    fig.tight_layout()
                    fig.savefig(output / f"crop_example_{actual}.png", dpi=150)
                    plt.close(fig)
                    example_categories.add(actual)
            details = ""
            if cfg["experiment"]["name"] == "E3":
                details = " " + " ".join(f"{name}={float(value.detach()):.4f}" for name, value in regions.items())
            elif aux:
                details = f" supcon={float(con.detach()):.4f} valid_anchors={stats.get('valid_anchors', 0)}"
            print(
                f"epoch {epoch + 1}/{max_epochs} batch {batch_index}/{len(loader)} "
                f"lr={epoch_learning_rate:.8g} loss={float(loss.detach()):.4f} "
                f"seg={float(seg.detach()):.4f}{details}",
                flush=True,
            )
        scheduler.step()
        train_row = {"epoch": epoch, "learning_rate": epoch_learning_rate,
                     **{k: v / len(loader) if k not in ("valid_anchors", "valid_positive_pairs") else v for k, v in totals.items()}}
        for i in range(4):
            for j in range(4):
                key = f"cosine_{i}_{j}"
                if totals.get(f"{key}_count"):
                    train_row[key] = totals[key] / totals[f"{key}_count"]
        train_row["weighted_contrastive"] = cfg.get("supcon", {}).get("weight", 0.) * train_row["contrastive"]
        with (output / "training.jsonl").open("a") as stream: stream.write(json.dumps(train_row) + "\n")
        if cfg["experiment"]["name"] == "E2":
            with (output / "crop_sampling.jsonl").open("a") as stream: stream.write(json.dumps({"epoch": epoch, **crop_stats}) + "\n")
        if (epoch + 1) % 5 == 0:
            summary = evaluate_model(model, cfg, device)
            score = summary["et_tc_mean_scan_dice"]
            with (output / "validation.jsonl").open("a") as stream: stream.write(json.dumps({"epoch": epoch, **summary}) + "\n")
            if score is not None and score > best_score:
                best_score, best_epoch = score, epoch
                _atomic_save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch,
                              "fold": 2, "best_metric": score,
                              "aux_state_dict": {k: v.detach().cpu() for k, v in aux.state_dict().items()} if aux else None}, output / "best_et_tc.pt")
                (output / "best.json").write_text(json.dumps({"epoch": epoch, "et_tc_mean_scan_dice": score, "summary": summary}, indent=2))
        state = {"config": cfg, "epoch": epoch, "model": model.state_dict(), "aux": aux.state_dict() if aux else None,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "best_score": best_score, "best_epoch": best_epoch, "python_rng": random.getstate(),
                 "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                 "loader_rng": loader.generator.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        _atomic_save(state, output / "checkpoint_latest.pt")
        print(json.dumps({"epoch": epoch, "train_loss": train_row["loss"], "best_et_tc": best_score}), flush=True)


def audit_original_crops(cfg):
    """One manual pass through the specialist's unmodified crop transform."""
    args = runtime_args(cfg)
    args.crop_sampling = {"enabled": False}
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    loader, _ = get_loader(args)
    counts = {name: 0 for name in ("ET", "TC", "WT")}
    voxels = {name: 0 for name in ("ET", "TC", "WT")}
    total = 0
    for batch in loader:
        target = batch["label"]
        total += len(target)
        for name, channel in (("ET", 2), ("TC", 0), ("WT", 1)):
            counts[name] += int(target[:, channel].flatten(1).any(1).sum())
            voxels[name] += int(target[:, channel].sum())
    output = Path(cfg["output"]["directory"])
    output.mkdir(parents=True, exist_ok=True)
    result = {"crops": total, "contains": counts, "voxels": voxels,
              "voxel_denominator": total * 96 ** 3}
    (output / "original_crop_audit.json").write_text(json.dumps(result, indent=2))
    return result


def e5_embedding_figure(model, cfg, checkpoint_path, device, destination):
    """Project identical fixed validation positions before and after E5."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from c4 import exclusive_tissue_labels, gather_spatial
    from experiment_components import balanced_positions

    settings = cfg["supcon"]
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if saved.get("aux_state_dict") is None:
        raise ValueError("E5 checkpoint lacks its projection head")
    aux = E5Auxiliary(48, settings["projection_dim"], settings["temperature"], settings["samples_per_crop"]).to(device)
    aux.load_state_dict(saved["aux_state_dict"])
    aux.eval()
    batch = next(iter(get_loader(runtime_args(cfg, test_mode=True))))
    image, target = batch["image"], batch["label"]
    wt = target[0, 1].nonzero()
    center = wt.float().mean(0).long().tolist() if len(wt) else [s // 2 for s in image.shape[2:]]
    starts = [min(max(c - 48, 0), s - 96) for c, s in zip(center, image.shape[2:])]
    slices = tuple(slice(s, s + 96) for s in starts)
    image, target = image[(...,) + slices].to(device), target[(...,) + slices].to(device)

    def embeddings_for(active):
        active.eval()
        with torch.inference_mode():
            _, features = capture_encoder2(active, image)
            labels, valid = exclusive_tissue_labels(target, output_size=features.shape[2:], exclude_ambiguous_boundaries=True)
            generator = torch.Generator(device=device.type).manual_seed(12345)
            positions = balanced_positions(labels, valid, settings["samples_per_crop"], generator)
            z = gather_spatial(aux.projection(features), positions).float().cpu().numpy()
            y = labels.reshape(-1).index_select(0, positions).cpu().numpy()
        return z, y

    after, labels = embeddings_for(model)
    model.cpu()
    if device.type == "cuda": torch.cuda.empty_cache()
    original = build_model(runtime_args(cfg, test_mode=True)).to(device)
    load_model_weights(str(BASELINE), original, fold=2, role="E5 feature baseline")
    before, before_labels = embeddings_for(original)
    if not np.array_equal(labels, before_labels):
        raise RuntimeError("E5 feature sample positions changed between checkpoints")
    combined = np.concatenate((before, after))
    centered = combined - combined.mean(0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    reduced = centered @ axes[:2].T
    names = ("background", "WT only", "TC only", "ET")
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, points, title in zip(panels, np.split(reduced, 2), ("specialist", "E5")):
        for cls, name in enumerate(names):
            ax.scatter(points[labels == cls, 0], points[labels == cls, 1], s=10, alpha=.5, label=name)
        ax.set_title(title)
        ax.set(xlabel="PC1", ylabel="PC2")
    panels[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(destination) / "e5_fixed_validation_embeddings.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "evaluate"):
        command = sub.add_parser(action)
        command.add_argument("--config", required=True)
        if action == "train":
            command.add_argument("--resume")
            command.add_argument("--retry-failed-start", action="store_true")
            command.add_argument("--stop-after-epoch", type=int,
                                 help="Complete through this 1-based epoch, retaining the 100-epoch scheduler")
        else: command.add_argument("--checkpoint")
    command = sub.add_parser("compare")
    command.add_argument("--output", default="runs/e2_e3_e5_100ep_comparison")
    command = sub.add_parser("audit-original-crops")
    command.add_argument("--config", required=True)
    opts = parser.parse_args()
    if opts.action == "compare":
        paths = {"specialist": "runs/e2_e3_e5_specialist_evaluation",
                 **{name: str(Path(read_config(path)["output"]["directory"]) / "evaluation")
                    for name, path in CONFIGS.items()}}
        compare(paths, opts.output)
    else:
        cfg = read_config(opts.config)
        if opts.action == "audit-original-crops":
            audit_original_crops(cfg)
        elif opts.action == "train":
            train(cfg, opts.resume, opts.retry_failed_start, opts.stop_after_epoch)
        else:
            checkpoint = opts.checkpoint or (str(BASELINE) if cfg["experiment"]["name"] == "specialist" else str(Path(cfg["output"]["directory"]) / "best_et_tc.pt"))
            args = runtime_args(cfg, test_mode=True)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = build_model(args).to(device)
            load_model_weights(checkpoint, model, fold=2)
            save_dir = "runs/e2_e3_e5_specialist_evaluation" if Path(checkpoint) == BASELINE else str(Path(cfg["output"]["directory"]) / "evaluation")
            baseline_path = Path("runs/e2_e3_e5_specialist_evaluation/per_scan.json")
            baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() and Path(checkpoint) != BASELINE else None
            evaluate_model(model, cfg, device, save_dir, baseline)
            if cfg["experiment"]["name"] in SUPCON_EXPERIMENTS and Path(checkpoint) != BASELINE:
                e5_embedding_figure(model, cfg, checkpoint, device, save_dir)


if __name__ == "__main__":
    main()
