#!/usr/bin/env python3
"""Read-only source diagnosis for E2/E3/E5; all work is invoked explicitly.

Stages write only beneath --output. Run snapshot once to pin mutable best
checkpoints before collect/features/overlays/analyze. No stage runs on import.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from c4 import exclusive_tissue_labels, gather_spatial
from experiment_components import balanced_positions
from experiments import BASELINE, CONFIGS, capture_encoder2, read_config, runtime_args
from models import build_model
from shared_evaluation import REGIONS, COLORS, compare, save_results, scan_metrics, summarize
from utils.checkpoint import load_checkpoint_file, load_model_weights
from utils.data_utils import datafold_read, get_loader

NAMES = ("specialist", "E2", "E3", "E5")
RUNS = {name: Path(read_config(path)["output"]["directory"]) for name, path in CONFIGS.items()}
SOURCE = {"specialist": BASELINE, **{name: run / "best_et_tc.pt" for name, run in RUNS.items()}}
CLASSES = ("background", "wt_only", "tc_only", "et")


def checkpoint_read(path):
    """Memory-map trusted local checkpoints when PyTorch supports it."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return load_checkpoint_file(path)


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def snapshot(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new, empty diagnosis directory: {output}")
    checks = {}
    for name, source in SOURCE.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        checks[name] = source
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, source in checks.items():
        target = output / "checkpoints" / f"{name}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)  # Atomic-save training replaces the source path, not this inode.
            method = "hardlink"
        except OSError:
            shutil.copyfile(source, target)
            method = "copy"
        checkpoint = checkpoint_read(target)
        state = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
        if state is None:
            raise ValueError(f"{name} checkpoint contains no model state")
        records[name] = {"source": str(source), "snapshot": str(target), "method": method,
                         "epoch_zero_based": checkpoint.get("epoch"), "size_bytes": target.stat().st_size,
                         "model_keys": len(state), "best_metric": checkpoint.get("best_metric", checkpoint.get("best_acc"))}
        if name != "specialist":
            latest = RUNS[name] / "checkpoint_latest.pt"
            if latest.is_file():
                latest_target = output / "checkpoints" / f"{name}_latest.pt"
                try:
                    os.link(latest, latest_target)
                except OSError:
                    shutil.copyfile(latest, latest_target)
                latest_state = checkpoint_read(latest_target)
                records[name]["latest_epoch_zero_based"] = latest_state.get("epoch")
                records[name]["latest_snapshot"] = str(latest_target)
    # Pin changing diagnostic logs along with the mutable best checkpoints.
    for name, run in RUNS.items():
        for filename in ("training.jsonl", "validation.jsonl", "crop_samples.jsonl", "original_crop_audit.json"):
            source = run / filename
            if not source.is_file():
                continue
            target = output / "logs" / name / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if filename.endswith(".jsonl"):
                content = source.read_bytes()
                if content and not content.endswith(b"\n"):
                    content = content.rsplit(b"\n", 1)[0] + b"\n" if b"\n" in content else b""
                target.write_bytes(content)
            else:
                shutil.copyfile(source, target)
    if records["specialist"]["epoch_zero_based"] != 279:
        raise ValueError("Pinned specialist is not epoch 279")
    write_json(output / "manifest.json", records)
    return records


def manifest(output):
    path = Path(output) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run snapshot first: {path}")
    records = json.loads(path.read_text())
    for name in NAMES:
        if not Path(records[name]["snapshot"]).is_file():
            raise FileNotFoundError(records[name]["snapshot"])
    return records


def case_ids(args):
    _, cases = datafold_read(args.json_list, args.data_dir, fold=2)
    return [Path(case["label"]).name.removesuffix("-seg.nii.gz") for case in cases]


def build_loaded(name, records, device):
    cfg = read_config(CONFIGS["E2" if name == "specialist" else name])
    args = runtime_args(cfg, test_mode=True)
    model = build_model(args).to(device)
    load_model_weights(records[name]["snapshot"], model, fold=2, role=f"pinned {name}")
    model.eval()
    return model, cfg


def collect(output, device):
    """Four full validation passes, each using the shared scan_metrics contract."""
    records = manifest(output)
    for name in NAMES:
        directory = Path(output) / "scans" / name
        if (directory / "per_scan.json").exists():
            print(f"Using cached {name} per-scan results in {directory}")
            continue
        model, cfg = build_loaded(name, records, device)
        args = runtime_args(cfg, test_mode=True)
        loader = get_loader(args)
        ids = case_ids(args)
        rows = []
        with torch.inference_mode():
            for i, batch in enumerate(loader):
                image = batch["image"].to(device)
                if hasattr(image, "as_tensor"):
                    image = image.as_tensor()
                with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                    logits = sliding_window_inference(
                        image, (96, 96, 96), cfg["validation"]["sw_batch_size"],
                        model, overlap=cfg["validation"]["infer_overlap"])
                rows.append(scan_metrics(torch.sigmoid(logits.float()).cpu()[0] >= .5,
                                         batch["label"][0], ids[i]))
                print(f"{name} {i+1}/{len(ids)} {ids[i]}", flush=True)
        if len(rows) != len(ids):
            raise RuntimeError(f"{name} scan count mismatch")
        base_path = Path(output) / "scans" / "specialist" / "per_scan.json"
        baseline = json.loads(base_path.read_text()) if name != "specialist" else None
        save_results(directory, rows, baseline)
        del model
        if device.type == "cuda": torch.cuda.empty_cache()


def load_rows(output):
    rows = {}
    for name in NAMES:
        path = Path(output) / "scans" / name / "per_scan.json"
        if not path.is_file():
            raise FileNotFoundError(f"Run collect first: {path}")
        rows[name] = json.loads(path.read_text())
    identities = [set(r["case_id"] for r in rows[name]) for name in NAMES]
    if len(set(map(frozenset, identities))) != 1:
        raise ValueError("Per-scan case IDs differ among models")
    return rows


def group_for_key(key):
    key = key.removeprefix("module.")
    if key.startswith(("swinViT.", "encoder1.", "encoder2.", "encoder3.",
                       "encoder4.", "encoder10.")):
        return "encoder"
    if key.startswith(("decoder1.", "decoder2.", "decoder3.", "decoder4.", "decoder5.")):
        return "decoder"
    if key.startswith("out."):
        return "segmentation_head"
    raise ValueError(f"Unclassified model parameter: {key}")


def model_state(path):
    checkpoint = checkpoint_read(path)
    return checkpoint.get("state_dict", checkpoint.get("model_state_dict"))


def parameter_drift(reference, candidate):
    """Streaming L2/cosine calculations; avoids a giant flattened copy."""
    if set(reference) != set(candidate):
        raise ValueError("Model state keys differ")
    accum = {g: {"parameters": 0, "reference_sq": 0., "delta_sq": 0., "candidate_sq": 0.,
                 "dot": 0., "max_abs_delta": 0.} for g in ("encoder", "decoder", "segmentation_head")}
    for key in reference:
        a, b = reference[key], candidate[key]
        if a.shape != b.shape:
            raise ValueError(f"Parameter shape mismatch: {key}")
        if not torch.is_floating_point(a):
            continue
        group = group_for_key(key)
        x, y = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
        delta = y - x
        item = accum[group]
        item["parameters"] += x.numel()
        item["reference_sq"] += float(torch.dot(x, x))
        item["candidate_sq"] += float(torch.dot(y, y))
        item["delta_sq"] += float(torch.dot(delta, delta))
        item["dot"] += float(torch.dot(x, y))
        item["max_abs_delta"] = max(item["max_abs_delta"], float(delta.abs().max()))
    out = {}
    for group, item in accum.items():
        if not item["parameters"]:
            raise ValueError(f"Empty parameter group {group}")
        out[group] = {"parameters": item["parameters"],
                      "relative_l2": math.sqrt(item["delta_sq"] / item["reference_sq"]) if item["reference_sq"] else None,
                      "rms_delta": math.sqrt(item["delta_sq"] / item["parameters"]),
                      "cosine": item["dot"] / math.sqrt(item["reference_sq"] * item["candidate_sq"]) if item["reference_sq"] and item["candidate_sq"] else None,
                      "max_abs_delta": item["max_abs_delta"]}
    return out


def drift_analysis(output):
    records = manifest(output)
    reference = model_state(records["specialist"]["snapshot"])
    rows = []
    for name in NAMES[1:]:
        best = model_state(records[name]["snapshot"])
        for group, values in parameter_drift(reference, best).items():
            rows.append({"experiment": name, "checkpoint": "best", "epoch": records[name]["epoch_zero_based"] + 1,
                         "group": group, **values})
        latest = records[name].get("latest_snapshot")
        if latest:
            saved = checkpoint_read(latest)
            state = saved["model"]
            for group, values in parameter_drift(reference, state).items():
                rows.append({"experiment": name, "checkpoint": "latest", "epoch": saved["epoch"] + 1,
                             "group": group, **values})
    write_json(Path(output) / "drift.json", rows)
    return rows


def train_logs(output):
    out = {}
    for name in RUNS:
        records = {}
        for kind in ("training", "validation"):
            path = Path(output) / "logs" / name / f"{kind}.jsonl"
            records[kind] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        out[name] = records
    return out


def crop_analysis(output):
    path = Path(output) / "logs" / "E2" / "crop_samples.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("E2 has no crop diagnostics")
    from collections import Counter
    requested, actual = Counter(r["requested"] for r in rows), Counter(r["actual"] for r in rows)
    fallback = Counter(f"{r['requested']}→{r['actual']}" for r in rows if r["requested"] != r["actual"])
    summary = {"crops": len(rows), "requested": {k: v / len(rows) for k, v in requested.items()},
               "actual": {k: v / len(rows) for k, v in actual.items()},
               "fallback_counts": dict(fallback), "fallback_fraction": sum(fallback.values()) / len(rows)}
    for region in ("et", "tc", "wt"):
        volumes = [r[f"crop_{region}_voxels"] for r in rows]
        summary[region] = {"presence_fraction": sum(v > 0 for v in volumes) / len(rows),
                           "empty_count": sum(v == 0 for v in volumes),
                           "voxel_fraction": sum(volumes) / sum(r["crop_voxels"] for r in rows)}
        positive = sorted((r for r in rows if r[f"source_{region}_voxels"] > 0),
                          key=lambda r: r[f"source_{region}_voxels"])
        summary[region]["source_volume_quartiles"] = [
            {"crops": len(indices),
             "presence_fraction": float(np.mean([positive[i][f"crop_{region}_voxels"] > 0 for i in indices])) if len(indices) else None}
            for indices in np.array_split(np.arange(len(positive)), 4)]
    audit = Path(output) / "logs" / "E2" / "original_crop_audit.json"
    if audit.exists():
        summary["original_sampler"] = json.loads(audit.read_text())
    return summary


def case_comparisons(rows):
    base = {r["case_id"]: r for r in rows["specialist"]}
    result = []
    for name in NAMES[1:]:
        for row in rows[name]:
            reference = base[row["case_id"]]
            for region in REGIONS:
                current, old = row[region], reference[region]
                if current["dice"] is None or old["dice"] is None:
                    continue
                result.append({"experiment": name, "case_id": row["case_id"], "region": region,
                               "reference_voxels": current["reference_voxels"], "baseline_dice": old["dice"],
                               "experiment_dice": current["dice"], "delta_dice": current["dice"] - old["dice"],
                               "delta_tp": current["tp"] - old["tp"], "delta_fp": current["fp"] - old["fp"],
                               "delta_fn": current["fn"] - old["fn"]})
    return result


def select_overlays(comparisons, limit=6):
    # Rank by the ET/TC mean among regions present on the same scan.
    grouped = {}
    for row in comparisons:
        if row["region"] in ("ET", "TC"):
            grouped.setdefault((row["experiment"], row["case_id"]), []).append(row["delta_dice"])
    choices = []
    for name in NAMES[1:]:
        scores = sorted(((float(np.mean(v)), case) for (experiment, case), v in grouped.items() if experiment == name))
        if scores:
            if scores[0][0] < 0:
                choices.append({"experiment": name, "case_id": scores[0][1], "kind": "regression", "mean_delta": scores[0][0]})
            if scores[-1][0] > 0:
                choices.append({"experiment": name, "case_id": scores[-1][1], "kind": "improvement", "mean_delta": scores[-1][0]})
    unique = []
    seen = set()
    for choice in sorted(choices, key=lambda x: -abs(x["mean_delta"])):
        if choice["case_id"] not in seen:
            unique.append(choice); seen.add(choice["case_id"])
    return unique[:limit]


def plot_analysis(output, rows, drift, crop, logs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    colors = [COLORS[n] for n in NAMES]
    # Pooled FP/FN and scan precision/recall use identical axes across models.
    for region in REGIONS:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for index, name in enumerate(NAMES):
            entry = summarize(rows[name])["regions"][region]
            axes[0].bar(index-.15, entry["pooled"]["fp"], .3, color="#D55E00")
            axes[0].bar(index+.15, entry["pooled"]["fn"], .3, color="#0072B2")
            p, r = entry["mean_scan_precision"], entry["mean_scan_recall"]
            if p is not None and r is not None:
                axes[1].scatter(r, p, color=colors[index], label=name)
        axes[0].set_xticks(range(4), NAMES)
        axes[0].set_ylabel(f"{region} pooled voxels (orange FP, blue FN)")
        axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean scan recall", ylabel="Mean scan precision")
        axes[1].legend()
        fig.tight_layout(); fig.savefig(output / f"{region.lower()}_fp_fn_precision_recall.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    for j, name in enumerate(NAMES):
        values = [summarize(rows[name])["regions"][r]["smallest_quartile_mean_scan_dice"] for r in REGIONS]
        ax.bar(x + (j-1.5)*.2, values, .19, label=name, color=COLORS[name])
    ax.set_xticks(x, REGIONS); ax.set_ylim(0, 1); ax.set_ylabel("Smallest reference-volume quartile mean Dice"); ax.legend()
    fig.tight_layout(); fig.savefig(output / "smallest_quartile_dice.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in NAMES[1:]:
        values = [r for r in drift if r["experiment"] == name and r["checkpoint"] == "best"]
        ax.plot(["encoder", "decoder", "segmentation_head"], [next(v["relative_l2"] for v in values if v["group"] == g) for g in ("encoder", "decoder", "segmentation_head")], marker="o", label=name, color=COLORS[name])
        latest = [r for r in drift if r["experiment"] == name and r["checkpoint"] == "latest"]
        if latest:
            ax.plot(["encoder", "decoder", "segmentation_head"],
                    [next(v["relative_l2"] for v in latest if v["group"] == g) for g in ("encoder", "decoder", "segmentation_head")],
                    linestyle="--", marker="x", color=COLORS[name], alpha=.7)
    ax.set(ylabel="Relative L2 drift from specialist", xlabel="Parameter group")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "parameter_drift.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    categories = ("et", "tc_non_et", "non_target")
    ax.bar(np.arange(3)-.2, [crop["requested"].get(c, 0) for c in categories], .4, label="requested")
    ax.bar(np.arange(3)+.2, [crop["actual"].get(c, 0) for c in categories], .4, label="actual")
    ax.set_xticks(range(3), categories); ax.set_ylabel("Fraction of E2 crop centers"); ax.legend()
    fig.tight_layout(); fig.savefig(output / "e2_sampling.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for region, color in (("et", COLORS["E2"]), ("tc", COLORS["E3"])):
        quartiles = crop[region]["source_volume_quartiles"]
        ax.plot(range(1, 5), [q["presence_fraction"] for q in quartiles],
                marker="o", color=color, label=region.upper())
    ax.set(xlabel="Source-volume quartile (smallest first)", ylabel="Crop presence fraction", ylim=(0, 1), xticks=range(1, 5))
    ax.legend(); fig.tight_layout(); fig.savefig(output / "e2_small_region_exposure.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in NAMES[1:]:
        train, val = logs[name]["training"], logs[name]["validation"]
        axes[0].plot([r["epoch"]+1 for r in train], [r["loss"] for r in train], label=name, color=COLORS[name])
        axes[1].plot([r["epoch"]+1 for r in val], [r["et_tc_mean_scan_dice"] for r in val], marker="o", label=name, color=COLORS[name])
    axes[0].set(xlabel="Epoch", ylabel="Training objective (different loss scales)")
    axes[1].set(xlabel="Epoch", ylabel="Validation ET/TC mean scan Dice", ylim=(0, 1))
    axes[0].legend(); axes[1].legend(); fig.tight_layout(); fig.savefig(output / "optimization.png", dpi=150); plt.close(fig)


def analyze(output):
    records = manifest(output)
    rows = load_rows(output)
    directory = Path(output) / "analysis"
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Analysis already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    # Reuse the repository's existing comparison plots and scan aggregation.
    compare({name: Path(output) / "scans" / name for name in NAMES}, directory / "shared")
    drift = drift_analysis(output)
    crop = crop_analysis(output)
    logs = train_logs(output)
    comparisons = case_comparisons(rows)
    summaries = {name: summarize(rows[name], rows["specialist"] if name != "specialist" else None) for name in NAMES}
    write_json(directory / "summaries.json", summaries)
    write_json(directory / "e2_sampling.json", crop)
    write_json(directory / "optimization.json", logs)
    write_json(directory / "overlay_selection.json", select_overlays(comparisons))
    with (directory / "paired_scans.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    table = []
    for name, summary in summaries.items():
        for region in REGIONS:
            x = summary["regions"][region]
            table.append({"experiment": name, "region": region,
                          "mean_scan_dice": x["mean_scan_dice"],
                          "delta_dice_vs_specialist": x["mean_scan_dice"]-summaries["specialist"]["regions"][region]["mean_scan_dice"],
                          "mean_scan_precision": x["mean_scan_precision"], "mean_scan_recall": x["mean_scan_recall"],
                          "pooled_tp": x["pooled"]["tp"], "pooled_fp": x["pooled"]["fp"], "pooled_fn": x["pooled"]["fn"],
                          "pooled_volume_ratio": x["pooled_volume_ratio"],
                          "smallest_quartile_dice": x["smallest_quartile_mean_scan_dice"],
                          "zero_overlap_cases": x["zero_overlap_cases"],
                          "improved_scans": summary.get("paired", {}).get(region, {}).get("improved"),
                          "regressed_scans": summary.get("paired", {}).get(region, {}).get("regressed")})
    with (directory / "diagnostic_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    with (directory / "parameter_drift.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(drift[0])); writer.writeheader(); writer.writerows(drift)
    plot_analysis(directory, rows, drift, crop, logs)
    return summaries


def feature_scores(embeddings, labels):
    z = torch.nn.functional.normalize(torch.as_tensor(embeddings, dtype=torch.float32), dim=1)
    y = torch.as_tensor(labels, dtype=torch.long)
    similarity = z @ z.T
    same = y[:, None].eq(y[None, :])
    eye = torch.eye(len(y), dtype=torch.bool)
    within = same & ~eye
    between = ~same
    matrix = []
    for i in range(4):
        line = []
        for j in range(4):
            selected = (y[:, None] == i) & (y[None, :] == j)
            if i == j: selected &= ~eye
            line.append(float(similarity[selected].mean()) if selected.any() else None)
        matrix.append(line)
    valid = within.any(1) & between.any(1)
    nearest = similarity.masked_fill(eye, -torch.inf).argmax(1)
    return {"samples": len(y), "class_counts": {CLASSES[i]: int((y == i).sum()) for i in range(4)},
            "within_cosine": float(similarity[within].mean()) if within.any() else None,
            "between_cosine": float(similarity[between].mean()) if between.any() else None,
            "separation_margin": float(similarity[within].mean()-similarity[between].mean()) if within.any() and between.any() else None,
            "nearest_neighbor_accuracy": float((y[nearest][valid] == y[valid]).float().mean()) if valid.any() else None,
            "cosine_matrix": matrix}


def features(output, device, max_cases=8, samples_per_class=64):
    records = manifest(output)
    destination = Path(output) / "features"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cfg = read_config(CONFIGS["E5"])
    args = runtime_args(cfg, test_mode=True)
    dataset = get_loader(args).dataset
    ids = case_ids(args)
    models = {name: build_loaded(name, records, device)[0] for name in NAMES}
    embeddings = {name: [] for name in NAMES}
    labels_all, case_all, per_case = [], [], []
    for index in range(len(dataset)):
        if len(per_case) >= max_cases:
            break
        batch = dataset[index]
        image, target = batch["image"], batch["label"]
        if hasattr(image, "as_tensor"): image = image.as_tensor()
        if hasattr(target, "as_tensor"): target = target.as_tensor()
        wt = (target[1] > .5).nonzero()
        center = wt.float().mean(0).long().tolist() if len(wt) else [s//2 for s in image.shape[1:]]
        starts = [min(max(c-48, 0), s-96) for c, s in zip(center, image.shape[1:])]
        slices = tuple(slice(s, s+96) for s in starts)
        image = image[(...,)+slices][None].to(device)
        target = target[(...,)+slices][None].to(device)
        row = {}
        with torch.inference_mode():
            for name, model in models.items():
                with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                    _, feature = capture_encoder2(model, image)
                if hasattr(feature, "as_tensor"): feature = feature.as_tensor()
                if name == "specialist":
                    labels, valid = exclusive_tissue_labels(target, output_size=feature.shape[2:], exclude_ambiguous_boundaries=True)
                    flat = labels.reshape(-1)
                    generator = torch.Generator(device=device.type).manual_seed(12345+index)
                    # Class-balanced, identical positions for both models.
                    selected = []
                    for cls in range(4):
                        candidates = ((flat == cls) & valid.reshape(-1)).nonzero().flatten()
                        order = torch.randperm(len(candidates), device=device, generator=generator)
                        selected.append(candidates[order[:samples_per_class]])
                    positions = torch.cat(selected)
                    if len(positions) < 8 or len(torch.unique(flat[positions])) < 2:
                        break
                    selected_labels = flat[positions].cpu().numpy()
                z = gather_spatial(feature, positions).float().cpu()
                embeddings[name].append(z)
                row[name] = feature_scores(z, selected_labels)
        if len(row) != len(NAMES):
            continue
        labels_all.extend(selected_labels.tolist())
        case_all.extend([ids[index]]*len(selected_labels))
        per_case.append({"case_id": ids[index], "crop_start": starts, "classes": row})
        print(f"features {len(per_case)}/{max_cases}: {ids[index]}", flush=True)
    if not per_case:
        raise RuntimeError("No valid fixed validation feature crops")
    arrays = {name: torch.cat(values).numpy() for name, values in embeddings.items()}
    labels_np = np.asarray(labels_all)
    np.savez_compressed(destination / "fixed_feature_samples.npz", labels=labels_np,
                        case_ids=np.asarray(case_all), **arrays)
    aggregate = {name: feature_scores(value, labels_np) for name, value in arrays.items()}
    write_json(destination / "feature_separation.json", {"aggregate": aggregate, "per_case": per_case,
        "note": "Raw encoder2 features; same scans, crops, tissue positions and common PCA basis. Spatially correlated neighbors may inflate kNN accuracy."})
    plot_features(destination, arrays, labels_np)


def plot_features(destination, arrays, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    combined = np.concatenate([arrays[name] for name in NAMES])
    centered = combined - combined.mean(0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ basis[:2].T
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    colors = ("#333333", "#009E73", "#0072B2", "#D55E00")
    for ax, points, name in zip(axes.flat, np.split(projected, len(NAMES)), NAMES):
        for cls in range(4):
            mask = labels == cls
            ax.scatter(points[mask, 0], points[mask, 1], s=5, alpha=.3, color=colors[cls], label=CLASSES[cls])
        ax.set(xlabel="Common PC1", ylabel="Common PC2", title=name)
    axes.flat[-1].legend(fontsize=8); fig.tight_layout(); fig.savefig(destination / "fixed_validation_pca.png", dpi=150); plt.close(fig)
    data = json.loads((destination / "feature_separation.json").read_text())["aggregate"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, name in zip(axes.flat, NAMES):
        matrix = np.array([[x if x is not None else np.nan for x in line] for line in data[name]["cosine_matrix"]])
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(4), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(4), CLASSES); ax.set_title(name)
    fig.colorbar(im, ax=axes, label="Cosine similarity")
    fig.savefig(destination / "cosine_matrices.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def overlays(output, device):
    records = manifest(output)
    selection_path = Path(output) / "analysis" / "overlay_selection.json"
    if not selection_path.exists(): raise FileNotFoundError("Run analyze before overlays")
    selected = json.loads(selection_path.read_text())
    destination = Path(output) / "overlays"
    if destination.exists() and any(destination.iterdir()): raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cfg = read_config(CONFIGS["E2"]); args = runtime_args(cfg, test_mode=True)
    dataset = get_loader(args).dataset; ids = case_ids(args)
    by_id = {case_id: i for i, case_id in enumerate(ids)}
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    for choice in selected:
        case_id = choice["case_id"]
        batch = dataset[by_id[case_id]]
        image, target = batch["image"], batch["label"]
        if hasattr(image, "as_tensor"): image = image.as_tensor()
        if hasattr(target, "as_tensor"): target = target.as_tensor()
        masks = {}
        with torch.inference_mode():
            for name in NAMES:
                model, cfg = build_loaded(name, records, device)
                with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                    logits = sliding_window_inference(image[None].to(device), (96,96,96),
                        cfg["validation"]["sw_batch_size"], model, overlap=cfg["validation"]["infer_overlap"])
                masks[name] = (torch.sigmoid(logits.float()).cpu()[0] >= .5).numpy()
                del model
                if device.type == "cuda": torch.cuda.empty_cache()
        truth = target.numpy() > .5
        z = int(np.argmax(truth[0].sum((0,1))+truth[2].sum((0,1))))
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
        for row, (region, channel) in enumerate((("ET",2),("TC",0))):
            for col, name in enumerate(NAMES):
                ax=axes[row,col]
                ax.imshow(image[0,:,:,z].numpy().T,cmap="gray",origin="lower")
                if truth[channel,:,:,z].any(): ax.contour(truth[channel,:,:,z].T,levels=[.5],colors=["#009E73"],linewidths=1)
                if masks[name][channel,:,:,z].any(): ax.contour(masks[name][channel,:,:,z].T,levels=[.5],colors=["#D55E00"],linewidths=1)
                ax.set_title(f"{name} {region}")
        fig.suptitle(f"{case_id}: {choice['experiment']} {choice['kind']} (reference green, prediction orange)")
        fig.tight_layout();fig.savefig(destination / f"{case_id}.png",dpi=130);plt.close(fig)
        print(f"overlay {case_id}",flush=True)
    write_json(destination / "selection.json", selected)


def report(output):
    output = Path(output)
    summaries = json.loads((output / "analysis" / "summaries.json").read_text())
    drift = json.loads((output / "drift.json").read_text())
    crop = json.loads((output / "analysis" / "e2_sampling.json").read_text())
    logs = json.loads((output / "analysis" / "optimization.json").read_text())
    feature_path = output / "features" / "feature_separation.json"
    features_data = json.loads(feature_path.read_text()) if feature_path.exists() else None
    base = summaries["specialist"]
    lines = ["# E2/E3/E5 missing-T1c diagnosis", "", "## Confirmed measurements", "",
             "The table uses mean scan Dice over nonempty references. Pooled TP/FP/FN are voxel counts and are separate measures.", "",
             "| Model | ET | TC | WT | ET/TC mean | Δ ET/TC |", "|---|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        s=summaries[name];delta=s["et_tc_mean_scan_dice"]-base["et_tc_mean_scan_dice"]
        lines.append(f"| {name} | {s['regions']['ET']['mean_scan_dice']:.4f} | {s['regions']['TC']['mean_scan_dice']:.4f} | {s['regions']['WT']['mean_scan_dice']:.4f} | {s['et_tc_mean_scan_dice']:.4f} | {delta:+.4f} |")
    lines += ["", "See `analysis/diagnostic_comparison.csv` for TP, FP, FN, precision, recall, volume ratio, small-region Dice, zero overlaps and paired scan changes.", ""]
    for name in NAMES[1:]:
        lines.append(f"### {name} error changes versus specialist")
        lines.append("")
        for region in REGIONS:
            old, new = base["regions"][region], summaries[name]["regions"][region]
            paired = summaries[name]["paired"][region]
            precision_delta = (new["mean_scan_precision"]-old["mean_scan_precision"]
                               if new["mean_scan_precision"] is not None and old["mean_scan_precision"] is not None else None)
            precision_text = f"{precision_delta:+.4f}" if precision_delta is not None else "undefined"
            lines.append(
                f"- {region}: ΔTP {new['pooled']['tp']-old['pooled']['tp']:+,}; "
                f"ΔFP {new['pooled']['fp']-old['pooled']['fp']:+,}; "
                f"ΔFN {new['pooled']['fn']-old['pooled']['fn']:+,}; "
                f"Δprecision {precision_text}; Δrecall {new['mean_scan_recall']-old['mean_scan_recall']:+.4f}; "
                f"volume ratio {old['pooled_volume_ratio']:.3f}→{new['pooled_volume_ratio']:.3f}; "
                f"smallest-quartile Dice {old['smallest_quartile_mean_scan_dice']:.4f}→{new['smallest_quartile_mean_scan_dice']:.4f}; "
                f"zero-overlap {old['zero_overlap_cases']}→{new['zero_overlap_cases']}; "
                f"improved/regressed scans {paired['improved']}/{paired['regressed']}."
            )
        lines.append("")
    lines.append(f"E2 requested centers: {crop['requested']}; actual centers: {crop['actual']}. Fallback fraction: {crop['fallback_fraction']:.1%}.")
    for region in ("et","tc"):
        x=crop[region];lines.append(f"E2 {region.upper()} crop presence {x['presence_fraction']:.1%}; voxel fraction {x['voxel_fraction']:.2%}; empty crops {x['empty_count']}.")
    lines += ["", "## Optimization and parameter drift", ""]
    for name in NAMES[1:]:
        values={r['group']:r['relative_l2'] for r in drift if r['experiment']==name and r['checkpoint']=='best'}
        lines.append(f"{name} best-checkpoint relative L2 drift: encoder {values['encoder']:.4g}, decoder {values['decoder']:.4g}, segmentation head {values['segmentation_head']:.4g}.")
    lines.append("Training and validation trajectories are plotted in `analysis/optimization.png`. Loss scales differ between E3 and Dice-based experiments; compare trends within each run.")
    for name in NAMES[1:]:
        best_rows={r['group']:r for r in drift if r['experiment']==name and r['checkpoint']=='best'}
        latest_rows={r['group']:r for r in drift if r['experiment']==name and r['checkpoint']=='latest'}
        if not latest_rows:
            continue
        validation={r['epoch']+1:r for r in logs[name]['validation']}
        best_epoch=next(iter(best_rows.values()))['epoch']
        latest_epoch=next(iter(latest_rows.values()))['epoch']
        if best_epoch in validation and latest_epoch in validation:
            score_delta=validation[latest_epoch]['et_tc_mean_scan_dice']-validation[best_epoch]['et_tc_mean_scan_dice']
            changes={g:latest_rows[g]['relative_l2']-best_rows[g]['relative_l2'] for g in best_rows}
            lines.append(f"{name} two-point drift/validation check (epochs {best_epoch}→{latest_epoch}): "
                         f"ΔET/TC Dice {score_delta:+.4f}; " + ", ".join(f"Δ{g} relative L2 {v:+.4g}" for g,v in changes.items()) + ".")
        else:
            lines.append(f"{name}: latest checkpoint epoch {latest_epoch} has no matching pinned validation record; drift and validation cannot be paired at that time.")
    lines.append("Only best and latest checkpoints are retained. Two points, when available, are descriptive and cannot establish a drift–degradation correlation or causality.")
    lines += ["", "## E5 tissue-feature discrimination", ""]
    if features_data:
        for name in NAMES:
            x=features_data['aggregate'][name]
            lines.append(f"{name}: within-class cosine {x['within_cosine']:.4f}; between-class cosine {x['between_cosine']:.4f}; separation margin {x['separation_margin']:.4f}; nearest-neighbor accuracy {x['nearest_neighbor_accuracy']:.4f}.")
        lines.append("All four models use raw encoder2 features, the same fixed validation tissue positions and a common PCA basis. Visual clustering alone is not evidence of segmentation improvement.")
        old=features_data['aggregate']['specialist']['separation_margin']
        for name in NAMES[1:]:
            new=features_data['aggregate'][name]['separation_margin']
            if old is not None and new is not None:
                lines.append(f"{name} minus specialist separation margin: {new-old:+.4f}. "
                             + ("This supports improved raw-feature discrimination on these samples, subject to paired case consistency."
                                if new > old else "This suggests feature-separation damage on these samples, but does not establish a causal mechanism for Dice."))
    else:
        lines.append("Feature extraction has not been run; no representation-learning conclusion is available.")
    e5_train=logs['E5']['training']
    if e5_train:
        latest=e5_train[-1]
        lines.append(f"Latest logged E5 SupCon contribution: {latest['weighted_contrastive']:.4f}; valid anchors per epoch: {latest['valid_anchors']}.")
    lines += ["", "## Interpretation and smallest next experiment", ""]
    e3=summaries['E3']['regions']
    if all(e3[r]['pooled']['fp'] < base['regions'][r]['pooled']['fp'] and
           e3[r]['pooled']['fn'] > base['regions'][r]['pooled']['fn'] for r in ('ET','TC')):
        lines.append("E3 confirms an ET/TC FP-to-FN trade-off in pooled voxel counts. Inspect small-quartile recall and zero-overlap changes before attributing lower Dice to suppressed small predictions.")
    else:
        lines.append("E3 does not show a uniform ET/TC pooled FP-to-FN trade-off; inspect the per-region table before assigning a mechanism.")
    if crop['fallback_fraction'] > .2:
        lines.append("E2 fallback exceeds 20% of crops, so realized sampling differs materially from requested probabilities. This is a plausible dilution mechanism, not a proven cause of lower Dice.")
    else:
        lines.append("E2 fallback is limited; crop exposure alone does not explain its Dice difference.")
    if features_data and features_data['aggregate']['E5']['separation_margin'] is not None and features_data['aggregate']['specialist']['separation_margin'] is not None and features_data['aggregate']['E5']['separation_margin'] > features_data['aggregate']['specialist']['separation_margin']:
        lines.append("Smallest next experiment: repeat E5 from the epoch-279 specialist with only λ_supcon reduced from 0.02 to 0.01. Keep crop policy, optimizer, schedule, split, and evaluation fixed to test whether a smaller auxiliary gradient preserves discrimination while improving Dice.")
    else:
        lines.append("Smallest next experiment: run one segmentation-only control from the same specialist with only the learning rate reduced to 5e-6. Keep the original crop policy and validation fixed to test whether fine-tuning drift is the dominant issue.")
    lines.append("")
    write_path=output / "DIAGNOSTIC_REPORT.md"
    if write_path.exists(): raise FileExistsError(write_path)
    write_path.write_text("\n".join(lines))
    return write_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("snapshot","collect","analyze","features","overlays","report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--feature-cases", type=int, default=8)
    parser.add_argument("--samples-per-class", type=int, default=64)
    args=parser.parse_args()
    if args.feature_cases < 1 or args.samples_per_class < 2:
        parser.error("feature-cases must be >=1 and samples-per-class >=2")
    if args.stage in ("collect","features","overlays") and args.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose --device cpu only if intentional")
    if args.stage=="snapshot": snapshot(args.output)
    elif args.stage=="collect": collect(args.output,torch.device(args.device))
    elif args.stage=="analyze": analyze(args.output)
    elif args.stage=="features": features(args.output,torch.device(args.device),args.feature_cases,args.samples_per_class)
    elif args.stage=="overlays": overlays(args.output,torch.device(args.device))
    else: print(report(args.output))


if __name__=="__main__": main()
