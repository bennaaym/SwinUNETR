"""Shared, scan-level evaluation for the missing-T1c experiments.

Inference is opt-in via ``experiments.py evaluate``. Summaries and plots use saved
JSON rows and therefore need no second inference pass.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

REGIONS = {"ET": 2, "TC": 0, "WT": 1}
COLORS = {"specialist": "#333333", "E2": "#0072B2", "E3": "#D55E00", "E5": "#009E73",
          "E5-LowSupCon": "#CC79A7"}


def scan_metrics(prediction, reference, case_id):
    pred = torch.as_tensor(prediction).bool()
    ref = torch.as_tensor(reference).bool()
    if pred.shape != ref.shape or pred.shape[0] != 3:
        raise ValueError("Expected matching [TC,WT,ET,...] masks")
    row = {"case_id": case_id}
    for name, channel in REGIONS.items():
        row[name] = region_metrics(pred[channel], ref[channel])
    return row


def region_metrics(prediction, reference):
    p, r = torch.as_tensor(prediction).bool(), torch.as_tensor(reference).bool()
    if p.shape != r.shape:
        raise ValueError("Prediction/reference region shapes differ")
    tp = int((p & r).sum())
    fp = int((p & ~r).sum())
    fn = int((~p & r).sum())
    return region_metrics_from_counts(tp, fp, fn)


def region_metrics_from_counts(tp, fp, fn):
    """Use the shared scoring convention with precomputed voxel counts."""
    tp, fp, fn = int(tp), int(fp), int(fn)
    nref = tp + fn
    npred = tp + fp
    return {
        "tp": tp, "fp": fp, "fn": fn, "reference_voxels": nref,
        "predicted_voxels": npred,
        "dice": 2 * tp / (2 * tp + fp + fn) if nref else None,
        "precision": tp / npred if npred else None,
        "recall": tp / nref if nref else None,
        "volume_ratio": npred / nref if nref else None,
        "fp_per_100_reference": 100 * fp / nref if nref else None,
        "fn_per_100_reference": 100 * fn / nref if nref else None,
        "prediction_on_negative": bool(npred) if not nref else None,
        "zero_overlap": bool(tp == 0) if nref else None,
    }

def summarize(rows, baseline=None):
    out = {"scans": len(rows), "regions": {}}
    for name in REGIONS:
        nonempty = [r[name] for r in rows if r[name]["reference_voxels"]]
        sums = {field: sum(r[name][field] for r in rows) for field in ("tp", "fp", "fn", "reference_voxels", "predicted_voxels")}
        volumes = np.array([r["reference_voxels"] for r in nonempty])
        dice = np.array([r["dice"] for r in nonempty])
        quartiles = []
        if len(nonempty):
            # Rank-based quartiles give deterministic groups when volumes tie.
            for indices in np.array_split(np.argsort(volumes, kind="stable"), 4):
                quartiles.append({"n": len(indices), "mean_dice": float(dice[indices].mean()) if len(indices) else None,
                                  "mean_recall": float(np.mean([nonempty[i]["recall"] for i in indices])) if len(indices) else None,
                                  "zero_overlap_cases": sum(nonempty[i]["zero_overlap"] for i in indices),
                                  "max_reference_voxels": int(volumes[indices].max()) if len(indices) else None})
        out["regions"][name] = {
            "mean_scan_dice": float(dice.mean()) if len(dice) else None,
            "mean_scan_precision": float(np.mean([r["precision"] for r in nonempty if r["precision"] is not None])) if any(r["precision"] is not None for r in nonempty) else None,
            "mean_scan_recall": float(np.mean([r["recall"] for r in nonempty])) if nonempty else None,
            "zero_overlap_cases": sum(r["zero_overlap"] for r in nonempty),
            "negative_scans_with_prediction": sum(r[name]["prediction_on_negative"] for r in rows if not r[name]["reference_voxels"]),
            "quartiles": quartiles, "pooled": sums,
            "smallest_quartile_mean_scan_dice": quartiles[0]["mean_dice"] if quartiles else None,
            "pooled_volume_ratio": sums["predicted_voxels"] / sums["reference_voxels"] if sums["reference_voxels"] else None,
        }
    means = [out["regions"][n]["mean_scan_dice"] for n in REGIONS]
    out["et_tc_mean_scan_dice"] = float(np.mean(means[:2])) if all(x is not None for x in means[:2]) else None
    out["all_mean_scan_dice"] = float(np.mean(means)) if all(x is not None for x in means) else None
    if baseline is not None:
        base = {r["case_id"]: r for r in baseline}
        if set(base) != {r["case_id"] for r in rows}:
            raise ValueError("Baseline and experiment case IDs differ")
        out["paired"] = {}
        for name in REGIONS:
            pairs = [(r[name]["dice"], base[r["case_id"]][name]["dice"]) for r in rows]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            out["paired"][name] = {"improved": sum(a > b for a, b in pairs), "regressed": sum(a < b for a, b in pairs), "tied": sum(a == b for a, b in pairs)}
    return out


def save_results(directory, rows, baseline=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "per_scan.json").write_text(json.dumps(rows, indent=2))
    summary = summarize(rows, baseline)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def compare(directories, output):
    """Regenerate a consolidated table and fixed-style figures from saved rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = {name: json.loads((Path(path) / "per_scan.json").read_text()) for name, path in directories.items()}
    baseline = rows["specialist"]
    summaries = {name: summarize(value, baseline if name != "specialist" else None) for name, value in rows.items()}
    (output / "comparison.json").write_text(json.dumps(summaries, indent=2))
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["experiment", "ET", "TC", "WT", "ET_TC_mean", "all_mean"])
        for name, summary in summaries.items():
            writer.writerow([name, *(summary["regions"][r]["mean_scan_dice"] for r in REGIONS), summary["et_tc_mean_scan_dice"], summary["all_mean_scan_dice"]])
    names = list(rows)
    x = np.arange(len(names))
    for field, ylabel, filename in (("mean_scan_dice", "Mean scan Dice", "dice.png"), ("fp", "Pooled voxels", "false_positives.png"), ("fn", "Pooled voxels", "false_negatives.png"), ("pooled_volume_ratio", "Predicted/reference volume", "volume_ratio.png")):
        fig, ax = plt.subplots(figsize=(7, 4))
        for j, region in enumerate(REGIONS):
            vals = [summaries[n]["regions"][region]["pooled"].get(field) if field in ("fp", "fn") else summaries[n]["regions"][region][field] for n in names]
            ax.bar(x + (j-1)*0.24, vals, width=0.23, label=region)
        ax.set_xticks(x, names)
        ax.set_ylabel(ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)
    for region in REGIONS:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, cases in rows.items():
            selected = [r[region] for r in cases if r[region]["reference_voxels"]]
            ax.scatter([r["reference_voxels"] for r in selected], [r["dice"] for r in selected], s=8, alpha=.35, label=name, color=COLORS.get(name))
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Reference voxels")
        ax.set_ylabel(f"{region} scan Dice")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{region.lower()}_dice_vs_volume.png", dpi=150)
        plt.close(fig)
    for region in ("ET", "TC"):
        fig, ax = plt.subplots(figsize=(6, 4))
        offsets = np.linspace(-.3, .3, len(names))
        for offset, name in zip(offsets, names):
            quartiles = summaries[name]["regions"][region]["quartiles"]
            ax.bar(np.arange(1, 5) + offset,
                   [q["mean_dice"] if q["mean_dice"] is not None else np.nan for q in quartiles],
                   width=.6 / len(names), label=name, color=COLORS.get(name))
        ax.set_xticks(range(1, 5))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Reference-volume quartile (smallest first)")
        ax.set_ylabel(f"{region} mean scan Dice")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{region.lower()}_quartiles.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    for name in names:
        for region, marker in (("ET", "o"), ("TC", "s")):
            r = summaries[name]["regions"][region]
            if r["mean_scan_precision"] is not None and r["mean_scan_recall"] is not None:
                ax.scatter(r["mean_scan_recall"], r["mean_scan_precision"], marker=marker,
                           color=COLORS.get(name), label=f"{name} {region}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean scan recall", ylabel="Mean scan precision")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "precision_recall.png", dpi=150)
    plt.close(fig)
    for name, directory in directories.items():
        training = Path(directory).parent / "training.jsonl"
        validation = Path(directory).parent / "validation.jsonl"
        if not training.exists():
            continue
        train_rows = [json.loads(line) for line in training.read_text().splitlines()]
        val_rows = [json.loads(line) for line in validation.read_text().splitlines()] if validation.exists() else []
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        axes[0].plot([r["epoch"] + 1 for r in train_rows], [r["segmentation"] for r in train_rows], label="segmentation")
        if name in ("E5", "E5-LowSupCon"):
            axes[0].plot([r["epoch"] + 1 for r in train_rows], [r["contrastive"] for r in train_rows], label="SupCon")
        axes[0].set(xlabel="Epoch", ylabel="Training loss")
        axes[0].legend()
        axes[1].plot([r["epoch"] + 1 for r in val_rows], [r["et_tc_mean_scan_dice"] for r in val_rows], marker="o")
        axes[1].set(xlabel="Epoch", ylabel="Validation ET/TC mean scan Dice", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(output / f"{name.lower()}_curves.png", dpi=150)
        plt.close(fig)
        if name in ("E5", "E5-LowSupCon") and train_rows:
            labels = ("background", "wt_only", "tc_only", "et")
            fig, ax = plt.subplots(figsize=(6, 4))
            for label in labels:
                ax.plot([r["epoch"] + 1 for r in train_rows],
                        [r.get(f"samples_{label}", 0) for r in train_rows], label=label)
            ax.set(xlabel="Epoch", ylabel="Mean sampled features per crop")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / f"{name.lower().replace('-', '_')}_class_samples.png", dpi=150)
            plt.close(fig)
            matrix = np.array([[train_rows[-1].get(f"cosine_{i}_{j}", np.nan) for j in range(4)] for i in range(4)])
            fig, ax = plt.subplots(figsize=(5, 4))
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(range(4), labels, rotation=45, ha="right")
            ax.set_yticks(range(4), labels)
            fig.colorbar(image, ax=ax, label="Mean cosine similarity")
            fig.tight_layout()
            fig.savefig(output / f"{name.lower().replace('-', '_')}_cosine_matrix.png", dpi=150)
            plt.close(fig)
    crop_log = Path(directories.get("E2", "")) .parent / "crop_samples.jsonl"
    if crop_log.exists():
        samples = [json.loads(line) for line in crop_log.read_text().splitlines()]
        fig, ax = plt.subplots(figsize=(6, 4))
        categories = ("et", "tc_non_et", "non_target")
        ax.bar(np.arange(3) - .2, [sum(r["requested"] == n for r in samples) / len(samples) for n in categories], .4, label="requested")
        ax.bar(np.arange(3) + .2, [sum(r["actual"] == n for r in samples) / len(samples) for n in categories], .4, label="actual")
        ax.set_xticks(range(3), categories)
        ax.set_ylabel("Fraction of crops")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "e2_crop_centers.png", dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        for region, color in (("et", COLORS["E2"]), ("tc", COLORS["E3"])):
            positive = [r for r in samples if r[f"source_{region}_voxels"] > 0]
            ordered = sorted(positive, key=lambda row: row[f"source_{region}_voxels"])
            groups = np.array_split(np.arange(len(ordered)), 4)
            coverage = [np.mean([ordered[i][f"crop_{region}_voxels"] > 0 for i in indices]) if len(indices) else np.nan for indices in groups]
            ax.plot(range(1, 5), coverage, marker="o", label=region.upper(), color=color)
        ax.set(xlabel="Source reference-volume quartile", ylabel="Fraction of crops containing region", ylim=(0, 1), xticks=range(1, 5))
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "e2_crop_coverage_quartiles.png", dpi=150)
        plt.close(fig)
        audit_path = crop_log.parent / "original_crop_audit.json"
        if audit_path.exists():
            original = json.loads(audit_path.read_text())
            fig, ax = plt.subplots(figsize=(6, 4))
            labels = ("ET", "TC", "WT")
            ax.bar(np.arange(3) - .2, [original["contains"][n] / original["crops"] for n in labels], .4, label="original")
            ax.bar(np.arange(3) + .2, [np.mean([r[f"crop_{n.lower()}_voxels"] > 0 for r in samples]) for n in labels], .4, label="E2")
            ax.set_xticks(range(3), labels)
            ax.set(ylabel="Fraction of sampled crops containing region", ylim=(0, 1))
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / "original_vs_e2_crop_coverage.png", dpi=150)
            plt.close(fig)
    return summaries
