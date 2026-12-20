#!/usr/bin/env python3
"""Manual, patient-split threshold calibration for specialist and E5.

Cache runs full Fold-2 inference once per supplied checkpoint. Sweep reads only
cached float32 sigmoid probabilities and ground truth; it never runs inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from experiments import CONFIGS, read_config, runtime_args
from models import build_model
from shared_evaluation import REGIONS, region_metrics_from_counts, summarize
from utils.checkpoint import load_model_weights
from utils.data_utils import datafold_read, get_loader

MODELS = ("specialist", "E5")
GRID = tuple(round(.30 + .05*i, 2) for i in range(13))


def patient_id(case_id):
    return case_id.rsplit("-", 1)[0]


def patient_split(case_ids, seed=12345, calibration_fraction=.5):
    patients = sorted({patient_id(case) for case in case_ids})
    if len(patients) < 2 or not 0 < calibration_fraction < 1:
        raise ValueError("Need at least two patients and a split fraction in (0,1)")
    random.Random(seed).shuffle(patients)
    count = max(1, min(len(patients)-1, round(len(patients)*calibration_fraction)))
    calibration = set(patients[:count])
    heldout = set(patients[count:])
    assert calibration.isdisjoint(heldout)
    return {"calibration": [case for case in case_ids if patient_id(case) in calibration],
            "heldout": [case for case in case_ids if patient_id(case) in heldout]}


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def cache(output, model_name, checkpoint_path, device):
    output = Path(output)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    directory = output / "cache" / model_name
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "metadata.json"
    identity = {"checkpoint": str(checkpoint_path.resolve()), "checkpoint_size": checkpoint_path.stat().st_size,
                "model": model_name, "dtype": "float32", "threshold_policy": "independent_channels_no_hierarchy_projection"}
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing != identity:
            raise ValueError(f"Existing cache has a different checkpoint or protocol: {meta_path}")
    else:
        _atomic_json(meta_path, identity)
    cfg = read_config(CONFIGS["E5"])
    args = runtime_args(cfg, test_mode=True)
    loader = get_loader(args)
    _, cases = datafold_read(args.json_list, args.data_dir, fold=2)
    model = build_model(args).to(device)
    load_model_weights(str(checkpoint_path), model, fold=2, role=f"calibration {model_name}")
    model.eval()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            case_id = Path(cases[index]["label"]).name.removesuffix("-seg.nii.gz")
            destination = directory / f"{case_id}.npz"
            if destination.exists():
                continue
            image = batch["image"].to(device)
            if hasattr(image, "as_tensor"): image = image.as_tensor()
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = sliding_window_inference(image, (96,96,96), cfg["validation"]["sw_batch_size"],
                                                  model, overlap=cfg["validation"]["infer_overlap"])
            probabilities = torch.sigmoid(logits.float()).cpu()[0].numpy()
            truth = torch.as_tensor(batch["label"][0]).bool().numpy()
            temporary = destination.with_suffix(".tmp.npz")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, probabilities=probabilities, target=truth)
            os.replace(temporary, destination)
            print(f"{model_name} cached {index+1}/{len(cases)} {case_id}", flush=True)
    return directory


def _case_metrics(cache_dir, case_ids):
    result = {}
    for case_id in case_ids:
        with np.load(Path(cache_dir) / f"{case_id}.npz") as saved:
            probs = saved["probabilities"]
            target = saved["target"]
        if probs.shape != target.shape or probs.shape[0] != 3 or probs.dtype != np.float32:
            raise ValueError(f"Invalid probability cache for {case_id}")
        row = {}
        for region, channel in REGIONS.items():
            thresholds = (0.5,) if region == "WT" else GRID
            truth = target[channel].astype(bool, copy=False)
            boundaries = np.concatenate((np.array([-np.inf], dtype=np.float32),
                                         np.asarray(thresholds, dtype=np.float32),
                                         np.array([np.inf], dtype=np.float32)))
            positives = np.histogram(probs[channel][truth], bins=boundaries)[0]
            negatives = np.histogram(probs[channel][~truth], bins=boundaries)[0]
            total_positive = int(positives.sum())
            row[region] = {}
            for index, threshold in enumerate(thresholds):
                tp = int(positives[index + 1:].sum())
                fp = int(negatives[index + 1:].sum())
                row[region][threshold] = region_metrics_from_counts(tp, fp, total_positive - tp)
        result[case_id] = row
    return result


def _rows_for(metrics, cases, et_threshold, tc_threshold):
    return [{"case_id": case_id,
             "ET": metrics[case_id]["ET"][et_threshold],
             "TC": metrics[case_id]["TC"][tc_threshold],
             "WT": metrics[case_id]["WT"][.5]} for case_id in cases]


def _flatten(model, subset, et, tc, summary):
    row = {"model": model, "subset": subset, "et_threshold": et, "tc_threshold": tc,
           "wt_threshold": .5, "et_tc_mean_scan_dice": summary["et_tc_mean_scan_dice"],
           "all_mean_scan_dice": summary["all_mean_scan_dice"], "scans": summary["scans"]}
    for region in REGIONS:
        item = summary["regions"][region]
        prefix = region.lower()
        for field in ("mean_scan_dice", "mean_scan_precision", "mean_scan_recall", "pooled_volume_ratio",
                      "smallest_quartile_mean_scan_dice", "zero_overlap_cases", "negative_scans_with_prediction"):
            row[f"{prefix}_{field}"] = item[field]
        for field in ("tp", "fp", "fn"):
            row[f"{prefix}_{field}"] = item["pooled"][field]
    return row


def choose_threshold(rows):
    candidates = [r for r in rows if r["subset"] == "calibration"]
    if not candidates:
        raise ValueError("No calibration rows")
    # Tie-break toward unchanged 0.5 thresholds to limit unnecessary tuning.
    return max(candidates, key=lambda r:(r["et_tc_mean_scan_dice"],
                                          -abs(r["et_threshold"]-.5)-abs(r["tc_threshold"]-.5),
                                          -r["et_threshold"], -r["tc_threshold"]))


def sweep(output, seed=12345, calibration_fraction=.5):
    output = Path(output)
    result_dir = output / "sweep"
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"Choose a new output directory; sweep already exists: {result_dir}")
    caches = {name: output / "cache" / name for name in MODELS}
    for directory in caches.values():
        if not (directory / "metadata.json").exists():
            raise FileNotFoundError(f"Run cache for {directory.name} first")
    ids = sorted(p.stem for p in caches["specialist"].glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not ids or ids != sorted(p.stem for p in caches["E5"].glob("*.npz") if not p.name.endswith(".tmp.npz")):
        raise ValueError("Specialist and E5 caches have different scan IDs")
    cfg = read_config(CONFIGS["E5"])
    _, cases = datafold_read(cfg["data"]["json_list"], cfg["data"]["data_dir"], fold=2)
    expected = sorted(Path(case["label"]).name.removesuffix("-seg.nii.gz") for case in cases)
    if ids != expected:
        raise ValueError("Probability caches do not cover the complete Fold-2 validation partition")
    split = patient_split(ids, seed, calibration_fraction)
    result_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(result_dir / "split.json", {"seed": seed, "calibration_fraction": calibration_fraction,
                                           "patients_calibration": sorted({patient_id(c) for c in split["calibration"]}),
                                           "patients_heldout": sorted({patient_id(c) for c in split["heldout"]}),
                                           "scans": split})
    all_rows = []
    for model in MODELS:
        metrics = _case_metrics(caches[model], ids)
        for subset, selected in split.items():
            for et in GRID:
                for tc in GRID:
                    summary = summarize(_rows_for(metrics, selected, et, tc))
                    all_rows.append(_flatten(model, subset, et, tc, summary))
        print(f"Completed cached threshold grid for {model}", flush=True)
    with (result_dir / "all_threshold_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    selected = {model: choose_threshold([r for r in all_rows if r["model"] == model]) for model in MODELS}
    _atomic_json(result_dir / "selected_thresholds.json", {m:{"et":r["et_threshold"],"tc":r["tc_threshold"]} for m,r in selected.items()})
    plot_sweep(result_dir, all_rows)
    write_summary(result_dir, all_rows, selected, split)


def plot_sweep(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"specialist":"#333333", "E5":"#009E73"}
    for region in ("et", "tc"):
        key = f"{region}_threshold"
        other = "tc_threshold" if region == "et" else "et_threshold"
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for model in MODELS:
            for subset, style in (("calibration","-"),("heldout","--")):
                selected = sorted((r for r in rows if r["model"]==model and r["subset"]==subset and r[other]==.5), key=lambda r:r[key])
                x=[r[key] for r in selected]
                axes[0].plot(x,[r[f"{region}_mean_scan_dice"] for r in selected],style,color=colors[model],label=f"{model} {subset}")
                axes[1].plot([r[f"{region}_mean_scan_recall"] for r in selected],
                             [r[f"{region}_mean_scan_precision"] for r in selected],style,color=colors[model])
                axes[2].plot(x,[r[f"{region}_fp"] for r in selected],style,color=colors[model],alpha=.9)
                axes[2].plot(x,[r[f"{region}_fn"] for r in selected],style,color=colors[model],alpha=.5)
        axes[0].set(xlabel=f"{region.upper()} threshold",ylabel="Mean scan Dice")
        axes[1].set(xlabel="Mean scan recall",ylabel="Mean scan precision",xlim=(0,1),ylim=(0,1))
        axes[2].set(xlabel=f"{region.upper()} threshold",ylabel="Pooled FP (opaque) / FN (faint)")
        axes[0].legend(fontsize=7)
        fig.tight_layout();fig.savefig(output/f"{region}_threshold_tradeoff.png",dpi=150);plt.close(fig)


def write_summary(output, rows, selected, split):
    lookup={(r["model"],r["subset"],r["et_threshold"],r["tc_threshold"]):r for r in rows}
    lines=["# E5 threshold calibration", "",
           "Fold-2 patients were split with a fixed seed; thresholds were selected only on the calibration subset.",
           "The held-out subset is held out from *threshold selection*, but not from checkpoint selection: both checkpoints were selected using the full Fold-2 validation partition. These are not independent test results.",
           "The original inference pipeline thresholds [TC,WT,ET] sigmoid channels independently; it does not project ET⊆TC⊆WT. This calibration preserves that policy and fixes WT at 0.50.", "",
           f"Calibration patients: {len({patient_id(c) for c in split['calibration']})}; held-out patients: {len({patient_id(c) for c in split['heldout']})}.", "",
           "| Model | Subset | ET threshold | TC threshold | ET Dice | TC Dice | WT Dice | ET/TC mean |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        chosen=selected[model]
        for subset in ("calibration","heldout"):
            for label, et, tc in (("default",.5,.5),("calibrated",chosen["et_threshold"],chosen["tc_threshold"])):
                row=lookup[(model,subset,et,tc)]
                lines.append(f"| {model} {label} | {subset} | {et:.2f} | {tc:.2f} | {row['et_mean_scan_dice']:.4f} | {row['tc_mean_scan_dice']:.4f} | {row['wt_mean_scan_dice']:.4f} | {row['et_tc_mean_scan_dice']:.4f} |")
    lines += ["", "All threshold configurations and FP/FN, precision, recall, volume ratio, small-region and negative-reference diagnostics are in `all_threshold_results.csv`."]
    (output / "CALIBRATION_SUMMARY.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    command=sub.add_parser("cache")
    command.add_argument("--model",choices=MODELS,required=True)
    command.add_argument("--checkpoint",required=True)
    command.add_argument("--output",type=Path,required=True)
    command.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    command=sub.add_parser("sweep")
    command.add_argument("--output",type=Path,required=True)
    command.add_argument("--seed",type=int,default=12345)
    command.add_argument("--calibration-fraction",type=float,default=.5)
    args=parser.parse_args()
    if args.action=="cache":
        device=torch.device(args.device)
        if device.type=="cuda" and not torch.cuda.is_available(): parser.error("CUDA unavailable")
        cache(args.output,args.model,args.checkpoint,device)
    else:
        sweep(args.output,args.seed,args.calibration_fraction)


if __name__=="__main__": main()
