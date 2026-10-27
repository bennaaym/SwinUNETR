#!/usr/bin/env python3
"""Fold-2 Dice extraction and patient-paired descriptive analysis.

This module intentionally leaves the training/evaluation entry points untouched.  Inference,
thresholding, region construction, fixed modality masking, and authoritative aggregation mirror
``main.py``/``trainer.val_epoch``.  The extra scan-level Dice values are recorded alongside that
legacy accumulator; they do not redefine the reported aggregate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.cuda.amp import autocast

from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete
from monai.utils.enums import MetricReduction

from models import build_model, supports_modality_mask
from trainer import _assert_specialist_output, _assert_specialist_tensor
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config
from utils.data_utils import datafold_read, get_loader
from utils.modality import apply_fixed_modality_mask
from utils.utils import AverageMeter


REGIONS = ("ET", "TC", "WT", "mean")
LEGACY_CHANNELS = {"TC": 0, "WT": 1, "ET": 2}
MASKS = {
    "all": [1, 1, 1, 1],
    "no_t1n": [0, 1, 1, 1],
    "no_t1c": [1, 0, 1, 1],
    "no_t2w": [1, 1, 0, 1],
    "no_t2f": [1, 1, 1, 0],
}
MODEL_SPECS = {
    "b0": {
        "config": "configs/b0_full_modalities_fold2.yaml",
        "conditions": tuple(MASKS),
    },
    "b1_weighted": {
        "config": "configs/b1_modality_dropout_weighted_fold2.yaml",
        "conditions": tuple(MASKS),
    },
    "specialist_t1n": {
        "config": "configs/t1n_missing_3ch_specialist_fold2.yaml",
        "conditions": ("no_t1n",),
    },
    "specialist_t1c": {
        "config": "configs/t1c_missing_3ch_specialist_fold2.yaml",
        "conditions": ("no_t1c",),
    },
    "specialist_t2w": {
        "config": "configs/t2w_missing_3ch_specialist_fold2.yaml",
        "conditions": ("no_t2w",),
    },
    "specialist_t2f": {
        "config": "configs/t2f_missing_3ch_specialist_fold2.yaml",
        "conditions": ("no_t2f",),
    },
}

# Exact values supplied with the analysis request.  B0's checkpoint stores only its selected
# full-modality mean (and repository logs contain no per-region/missing-modality summaries).
REFERENCES = {
    "b0": {"all": {"mean": 0.79591054}},
    "b1_weighted": {
        "all": {"ET": 0.759214460849762, "TC": 0.7531715035438538,
                "WT": 0.8920779228210449, "mean": 0.801487922668457},
        "no_t1n": {"ET": 0.7195205092430115, "TC": 0.715086817741394,
                   "WT": 0.8821428418159485, "mean": 0.7722501158714294},
        "no_t1c": {"ET": 0.3405323624610901, "TC": 0.37114042043685913,
                   "WT": 0.8762643337249756, "mean": 0.5293123722076416},
        "no_t2w": {"ET": 0.7492501139640808, "TC": 0.7412713170051575,
                   "WT": 0.8796271681785583, "mean": 0.7900495529174805},
        "no_t2f": {"ET": 0.7492078542709351, "TC": 0.7447659969329834,
                   "WT": 0.8041626214981079, "mean": 0.7660455107688904},
    },
    "specialist_t1n": {
        "no_t1n": {"ET": 0.7224314212799072, "TC": 0.7152521014213562,
                   "WT": 0.8869292736053467, "mean": 0.7748709321022034},
    },
    "specialist_t1c": {
        "no_t1c": {"ET": 0.39468497037887573, "TC": 0.42951831221580505,
                   "WT": 0.883457362651825, "mean": 0.569220244884491},
    },
    "specialist_t2w": {
        "no_t2w": {"ET": 0.7485358119010925, "TC": 0.7428030371665955,
                   "WT": 0.8845509886741638, "mean": 0.7919632792472839},
    },
    "specialist_t2f": {
        "no_t2f": {"ET": 0.7497022747993469, "TC": 0.745827317237854,
                   "WT": 0.8315588235855103, "mean": 0.7756960988044739},
    },
}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), help="evaluate one model")
    parser.add_argument("--checkpoint", help="checkpoint used with --model")
    parser.add_argument("--b0-checkpoint")
    parser.add_argument("--b1-checkpoint", dest="b1_weighted_checkpoint")
    parser.add_argument("--t1n-specialist-checkpoint", dest="specialist_t1n_checkpoint")
    parser.add_argument("--t1c-specialist-checkpoint", dest="specialist_t1c_checkpoint")
    parser.add_argument("--t2w-specialist-checkpoint", dest="specialist_t2w_checkpoint")
    parser.add_argument("--t2f-specialist-checkpoint", dest="specialist_t2f_checkpoint")
    parser.add_argument("--data-dir")
    parser.add_argument("--json-list")
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--output-dir", default="runs/fold2_statistics")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="reuse complete 261-row model/condition results already in --output-dir",
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--noamp", action="store_true")
    parser.add_argument(
        "--reference-tolerance",
        type=float,
        default=1e-4,
        help="absolute old-vs-new aggregate tolerance (default: 1e-4 for GPU threshold variation)",
    )
    return parser


def requested_models(cli):
    if bool(cli.model) != bool(cli.checkpoint):
        raise ValueError("--model and --checkpoint must be supplied together")
    selected = []
    if cli.model:
        selected.append((cli.model, cli.checkpoint))
    for model in MODEL_SPECS:
        checkpoint = getattr(cli, f"{model}_checkpoint", None)
        if checkpoint:
            selected.append((model, checkpoint))
    names = [name for name, _ in selected]
    if not selected:
        raise ValueError("supply --model/--checkpoint or at least one named checkpoint option")
    if len(names) != len(set(names)):
        raise ValueError("a model checkpoint was supplied more than once")
    # When a multi-model run includes the published B1 baseline, make its five-condition
    # compatibility gate run before any other expensive inference.
    return sorted(selected, key=lambda item: item[0] != "b1_weighted")


def build_args(model_name, cli):
    config = load_experiment_config(MODEL_SPECS[model_name]["config"])
    values = {
        "architecture": "swinunetr", "feature_size": 48, "in_channels": 4,
        "out_channels": 3, "roi_x": 96, "roi_y": 96, "roi_z": 96,
        "use_checkpoint": True, "batch_size": 1, "workers": 8,
        "sw_batch_size": 4, "infer_overlap": 0.5, "dataset": "brats2024",
        "rank": 0, "distributed": False, "test_mode": True,
        "missing_modality": {"enabled": False}, "specialist": {"enabled": False},
    }
    values.update(config_to_argparse_defaults(config))
    values["fold"] = cli.fold
    values["amp"] = not cli.noamp
    if cli.data_dir:
        values["data_dir"] = cli.data_dir
    if cli.json_list:
        values["json_list"] = cli.json_list
    if cli.workers is not None:
        values["workers"] = cli.workers
    return SimpleNamespace(**values)


def validation_cases(args):
    _, cases = datafold_read(args.json_list, args.data_dir, fold=args.fold)
    return cases


def case_identity(case):
    label_name = Path(case["label"]).name
    suffix = "-seg.nii.gz"
    case_id = label_name[:-len(suffix)] if label_name.endswith(suffix) else Path(label_name).stem
    patient_id = case.get("patient")
    if not patient_id:
        # BraTS-GLI-NNNNN-TTT -> BraTS-GLI-NNNNN.  JSON patient metadata remains preferred.
        chunks = case_id.rsplit("-", 1)
        patient_id = chunks[0] if len(chunks) == 2 else case_id
    else:
        # datafold_read joins every string field to basedir, including metadata such as
        # ``patient``.  Keep the identifier, not that synthetic filesystem prefix.
        patient_id = Path(patient_id).name
    return case_id, patient_id


def _legacy_values(array):
    return {
        "ET": float(array[LEGACY_CHANNELS["ET"]]),
        "TC": float(array[LEGACY_CHANNELS["TC"]]),
        "WT": float(array[LEGACY_CHANNELS["WT"]]),
        "mean": float(np.mean(array)),
    }


def evaluate_condition(model, loader, cases, args, model_name, condition, device):
    specialist = model_name.startswith("specialist_")
    modality_mask = None if specialist else MASKS[condition]
    inferer = partial(
        sliding_window_inference,
        roi_size=(args.roi_x, args.roi_y, args.roi_z),
        sw_batch_size=args.sw_batch_size,
        predictor=model,
        overlap=args.infer_overlap,
    )
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)
    dice = DiceMetric(
        include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True
    )
    legacy_accumulator = AverageMeter()
    rows = []
    model.eval()
    with torch.no_grad():
        for index, batch in enumerate(loader):
            data = batch["image"].to(device)
            target = batch["label"].to(device)
            _assert_specialist_tensor(data, args)
            if modality_mask is not None:
                data = apply_fixed_modality_mask(data, modality_mask)
            with autocast(enabled=args.amp):
                if supports_modality_mask(model) and modality_mask is not None:
                    mask_tensor = data.new_tensor(modality_mask).view(1, -1)
                    logits = inferer(data, modality_mask=mask_tensor)
                else:
                    logits = inferer(data)
            _assert_specialist_output(logits, args)
            labels = decollate_batch(target)
            predictions = [post_pred(post_sigmoid(item)) for item in decollate_batch(logits)]

            # This is the authoritative trainer.val_epoch aggregation, including per-region
            # not_nans weights for empty ground-truth regions.
            dice.reset()
            dice(y_pred=predictions, y=labels)
            values_tensor, not_nans_tensor = dice.aggregate()
            values = values_tensor.cpu().numpy()
            not_nans = not_nans_tensor.cpu().numpy()
            legacy_accumulator.update(values, n=not_nans)

            case_id, patient_id = case_identity(cases[index])
            per_case = {}
            for region, channel in LEGACY_CHANNELS.items():
                per_case[region] = float(values[channel]) if not_nans[channel] else math.nan
            available = [per_case[name] for name in ("ET", "TC", "WT")
                         if not math.isnan(per_case[name])]
            per_case["mean"] = float(np.mean(available)) if available else math.nan
            gt_present = target.bool().flatten(2).any(dim=2)[0].cpu().tolist()
            pred_present = predictions[0].bool().flatten(1).any(dim=1).cpu().tolist()
            rows.append({
                "model": model_name, "condition": condition, "case_id": case_id,
                "patient_id": patient_id, **per_case,
                "ET_present_gt": bool(gt_present[2]), "TC_present_gt": bool(gt_present[0]),
                "WT_present_gt": bool(gt_present[1]),
                "ET_present_pred": bool(pred_present[2]), "TC_present_pred": bool(pred_present[0]),
                "WT_present_pred": bool(pred_present[1]),
            })
            print(f"[{model_name}/{condition}] {index + 1}/{len(loader)} {case_id}", flush=True)
    return _legacy_values(legacy_accumulator.avg), rows


def check_reference(model, condition, observed, tolerance):
    reference = REFERENCES.get(model, {}).get(condition)
    checks = {}
    if not reference:
        print(f"No stored reference for {model}/{condition}; aggregate={observed}")
        return checks
    for metric, old_value in reference.items():
        difference = observed[metric] - old_value
        match = math.isclose(observed[metric], old_value, rel_tol=0.0, abs_tol=tolerance)
        checks[metric] = {"old": old_value, "new": observed[metric],
                          "difference": difference, "match": match}
        print(f"condition={condition} metric={metric} old={old_value:.12f} "
              f"new={observed[metric]:.12f} diff={difference:+.3e} match={match}")
    return checks


def compatibility_failure_message(model, condition, checks, tolerance):
    failures = [
        f"{metric}: old={result['old']:.12f}, new={result['new']:.12f}, "
        f"diff={result['difference']:+.3e}"
        for metric, result in checks.items()
        if not result["match"]
    ]
    return (
        f"Compatibility failure for {model}/{condition} at absolute tolerance {tolerance:g}: "
        + "; ".join(failures)
        + ". Completed results were saved; refusing to continue."
    )


def patient_rows(scan_rows):
    grouped = defaultdict(list)
    for row in scan_rows:
        grouped[(row["model"], row["condition"], row["patient_id"])].append(row)
    result = []
    for (model, condition, patient), scans in sorted(grouped.items()):
        output = {"model": model, "condition": condition, "patient_id": patient,
                  "n_scans": len(scans)}
        for metric in REGIONS:
            values = np.asarray([scan[metric] for scan in scans], dtype=float)
            output[metric] = float(np.nanmean(values)) if np.isfinite(values).any() else math.nan
        result.append(output)
    return result


def describe(values):
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {key: None for key in ("n", "mean", "std", "median", "q1", "q3", "min", "max")}
    return {
        "n": int(len(array)), "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)), "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)), "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def descriptive_statistics(scan_rows, patients):
    result = []
    keys = sorted({(row["model"], row["condition"]) for row in scan_rows})
    for model, condition in keys:
        for level, rows in (("scan", scan_rows), ("patient", patients)):
            selected = [row for row in rows if row["model"] == model and row["condition"] == condition]
            for metric in REGIONS:
                result.append({"model": model, "condition": condition, "level": level,
                               "metric": metric, **describe(row[metric] for row in selected)})
    return result


def _beta_continued_fraction(a, b, x):
    maximum_iterations, epsilon, floor = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / max(abs(d), floor) * (1 if d >= 0 else -1)
    h = d
    for iteration in range(1, maximum_iterations + 1):
        m2 = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = d if abs(d) >= floor else floor
        c = 1.0 + aa / c
        c = c if abs(c) >= floor else floor
        d = 1.0 / d
        h *= d * c
        aa = -(a + iteration) * (qab + iteration) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = d if abs(d) >= floor else floor
        c = 1.0 + aa / c
        c = c if abs(c) >= floor else floor
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            return h
    raise RuntimeError("incomplete-beta continued fraction did not converge")


def _regularized_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _student_t_cdf(value, degrees_freedom):
    x = degrees_freedom / (degrees_freedom + value * value)
    tail = 0.5 * _regularized_beta(x, degrees_freedom / 2.0, 0.5)
    return 1.0 - tail if value >= 0 else tail


def student_t_critical_975(degrees_freedom):
    if degrees_freedom <= 0:
        return math.nan
    low, high = 0.0, 16.0
    for _ in range(80):
        middle = (low + high) / 2.0
        if _student_t_cdf(middle, degrees_freedom) < 0.975:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def paired_comparisons(patients):
    requested = [
        ("b0", "b1_weighted", condition) for condition in MASKS if condition != "all"
    ] + [
        ("b1_weighted", f"specialist_{modality}", f"no_{modality}")
        for modality in ("t1n", "t1c", "t2w", "t2f")
    ]
    lookup = {(row["model"], row["condition"], row["patient_id"]): row for row in patients}
    patient_sets = defaultdict(set)
    for row in patients:
        patient_sets[(row["model"], row["condition"])].add(row["patient_id"])
    output = []
    for model_a, model_b, condition in requested:
        ids = sorted(patient_sets[(model_a, condition)] & patient_sets[(model_b, condition)])
        if not ids:
            continue
        for metric in REGIONS:
            deltas = []
            for patient in ids:
                a = lookup[(model_a, condition, patient)][metric]
                b = lookup[(model_b, condition, patient)][metric]
                if math.isfinite(a) and math.isfinite(b):
                    deltas.append(b - a)
            stats = describe(deltas)
            n = stats["n"] or 0
            if n >= 2:
                half_width = student_t_critical_975(n - 1) * stats["std"] / math.sqrt(n)
                ci_low, ci_high = stats["mean"] - half_width, stats["mean"] + half_width
            elif n == 1:
                ci_low = ci_high = stats["mean"]
            else:
                ci_low = ci_high = None
            output.append({
                "model_a": model_a, "model_b": model_b, "condition": condition,
                "metric": metric, "n_paired_patients": n,
                "mean_delta": stats["mean"], "std_delta": stats["std"],
                "median_delta": stats["median"],
                "percentage_improved": 100.0 * sum(value > 0 for value in deltas) / n if n else None,
                "ci95_low": ci_low, "ci95_high": ci_high,
                "ci_method": "two-sided paired t, mean(delta) +/- t_0.975,df * s/sqrt(n)",
            })
    return output


def _clean_json(value):
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(value, float) and not math.isfinite(value) else value
                             for key, value in row.items()})


def load_existing_outputs(output_dir):
    scan_path = output_dir / "fold2_scan_dice.csv"
    aggregate_path = output_dir / "fold2_aggregate_metrics.json"
    compatibility_path = output_dir / "fold2_compatibility.json"
    present = [path.exists() for path in (scan_path, aggregate_path)]
    if not any(present):
        return [], {}, []
    if not all(present):
        raise RuntimeError(
            "cannot resume: both fold2_scan_dice.csv and fold2_aggregate_metrics.json are required"
        )
    with scan_path.open(newline="", encoding="utf-8") as stream:
        scan_rows = list(csv.DictReader(stream))
    for row in scan_rows:
        for metric in REGIONS:
            row[metric] = float(row[metric]) if row[metric] else math.nan
        for field in (
            "ET_present_gt", "TC_present_gt", "WT_present_gt",
            "ET_present_pred", "TC_present_pred", "WT_present_pred",
        ):
            row[field] = row[field].lower() == "true"
    with aggregate_path.open(encoding="utf-8") as stream:
        aggregate_rows = json.load(stream)
    aggregates = {
        (row["model"], row["condition"]): {
            metric: float(row[metric]) for metric in REGIONS
        }
        for row in aggregate_rows
    }
    if compatibility_path.exists():
        with compatibility_path.open(encoding="utf-8") as stream:
            compatibility = json.load(stream)
    else:
        compatibility = []
    return scan_rows, aggregates, compatibility


def upsert_compatibility(compatibility, record):
    compatibility[:] = [
        item for item in compatibility
        if (item["model"], item["condition"]) != (record["model"], record["condition"])
    ]
    compatibility.append(record)


def write_outputs(output_dir, scan_rows, aggregates, compatibility):
    output_dir.mkdir(parents=True, exist_ok=True)
    patients = patient_rows(scan_rows)
    descriptions = descriptive_statistics(scan_rows, patients)
    comparisons = paired_comparisons(patients)
    write_csv(output_dir / "fold2_scan_dice.csv", scan_rows)
    write_csv(output_dir / "fold2_patient_dice.csv", patients)
    write_csv(output_dir / "fold2_descriptive_statistics.csv", descriptions)
    write_csv(output_dir / "fold2_paired_comparisons.csv", comparisons)
    aggregate_rows = [{"model": model, "condition": condition, **metrics}
                      for (model, condition), metrics in sorted(aggregates.items())]
    write_csv(output_dir / "fold2_aggregate_metrics.csv", aggregate_rows)
    payloads = {
        "fold2_aggregate_metrics.json": aggregate_rows,
        "fold2_descriptive_statistics.json": descriptions,
        "fold2_paired_comparisons.json": comparisons,
        "fold2_compatibility.json": compatibility,
    }
    for filename, payload in payloads.items():
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            json.dump(_clean_json(payload), stream, indent=2, allow_nan=False)


def main(argv=None):
    cli = _parser().parse_args(argv)
    selected = requested_models(cli)
    if cli.fold != 2:
        raise ValueError("this utility is deliberately restricted to the established Fold-2 split")
    device = torch.device(cli.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(device)
    elif not cli.noamp:
        raise ValueError("use --noamp for CPU evaluation")

    output_dir = Path(cli.output_dir)
    if cli.resume_existing:
        scan_rows, aggregates, compatibility = load_existing_outputs(output_dir)
        print(f"Loaded {len(scan_rows)} existing scan rows from {output_dir}")
    else:
        scan_rows, aggregates, compatibility = [], {}, []
    for model_name, checkpoint in selected:
        args = build_args(model_name, cli)
        cases = validation_cases(args)
        patient_count = len({case.get("patient") for case in cases})
        if len(cases) != 261 or patient_count != 123:
            raise RuntimeError(
                f"Fold-2 identity check failed: found {len(cases)} scans/{patient_count} patients, "
                "expected 261/123"
            )
        loader = get_loader(args)
        if len(loader.dataset) != len(cases):
            raise RuntimeError("loader case count differs from the JSON Fold-2 case count")
        model = build_model(args)
        load_model_weights(checkpoint, model, fold=2, role=model_name)
        model.to(device)
        print(f"Evaluating {model_name}: 261 scans, 123 patients, checkpoint={checkpoint}")
        for condition in MODEL_SPECS[model_name]["conditions"]:
            key = (model_name, condition)
            existing_rows = [
                row for row in scan_rows
                if (row["model"], row["condition"]) == key
            ]
            if cli.resume_existing and existing_rows:
                if len(existing_rows) != 261 or key not in aggregates:
                    raise RuntimeError(
                        f"cannot resume incomplete {model_name}/{condition}: "
                        f"found {len(existing_rows)} scan rows"
                    )
                aggregate = aggregates[key]
                rows = None
                print(f"Reusing completed {model_name}/{condition} (261 scans)")
            else:
                aggregate, rows = evaluate_condition(
                    model, loader, cases, args, model_name, condition, device
                )
            check = check_reference(model_name, condition, aggregate, cli.reference_tolerance)
            aggregates[key] = aggregate
            if rows is not None:
                scan_rows.extend(rows)
            matches_reference = all(item["match"] for item in check.values())
            record = {
                "model": model_name,
                "condition": condition,
                "reference_available": bool(check),
                "match": matches_reference if check else None,
                "tolerance": cli.reference_tolerance,
                "metrics": check,
            }
            upsert_compatibility(compatibility, record)
            # Preserve each completed expensive condition before applying the compatibility gate.
            write_outputs(output_dir, scan_rows, aggregates, compatibility)
            if check and not matches_reference:
                raise RuntimeError(
                    compatibility_failure_message(
                        model_name, condition, check, cli.reference_tolerance
                    )
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Saved Fold-2 statistics to {output_dir}")


if __name__ == "__main__":
    main()
