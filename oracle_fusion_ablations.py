"""Evaluation-only O2--O5 ablations for exact B1 T1c residual fusion.

The implementation reuses :mod:`hierarchical_t1c_oracle`; only configuration
objects differ between experiments.  It intentionally contains no optimizer,
backward pass, or checkpoint write.
"""

import argparse
import copy
import csv
import json
import os
from contextlib import nullcontext
from functools import partial

import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete
from monai.utils.enums import MetricReduction

from hierarchical_t1c_oracle import (
    BASELINE,
    DEFAULT_COMPLETION,
    DEFAULT_CONFIG,
    DEFAULT_SPECIALIST,
    DEFAULT_TEACHER,
    SCALES,
    HierarchicalT1cOracle,
    MeanDiagnostics,
    _atomic_json,
    _freeze_and_verify,
    _metric_record,
    _repository_args,
    _sliding,
    _verify_specialist_identity,
    _with_delta,
)
from models import build_model
from utils.checkpoint import load_model_weights
from utils.data_utils import get_loader


DEFAULT_OUTPUT = "./runs/oracle_fusion_ablations/fold_2"
EXPERIMENT_FILES = {
    "O2": "O2_reliability_ablation.json",
    "O3": "O3_region_ablation.json",
    "O4": "O4_scale_ablation.json",
    "O5": "O5_projection_ablation.json",
}


def _fixed_alpha(value):
    return {scale: float(value) for scale in SCALES}


def _configuration(
    name,
    active_scales=SCALES,
    alpha_values=None,
    reliability_mode="predicted",
    region_mode="enhanced",
    projection_mode="learned",
):
    active_scales = tuple(scale for scale in SCALES if scale in active_scales)
    if alpha_values is not None:
        alpha_values = {scale: float(alpha_values[scale]) for scale in SCALES}
    return {
        "name": name,
        "active_scales": active_scales,
        "alpha_values": alpha_values,
        "reliability_mode": reliability_mode,
        "region_mode": region_mode,
        "projection_mode": projection_mode,
    }


def experiment_configurations(experiment):
    """Return the complete, deterministic configuration grid for O2--O5."""
    alpha_sweep = (("learned", None),) + tuple(
        (f"alpha_{value:.2f}".replace(".", "_"), _fixed_alpha(value))
        for value in (0.05, 0.10, 0.20)
    )
    if experiment == "O2":
        return [
            _configuration(
                f"{reliability_name}_{alpha_name}",
                alpha_values=alpha,
                reliability_mode=reliability_mode,
            )
            for reliability_name, reliability_mode in (
                ("original_reliability", "predicted"),
                ("reliability_disabled", "ones"),
            )
            for alpha_name, alpha in alpha_sweep
        ]
    if experiment == "O3":
        gate_modes = (
            ("original_region_enhancement", "predicted", "enhanced"),
            ("region_enhancement_disabled", "predicted", "disabled"),
            ("reliability_and_region_disabled", "ones", "disabled"),
        )
        return [
            _configuration(
                f"{gate_name}_{alpha_name}",
                alpha_values=alpha,
                reliability_mode=reliability_mode,
                region_mode=region_mode,
            )
            for gate_name, reliability_mode, region_mode in gate_modes
            for alpha_name, alpha in alpha_sweep
        ]
    if experiment == "O4":
        scale_sets = (
            ("baseline", ()),
            ("24_only", ("24",)),
            ("48_only", ("48",)),
            ("96_only", ("96",)),
            ("24_48", ("24", "48")),
            ("24_96", ("24", "96")),
            ("48_96", ("48", "96")),
            ("all_scales", SCALES),
        )
        return [
            _configuration(
                name,
                active_scales=scales,
                alpha_values=_fixed_alpha(0.05),
                reliability_mode="ones",
                region_mode="disabled",
            )
            for name, scales in scale_sets
        ]
    if experiment == "O5":
        configurations = [
            _configuration(
                "zero_alpha_baseline",
                alpha_values=_fixed_alpha(0.0),
                reliability_mode="ones",
                region_mode="disabled",
            )
        ]
        scale_sets = (
            ("24_only", ("24",)),
            ("48_only", ("48",)),
            ("96_only", ("96",)),
            ("all_scales", SCALES),
        )
        for projection_mode in ("learned", "identity"):
            for scale_name, scales in scale_sets:
                for alpha in (0.01, 0.05, 0.10, 0.20):
                    configurations.append(_configuration(
                        f"{projection_mode}_{scale_name}_alpha_{alpha:.2f}".replace(".", "_"),
                        active_scales=scales,
                        alpha_values=_fixed_alpha(alpha),
                        reliability_mode="ones",
                        region_mode="disabled",
                        projection_mode=projection_mode,
                    ))
        return configurations
    raise ValueError(f"Unknown experiment: {experiment}")


def _is_no_correction(configuration):
    """Whether a configuration is guaranteed to apply exactly zero correction."""
    return not configuration["active_scales"] or (
        configuration["alpha_values"] is not None
        and all(value == 0.0 for value in configuration["alpha_values"].values())
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="O2--O5 exact-B1-residual oracle fusion ablations"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--completion-checkpoint", default=DEFAULT_COMPLETION)
    parser.add_argument("--specialist-checkpoint", default=DEFAULT_SPECIALIST)
    parser.add_argument("--teacher-checkpoint", default=DEFAULT_TEACHER)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--experiments", nargs="+", choices=tuple(EXPERIMENT_FILES),
        default=tuple(EXPERIMENT_FILES),
    )
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--restart", action="store_true",
        help="Ignore completed configurations in existing result JSON files.",
    )
    return parser.parse_args()


def _evaluate(loader, inferer, metric, post_sigmoid, post_pred, args):
    totals = torch.zeros(3, dtype=torch.float64)
    counts = torch.zeros(3, dtype=torch.float64)
    for index, batch in enumerate(loader):
        # The specialist image is always [T1n,T2w,T2f]. T1c is appended only
        # to the paired sliding-window carrier and split off before encoding.
        student = batch["image"].cuda(args.gpu, non_blocking=True)
        t1c = batch["t1c_target"].cuda(args.gpu, non_blocking=True)
        target = batch["label"].cuda(args.gpu, non_blocking=True)
        paired = torch.cat((student, t1c), dim=1)
        context = torch.amp.autocast("cuda", enabled=args.amp) if args.amp else nullcontext()
        with context:
            logits = inferer(paired)
        predictions = [post_pred(post_sigmoid(value)) for value in decollate_batch(logits)]
        labels = decollate_batch(target)
        metric.reset()
        metric(y_pred=predictions, y=labels)
        values, not_nans = metric.aggregate()
        totals += (values.double() * not_nans.double()).cpu()
        counts += not_nans.double().cpu()
        print(f"Oracle ablation validation volume {index + 1}/{len(loader)}")
        del student, t1c, target, paired, logits, predictions, labels
    if torch.any(counts == 0):
        raise RuntimeError(f"Oracle Dice contains empty metric counts: {counts.tolist()}")
    return _metric_record((totals / counts).numpy())


def _interpret(et_tc_mean):
    if et_tc_mean >= 0.43211:
        return "strong_improvement_worth_investigating"
    if et_tc_mean >= 0.42211:
        return "meaningful_improvement_worth_investigating"
    if et_tc_mean > 0.41211:
        return "positive_but_potentially_negligible"
    return "no_improvement"


def _result_record(configuration, metrics, diagnostics):
    scales = {}
    for scale in SCALES:
        scales[scale] = {
            "alpha": diagnostics.value(f"alpha_{scale}"),
            "raw_correction_ratio": diagnostics.value(f"raw_correction_ratio_{scale}"),
            "final_correction_ratio": diagnostics.value(f"final_correction_ratio_{scale}"),
        }
    alpha_values = {scale: scales[scale]["alpha"] for scale in SCALES}
    record = {
        **_with_delta(metrics, BASELINE),
        "active_scales": list(configuration["active_scales"]),
        "alpha_values": alpha_values,
        "reliability_mode": configuration["reliability_mode"],
        "region_mode": configuration["region_mode"],
        "projection_mode": configuration["projection_mode"],
        "raw_correction_ratio_24": scales["24"]["raw_correction_ratio"],
        "raw_correction_ratio_48": scales["48"]["raw_correction_ratio"],
        "raw_correction_ratio_96": scales["96"]["raw_correction_ratio"],
        "final_correction_ratio_24": scales["24"]["final_correction_ratio"],
        "final_correction_ratio_48": scales["48"]["final_correction_ratio"],
        "final_correction_ratio_96": scales["96"]["final_correction_ratio"],
        "interpretation": _interpret(metrics["ET_TC_mean"]),
    }
    return record


def _comparison_rows(experiment_payloads):
    rows = []
    for experiment, payload in experiment_payloads.items():
        for name, result in payload.get("configurations", {}).items():
            rows.append({
                "experiment": experiment,
                "configuration": name,
                "ET": result["ET"],
                "TC": result["TC"],
                "WT": result["WT"],
                "mean": result["mean"],
                "ET_TC_mean": result["ET_TC_mean"],
                "delta_ET": result["delta_vs_specialist"]["ET"],
                "delta_TC": result["delta_vs_specialist"]["TC"],
                "delta_WT": result["delta_vs_specialist"]["WT"],
                "delta_ET_TC_mean": result["delta_vs_specialist"]["ET_TC_mean"],
                "interpretation": result["interpretation"],
            })
    return sorted(rows, key=lambda row: row["ET_TC_mean"], reverse=True)


def _atomic_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    fieldnames = list(rows[0]) if rows else ["experiment", "configuration"]
    with open(temporary, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _initial_payload(experiment, cli, args):
    return {
        "experiment": EXPERIMENT_FILES[experiment][:-5],
        "status": "in_progress",
        "fold": 2,
        "protocol": {
            "roi": [args.roi_x, args.roi_y, args.roi_z],
            "sw_batch_size": 1,
            "overlap": 0.5,
            "amp": bool(args.amp),
            "exact_b1_residual": "F_B1_full_minus_F_B1_noT1c",
            "specialist_modalities": ["t1n", "t2w", "t2f"],
        },
        "checkpoints": {
            "completion": cli.completion_checkpoint,
            "specialist": cli.specialist_checkpoint,
            "teacher": cli.teacher_checkpoint,
        },
        "specialist_reference": dict(BASELINE),
        "configurations": {},
        "comparison_table": [],
        "best_configuration": None,
        "all_parameters_frozen": True,
        "optimizer_used": False,
    }


def _load_resume_payload(path, experiment, cli, args):
    if cli.restart or not os.path.isfile(path):
        return _initial_payload(experiment, cli, args)
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    expected = _initial_payload(experiment, cli, args)
    for key in ("experiment", "fold", "protocol", "checkpoints"):
        if payload.get(key) != expected[key]:
            raise RuntimeError(
                f"Cannot resume {path}: {key} differs; use --restart or another output directory"
            )
    payload["status"] = "in_progress"
    return payload


def _update_rankings(payload):
    rows = _comparison_rows({payload["experiment"]: payload})
    payload["comparison_table"] = rows
    if rows:
        name = rows[0]["configuration"]
        payload["best_configuration"] = {
            "name": name,
            **payload["configurations"][name],
        }
    else:
        payload["best_configuration"] = None


def _run_experiment(
    experiment, cli, args, loader, oracle, metric, post_sigmoid, post_pred
):
    path = os.path.join(cli.output_dir, EXPERIMENT_FILES[experiment])
    payload = _load_resume_payload(path, experiment, cli, args)
    for configuration in experiment_configurations(experiment):
        name = configuration["name"]
        if name in payload["configurations"]:
            print(f"Skipping completed {experiment} configuration: {name}")
            continue
        print(f"Evaluating {experiment} configuration: {name}")
        oracle.hybrid[name] = MeanDiagnostics()
        predictor = partial(
            oracle.hybrid_patch,
            variant=name,
            alpha_values=configuration["alpha_values"],
            active_scales=configuration["active_scales"],
            reliability_mode=configuration["reliability_mode"],
            region_mode=configuration["region_mode"],
            projection_mode=configuration["projection_mode"],
        )
        metrics = _evaluate(
            loader, _sliding(predictor, args), metric,
            post_sigmoid, post_pred, args,
        )
        payload["configurations"][name] = _result_record(
            configuration, metrics, oracle.hybrid[name]
        )
        no_correction = _is_no_correction(configuration)
        if no_correction:
            metric_error = max(
                abs(metrics[key] - BASELINE[key])
                for key in ("ET", "TC", "WT", "ET_TC_mean")
            )
            payload["configurations"][name][
                "specialist_reproduction_max_metric_error"
            ] = metric_error
            payload["configurations"][name][
                "specialist_reproduction_verified"
            ] = metric_error <= 1e-5
            if metric_error > 1e-5:
                raise RuntimeError(
                    f"{name} did not reproduce the frozen specialist reference: "
                    f"max metric error={metric_error}"
                )
        _update_rankings(payload)
        _atomic_json(path, payload)
    payload["status"] = "complete"
    _update_rankings(payload)
    _atomic_json(path, payload)
    return payload


def _available_experiment_payloads(output_dir, current):
    """Merge current results with compatible O2--O5 files already on disk."""
    available = dict(current)
    for experiment, filename in EXPERIMENT_FILES.items():
        if experiment in available:
            continue
        path = os.path.join(output_dir, filename)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as stream:
                payload = json.load(stream)
            if payload.get("fold") == 2 and payload.get("configurations"):
                available[experiment] = payload
    return available


def main():
    cli = _parse_args()
    args = _repository_args(cli.config, cli)
    if (args.roi_x, args.roi_y, args.roi_z) != (96, 96, 96):
        raise ValueError("Oracle fusion ablations require roi=[96,96,96]")
    for path in (cli.completion_checkpoint, cli.specialist_checkpoint, cli.teacher_checkpoint):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    loader = get_loader(args)
    completion = build_model(args, use_checkpoint=False)
    load_model_weights(cli.completion_checkpoint, completion, fold=2, role="calibrated completion")

    specialist_args = copy.copy(args)
    specialist_args.latent_t1c_completion = {"enabled": False}
    specialist = build_model(specialist_args, use_checkpoint=False)
    load_model_weights(cli.specialist_checkpoint, specialist, fold=2, role="frozen no-T1c specialist")

    teacher_args = copy.copy(args)
    teacher_args.in_channels = 4
    teacher_args.specialist = {"enabled": False}
    teacher_args.latent_t1c_completion = {"enabled": False}
    teacher = build_model(teacher_args, use_checkpoint=False)
    load_model_weights(cli.teacher_checkpoint, teacher, fold=2, role="frozen B1 teacher")

    _verify_specialist_identity(specialist, completion)
    _freeze_and_verify(specialist, completion, teacher)
    specialist.cuda(args.gpu)
    completion.cuda(args.gpu)
    teacher.cuda(args.gpu)
    oracle = HierarchicalT1cOracle(specialist, completion, teacher)

    metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)
    experiment_payloads = {}
    with torch.inference_mode():
        for experiment in cli.experiments:
            experiment_payloads[experiment] = _run_experiment(
                experiment, cli, args, loader, oracle, metric, post_sigmoid, post_pred
            )

    experiment_payloads = _available_experiment_payloads(
        cli.output_dir, experiment_payloads
    )
    rows = _comparison_rows(experiment_payloads)
    consolidated = {
        "sorted_by": "ET_TC_mean_descending",
        "specialist_reference": dict(BASELINE),
        "experiments": {
            experiment: {
                "result_file": EXPERIMENT_FILES[experiment],
                "best_configuration": payload["best_configuration"],
            }
            for experiment, payload in experiment_payloads.items()
        },
        "comparison_table": rows,
    }
    _atomic_json(os.path.join(cli.output_dir, "consolidated_comparison.json"), consolidated)
    _atomic_csv(os.path.join(cli.output_dir, "consolidated_comparison.csv"), rows)
    print(json.dumps(consolidated, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
