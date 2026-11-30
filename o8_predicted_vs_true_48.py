"""O8: compare predicted and true B1 residual injection at the 48^3 skip.

Evaluation only.  The calibrated 24->48 hierarchical mapper and learned 48^3
projection are reused exactly; reliability, region enhancement, and 24/96
decoder corrections are bypassed.
"""

import argparse
import copy
import csv
import json
import os
from functools import partial

import torch
import torch.nn.functional as F
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete
from monai.utils.enums import MetricReduction

from hierarchical_t1c_oracle import (
    BASELINE,
    DEFAULT_COMPLETION,
    DEFAULT_CONFIG,
    DEFAULT_SPECIALIST,
    DEFAULT_TEACHER,
    MeanDiagnostics,
    _atomic_json,
    _decode,
    _encode_all,
    _freeze_and_verify,
    _repository_args,
    _sliding,
    _teacher_input,
    _verify_specialist_identity,
    _with_delta,
)
from models import build_model
from oracle_fusion_ablations import _evaluate, _interpret
from utils.checkpoint import load_model_weights
from utils.data_utils import get_loader


DEFAULT_OUTPUT = "./runs/oracle_fusion_ablations/fold_2/O8_predicted_vs_true_48"
RESULT_NAME = "o8_results.json"
CSV_NAME = "o8_comparison.csv"
DIAGNOSTICS_NAME = "o8_diagnostics.json"
MEANINGFUL_GAIN_EPS = 1e-6
REFERENCE_TOLERANCE = 1e-5
O5_ORACLE_ALPHA_020 = {
    "ET": 0.40638,
    "TC": 0.44139,
    "WT": 0.88348,
    "ET_TC_mean": 0.42388,
}
CONFIGURATIONS = (
    ("baseline", "none", 0.0),
    ("O8-oracle-0.05", "oracle", 0.05),
    ("O8-oracle-0.10", "oracle", 0.10),
    ("O8-oracle-0.20", "oracle", 0.20),
    ("O8-predicted-0.05", "predicted", 0.05),
    ("O8-predicted-0.10", "predicted", 0.10),
    ("O8-predicted-0.20", "predicted", 0.20),
)


def _encode_teacher_48(model, inputs):
    """Extract the exact encoder2(hidden[0]) feature without unused 24/96 heads."""
    hidden = model.swinViT(inputs, model.normalize)
    feature48 = model.encoder2(hidden[0])
    del hidden
    return feature48


def _latent_comparison(prediction, target, eps=1e-6):
    """Use the repository's channel-normalized latent diagnostic convention."""
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"O8 latent shape mismatch: {tuple(prediction.shape)} versus {tuple(target.shape)}"
        )
    prediction_normalized = F.normalize(prediction.float(), p=2, dim=1, eps=eps)
    target_normalized = F.normalize(target.detach().float(), p=2, dim=1, eps=eps)
    cosine = (prediction_normalized * target_normalized).sum(dim=1).mean()
    normalized_l1 = F.l1_loss(prediction_normalized, target_normalized)
    prediction_norm = prediction.float().flatten(1).norm(dim=1)
    target_norm = target.detach().float().flatten(1).norm(dim=1).clamp_min(eps)
    return {
        "cosine_similarity": float(cosine.item()),
        "normalized_l1_error": float(normalized_l1.item()),
        "predicted_to_true_norm_ratio": float((prediction_norm / target_norm).mean().item()),
    }


class PredictedVsTrue48Evaluator:
    """Construct one 48^3 correction and decode it through the frozen specialist path."""

    def __init__(self, completion, teacher):
        self.completion = completion
        self.teacher = teacher
        self.diagnostics = {}
        self.feature_shapes = {}
        self.baseline_max_absolute_logit_error = 0.0
        self.mapper24_calls = 0
        self.mapper48_calls = 0

    @staticmethod
    def _split_paired(paired_patch):
        if paired_patch.ndim != 5 or paired_patch.shape[1] != 4:
            raise ValueError(
                f"Expected paired [T1n,T2w,T2f]+T1c patch, got {tuple(paired_patch.shape)}"
            )
        specialist_patch = paired_patch[:, :3]
        t1c_patch = paired_patch[:, 3:4]
        if specialist_patch.shape[2:] != t1c_patch.shape[2:]:
            raise RuntimeError("O8 specialist and T1c crops are not spatially aligned")
        return specialist_patch, t1c_patch

    def _predicted_residual_48(self, observed):
        mapper24 = self.completion.latent_mappers["24"]
        mapper48 = self.completion.latent_mappers["48"]
        predicted24, _aligned24, _input24 = mapper24(observed["24"])
        self.mapper24_calls += 1
        up24 = F.interpolate(
            predicted24,
            size=observed["48"].shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        predicted48, aligned48, _input48 = mapper48(observed["48"], up24)
        self.mapper48_calls += 1
        if aligned48 is None:
            raise RuntimeError("O8 48^3 mapper did not consume its trained 24^3 context")
        return predicted48, up24, aligned48

    def _true_residual_48(self, specialist_patch, t1c_patch):
        full_input = _teacher_input(specialist_patch, t1c_patch)
        missing_input = full_input.clone()
        missing_input[:, 1:2] = 0
        full_feature = _encode_teacher_48(self.teacher, full_input)
        missing_feature = _encode_teacher_48(self.teacher, missing_input)
        residual = full_feature - missing_feature
        return residual, full_input, missing_input

    def predict_patch(self, paired_patch, variant, residual_source, alpha):
        if residual_source not in {"none", "oracle", "predicted"}:
            raise ValueError(f"Unsupported O8 residual source: {residual_source!r}")
        specialist_patch, t1c_patch = self._split_paired(paired_patch)
        if specialist_patch.shape[1] != 3:
            raise RuntimeError("O8 specialist input must remain strictly three-channel")

        observed = _encode_all(self.completion, specialist_patch)
        fused = dict(observed)
        stats = self.diagnostics.setdefault(variant, MeanDiagnostics())
        alpha_tensor = observed["48"].new_tensor(float(alpha))

        if residual_source == "none":
            stats.mean("final_correction_ratio_48", 0.0)
            stats.mean("mapper24_used", 0.0)
        else:
            # Prediction depends only on the three-channel specialist features.
            predicted48, up24, aligned48 = self._predicted_residual_48(observed)
            # T1c is used only to construct the oracle source and diagnostics.
            true48, full_input, missing_input = self._true_residual_48(
                specialist_patch, t1c_patch
            )
            if predicted48.shape != true48.shape or true48.shape != observed["48"].shape:
                raise RuntimeError(
                    "O8 48^3 shapes differ: predicted={} true={} observed={}".format(
                        tuple(predicted48.shape), tuple(true48.shape), tuple(observed["48"].shape)
                    )
                )
            if torch.count_nonzero(missing_input[:, 1:2]).item() != 0:
                raise RuntimeError("O8 no-T1c teacher input was not zeroed")
            if not torch.equal(full_input[:, 0:1], specialist_patch[:, 0:1]) or not torch.equal(
                full_input[:, 2:4], specialist_patch[:, 1:3]
            ):
                raise RuntimeError("O8 teacher/specialist non-T1c modalities are misaligned")

            projection = self.completion.latent_fusions["48"].pseudo_projection
            projected_true = projection(true48)
            projected_predicted = projection(predicted48)
            selected_projected = (
                projected_true if residual_source == "oracle" else projected_predicted
            )
            correction48 = alpha_tensor * selected_projected
            fused["48"] = observed["48"] + correction48

            before = _latent_comparison(predicted48, true48)
            after = _latent_comparison(projected_predicted, projected_true)
            observed_norm = observed["48"].float().norm().clamp_min(1e-8)
            stats.mean("before_cosine_similarity", before["cosine_similarity"])
            stats.mean("before_normalized_l1_error", before["normalized_l1_error"])
            stats.mean("before_predicted_to_true_norm_ratio", before["predicted_to_true_norm_ratio"])
            stats.mean("after_cosine_similarity", after["cosine_similarity"])
            stats.mean("after_normalized_l1_error", after["normalized_l1_error"])
            stats.mean("after_predicted_to_true_norm_ratio", after["predicted_to_true_norm_ratio"])
            stats.mean(
                "final_correction_ratio_48",
                (correction48.float().norm() / observed_norm).item(),
            )
            stats.mean("mapper24_used", 1.0)
            stats.mean("upstream_24_norm", up24.float().norm().item())
            stats.mean("aligned_24_context_norm", aligned48.float().norm().item())
            self.feature_shapes = {
                "specialist_48": list(observed["48"].shape),
                "predicted_residual_48": list(predicted48.shape),
                "true_residual_48": list(true48.shape),
                "projected_predicted_48": list(projected_predicted.shape),
                "projected_true_48": list(projected_true.shape),
            }

        # These are structural zeros: fused retains the exact observed tensor
        # objects at 24^3 and 96^3, without allocating large zero volumes.
        if fused["24"] is not observed["24"] or fused["96"] is not observed["96"]:
            raise RuntimeError("O8 modified an inactive 24^3/96^3 decoder skip")
        stats.mean("final_correction_ratio_24", 0.0)
        stats.mean("final_correction_ratio_96", 0.0)
        logits = _decode(self.completion, fused)
        if residual_source == "none":
            baseline_logits = _decode(self.completion, observed)
            self.baseline_max_absolute_logit_error = max(
                self.baseline_max_absolute_logit_error,
                float((logits - baseline_logits).abs().float().max().item()),
            )
        return logits


def _parse_args():
    parser = argparse.ArgumentParser(
        description="O8 predicted versus true 48^3 residual evaluation"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--completion-checkpoint", default=DEFAULT_COMPLETION)
    parser.add_argument("--specialist-checkpoint", default=DEFAULT_SPECIALIST)
    parser.add_argument("--teacher-checkpoint", default=DEFAULT_TEACHER)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--predicted-only", action="store_true",
        help="Run only predicted configurations after baseline/oracle verification exists.",
    )
    parser.add_argument(
        "--oracle-only", action="store_true",
        help="Run baseline and oracle configurations, leaving predicted runs for later.",
    )
    cli = parser.parse_args()
    if cli.predicted_only and cli.oracle_only:
        parser.error("--predicted-only and --oracle-only are mutually exclusive")
    if cli.predicted_only and cli.restart:
        parser.error("--predicted-only cannot be combined with --restart")
    return cli


def _diagnostic_record(stats):
    if "before_cosine_similarity" not in stats.sums:
        return {}
    return {
        "before_projection": {
            "cosine_similarity": stats.value("before_cosine_similarity"),
            "normalized_l1_error": stats.value("before_normalized_l1_error"),
            "predicted_to_true_residual_norm_ratio": stats.value(
                "before_predicted_to_true_norm_ratio"
            ),
        },
        "after_projection": {
            "cosine_similarity": stats.value("after_cosine_similarity"),
            "normalized_l1_error": stats.value("after_normalized_l1_error"),
            "predicted_to_true_projected_correction_norm_ratio": stats.value(
                "after_predicted_to_true_norm_ratio"
            ),
        },
        "upstream_24_mapper_used": bool(round(stats.value("mapper24_used"))),
        "upstream_24_prediction_norm": stats.value("upstream_24_norm"),
        "aligned_24_context_norm": stats.value("aligned_24_context_norm"),
    }


def _configuration_record(metrics, source, alpha, stats):
    return {
        **_with_delta(metrics, BASELINE),
        "residual_source": source,
        "active_scales": [] if source == "none" else ["48"],
        "alpha": float(alpha),
        "projection_mode": "learned",
        "reliability_mode": "ones",
        "region_mode": "disabled",
        "final_correction_ratio_24": stats.value("final_correction_ratio_24"),
        "final_correction_ratio_48": stats.value("final_correction_ratio_48"),
        "final_correction_ratio_96": stats.value("final_correction_ratio_96"),
        "interpretation": _interpret(metrics["ET_TC_mean"]),
    }


def _comparison_rows(configurations):
    return sorted(
        [
            {
                "configuration": name,
                "residual_source": result["residual_source"],
                "alpha": result["alpha"],
                "ET": result["ET"],
                "TC": result["TC"],
                "WT": result["WT"],
                "mean": result["mean"],
                "ET_TC_mean": result["ET_TC_mean"],
                "delta_ET_TC_mean": result["delta_vs_specialist"]["ET_TC_mean"],
                "final_correction_ratio_48": result["final_correction_ratio_48"],
                "interpretation": result["interpretation"],
            }
            for name, result in configurations.items()
        ],
        key=lambda row: row["ET_TC_mean"],
        reverse=True,
    )


def _gain_recovery(configurations):
    baseline = configurations.get("baseline")
    if baseline is None:
        return {}
    baseline_score = baseline["ET_TC_mean"]
    comparisons = {}
    for alpha in (0.05, 0.10, 0.20):
        suffix = f"{alpha:.2f}"
        oracle = configurations.get(f"O8-oracle-{suffix}")
        predicted = configurations.get(f"O8-predicted-{suffix}")
        if oracle is None or predicted is None:
            continue
        oracle_gain = oracle["ET_TC_mean"] - baseline_score
        predicted_gain = predicted["ET_TC_mean"] - baseline_score
        recovery = (
            predicted_gain / oracle_gain
            if abs(oracle_gain) > MEANINGFUL_GAIN_EPS
            else None
        )
        comparisons[suffix] = {
            "oracle_gain": oracle_gain,
            "predicted_gain": predicted_gain,
            "gain_recovery_ratio": recovery,
            "successful_positive_recovery": bool(
                recovery is not None and recovery > 0.0 and predicted_gain > 0.0
            ),
        }
        predicted["oracle_gain"] = oracle_gain
        predicted["predicted_gain"] = predicted_gain
        predicted["gain_recovery_ratio"] = recovery
    return comparisons


def _atomic_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    fields = list(rows[0]) if rows else ["configuration"]
    with open(temporary, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _initial_payload(cli, args):
    return {
        "experiment": "O8_predicted_vs_true_48",
        "status": "in_progress",
        "fold": 2,
        "protocol": {
            "roi": [args.roi_x, args.roi_y, args.roi_z],
            "sw_batch_size": 1,
            "overlap": 0.5,
            "amp": bool(args.amp),
        },
        "checkpoints": {
            "specialist": cli.specialist_checkpoint,
            "B1_teacher": cli.teacher_checkpoint,
            "calibrated_completion": cli.completion_checkpoint,
        },
        "fusion": {
            "active_scale": "48",
            "operation": "F_specialist_48 + alpha * learned_projection_48(residual)",
            "reliability_mode": "ones",
            "region_mode": "disabled",
            "correction_24": "exact_zero",
            "correction_96": "exact_zero",
        },
        "implementation_verification": {
            "predicted_residual_input": "three-channel specialist features only",
            "upstream_24_mapper_computed": True,
            "upstream_24_decoder_correction_applied": False,
            "mapper_96_computed": False,
            "same_learned_projection_for_both_sources": True,
            "fusion_forward_called": False,
        },
        "expected_references": {
            "specialist": dict(BASELINE),
            "O5_oracle_48_alpha_0.20": dict(O5_ORACLE_ALPHA_020),
            "tolerance": REFERENCE_TOLERANCE,
        },
        "configurations": {},
        "comparison_table": [],
        "gain_recovery_by_alpha": {},
        "best_configuration": None,
        "baseline_verified": False,
        "oracle_reference_verified": False,
        "all_parameters_frozen": True,
        "optimizer_used": False,
    }


def _load_payload(path, cli, args):
    expected = _initial_payload(cli, args)
    if cli.restart or not os.path.isfile(path):
        return expected
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    for key in ("experiment", "fold", "protocol", "checkpoints", "fusion"):
        if payload.get(key) != expected[key]:
            raise RuntimeError(
                f"Cannot resume {path}: {key} differs; use --restart or another output directory"
            )
    payload["status"] = "in_progress"
    return payload


def _update_summary(payload):
    rows = _comparison_rows(payload["configurations"])
    payload["comparison_table"] = rows
    payload["gain_recovery_by_alpha"] = _gain_recovery(payload["configurations"])
    if rows:
        name = rows[0]["configuration"]
        payload["best_configuration"] = {
            "name": name,
            **payload["configurations"][name],
        }


def _write_diagnostics(path, payload, per_configuration, evaluator):
    diagnostic_payload = {
        "experiment": payload["experiment"],
        "comparison_convention": {
            "cosine_and_l1": "channel-L2-normalized per spatial location, then mean",
            "norm_ratio": "mean per-sample full-tensor L2 norm ratio",
        },
        "feature_shapes": evaluator.feature_shapes,
        "mapper_call_counts": {
            "24": evaluator.mapper24_calls,
            "48": evaluator.mapper48_calls,
        },
        "same_learned_projection_for_both_sources": True,
        "by_configuration": per_configuration,
    }
    _atomic_json(path, diagnostic_payload)


def _selected_configurations(cli):
    if cli.predicted_only:
        return tuple(item for item in CONFIGURATIONS if item[1] == "predicted")
    if cli.oracle_only:
        return tuple(item for item in CONFIGURATIONS if item[1] != "predicted")
    return CONFIGURATIONS


def main():
    cli = _parse_args()
    args = _repository_args(cli.config, cli)
    if (args.roi_x, args.roi_y, args.roi_z) != (96, 96, 96):
        raise ValueError("O8 requires roi=[96,96,96]")
    for path in (cli.completion_checkpoint, cli.specialist_checkpoint, cli.teacher_checkpoint):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    output_path = os.path.join(cli.output_dir, RESULT_NAME)
    diagnostics_path = os.path.join(cli.output_dir, DIAGNOSTICS_NAME)
    payload = _load_payload(output_path, cli, args)
    if "baseline" in payload["configurations"] and not payload.get("baseline_verified"):
        raise RuntimeError(
            "Existing O8 baseline failed reference verification; inspect the saved result "
            "and use --restart after correcting the inconsistency"
        )
    if (
        "O8-oracle-0.20" in payload["configurations"]
        and not payload.get("oracle_reference_verified")
    ):
        raise RuntimeError(
            "Existing O8 oracle alpha=0.20 failed O5 reference verification; inspect the "
            "saved result and use --restart after correcting the inconsistency"
        )
    if cli.predicted_only and not (
        payload.get("baseline_verified") and payload.get("oracle_reference_verified")
    ):
        raise RuntimeError(
            "--predicted-only requires an existing O8 result with verified baseline and "
            "O8-oracle-0.20 reference; run --oracle-only first"
        )

    loader = get_loader(args)
    completion = build_model(args, use_checkpoint=False)
    load_model_weights(cli.completion_checkpoint, completion, fold=2, role="calibrated completion")
    if completion.latent_mapper_architecture != "hierarchical_uncertainty_region":
        raise RuntimeError(
            "O8 requires the calibrated hierarchical_uncertainty_region checkpoint"
        )
    if completion.latent_mappers["48"].context_projection is None:
        raise RuntimeError("O8 calibrated 48^3 mapper has no trained 24^3 context path")
    specialist_args = copy.copy(args)
    specialist_args.latent_t1c_completion = {"enabled": False}
    specialist = build_model(specialist_args, use_checkpoint=False)
    load_model_weights(cli.specialist_checkpoint, specialist, fold=2, role="frozen no-T1c specialist")
    _verify_specialist_identity(specialist, completion)
    _freeze_and_verify(specialist, completion)
    del specialist

    teacher_args = copy.copy(args)
    teacher_args.in_channels = 4
    teacher_args.specialist = {"enabled": False}
    teacher_args.latent_t1c_completion = {"enabled": False}
    teacher = build_model(teacher_args, use_checkpoint=False)
    load_model_weights(cli.teacher_checkpoint, teacher, fold=2, role="frozen B1 teacher")
    _freeze_and_verify(completion, teacher)
    completion.cuda(args.gpu)
    teacher.cuda(args.gpu)
    evaluator = PredictedVsTrue48Evaluator(completion, teacher)

    metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)
    per_configuration_diagnostics = {}
    if os.path.isfile(diagnostics_path) and not cli.restart:
        with open(diagnostics_path, encoding="utf-8") as stream:
            per_configuration_diagnostics = json.load(stream).get("by_configuration", {})

    with torch.inference_mode():
        for name, source, alpha in _selected_configurations(cli):
            if name in payload["configurations"]:
                print(f"Skipping completed O8 configuration: {name}")
                continue
            print(f"Evaluating O8 configuration: {name}")
            evaluator.diagnostics[name] = MeanDiagnostics()
            predictor = partial(
                evaluator.predict_patch,
                variant=name,
                residual_source=source,
                alpha=alpha,
            )
            metrics = _evaluate(
                loader, _sliding(predictor, args), metric,
                post_sigmoid, post_pred, args,
            )
            stats = evaluator.diagnostics[name]
            payload["configurations"][name] = _configuration_record(
                metrics, source, alpha, stats
            )
            per_configuration_diagnostics[name] = _diagnostic_record(stats)
            verification_error = None

            if name == "baseline":
                metric_error = max(
                    abs(metrics[key] - BASELINE[key])
                    for key in ("ET", "TC", "WT", "ET_TC_mean")
                )
                payload["baseline_max_absolute_logit_error"] = (
                    evaluator.baseline_max_absolute_logit_error
                )
                payload["baseline_max_absolute_metric_error"] = metric_error
                payload["baseline_verified"] = (
                    evaluator.baseline_max_absolute_logit_error == 0.0
                    and metric_error <= REFERENCE_TOLERANCE
                )
                if not payload["baseline_verified"]:
                    verification_error = RuntimeError(
                        "O8 baseline did not reproduce the specialist: "
                        f"logit_error={evaluator.baseline_max_absolute_logit_error} "
                        f"metric_error={metric_error}"
                    )
            if name == "O8-oracle-0.20":
                reference_error = max(
                    abs(metrics[key] - O5_ORACLE_ALPHA_020[key])
                    for key in O5_ORACLE_ALPHA_020
                )
                payload["oracle_reference_max_absolute_metric_error"] = reference_error
                payload["oracle_reference_verified"] = (
                    reference_error <= REFERENCE_TOLERANCE
                )
                if not payload["oracle_reference_verified"]:
                    verification_error = RuntimeError(
                        "O8 true residual alpha=0.20 did not reproduce O5: "
                        f"max metric error={reference_error}"
                    )

            _update_summary(payload)
            _atomic_json(output_path, payload)
            _write_diagnostics(
                diagnostics_path, payload, per_configuration_diagnostics, evaluator
            )
            if verification_error is not None:
                raise verification_error

    expected_names = {name for name, _source, _alpha in CONFIGURATIONS}
    payload["status"] = (
        "complete"
        if expected_names.issubset(payload["configurations"])
        else "partial"
    )
    _update_summary(payload)
    _atomic_json(output_path, payload)
    _write_diagnostics(
        diagnostics_path, payload, per_configuration_diagnostics, evaluator
    )
    _atomic_csv(os.path.join(cli.output_dir, CSV_NAME), payload["comparison_table"])
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
