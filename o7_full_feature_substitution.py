"""O7: evaluation-only B1 full-feature substitution into the 3-channel specialist.

No residual, completion mapper, fusion projection, gate, attention map, or alpha
is used. Selected specialist skip tensors are replaced directly by aligned B1
full-modality tensors before running the frozen specialist decoder.
"""

import argparse
import copy
import csv
import json
import os
from functools import partial

import torch

from hierarchical_t1c_oracle import (
    BASELINE,
    DEFAULT_COMPLETION,
    DEFAULT_CONFIG,
    DEFAULT_SPECIALIST,
    DEFAULT_TEACHER,
    SCALES,
    MeanDiagnostics,
    _atomic_json,
    _decode,
    _encode_all,
    _encode_injection_features,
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


DEFAULT_OUTPUT = "./runs/oracle_fusion_ablations/fold_2/O7_full_feature_substitution"
RESULT_NAME = "o7_results.json"
CSV_NAME = "o7_comparison.csv"
O7_BASELINE = {
    **BASELINE,
    "mean": (BASELINE["ET"] + BASELINE["TC"] + BASELINE["WT"]) / 3.0,
}
VARIANTS = (
    ("baseline", ()),
    ("O7-24", ("24",)),
    ("O7-48", ("48",)),
    ("O7-96", ("96",)),
    ("O7-24-48", ("24", "48")),
    ("O7-24-96", ("24", "96")),
    ("O7-48-96", ("48", "96")),
    ("O7-all", SCALES),
)

FEATURE_INJECTION_POINTS = {
    "24": {
        "extraction": "encoder3(swinViT_hidden[1])",
        "decoder_consumer": "specialist.decoder3 skip input",
    },
    "48": {
        "extraction": "encoder2(swinViT_hidden[0])",
        "decoder_consumer": "specialist.decoder2 skip input",
    },
    "96": {
        "extraction": "encoder1(input)",
        "decoder_consumer": "specialist.decoder1 skip input",
    },
}

HISTORICAL_B5 = {
    "label": "Historical B5/B4c full-feature substitution (different model configuration)",
    "metrics": {
        "baseline": {"ET": 0.3350, "TC": 0.3683, "WT": 0.8790, "mean": 0.5274},
        "oracle_96": {"ET": 0.6361, "TC": 0.6171, "WT": 0.8523, "mean": 0.7018},
    },
    "source_teacher_checkpoint": "./runs/b0_full_modalities/fold_2/model.pt",
    "target_model_checkpoint": "./runs/b4c_feature_compensation/fold_2/model.pt",
    "target_input": "4 channels with T1c zeroed",
    "feature_extraction_location_96": "encoder1(input) / decoder1_skip",
    "replacement_operation": "direct teacher tensor substitution",
    "decoder_path": "B4c student decoder",
    "validation_protocol": {
        "fold": 2,
        "roi": [96, 96, 96],
        "configured_sw_batch_size": 4,
        "overlap": 0.5,
    },
    "warning": (
        "Historical B5 metrics use their own 0.35165 ET/TC baseline and must not "
        "be used to compute improvement over the current specialist."
    ),
}
HISTORICAL_B5["metrics"]["baseline"]["ET_TC_mean"] = (
    HISTORICAL_B5["metrics"]["baseline"]["ET"]
    + HISTORICAL_B5["metrics"]["baseline"]["TC"]
) / 2.0
HISTORICAL_B5["metrics"]["oracle_96"]["ET_TC_mean"] = (
    HISTORICAL_B5["metrics"]["oracle_96"]["ET"]
    + HISTORICAL_B5["metrics"]["oracle_96"]["TC"]
) / 2.0


class FullFeatureSubstitutionOracle:
    """Decode selected B1-full skip features with the specialist decoder."""

    def __init__(self, specialist, teacher):
        self.specialist = specialist
        self.teacher = teacher
        self.diagnostics = {}
        self.feature_shapes = {}
        self.baseline_max_absolute_logit_error = 0.0

    @staticmethod
    def _split_paired(paired_patch):
        if paired_patch.ndim != 5 or paired_patch.shape[1] != 4:
            raise ValueError(
                f"Expected paired [T1n,T2w,T2f]+T1c patch, got {tuple(paired_patch.shape)}"
            )
        specialist_patch = paired_patch[:, :3]
        t1c_patch = paired_patch[:, 3:4]
        if specialist_patch.shape[2:] != t1c_patch.shape[2:]:
            raise RuntimeError("Specialist and T1c oracle crops are not spatially aligned")
        return specialist_patch, t1c_patch

    def predict_patch(self, paired_patch, variant, active_replacement_scales):
        active_replacement_scales = frozenset(active_replacement_scales)
        unknown = active_replacement_scales.difference(SCALES)
        if unknown:
            raise ValueError(f"Unknown replacement scales: {sorted(unknown)}")

        specialist_patch, t1c_patch = self._split_paired(paired_patch)
        if specialist_patch.shape[1] != 3:
            raise RuntimeError("O7 specialist input must remain strictly 3-channel")
        teacher_full_input = _teacher_input(specialist_patch, t1c_patch)
        if teacher_full_input.shape[1] != 4:
            raise RuntimeError("O7 B1 teacher input must contain all four modalities")

        specialist_features = _encode_all(self.specialist, specialist_patch)
        teacher_features = _encode_injection_features(self.teacher, teacher_full_input)
        stats = self.diagnostics.setdefault(variant, MeanDiagnostics())
        substituted = dict(specialist_features)

        for scale in SCALES:
            specialist_feature = specialist_features[scale]
            teacher_feature = teacher_features[scale]
            if specialist_feature.shape != teacher_feature.shape:
                raise RuntimeError(
                    f"O7 feature shape mismatch at {scale}: "
                    f"specialist={tuple(specialist_feature.shape)} "
                    f"B1_full={tuple(teacher_feature.shape)}"
                )
            if not torch.isfinite(specialist_feature).all() or not torch.isfinite(teacher_feature).all():
                raise RuntimeError(f"O7 encountered non-finite features at {scale}")

            specialist_float = specialist_feature.float()
            teacher_float = teacher_feature.float()
            specialist_norm = specialist_float.norm().clamp_min(1e-8)
            teacher_norm = teacher_float.norm()
            cosine = torch.nn.functional.cosine_similarity(
                teacher_float.reshape(teacher_float.shape[0], -1),
                specialist_float.reshape(specialist_float.shape[0], -1),
                dim=1,
                eps=1e-8,
            ).mean()
            stats.mean(f"norm_ratio_{scale}", (teacher_norm / specialist_norm).item())
            stats.mean(f"cosine_similarity_{scale}", cosine.item())
            self.feature_shapes[scale] = {
                "specialist": list(specialist_feature.shape),
                "B1_full": list(teacher_feature.shape),
            }

            if scale in active_replacement_scales:
                # Direct object replacement: no residual arithmetic and no
                # calibrated completion/fusion module is called.
                substituted[scale] = teacher_feature
                if substituted[scale] is not teacher_feature:
                    raise RuntimeError(f"O7 failed direct substitution at {scale}")

        logits = _decode(self.specialist, substituted)
        if not active_replacement_scales:
            baseline_logits = _decode(self.specialist, specialist_features)
            self.baseline_max_absolute_logit_error = max(
                self.baseline_max_absolute_logit_error,
                float((logits - baseline_logits).abs().float().max().item()),
            )
        return logits


def _parse_args():
    parser = argparse.ArgumentParser(
        description="O7 direct B1 full-feature substitution oracle"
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
    return parser.parse_args()


def _variant_record(metrics, active_scales, diagnostics, feature_shapes):
    record = {
        **_with_delta(metrics, O7_BASELINE),
        "active_replacement_scales": list(active_scales),
        "source_model": "B1 full-modality teacher",
        "target_model": "frozen 3-channel T1c-missing specialist",
        "feature_shapes": feature_shapes,
        "feature_norm_ratio_B1_to_specialist": {
            scale: diagnostics.value(f"norm_ratio_{scale}") for scale in SCALES
        },
        "feature_cosine_similarity_B1_vs_specialist": {
            scale: diagnostics.value(f"cosine_similarity_{scale}") for scale in SCALES
        },
        "interpretation": _interpret(metrics["ET_TC_mean"]),
    }
    return record


def _comparison_rows(results):
    return sorted(
        [
            {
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
            }
            for name, result in results.items()
        ],
        key=lambda row: row["ET_TC_mean"],
        reverse=True,
    )


def _atomic_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _initial_payload(cli, args):
    return {
        "experiment": "O7_full_feature_substitution",
        "status": "in_progress",
        "fold": 2,
        "protocol": {
            "roi": [args.roi_x, args.roi_y, args.roi_z],
            "sw_batch_size": 1,
            "overlap": 0.5,
            "amp": bool(args.amp),
            "specialist_modalities": ["t1n", "t2w", "t2f"],
            "teacher_modalities": ["t1n", "t1c", "t2w", "t2f"],
        },
        "checkpoints": {
            "specialist": cli.specialist_checkpoint,
            "B1_teacher": cli.teacher_checkpoint,
            "calibrated_completion_identity_check_only": cli.completion_checkpoint,
        },
        "operation": "F_fused,l = F_B1_full,l at active replacement scales",
        "unused_components": [
            "residual prediction", "learned fusion projection", "reliability gate",
            "region attention", "alpha scaling", "calibrated completion mapper",
        ],
        "feature_injection_points": FEATURE_INJECTION_POINTS,
        "specialist_reference": O7_BASELINE,
        "variants": {},
        "comparison_table": [],
        "best_configuration": None,
        "current_vs_previous_oracles": {},
        "historical_B5_context": HISTORICAL_B5,
        "all_parameters_frozen": True,
        "optimizer_used": False,
    }


def _load_payload(path, cli, args):
    expected = _initial_payload(cli, args)
    if cli.restart or not os.path.isfile(path):
        return expected
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    for key in ("experiment", "fold", "protocol", "checkpoints", "operation"):
        if payload.get(key) != expected[key]:
            raise RuntimeError(
                f"Cannot resume {path}: {key} differs; use --restart or another output directory"
            )
    payload["status"] = "in_progress"
    return payload


def _update_summary(payload):
    rows = _comparison_rows(payload["variants"])
    payload["comparison_table"] = rows
    if rows:
        name = rows[0]["configuration"]
        payload["best_configuration"] = {"name": name, **payload["variants"][name]}
    o7_96 = payload["variants"].get("O7-96", {}).get("ET_TC_mean")
    o7_all = payload["variants"].get("O7-all", {}).get("ET_TC_mean")
    payload["current_vs_previous_oracles"] = {
        "Frozen specialist": O7_BASELINE["ET_TC_mean"],
        "Previous residual oracle, best alpha": 0.41221,
        "O7-96": o7_96,
        "O7-all": o7_all,
        "Historical B5 oracle 96 (different configuration)": (
            HISTORICAL_B5["metrics"]["oracle_96"]["ET_TC_mean"]
        ),
    }


def main():
    cli = _parse_args()
    args = _repository_args(cli.config, cli)
    if (args.roi_x, args.roi_y, args.roi_z) != (96, 96, 96):
        raise ValueError("O7 requires roi=[96,96,96]")
    for path in (cli.completion_checkpoint, cli.specialist_checkpoint, cli.teacher_checkpoint):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    loader = get_loader(args)

    # Load the calibrated model on CPU only to prove its backbone is identical.
    # It is deleted before GPU inference and cannot activate completion modules.
    completion = build_model(args, use_checkpoint=False)
    load_model_weights(cli.completion_checkpoint, completion, fold=2, role="calibrated identity check")
    specialist_args = copy.copy(args)
    specialist_args.latent_t1c_completion = {"enabled": False}
    specialist = build_model(specialist_args, use_checkpoint=False)
    load_model_weights(cli.specialist_checkpoint, specialist, fold=2, role="frozen no-T1c specialist")
    _verify_specialist_identity(specialist, completion)
    _freeze_and_verify(specialist, completion)
    del completion

    teacher_args = copy.copy(args)
    teacher_args.in_channels = 4
    teacher_args.specialist = {"enabled": False}
    teacher_args.latent_t1c_completion = {"enabled": False}
    teacher = build_model(teacher_args, use_checkpoint=False)
    load_model_weights(cli.teacher_checkpoint, teacher, fold=2, role="frozen B1 teacher")
    _freeze_and_verify(specialist, teacher)
    specialist.cuda(args.gpu)
    teacher.cuda(args.gpu)

    oracle = FullFeatureSubstitutionOracle(specialist, teacher)
    from monai.metrics import DiceMetric
    from monai.transforms import Activations, AsDiscrete
    from monai.utils.enums import MetricReduction

    metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)

    output_path = os.path.join(cli.output_dir, RESULT_NAME)
    payload = _load_payload(output_path, cli, args)
    with torch.inference_mode():
        for name, active_scales in VARIANTS:
            if name in payload["variants"]:
                print(f"Skipping completed O7 variant: {name}")
                continue
            print(f"Evaluating O7 variant: {name}")
            oracle.diagnostics[name] = MeanDiagnostics()
            predictor = partial(
                oracle.predict_patch,
                variant=name,
                active_replacement_scales=active_scales,
            )
            metrics = _evaluate(
                loader, _sliding(predictor, args), metric,
                post_sigmoid, post_pred, args,
            )
            payload["variants"][name] = _variant_record(
                metrics, active_scales, oracle.diagnostics[name], oracle.feature_shapes
            )
            if name == "baseline":
                metric_error = max(
                    abs(metrics[key] - O7_BASELINE[key])
                    for key in ("ET", "TC", "WT", "mean", "ET_TC_mean")
                )
                payload["baseline_max_absolute_logit_error"] = (
                    oracle.baseline_max_absolute_logit_error
                )
                payload["baseline_max_absolute_metric_error"] = metric_error
                payload["baseline_verified"] = (
                    oracle.baseline_max_absolute_logit_error == 0.0 and metric_error <= 1e-5
                )
                if not payload["baseline_verified"]:
                    raise RuntimeError(
                        "O7 baseline did not reproduce the frozen specialist: "
                        f"logit_error={oracle.baseline_max_absolute_logit_error}, "
                        f"metric_error={metric_error}"
                    )
            _update_summary(payload)
            _atomic_json(output_path, payload)

    payload["status"] = "complete"
    _update_summary(payload)
    _atomic_json(output_path, payload)
    _atomic_csv(os.path.join(cli.output_dir, CSV_NAME), payload["comparison_table"])
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
