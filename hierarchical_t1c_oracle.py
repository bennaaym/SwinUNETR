"""Evaluation-only B1-residual oracle for hierarchical T1c completion.

This entry point is deliberately separate from the training pipeline. It never
constructs an optimizer, never enables gradients, and never mutates checkpoint
parameters. Every teacher/student comparison uses the same sliding-window crop.
"""

import argparse
import copy
import json
import os
from contextlib import nullcontext
from functools import partial

import numpy as np
import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete
from monai.utils.enums import MetricReduction

from main import parser as training_parser
from models import build_model
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config
from utils.data_utils import get_loader


SCALES = ("24", "48", "96")
BASELINE = {"ET": 0.3946933, "TC": 0.4295287, "WT": 0.8834577, "ET_TC_mean": 0.4121016413}
DEFAULT_CONFIG = "configs/not1c_specialist_hierarchical_t1c_completion_calibrated_fold2.yaml"
DEFAULT_COMPLETION = "./runs/specialist_hierarchical_t1c_completion_calibrated/fold_2/best_et_tc.pt"
DEFAULT_SPECIALIST = "./runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt"
DEFAULT_TEACHER = "./runs/b1_modality_dropout_weighted/fold_2/model.pt"
DEFAULT_OUTPUT = "./runs/oracle_diagnostics/fold_2"


def _parse_args():
    parser = argparse.ArgumentParser(description="Hierarchical T1c oracle evaluation")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--completion-checkpoint", default=DEFAULT_COMPLETION)
    parser.add_argument("--specialist-checkpoint", default=DEFAULT_SPECIALIST)
    parser.add_argument("--teacher-checkpoint", default=DEFAULT_TEACHER)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-name", default="oracle_summary.json")
    parser.add_argument(
        "--modes", nargs="+", choices=("baseline", "replay", "hybrid"),
        default=("baseline", "replay", "hybrid"),
    )
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def _repository_args(config_path, cli):
    config = load_experiment_config(config_path)
    defaults = config_to_argparse_defaults(config)
    training_parser.set_defaults(**defaults)
    args = training_parser.parse_args([])
    args.config = config_path
    args.eval_only = True
    args.test_mode = True
    args.distributed = False
    args.rank = 0
    args.gpu = 0
    args.world_size = 1
    args.amp = not cli.no_amp
    args.sw_batch_size = int(cli.sw_batch_size)
    args.infer_overlap = float(cli.overlap)
    if args.fold != 2:
        raise ValueError(f"Hierarchical oracle requires Fold 2, got fold={args.fold}")
    if args.sw_batch_size != 1:
        raise ValueError("The 20 GiB oracle protocol requires --sw-batch-size 1")
    if not np.isclose(args.infer_overlap, 0.5):
        raise ValueError("The oracle protocol requires overlap=0.5")
    return args


def _teacher_input(student_patch, t1c_patch):
    if student_patch.shape[1] != 3 or t1c_patch.shape[1] != 1:
        raise ValueError(
            f"Expected aligned student/T1c patches with 3+1 channels, got "
            f"{tuple(student_patch.shape)} and {tuple(t1c_patch.shape)}"
        )
    return torch.cat(
        (student_patch[:, 0:1], t1c_patch, student_patch[:, 1:3]), dim=1
    )


def _encode_injection_features(model, inputs):
    hidden = model.swinViT(inputs, model.normalize)
    features = {
        "96": model.encoder1(inputs),
        "48": model.encoder2(hidden[0]),
        "24": model.encoder3(hidden[1]),
    }
    del hidden
    return features


def _encode_all(model, inputs):
    hidden = model.swinViT(inputs, model.normalize)
    return {
        "deep": model.encoder10(hidden[4]),
        "skip3": hidden[3],
        "enc3": model.encoder4(hidden[2]),
        "24": model.encoder3(hidden[1]),
        "48": model.encoder2(hidden[0]),
        "96": model.encoder1(inputs),
    }


def _decode(model, features):
    dec3 = model.decoder5(features["deep"], features["skip3"])
    dec2 = model.decoder4(dec3, features["enc3"])
    dec1 = model.decoder3(dec2, features["24"])
    dec0 = model.decoder2(dec1, features["48"])
    out = model.decoder1(dec0, features["96"])
    return model.out(out)


def _metric_record(values):
    record = {
        "ET": float(values[2]),
        "TC": float(values[0]),
        "WT": float(values[1]),
        "mean": float(np.mean(values)),
    }
    record["ET_TC_mean"] = (record["ET"] + record["TC"]) / 2.0
    return record


def _with_delta(record, baseline):
    result = dict(record)
    result["delta_vs_specialist"] = {
        name: float(record[name] - baseline[name])
        for name in ("ET", "TC", "WT", "ET_TC_mean")
    }
    return result


class MeanDiagnostics:
    def __init__(self):
        self.sums = {}
        self.counts = {}
        self.maxima = {}

    def mean(self, key, value):
        self.sums[key] = self.sums.get(key, 0.0) + float(value)
        self.counts[key] = self.counts.get(key, 0) + 1

    def maximum(self, key, value):
        self.maxima[key] = max(self.maxima.get(key, 0.0), float(value))

    def value(self, key):
        return self.sums[key] / self.counts[key]


class HierarchicalT1cOracle:
    def __init__(self, specialist, completion, teacher):
        self.specialist = specialist
        self.completion = completion
        self.teacher = teacher
        self.replay = MeanDiagnostics()
        self.hybrid = {}
        self.feature_shapes = {}
        self.zero_alpha_max_abs_error = 0.0

    @staticmethod
    def _split_paired(paired_patch):
        if paired_patch.ndim != 5 or paired_patch.shape[1] != 4:
            raise ValueError(f"Expected paired 3-channel+T1c patch, got {tuple(paired_patch.shape)}")
        student_patch = paired_patch[:, :3]
        t1c_patch = paired_patch[:, 3:4]
        if student_patch.shape[2:] != t1c_patch.shape[2:]:
            raise RuntimeError("Student and T1c oracle crops are not spatially aligned")
        return student_patch, t1c_patch

    def baseline_patch(self, student_patch):
        return self.specialist(student_patch)

    def _teacher_residual(self, student_patch, t1c_patch):
        full_input = _teacher_input(student_patch, t1c_patch)
        missing_input = full_input.clone()
        missing_input[:, 1:2] = 0
        full_features = _encode_injection_features(self.teacher, full_input)
        missing_features = _encode_injection_features(self.teacher, missing_input)
        residual = {
            scale: full_features[scale] - missing_features[scale] for scale in SCALES
        }
        for scale in SCALES:
            expected = {"24": (96, 24), "48": (48, 48), "96": (48, 96)}[scale]
            shape = residual[scale].shape
            if shape[1] != expected[0] or tuple(shape[2:]) != (expected[1],) * 3:
                raise RuntimeError(f"Unexpected teacher residual shape at {scale}: {tuple(shape)}")
            self.feature_shapes[f"teacher_residual_{scale}"] = list(shape)
        return full_input, missing_input, full_features, missing_features, residual

    def replay_patch(self, paired_patch):
        student_patch, t1c_patch = self._split_paired(paired_patch)
        full_input = _teacher_input(student_patch, t1c_patch)
        missing_input = full_input.clone()
        missing_input[:, 1:2] = 0
        full_all = _encode_all(self.teacher, full_input)
        missing_injection = _encode_injection_features(self.teacher, missing_input)
        replay_features = dict(full_all)
        for scale in SCALES:
            residual = full_all[scale] - missing_injection[scale]
            reconstructed = missing_injection[scale] + residual
            absolute = (reconstructed - full_all[scale]).abs()
            epsilon = torch.finfo(reconstructed.dtype).eps
            feature_scale = max(
                float(full_all[scale].abs().max().item()),
                float(missing_injection[scale].abs().max().item()),
                1.0,
            )
            atol = 16.0 * epsilon * feature_scale
            rtol = 16.0 * epsilon
            if not torch.allclose(reconstructed, full_all[scale], atol=atol, rtol=rtol):
                raise RuntimeError(
                    f"B1 residual replay identity failed at {scale}: "
                    f"max_abs={absolute.max().item()} atol={atol} rtol={rtol}"
                )
            relative = (
                (reconstructed - full_all[scale]).float().norm()
                / full_all[scale].float().norm().clamp_min(1e-8)
            )
            self.replay.mean(f"mean_abs_{scale}", absolute.float().mean().item())
            self.replay.maximum(f"max_abs_{scale}", absolute.float().max().item())
            self.replay.mean(f"relative_l2_{scale}", relative.item())
            self.replay.maximum(f"identity_atol_{scale}", atol)
            self.replay.maximum(f"identity_rtol_{scale}", rtol)
            replay_features[scale] = reconstructed
            self.feature_shapes[f"replay_{scale}"] = list(reconstructed.shape)
        direct_logits = _decode(self.teacher, full_all)
        replay_logits = _decode(self.teacher, replay_features)
        prediction_error = (replay_logits - direct_logits).abs().float().max().item()
        prediction_scale = max(
            float(replay_logits.abs().max().item()),
            float(direct_logits.abs().max().item()),
            1.0,
        )
        prediction_atol = 32.0 * torch.finfo(replay_logits.dtype).eps * prediction_scale
        prediction_rtol = 32.0 * torch.finfo(replay_logits.dtype).eps
        if not torch.allclose(
            replay_logits, direct_logits, atol=prediction_atol, rtol=prediction_rtol
        ):
            raise RuntimeError(
                "Replayed B1 logits do not match direct full-modality logits: "
                f"max_abs={prediction_error} atol={prediction_atol} rtol={prediction_rtol}"
            )
        self.replay.maximum("prediction_max_abs", prediction_error)
        self.replay.maximum("prediction_atol", prediction_atol)
        self.replay.maximum("prediction_rtol", prediction_rtol)
        return replay_logits

    def hybrid_patch(
        self,
        paired_patch,
        variant,
        alpha_values,
        active_scales=SCALES,
        reliability_mode="predicted",
        region_mode="enhanced",
        projection_mode="learned",
    ):
        """Inject the exact B1 residual with evaluation-only fusion controls.

        The defaults reproduce the original oracle exactly.  Ablations bypass
        modules rather than modifying their weights, so checkpoint state and
        the calibrated training path are unaffected.
        """
        active_scales = frozenset(active_scales)
        unknown_scales = active_scales.difference(SCALES)
        if unknown_scales:
            raise ValueError(f"Unknown oracle injection scales: {sorted(unknown_scales)}")
        if reliability_mode not in {"predicted", "ones"}:
            raise ValueError(f"Unsupported reliability mode: {reliability_mode!r}")
        if region_mode not in {"enhanced", "disabled"}:
            raise ValueError(f"Unsupported region mode: {region_mode!r}")
        if projection_mode not in {"learned", "identity"}:
            raise ValueError(f"Unsupported projection mode: {projection_mode!r}")
        student_patch, t1c_patch = self._split_paired(paired_patch)
        observed = _encode_all(self.completion, student_patch)
        _, _, teacher_full, teacher_missing, residual = self._teacher_residual(
            student_patch, t1c_patch
        )
        # Only the differences are needed below. Releasing the two source maps
        # keeps the per-window memory footprint bounded during large sweeps.
        del teacher_full, teacher_missing
        stats = self.hybrid.setdefault(variant, MeanDiagnostics())
        fused = dict(observed)
        for scale in SCALES:
            if observed[scale].shape != residual[scale].shape:
                raise RuntimeError(
                    f"Oracle injection mismatch at {scale}: specialist={tuple(observed[scale].shape)} "
                    f"teacher={tuple(residual[scale].shape)}"
                )
            fusion = self.completion.latent_fusions[scale]
            if fusion.mode != "region_enhanced":
                raise RuntimeError(
                    f"Oracle requires region-enhanced fusion, got {fusion.mode!r}"
                )
            if reliability_mode == "predicted":
                # Reliability is recomputed from the true oracle residual;
                # no completion-prediction reliability map is reused.
                log_variance = fusion.uncertainty_head(residual[scale]).clamp(
                    min=fusion.logvar_min, max=fusion.logvar_max
                )
                reliability = torch.exp(-torch.exp(log_variance)).clamp(0.0, 1.0)
            else:
                # Do not call the learned head when the gate is bypassed.
                reliability = torch.ones_like(residual[scale][:, :1])
            if region_mode == "enhanced":
                region_attention = torch.sigmoid(fusion.region_head(observed[scale]))
                region_gate = 1.0 + fusion.beta_region * region_attention
            else:
                # A=0 makes the multiplicative enhancement exactly one.
                region_attention = torch.zeros_like(observed[scale][:, :1])
                region_gate = 1.0
            if projection_mode == "learned":
                projected_residual = fusion.pseudo_projection(residual[scale])
            else:
                # This branch intentionally never touches pseudo_projection.
                projected_residual = residual[scale]
                if projected_residual.shape != observed[scale].shape:
                    raise RuntimeError(
                        f"Identity projection mismatch at {scale}: "
                        f"residual={tuple(projected_residual.shape)} "
                        f"observed={tuple(observed[scale].shape)}"
                    )
            raw_correction = reliability * region_gate * projected_residual
            alpha = fusion.alpha if alpha_values is None else fusion.alpha.new_tensor(alpha_values[scale])
            if scale in active_scales:
                correction = alpha * raw_correction
            else:
                # Multiplication by zero could preserve NaNs; zeros_like makes
                # disabled scales unconditionally and exactly zero.
                raw_correction = torch.zeros_like(raw_correction)
                correction = torch.zeros_like(raw_correction)
                if torch.count_nonzero(correction).item() != 0:
                    raise RuntimeError(f"Disabled scale {scale} produced a correction")
            fused[scale] = observed[scale] + correction
            observed_norm = observed[scale].float().norm().clamp_min(1e-8)
            stats.mean(f"alpha_{scale}", alpha.item())
            stats.mean(f"region_attention_mean_{scale}", region_attention.float().mean().item())
            stats.mean(f"reliability_mean_{scale}", reliability.float().mean().item())
            stats.mean(f"raw_correction_ratio_{scale}", (raw_correction.float().norm() / observed_norm).item())
            stats.mean(f"final_correction_ratio_{scale}", (correction.float().norm() / observed_norm).item())
            self.feature_shapes[f"specialist_observed_{scale}"] = list(observed[scale].shape)
        logits = _decode(self.completion, fused)
        if not active_scales or (
            alpha_values is not None
            and all(float(value) == 0.0 for value in alpha_values.values())
        ):
            baseline_logits = _decode(self.completion, observed)
            self.zero_alpha_max_abs_error = max(
                self.zero_alpha_max_abs_error,
                float((logits - baseline_logits).abs().float().max().item()),
            )
        return logits


def _evaluate(loader, inferer, metric, post_sigmoid, post_pred, args, needs_t1c):
    totals = torch.zeros(3, dtype=torch.float64)
    counts = torch.zeros(3, dtype=torch.float64)
    for index, batch in enumerate(loader):
        student = batch["image"].cuda(args.gpu, non_blocking=True)
        target = batch["label"].cuda(args.gpu, non_blocking=True)
        inference_input = student
        if needs_t1c:
            t1c = batch["t1c_target"].cuda(args.gpu, non_blocking=True)
            inference_input = torch.cat((student, t1c), dim=1)
        context = torch.amp.autocast("cuda", enabled=args.amp) if args.amp else nullcontext()
        with context:
            logits = inferer(inference_input)
        predictions = [post_pred(post_sigmoid(value)) for value in decollate_batch(logits)]
        labels = decollate_batch(target)
        metric.reset()
        metric(y_pred=predictions, y=labels)
        values, not_nans = metric.aggregate()
        totals += (values.double() * not_nans.double()).cpu()
        counts += not_nans.double().cpu()
        print(f"Oracle validation volume {index + 1}/{len(loader)}")
        del student, target, inference_input, logits, predictions, labels
    if torch.any(counts == 0):
        raise RuntimeError(f"Oracle Dice contains empty metric counts: {counts.tolist()}")
    return _metric_record((totals / counts).numpy())


def _sliding(predictor, args):
    return partial(
        sliding_window_inference,
        roi_size=(args.roi_x, args.roi_y, args.roi_z),
        sw_batch_size=1,
        predictor=predictor,
        overlap=0.5,
    )


def _freeze_and_verify(*models):
    for model in models:
        model.requires_grad_(False)
        model.eval()
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError("Oracle models must be frozen and in eval mode")


def _verify_specialist_identity(specialist, completion):
    specialist_state = specialist.state_dict()
    completion_state = completion.state_dict()
    mismatched = []
    for name, value in specialist_state.items():
        if name not in completion_state or not torch.equal(value.cpu(), completion_state[name].cpu()):
            mismatched.append(name)
    if mismatched:
        raise RuntimeError(
            "Calibrated checkpoint does not preserve the selected specialist weights: "
            + ", ".join(mismatched[:10])
        )
    print("Calibrated specialist backbone identity: VERIFIED")


def _replay_payload(diagnostics):
    return {
        "reconstruction_error": {
            scale: {
                "mean_absolute": diagnostics.value(f"mean_abs_{scale}"),
                "max_absolute": diagnostics.maxima[f"max_abs_{scale}"],
                "relative_l2": diagnostics.value(f"relative_l2_{scale}"),
                "verification_atol": diagnostics.maxima[f"identity_atol_{scale}"],
                "verification_rtol": diagnostics.maxima[f"identity_rtol_{scale}"],
            }
            for scale in SCALES
        },
        "prediction_max_absolute_difference": diagnostics.maxima["prediction_max_abs"],
        "prediction_verification_atol": diagnostics.maxima["prediction_atol"],
        "prediction_verification_rtol": diagnostics.maxima["prediction_rtol"],
    }


def _fusion_payload(diagnostics):
    return {
        "scales": {
            scale: {
                "alpha": diagnostics.value(f"alpha_{scale}"),
                "region_attention_mean": diagnostics.value(f"region_attention_mean_{scale}"),
                "reliability_mean": diagnostics.value(f"reliability_mean_{scale}"),
                "raw_correction_ratio": diagnostics.value(f"raw_correction_ratio_{scale}"),
                "final_correction_ratio": diagnostics.value(f"final_correction_ratio_{scale}"),
            }
            for scale in SCALES
        }
    }


def _atomic_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    cli = _parse_args()
    args = _repository_args(cli.config, cli)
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
    payload = {
        "experiment": "hierarchical_t1c_oracle",
        "fold": 2,
        "checkpoint": cli.completion_checkpoint,
        "specialist_checkpoint": cli.specialist_checkpoint,
        "teacher_checkpoint": cli.teacher_checkpoint,
        "roi": [args.roi_x, args.roi_y, args.roi_z],
        "sw_batch_size": 1,
        "overlap": 0.5,
        "amp": bool(args.amp),
        "specialist_baseline": {},
        "b1_residual_replay": {},
        "hybrid_oracle": {},
    }

    with torch.inference_mode():
        if "baseline" in cli.modes or "hybrid" in cli.modes:
            baseline_metrics = _evaluate(
                loader, _sliding(oracle.baseline_patch, args), metric,
                post_sigmoid, post_pred, args, needs_t1c=False,
            )
            payload["specialist_baseline"] = _with_delta(baseline_metrics, BASELINE)
        else:
            baseline_metrics = BASELINE

        if "replay" in cli.modes:
            replay_metrics = _evaluate(
                loader, _sliding(oracle.replay_patch, args), metric,
                post_sigmoid, post_pred, args, needs_t1c=True,
            )
            payload["b1_residual_replay"] = {
                "direct_full_b1_metrics": replay_metrics,
                **_replay_payload(oracle.replay),
            }

        if "hybrid" in cli.modes:
            variants = (
                ("no_correction", {scale: 0.0 for scale in SCALES}),
                ("learned_alpha", None),
                ("alpha_0_05", {scale: 0.05 for scale in SCALES}),
                ("alpha_0_10", {scale: 0.10 for scale in SCALES}),
                ("alpha_0_20", {scale: 0.20 for scale in SCALES}),
            )
            for name, alpha_values in variants:
                print(f"Evaluating hybrid oracle variant: {name}")
                predictor = partial(
                    oracle.hybrid_patch,
                    variant=name,
                    alpha_values=(
                        alpha_values
                        if alpha_values is not None
                        else None
                    ),
                )
                metrics = _evaluate(
                    loader, _sliding(predictor, args), metric,
                    post_sigmoid, post_pred, args, needs_t1c=True,
                )
                payload["hybrid_oracle"][name] = {
                    **_with_delta(metrics, baseline_metrics),
                    **_fusion_payload(oracle.hybrid[name]),
                }
            payload["zero_alpha_max_absolute_logit_error"] = oracle.zero_alpha_max_abs_error
            if oracle.zero_alpha_max_abs_error > 1e-5:
                raise RuntimeError(
                    "Zero-alpha hybrid does not reproduce the completion model's frozen "
                    f"specialist path: max error={oracle.zero_alpha_max_abs_error}"
                )
            zero_metrics = payload["hybrid_oracle"]["no_correction"]
            zero_metric_error = max(
                abs(float(zero_metrics[name]) - float(baseline_metrics[name]))
                for name in ("ET", "TC", "WT", "mean", "ET_TC_mean")
            )
            payload["zero_alpha_max_absolute_metric_error"] = zero_metric_error
            if zero_metric_error > 1e-6:
                raise RuntimeError(
                    "Zero-alpha hybrid did not reproduce the frozen specialist metrics: "
                    f"max error={zero_metric_error}"
                )
            fixed_ratios = [
                payload["hybrid_oracle"][name]["scales"]["96"]["final_correction_ratio"]
                for name in ("alpha_0_05", "alpha_0_10", "alpha_0_20")
            ]
            if not (0.0 < fixed_ratios[0] < fixed_ratios[1] < fixed_ratios[2]):
                raise RuntimeError(f"Alpha sweep did not change fusion strength: {fixed_ratios}")

    payload["feature_shapes"] = oracle.feature_shapes
    payload["all_parameters_frozen"] = True
    payload["optimizer_used"] = False
    output_path = os.path.join(cli.output_dir, cli.summary_name)
    _atomic_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("Saved oracle summary:", output_path)


if __name__ == "__main__":
    main()
