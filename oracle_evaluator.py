"""Evaluation-only feature-substitution diagnostics for missing-modality models."""

import csv
import io
import json
import os

import numpy as np
import torch

from monai.inferers import sliding_window_inference

from trainer import val_epoch


ORACLE_MODES = (
    "no_comp",
    "learned_comp",
    "oracle_deep",
    "oracle_deep_skip3",
    "oracle_multiscale",
    "teacher_full_reference",
    "oracle_progressive_1",
    "oracle_progressive_2",
    "oracle_progressive_3",
    "oracle_progressive_4",
    "oracle_progressive_5",
    "oracle_progressive_6",
    "oracle_only_deep",
    "oracle_only_decoder5_skip",
    "oracle_only_decoder4_skip",
    "oracle_only_decoder3_skip",
    "oracle_only_decoder2_skip",
    "oracle_only_decoder1_skip",
)
FEATURE_NAMES = (
    "deep",
    "decoder5_skip",
    "decoder4_skip",
    "decoder3_skip",
    "decoder2_skip",
    "decoder1_skip",
)
MODE_SUBSTITUTIONS = {
    "no_comp": (),
    "learned_comp": (),
    "oracle_deep": ("deep",),
    "oracle_deep_skip3": ("deep", "decoder5_skip"),
    "oracle_multiscale": FEATURE_NAMES,
    "teacher_full_reference": FEATURE_NAMES,
    **{
        f"oracle_progressive_{level_count}": FEATURE_NAMES[:level_count]
        for level_count in range(1, len(FEATURE_NAMES) + 1)
    },
    **{
        f"oracle_only_{feature_name}": (feature_name,)
        for feature_name in FEATURE_NAMES
    },
}

# Public localization aliases reuse the already validated canonical paths.
MODE_ALIASES = {
    "oracle_progressive_1": "oracle_deep",
    "oracle_progressive_2": "oracle_deep_skip3",
    "oracle_progressive_6": "oracle_multiscale",
    "oracle_only_deep": "oracle_deep",
}
TEACHER_MODES = set(ORACLE_MODES) - {"no_comp", "learned_comp"}
METRIC_NAMES = ("ET", "TC", "WT", "mean")
MODALITY_TO_CHANNEL = {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3}


def mode_needs_teacher(mode):
    return mode in TEACHER_MODES


def canonical_mode(mode):
    return MODE_ALIASES.get(mode, mode)


def _localization_modes(config):
    localization = config.get("localization", {})
    if not localization.get("enabled", False):
        return list(config["modes"])
    multi_modality = bool(config.get("missing_modalities"))
    modes = ["no_comp" if multi_modality else "learned_comp"]
    if localization.get("progressive", False):
        modes.extend(f"oracle_progressive_{index}" for index in range(1, 7))
    if localization.get("per_scale", False):
        modes.extend(f"oracle_only_{name}" for name in FEATURE_NAMES)
    if multi_modality:
        modes.append("teacher_full_reference")
    return modes


def _unique_canonical_modes(modes):
    result = []
    for mode in modes:
        canonical = canonical_mode(mode)
        if canonical not in result:
            result.append(canonical)
    return result


class OracleEvaluator:
    """Decode selected teacher encoder tensors with the frozen student decoder."""

    def __init__(
        self, student, teacher=None, t1c_channel_index=1, diagnostics=None,
        missing_modality="t1c", missing_channel_index=None,
    ):
        self.student = student.module if hasattr(student, "module") else student
        self.teacher = teacher.module if hasattr(teacher, "module") else teacher
        if missing_modality not in MODALITY_TO_CHANNEL:
            raise ValueError(f"Unsupported missing modality: {missing_modality}")
        expected_index = MODALITY_TO_CHANNEL[missing_modality]
        if missing_channel_index is None:
            missing_channel_index = t1c_channel_index if missing_modality == "t1c" else expected_index
        self.missing_modality = missing_modality
        self.missing_channel_index = int(missing_channel_index)
        if self.missing_channel_index != expected_index:
            raise ValueError(
                f"{missing_modality} must use channel {expected_index}, got {self.missing_channel_index}"
            )
        # Backward-compatible attribute for callers inspecting the T1c evaluator.
        self.t1c_channel_index = self.missing_channel_index
        self.diagnostics = diagnostics or {}
        self.feature_shapes = {}
        self.oracle_identity_max_abs_error = {}
        self.oracle_identity_tolerance = {}
        self._printed_modes = set()

    @staticmethod
    def split_paired_patch(paired_patch, missing_channel_index=1):
        if paired_patch.ndim != 5 or paired_patch.shape[1] != 8:
            raise ValueError(f"Expected paired patch [B, 8, ...], got {tuple(paired_patch.shape)}")
        x_missing_patch = paired_patch[:, :4]
        x_full_patch = paired_patch[:, 4:]
        assert x_missing_patch.shape[2:] == x_full_patch.shape[2:]
        assert torch.count_nonzero(x_missing_patch[:, missing_channel_index]).item() == 0
        return x_missing_patch, x_full_patch

    @staticmethod
    def _encode(model, inputs):
        hidden = model.swinViT(inputs, model.normalize)
        enc0 = model.encoder1(inputs)
        enc1 = model.encoder2(hidden[0])
        enc2 = model.encoder3(hidden[1])
        enc3 = model.encoder4(hidden[2])
        deep = model.encoder10(hidden[4])
        return {
            "deep": deep,
            "decoder5_skip": hidden[3],
            "decoder4_skip": enc3,
            "decoder3_skip": enc2,
            "decoder2_skip": enc1,
            "decoder1_skip": enc0,
        }

    def _decode_with_student(self, features):
        dec3 = self.student.decoder5(features["deep"], features["decoder5_skip"])
        dec2 = self.student.decoder4(dec3, features["decoder4_skip"])
        dec1 = self.student.decoder3(dec2, features["decoder3_skip"])
        dec0 = self.student.decoder2(dec1, features["decoder2_skip"])
        out = self.student.decoder1(dec0, features["decoder1_skip"])
        return self.student.out(out)

    def _substitute(self, mode, student_features, teacher_features):
        selected = set(MODE_SUBSTITUTIONS[mode])
        result = dict(student_features)
        for name in selected:
            student_tensor = student_features[name]
            teacher_tensor = teacher_features[name]
            assert student_tensor.shape == teacher_tensor.shape, (
                f"Shape mismatch for {name}: student={tuple(student_tensor.shape)} "
                f"teacher={tuple(teacher_tensor.shape)}"
            )
            result[name] = teacher_tensor
        if mode != "teacher_full_reference" and selected:
            fs = student_features["deep"]
            ft = teacher_features["deep"]
            oracle_sum = fs + (ft - fs)
            if not torch.isfinite(oracle_sum).all() or not torch.isfinite(ft).all():
                raise AssertionError("Oracle identity check encountered non-finite feature values")
            error = float((oracle_sum - ft).abs().max().item())
            self.oracle_identity_max_abs_error[mode] = max(
                error, self.oracle_identity_max_abs_error.get(mode, 0.0)
            )
            # AMP commonly makes these tensors float16. Cancellation in
            # Fs + (Ft - Fs) then has an error proportional to feature scale,
            # so use the active dtype's machine precision instead of a fixed
            # float32-scale absolute tolerance. Decoding still consumes Ft
            # directly, as permitted by the diagnostic specification.
            epsilon = torch.finfo(oracle_sum.dtype).eps
            scale = max(float(fs.abs().max().item()), float(ft.abs().max().item()), 1.0)
            atol = 8.0 * epsilon * scale
            rtol = 8.0 * epsilon
            self.oracle_identity_tolerance[mode] = {"atol": atol, "rtol": rtol}
            if self.diagnostics.get("verify_oracle_identity", True):
                assert torch.allclose(oracle_sum, ft, rtol=rtol, atol=atol), (
                    f"Oracle identity failed for {mode}: max_abs_error={error}, "
                    f"dtype={oracle_sum.dtype}, atol={atol}, rtol={rtol}"
                )
        return result

    def _record_diagnostics(self, mode, student_features=None, teacher_features=None):
        if mode in self._printed_modes:
            return
        selected = set(MODE_SUBSTITUTIONS[mode])
        shapes = {}
        source = teacher_features or student_features
        if source is not None:
            shapes = {name: list(source[name].shape) for name in FEATURE_NAMES}
            self.feature_shapes[mode] = shapes
        if self.diagnostics.get("print_feature_shapes", True):
            print(f"Oracle mode: {mode}")
            print("  feature compensation used:", mode == "learned_comp")
            if mode == "teacher_full_reference":
                print("  full model: TEACHER encoder + TEACHER decoder (reference; no substitution)")
            for name in FEATURE_NAMES:
                owner = "TEACHER" if name in selected else "STUDENT"
                shape = shapes.get(name, "n/a")
                print(f"  {name}: {owner}, shape={shape}")
        self._printed_modes.add(mode)

    def predict_patch(self, patch, mode):
        if mode not in ORACLE_MODES:
            raise ValueError(f"Unsupported oracle mode '{mode}'")
        if mode in ("no_comp", "learned_comp"):
            if patch.shape[1] != 4:
                raise ValueError(f"Expected missing-modal patch [B, 4, ...], got {tuple(patch.shape)}")
            if self.diagnostics.get("verify_inputs", True):
                assert torch.count_nonzero(patch[:, self.missing_channel_index]).item() == 0
            if mode == "no_comp":
                logits = self.student(patch)
            else:
                if not hasattr(self.student, "feature_compensation"):
                    raise TypeError("learned_comp requires a FeatureCompensatedSwinUNETR student")
                mask_values = [1, 1, 1, 1]
                mask_values[self.missing_channel_index] = 0
                mask = patch.new_tensor(mask_values).view(1, 4).expand(patch.shape[0], -1)
                logits = self.student(patch, modality_mask=mask)
            self._record_diagnostics(mode)
            return logits

        if self.teacher is None:
            raise RuntimeError(f"Mode '{mode}' requires a B0 teacher")
        x_missing, x_full = self.split_paired_patch(patch, self.missing_channel_index)
        if self.diagnostics.get("verify_inputs", True):
            assert torch.equal(x_full, patch[:, 4:])
            for channel_index in range(4):
                if channel_index != self.missing_channel_index:
                    assert torch.equal(
                        x_missing[:, channel_index], x_full[:, channel_index]
                    )
        if mode == "teacher_full_reference":
            self._record_diagnostics(mode)
            return self.teacher(x_full)

        student_features = self._encode(self.student, x_missing)
        teacher_features = self._encode(self.teacher, x_full)
        features = self._substitute(mode, student_features, teacher_features)
        self._record_diagnostics(mode, student_features, teacher_features)
        return self._decode_with_student(features)

    def infer_volume(self, full_input, mode, roi_size, sw_batch_size, overlap):
        missing = full_input.clone()
        missing[:, self.missing_channel_index] = 0
        if mode_needs_teacher(mode):
            inference_input = torch.cat([missing, full_input], dim=1)
        else:
            inference_input = missing
        return sliding_window_inference(
            inference_input,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=lambda patch: self.predict_patch(patch, mode),
            overlap=overlap,
        )


def _metric_record(values):
    return {
        "ET": float(values[2]),
        "TC": float(values[0]),
        "WT": float(values[1]),
        "mean": float(np.mean(values)),
    }


def _evaluate_mode(evaluator, mode, loader, acc_func, args, post_sigmoid, post_pred):
    # Delegate postprocessing and aggregation to the repository's exact
    # validation evaluator; only the volume inferer is oracle-specific.
    values = val_epoch(
        evaluator.student,
        loader,
        epoch=0,
        acc_func=acc_func,
        args=args,
        model_inferer=lambda data: evaluator.infer_volume(
            data,
            mode,
            (args.roi_x, args.roi_y, args.roi_z),
            args.sw_batch_size,
            args.infer_overlap,
        ),
        post_sigmoid=post_sigmoid,
        post_pred=post_pred,
        modality_mask=None,
        condition_name=mode,
    )
    return _metric_record(values)


def _verify_learned_reference(metrics, config):
    expected = config.get("learned_comp_reference")
    if not expected:
        return
    tolerance = float(config.get("learned_comp_tolerance", 0.005))
    failures = {
        name: (metrics[name], float(expected[name]))
        for name in ("ET", "TC", "WT", "mean")
        if abs(metrics[name] - float(expected[name])) > tolerance
    }
    if failures:
        raise RuntimeError(
            "learned_comp did not reproduce the recorded B4c no_t1c result within "
            f"tolerance {tolerance}: {failures}. Oracle modes were not run."
        )


def _result_payload(args, config, results, evaluator, complete):
    modes = _localization_modes(config)
    localization_enabled = config.get("localization", {}).get("enabled", False)
    baseline_mode = "no_comp" if config.get("missing_modalities") else "learned_comp"
    baseline = results.get(baseline_mode)
    deltas = {}
    if baseline:
        delta_modes = [
            mode for mode in modes
            if mode not in (baseline_mode, "teacher_full_reference")
        ]
        for mode in delta_modes:
            if mode in results:
                deltas[mode] = {
                    f"delta_{name}": results[mode][name] - baseline[name]
                    for name in METRIC_NAMES
                }
    incremental = {}
    if localization_enabled and baseline:
        previous = baseline
        for index in range(1, 7):
            mode = f"oracle_progressive_{index}"
            if mode not in results:
                break
            incremental[mode] = {
                f"delta_{name}": results[mode][name] - previous[name]
                for name in METRIC_NAMES
            }
            previous = results[mode]
    return {
        "status": "complete" if complete else "in_progress",
        "completed_modes": [mode for mode in modes if mode in results],
        "student_checkpoint": config["student_checkpoint"],
        "teacher_checkpoint": config.get("teacher_checkpoint"),
        "fold": args.fold,
        "missing_modality": config["missing_modality"],
        "missing_channel_index": evaluator.missing_channel_index,
        "t1c_channel_index": config.get("t1c_channel_index", 1),
        "channel_order": ["t1n", "t1c", "t2w", "t2f"],
        "roi": [args.roi_x, args.roi_y, args.roi_z],
        "sw_batch_size": args.sw_batch_size,
        "overlap": args.infer_overlap,
        "oracle_modes": modes,
        "feature_substitution_mapping": {
            mode: {name: ("teacher" if name in MODE_SUBSTITUTIONS[mode] else "student") for name in FEATURE_NAMES}
            for mode in modes
        },
        "decoder_owner": {
            mode: ("teacher" if mode == "teacher_full_reference" else "student")
            for mode in modes
        },
        "metrics": results,
        "baseline_mode": baseline_mode,
        "deltas_relative_to_baseline": deltas,
        # Preserve the historical key for the original T1c localization output.
        "deltas_relative_to_learned_comp": deltas if baseline_mode == "learned_comp" else {},
        "incremental_deltas_relative_to_previous_progressive_level": incremental,
        "aliases_reused": {
            mode: canonical_mode(mode) for mode in modes if canonical_mode(mode) != mode
        },
        "feature_shapes": evaluator.feature_shapes,
        "oracle_identity_max_abs_error": evaluator.oracle_identity_max_abs_error,
        "oracle_identity_tolerance": evaluator.oracle_identity_tolerance,
    }


def _format_localization_table(payload, modes, incremental=False):
    lines = [
        "Mode                              Teacher levels          ET       TC       WT     Mean"
        + ("  Delta mean vs previous" if incremental else "  Delta mean vs baseline"),
        "-" * (105 if incremental else 108),
    ]
    baseline_mode = payload["baseline_mode"]
    baseline = payload["metrics"].get(baseline_mode)
    if baseline:
        lines.append(
            f"{baseline_mode:33s} {'none':20s} {baseline['ET']:.6f} {baseline['TC']:.6f} "
            f"{baseline['WT']:.6f} {baseline['mean']:.6f} {'n/a':>23s}"
        )
    for mode in modes:
        if mode not in payload["metrics"]:
            continue
        values = payload["metrics"][mode]
        selected = MODE_SUBSTITUTIONS[mode]
        indices = [FEATURE_NAMES.index(name) for name in selected]
        levels = (
            f"L{indices[0]}-L{indices[-1]}" if len(indices) > 1
            else f"L{indices[0]}"
        )
        if incremental:
            delta = payload["incremental_deltas_relative_to_previous_progressive_level"].get(
                mode, {}
            ).get("delta_mean")
        else:
            delta = payload["deltas_relative_to_baseline"].get(mode, {}).get("delta_mean")
        delta_text = "n/a" if delta is None else f"{delta:+.6f}"
        lines.append(
            f"{mode:33s} {levels:20s} {values['ET']:.6f} {values['TC']:.6f} "
            f"{values['WT']:.6f} {values['mean']:.6f} {delta_text:>23s}"
        )
    return "\n".join(lines)


def _localization_report(payload):
    progressive = [f"oracle_progressive_{index}" for index in range(1, 7)]
    per_scale = [f"oracle_only_{name}" for name in FEATURE_NAMES]
    metadata = {
        key: payload[key]
        for key in (
            "status", "student_checkpoint", "teacher_checkpoint", "fold", "roi",
            "overlap", "sw_batch_size", "channel_order", "feature_substitution_mapping",
            "feature_shapes", "aliases_reused", "missing_modality", "missing_channel_index",
        )
    }
    return (
        "ORACLE LOCALIZATION DIAGNOSTICS\n\n"
        + json.dumps(metadata, indent=2)
        + "\n\nTABLE A — Progressive\n"
        + _format_localization_table(payload, progressive, incremental=True)
        + "\n\nTABLE B — Per-scale\n"
        + _format_localization_table(payload, per_scale, incremental=False)
        + "\n"
    )


def _atomic_write(path, content):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _save_results(args, config, results, evaluator, complete=False):
    """Atomically checkpoint all result artifacts after every completed mode."""
    os.makedirs(args.logdir, exist_ok=True)
    localization_enabled = config.get("localization", {}).get("enabled", False)
    modes = _localization_modes(config)
    active_modality = config.get("_active_modality")
    if active_modality:
        filenames = (
            f"oracle_localization_{active_modality}.json",
            f"oracle_localization_{active_modality}.csv",
            f"oracle_localization_{active_modality}_diagnostics.txt",
        )
    elif localization_enabled:
        filenames = (
            "oracle_localization_results.json",
            "oracle_localization_results.csv",
            "oracle_localization_diagnostics.txt",
        )
    else:
        filenames = (
            "oracle_results.json", "oracle_results.csv", "oracle_diagnostics.txt"
        )
    output_paths = [
        os.path.join(args.logdir, filename)
        for filename in filenames
    ]
    payload = _result_payload(args, config, results, evaluator, complete)
    delta_fields = ["delta_ET", "delta_TC", "delta_WT", "delta_mean"]
    csv_stream = io.StringIO(newline="")
    fields = ["mode"]
    if localization_enabled:
        fields.extend(["canonical_mode", "teacher_levels"])
    fields.extend(["ET", "TC", "WT", "mean", *delta_fields])
    if localization_enabled:
        fields.append("delta_mean_vs_previous_level")
    writer = csv.DictWriter(csv_stream, fieldnames=fields)
    writer.writeheader()
    for mode in modes:
        if mode in results:
            row = {
                "mode": mode,
                **results[mode],
                **payload["deltas_relative_to_baseline"].get(mode, {}),
            }
            if localization_enabled:
                selected = MODE_SUBSTITUTIONS[mode]
                row.update({
                    "canonical_mode": canonical_mode(mode),
                    "teacher_levels": "+".join(selected) if selected else "none",
                    "delta_mean_vs_previous_level": payload[
                        "incremental_deltas_relative_to_previous_progressive_level"
                    ].get(mode, {}).get("delta_mean", ""),
                })
            writer.writerow(row)
    diagnostics = {
        "status": payload["status"],
        "completed_modes": payload["completed_modes"],
        "student_checkpoint": config["student_checkpoint"],
        "teacher_checkpoint": config.get("teacher_checkpoint"),
        "missing_modality": config["missing_modality"],
        "missing_channel_index": evaluator.missing_channel_index,
        "student_input": [
            "ZERO" if index == evaluator.missing_channel_index else name
            for index, name in enumerate(("T1n", "T1c", "T2w", "T2f"))
        ],
        "teacher_input": ["T1n", "T1c", "T2w", "T2f"],
        "teacher_eval_and_frozen": True,
        "feature_compensation_used_only_by": (
            "learned_comp" if payload["baseline_mode"] == "learned_comp" else None
        ),
        "feature_substitution_mapping": payload["feature_substitution_mapping"],
        "decoder_owner": payload["decoder_owner"],
        "feature_shapes": evaluator.feature_shapes,
        "oracle_identity_max_abs_error": evaluator.oracle_identity_max_abs_error,
        "oracle_identity_tolerance": evaluator.oracle_identity_tolerance,
        "aliases_reused": payload["aliases_reused"],
    }
    diagnostics_content = json.dumps(diagnostics, indent=2) + "\n"
    if localization_enabled:
        diagnostics_content = _localization_report(payload)
    # JSON is the resume commit marker, so publish it after the derived files.
    _atomic_write(output_paths[1], csv_stream.getvalue())
    _atomic_write(output_paths[2], diagnostics_content)
    _atomic_write(output_paths[0], json.dumps(payload, indent=2) + "\n")
    print(
        "Saved oracle progress ({}/{} modes) to {}".format(
            len(results), len(modes), args.logdir
        )
    )


def _load_partial_results(args, config, evaluator):
    localization_enabled = config.get("localization", {}).get("enabled", False)
    active_modality = config.get("_active_modality")
    if active_modality:
        filename = f"oracle_localization_{active_modality}.json"
    else:
        filename = "oracle_localization_results.json" if localization_enabled else "oracle_results.json"
    path = os.path.join(args.logdir, filename)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("status") == "complete" and not active_modality:
        raise FileExistsError(f"Refusing to overwrite completed oracle results: {path}")
    expected = {
        "student_checkpoint": config["student_checkpoint"],
        "teacher_checkpoint": config.get("teacher_checkpoint"),
        "fold": args.fold,
        "oracle_modes": _localization_modes(config),
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Existing oracle progress belongs to a different run: {mismatches}")
    results = payload.get("metrics", {})
    if not isinstance(results, dict) or not set(results).issubset(_localization_modes(config)):
        raise RuntimeError(f"Invalid oracle progress file: {path}")
    evaluator.feature_shapes.update(payload.get("feature_shapes", {}))
    evaluator.oracle_identity_max_abs_error.update(
        payload.get("oracle_identity_max_abs_error", {})
    )
    evaluator.oracle_identity_tolerance.update(payload.get("oracle_identity_tolerance", {}))
    if payload.get("status") == "complete":
        print(f"Reusing completed {active_modality} oracle localization results: {path}")
    else:
        print("Resuming oracle evaluation; completed modes:", sorted(results))
    return results


def _run_oracle_single(
    student, teacher, loader, acc_func, args, post_sigmoid, post_pred, config
):
    """Run one missing-modality diagnostic, returning results and whether work was done."""
    if not args.eval_only:
        raise AssertionError("Oracle evaluation is an evaluation-only diagnostic.")
    modes = _localization_modes(config)
    student.eval()
    if teacher is not None:
        teacher.eval()
        teacher.requires_grad_(False)
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("Oracle teacher must be in eval mode and fully frozen")
    evaluator = OracleEvaluator(
        student,
        teacher,
        t1c_channel_index=config.get("t1c_channel_index", 1),
        missing_modality=config["missing_modality"],
        missing_channel_index=MODALITY_TO_CHANNEL[config["missing_modality"]],
        diagnostics=config.get("diagnostics", {}),
    )
    results = _load_partial_results(args, config, evaluator)
    if "learned_comp" in results:
        _verify_learned_reference(results["learned_comp"], config)
    # Validate normal B4c behavior before any oracle substitution is trusted.
    execution_order = _unique_canonical_modes(modes)
    if "learned_comp" in execution_order:
        execution_order.remove("learned_comp")
        execution_order.insert(0, "learned_comp")
    did_work = False
    with torch.inference_mode():
        for mode in execution_order:
            aliases = [name for name in modes if canonical_mode(name) == mode]
            completed_aliases = [name for name in aliases if name in results]
            if completed_aliases:
                reference = results[completed_aliases[0]]
                if any(results[name] != reference for name in completed_aliases[1:]):
                    raise RuntimeError(f"Inconsistent resumed alias metrics for {mode}")
                for name in aliases:
                    results[name] = dict(reference)
                print("Skipping completed oracle mode:", mode)
                continue
            print("Oracle feature-substitution diagnostic:", mode)
            print("  student checkpoint:", config["student_checkpoint"])
            print("  teacher checkpoint:", config.get("teacher_checkpoint") if mode_needs_teacher(mode) else "not used")
            print(
                f"  missing modality/channel: {config['missing_modality']}/"
                f"{evaluator.missing_channel_index}"
            )
            student_input = ["T1n", "T1c", "T2w", "T2f"]
            student_input[evaluator.missing_channel_index] = "ZERO"
            print("  student input:", student_input)
            if mode_needs_teacher(mode):
                print("  teacher input: [T1n, T1c, T2w, T2f]")
                print("  teacher eval/frozen: true/true")
            metrics = _evaluate_mode(
                evaluator, mode, loader, acc_func, args, post_sigmoid, post_pred
            )
            if mode == "learned_comp":
                _verify_learned_reference(metrics, config)
            for name in aliases:
                results[name] = dict(metrics)
            did_work = True
            _save_results(args, config, results, evaluator, complete=False)
    if not did_work and set(results) == set(modes) and config.get("_active_modality"):
        return results, False
    _save_results(args, config, results, evaluator, complete=True)
    localization_enabled = config.get("localization", {}).get("enabled", False)
    if localization_enabled:
        payload = _result_payload(args, config, results, evaluator, complete=True)
        print("TABLE A — Progressive")
        print(_format_localization_table(
            payload, [f"oracle_progressive_{index}" for index in range(1, 7)], incremental=True
        ))
        print("\nTABLE B — Per-scale")
        print(_format_localization_table(
            payload, [f"oracle_only_{name}" for name in FEATURE_NAMES], incremental=False
        ))
    else:
        print("Mode                    ET       TC       WT       Mean")
        print("--------------------------------------------------------")
        for mode in modes:
            values = results[mode]
            print(f"{mode:23s} {values['ET']:.6f} {values['TC']:.6f} {values['WT']:.6f} {values['mean']:.6f}")
    baseline_mode = "no_comp" if config.get("missing_modalities") else "learned_comp"
    baseline = results.get(baseline_mode)
    if baseline:
        delta_modes = [
            mode for mode in modes
            if mode not in ("no_comp", "learned_comp", "teacher_full_reference")
        ]
        for mode in delta_modes:
            if mode in results:
                print(
                    f"{mode} deltas vs {baseline_mode}: "
                    f"ET={results[mode]['ET'] - baseline['ET']:+.6f}, "
                    f"TC={results[mode]['TC'] - baseline['TC']:+.6f}, "
                    f"WT={results[mode]['WT'] - baseline['WT']:+.6f}, "
                    f"mean={results[mode]['mean'] - baseline['mean']:+.6f}"
                )
    return results, did_work


def _combined_summary(modality_results):
    summaries = []
    for modality, results in modality_results.items():
        baseline = results["no_comp"]
        single_modes = [f"oracle_only_{name}" for name in FEATURE_NAMES]
        best_mode = max(single_modes, key=lambda mode: results[mode]["mean"])
        best_feature = MODE_SUBSTITUTIONS[best_mode][0]
        progressive = results["oracle_progressive_6"]
        summaries.append({
            "missing_modality": modality,
            "baseline_mean": baseline["mean"],
            "best_single_scale": best_feature,
            "best_single_scale_mean": results[best_mode]["mean"],
            "best_single_scale_delta": results[best_mode]["mean"] - baseline["mean"],
            "progressive_6_mean": progressive["mean"],
            "progressive_6_delta": progressive["mean"] - baseline["mean"],
            "teacher_full_reference_mean": results["teacher_full_reference"]["mean"],
        })
    return summaries


def _save_combined_results(args, config, modality_results):
    summaries = _combined_summary(modality_results)
    json_path = os.path.join(args.logdir, "oracle_localization_all_modalities.json")
    csv_path = os.path.join(args.logdir, "oracle_localization_all_modalities.csv")
    payload = {
        "status": "complete",
        "student_checkpoint": config["student_checkpoint"],
        "teacher_checkpoint": config["teacher_checkpoint"],
        "fold": args.fold,
        "modalities": list(modality_results),
        "modality_to_channel": MODALITY_TO_CHANNEL,
        "summary": summaries,
        "metrics": modality_results,
    }
    stream = io.StringIO(newline="")
    fields = list(summaries[0]) if summaries else []
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summaries)
    _atomic_write(csv_path, stream.getvalue())
    _atomic_write(json_path, json.dumps(payload, indent=2) + "\n")
    print("Saved combined oracle localization summary:", json_path)


def run_oracle_evaluation(student, teacher, loader, acc_func, args, post_sigmoid, post_pred):
    """Run configured modes without gradients, including optional modality iteration."""
    config = args.oracle_evaluation
    modalities = config.get("missing_modalities")
    if not modalities:
        results, _ = _run_oracle_single(
            student, teacher, loader, acc_func, args, post_sigmoid, post_pred, config
        )
        return results

    modality_results = {}
    any_work = False
    for modality in modalities:
        modality_config = dict(config)
        modality_config["missing_modality"] = modality
        modality_config["_active_modality"] = modality
        results, did_work = _run_oracle_single(
            student, teacher, loader, acc_func, args, post_sigmoid, post_pred, modality_config
        )
        modality_results[modality] = results
        any_work = any_work or did_work
    combined_path = os.path.join(args.logdir, "oracle_localization_all_modalities.json")
    if any_work or not os.path.exists(combined_path):
        _save_combined_results(args, config, modality_results)
    else:
        print("All modality results are already complete; combined summary left unchanged.")
    return modality_results
