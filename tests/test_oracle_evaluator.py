import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models import build_model
from oracle_evaluator import (
    FEATURE_NAMES,
    MODALITY_TO_CHANNEL,
    MODE_ALIASES,
    MODE_SUBSTITUTIONS,
    OracleEvaluator,
    canonical_mode,
    mode_needs_teacher,
    run_oracle_evaluation,
)
from utils.checkpoint import load_model_weights
from utils.config import (
    config_to_argparse_defaults,
    load_experiment_config,
    validate_experiment_config,
)


class AddBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, deep, skip):
        self.inputs.append((deep, skip))
        return deep + skip


class FakeSwin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, inputs, normalize):
        self.inputs.append(inputs.detach().clone())
        return [inputs + value for value in range(5)]


class CountingCompensation(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        return value.new_full(value.shape, 10.0)


class TinyOracleNet(torch.nn.Module):
    supports_modality_mask = True

    def __init__(self, compensated=False):
        super().__init__()
        self.normalize = True
        self.swinViT = FakeSwin()
        self.encoder1 = torch.nn.Identity()
        self.encoder2 = torch.nn.Identity()
        self.encoder3 = torch.nn.Identity()
        self.encoder4 = torch.nn.Identity()
        self.encoder10 = torch.nn.Identity()
        self.decoder5 = AddBlock()
        self.decoder4 = AddBlock()
        self.decoder3 = AddBlock()
        self.decoder2 = AddBlock()
        self.decoder1 = AddBlock()
        self.out = torch.nn.Identity()
        self.feature_compensation = CountingCompensation() if compensated else None
        self.anchor = torch.nn.Parameter(torch.ones(()))
        self.last_input = None

    def forward(self, inputs, modality_mask=None):
        self.last_input = inputs.detach().clone()
        features = OracleEvaluator._encode(self, inputs)
        if modality_mask is not None and self.feature_compensation is not None:
            features["deep"] = features["deep"] + self.feature_compensation(features["deep"])
        dec3 = self.decoder5(features["deep"], features["decoder5_skip"])
        dec2 = self.decoder4(dec3, features["decoder4_skip"])
        dec1 = self.decoder3(dec2, features["decoder3_skip"])
        dec0 = self.decoder2(dec1, features["decoder2_skip"])
        return self.decoder1(dec0, features["decoder1_skip"])


def paired_input():
    full = torch.randn(1, 4, 3, 3, 3)
    full[:, 1] = 7.0
    missing = full.clone()
    missing[:, 1] = 0
    return full, missing, torch.cat([missing, full], dim=1)


class OracleEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.student = TinyOracleNet(compensated=True).eval()
        self.teacher = TinyOracleNet().eval().requires_grad_(False)
        self.evaluator = OracleEvaluator(
            self.student,
            self.teacher,
            diagnostics={"print_feature_shapes": False, "verify_inputs": True, "verify_oracle_identity": True},
        )

    def test_no_comp_bypasses_compensation(self):
        _, missing, _ = paired_input()
        self.evaluator.predict_patch(missing, "no_comp")
        self.assertEqual(self.student.feature_compensation.calls, 0)

    def test_learned_comp_uses_compensation_and_matches_standard_forward(self):
        _, missing, _ = paired_input()
        expected = self.student(missing, modality_mask=torch.tensor([[1, 0, 1, 1]]))
        calls = self.student.feature_compensation.calls
        actual = self.evaluator.predict_patch(missing, "learned_comp")
        self.assertEqual(self.student.feature_compensation.calls, calls + 1)
        self.assertTrue(torch.equal(actual, expected))

    def test_oracles_bypass_compensation(self):
        _, _, paired = paired_input()
        localization_modes = [f"oracle_progressive_{index}" for index in range(1, 7)] + [
            f"oracle_only_{name}" for name in FEATURE_NAMES
        ]
        for mode in ("oracle_deep", "oracle_deep_skip3", "oracle_multiscale", *localization_modes):
            with self.subTest(mode=mode):
                before = self.student.feature_compensation.calls
                self.evaluator.predict_patch(paired, mode)
                self.assertEqual(self.student.feature_compensation.calls, before)

    def test_deep_substitution_and_student_decoder5_skip(self):
        _, _, paired = paired_input()
        missing, full = OracleEvaluator.split_paired_patch(paired)
        student_features = OracleEvaluator._encode(self.student, missing)
        teacher_features = OracleEvaluator._encode(self.teacher, full)
        self.evaluator.predict_patch(paired, "oracle_deep")
        deep, skip = self.student.decoder5.inputs[-1]
        self.assertTrue(torch.equal(deep, teacher_features["deep"]))
        self.assertTrue(torch.equal(skip, student_features["decoder5_skip"]))

    def test_deep_skip3_substitutes_both_and_keeps_remaining_student(self):
        _, _, paired = paired_input()
        missing, full = OracleEvaluator.split_paired_patch(paired)
        sf = OracleEvaluator._encode(self.student, missing)
        tf = OracleEvaluator._encode(self.teacher, full)
        self.evaluator.predict_patch(paired, "oracle_deep_skip3")
        self.assertTrue(torch.equal(self.student.decoder5.inputs[-1][0], tf["deep"]))
        self.assertTrue(torch.equal(self.student.decoder5.inputs[-1][1], tf["decoder5_skip"]))
        for decoder, name in zip(
            (self.student.decoder4, self.student.decoder3, self.student.decoder2, self.student.decoder1),
            ("decoder4_skip", "decoder3_skip", "decoder2_skip", "decoder1_skip"),
        ):
            self.assertTrue(torch.equal(decoder.inputs[-1][1], sf[name]))

    def test_multiscale_substitutes_every_encoder_tensor(self):
        _, _, paired = paired_input()
        _, full = OracleEvaluator.split_paired_patch(paired)
        tf = OracleEvaluator._encode(self.teacher, full)
        self.evaluator.predict_patch(paired, "oracle_multiscale")
        observed = (
            self.student.decoder5.inputs[-1][0],
            self.student.decoder5.inputs[-1][1],
            self.student.decoder4.inputs[-1][1],
            self.student.decoder3.inputs[-1][1],
            self.student.decoder2.inputs[-1][1],
            self.student.decoder1.inputs[-1][1],
        )
        self.assertTrue(all(torch.equal(value, tf[name]) for value, name in zip(observed, FEATURE_NAMES)))

    def test_paired_split_zeros_only_student_t1c_and_preserves_spatial_crop(self):
        full, missing, paired = paired_input()
        split_missing, split_full = OracleEvaluator.split_paired_patch(paired)
        self.assertTrue(torch.equal(split_missing, missing))
        self.assertTrue(torch.equal(split_full, full))
        self.assertEqual(split_missing.shape[2:], split_full.shape[2:])
        self.assertEqual(torch.count_nonzero(split_missing[:, 1]).item(), 0)
        self.evaluator.predict_patch(paired, "teacher_full_reference")
        self.assertTrue(torch.equal(self.teacher.last_input, full))

    def test_modality_channel_mapping_and_zeroing_are_generic(self):
        self.assertEqual(
            MODALITY_TO_CHANNEL, {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3}
        )
        full = torch.stack([
            torch.full((2, 2, 2), float(index + 1)) for index in range(4)
        ]).unsqueeze(0)
        for modality, missing_index in MODALITY_TO_CHANNEL.items():
            with self.subTest(modality=modality):
                evaluator = OracleEvaluator(
                    self.student, self.teacher, missing_modality=modality,
                    missing_channel_index=missing_index,
                    diagnostics={"print_feature_shapes": False},
                )
                evaluator.infer_volume(
                    full, "no_comp", roi_size=(2, 2, 2), sw_batch_size=1, overlap=0.0
                )
                observed = self.student.last_input
                self.assertEqual(torch.count_nonzero(observed[:, missing_index]).item(), 0)
                for channel_index in range(4):
                    if channel_index != missing_index:
                        self.assertTrue(torch.equal(
                            observed[:, channel_index], full[:, channel_index]
                        ))

    def test_teacher_is_full_modal_for_every_missing_modality(self):
        full = torch.stack([
            torch.full((2, 2, 2), float(index + 1)) for index in range(4)
        ]).unsqueeze(0)
        for modality, missing_index in MODALITY_TO_CHANNEL.items():
            with self.subTest(modality=modality):
                missing = full.clone()
                missing[:, missing_index] = 0
                evaluator = OracleEvaluator(
                    self.student, self.teacher, missing_modality=modality,
                    missing_channel_index=missing_index,
                    diagnostics={"print_feature_shapes": False, "verify_inputs": True},
                )
                evaluator.predict_patch(
                    torch.cat([missing, full], dim=1), "teacher_full_reference"
                )
                self.assertTrue(torch.equal(self.teacher.last_input, full))

    def test_eight_channel_sliding_window_gives_identical_student_teacher_crops(self):
        full = torch.randn(1, 4, 4, 4, 4)
        full[:, 1] = 7.0
        output = self.evaluator.infer_volume(
            full, "oracle_deep", roi_size=(2, 2, 2), sw_batch_size=2, overlap=0.5
        )
        self.assertEqual(output.shape, full.shape)
        student_patches = self.student.swinViT.inputs
        teacher_patches = self.teacher.swinViT.inputs
        self.assertEqual(len(student_patches), len(teacher_patches))
        self.assertGreater(len(student_patches), 1)
        for student_patch, teacher_patch in zip(student_patches, teacher_patches):
            self.assertEqual(student_patch.shape[2:], teacher_patch.shape[2:])
            self.assertEqual(torch.count_nonzero(student_patch[:, 1]).item(), 0)
            self.assertTrue(torch.equal(student_patch[:, :1], teacher_patch[:, :1]))
            self.assertTrue(torch.equal(student_patch[:, 2:], teacher_patch[:, 2:]))
            self.assertTrue(torch.equal(teacher_patch[:, 1], torch.full_like(teacher_patch[:, 1], 7.0)))

    def test_oracle_identity_and_substitution_shapes(self):
        _, _, paired = paired_input()
        self.evaluator.predict_patch(paired, "oracle_deep")
        self.assertLessEqual(self.evaluator.oracle_identity_max_abs_error["oracle_deep"], 1e-6)
        sf = {name: torch.zeros(1, 2, 2, 2, 2) for name in FEATURE_NAMES}
        tf = dict(sf)
        tf["deep"] = torch.zeros(1, 3, 2, 2, 2)
        with self.assertRaises(AssertionError):
            self.evaluator._substitute("oracle_deep", sf, tf)

    def test_oracle_identity_tolerance_accounts_for_amp_float16_cancellation(self):
        sf = {name: torch.full((1, 1, 1, 1, 1), 10.0, dtype=torch.float16) for name in FEATURE_NAMES}
        tf = {name: value.clone() for name, value in sf.items()}
        tf["deep"] = torch.full_like(tf["deep"], 0.01)
        substituted = self.evaluator._substitute("oracle_deep", sf, tf)
        self.assertIs(substituted["deep"], tf["deep"])
        self.assertGreater(self.evaluator.oracle_identity_max_abs_error["oracle_deep"], 1e-6)
        self.assertGreater(self.evaluator.oracle_identity_tolerance["oracle_deep"]["atol"], 1e-6)

    def test_teacher_is_frozen_and_teacher_modes_are_explicit(self):
        self.assertFalse(self.teacher.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.teacher.parameters()))
        self.assertFalse(mode_needs_teacher("learned_comp"))
        self.assertTrue(mode_needs_teacher("oracle_deep"))

    def test_mode_mapping_is_progressive(self):
        self.assertEqual(MODE_SUBSTITUTIONS["oracle_deep"], ("deep",))
        self.assertEqual(MODE_SUBSTITUTIONS["oracle_deep_skip3"], ("deep", "decoder5_skip"))
        self.assertEqual(MODE_SUBSTITUTIONS["oracle_multiscale"], FEATURE_NAMES)
        for index in range(1, 7):
            self.assertEqual(
                MODE_SUBSTITUTIONS[f"oracle_progressive_{index}"], FEATURE_NAMES[:index]
            )

    def test_per_scale_mapping_selects_exactly_one_level(self):
        for name in FEATURE_NAMES:
            mode = f"oracle_only_{name}"
            self.assertEqual(MODE_SUBSTITUTIONS[mode], (name,))

    def test_all_localization_substitutions_use_exact_declared_sources(self):
        sf = {name: torch.full((1,), index, dtype=torch.float32) for index, name in enumerate(FEATURE_NAMES)}
        tf = {name: torch.full((1,), index + 10, dtype=torch.float32) for index, name in enumerate(FEATURE_NAMES)}
        modes = [f"oracle_progressive_{index}" for index in range(1, 7)] + [
            f"oracle_only_{name}" for name in FEATURE_NAMES
        ]
        for mode in modes:
            with self.subTest(mode=mode):
                selected = set(MODE_SUBSTITUTIONS[mode])
                result = self.evaluator._substitute(mode, sf, tf)
                for name in FEATURE_NAMES:
                    self.assertIs(result[name], tf[name] if name in selected else sf[name])

    def test_per_scale_forward_uses_one_teacher_level_and_student_decoder(self):
        _, _, paired = paired_input()
        missing, full = OracleEvaluator.split_paired_patch(paired)
        sf = OracleEvaluator._encode(self.student, missing)
        tf = OracleEvaluator._encode(self.teacher, full)
        for selected in FEATURE_NAMES:
            with self.subTest(selected=selected):
                teacher_decoder_calls = len(self.teacher.decoder5.inputs)
                self.evaluator.predict_patch(paired, f"oracle_only_{selected}")
                observed = (
                    self.student.decoder5.inputs[-1][0],
                    self.student.decoder5.inputs[-1][1],
                    self.student.decoder4.inputs[-1][1],
                    self.student.decoder3.inputs[-1][1],
                    self.student.decoder2.inputs[-1][1],
                    self.student.decoder1.inputs[-1][1],
                )
                for value, name in zip(observed, FEATURE_NAMES):
                    expected = tf[name] if name == selected else sf[name]
                    self.assertTrue(torch.equal(value, expected), name)
                self.assertEqual(len(self.teacher.decoder5.inputs), teacher_decoder_calls)

    def test_alias_modes_are_numerically_equivalent(self):
        _, _, paired = paired_input()
        for alias, canonical in MODE_ALIASES.items():
            with self.subTest(alias=alias):
                self.assertEqual(canonical_mode(alias), canonical)
                actual = self.evaluator.predict_patch(paired, alias)
                expected = self.evaluator.predict_patch(paired, canonical)
                self.assertTrue(torch.equal(actual, expected))

    def test_teacher_decoder_is_only_used_for_full_reference(self):
        _, _, paired = paired_input()
        self.evaluator.predict_patch(paired, "oracle_progressive_6")
        self.assertEqual(len(self.teacher.decoder5.inputs), 0)
        self.evaluator.predict_patch(paired, "teacher_full_reference")
        self.assertEqual(len(self.teacher.decoder5.inputs), 1)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    @patch("oracle_evaluator._evaluate_mode", return_value={"ET": .3, "TC": .4, "WT": .8, "mean": .5})
    def test_runner_uses_inference_mode_and_writes_separate_outputs(self, evaluate_mode):
        seen = []
        evaluate_mode.side_effect = lambda *args: (
            seen.append(torch.is_inference_mode_enabled()) or {"ET": .3, "TC": .4, "WT": .8, "mean": .5}
        )
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                eval_only=True, oracle_evaluation={
                    "enabled": True, "modes": ["learned_comp", "no_comp"],
                    "missing_modality": "t1c", "t1c_channel_index": 1,
                    "student_checkpoint": "student.pt", "diagnostics": {"print_feature_shapes": False},
                }, logdir=directory, fold=2, roi_x=96, roi_y=96, roi_z=96,
                sw_batch_size=4, infer_overlap=.5, amp=False, rank=0,
            )
            run_oracle_evaluation(self.student, None, [], object(), args, object(), object())
            self.assertTrue(all(seen))
            for filename in ("oracle_results.json", "oracle_results.csv", "oracle_diagnostics.txt"):
                self.assertTrue(os.path.isfile(os.path.join(directory, filename)))

    def test_runner_rejects_training(self):
        args = SimpleNamespace(eval_only=False, oracle_evaluation={"enabled": True})
        with self.assertRaisesRegex(AssertionError, "evaluation-only"):
            run_oracle_evaluation(self.student, None, [], None, args, None, None)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    @patch("oracle_evaluator._evaluate_mode", return_value={"ET": .3, "TC": .4, "WT": .8, "mean": .5})
    def test_localization_runner_reuses_aliases_and_writes_isolated_outputs(self, evaluate_mode):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                eval_only=True, oracle_evaluation={
                    "enabled": True, "modes": ["learned_comp"],
                    "localization": {"enabled": True, "progressive": True, "per_scale": True},
                    "missing_modality": "t1c", "t1c_channel_index": 1,
                    "student_checkpoint": "student.pt", "teacher_checkpoint": "teacher.pt",
                    "diagnostics": {"print_feature_shapes": False},
                }, logdir=directory, fold=2, roi_x=96, roi_y=96, roi_z=96,
                sw_batch_size=4, infer_overlap=.5, amp=False, rank=0,
            )
            results = run_oracle_evaluation(
                self.student, self.teacher, [], object(), args, object(), object()
            )
            self.assertEqual(evaluate_mode.call_count, 12)
            self.assertEqual(len(results), 13)
            for alias, canonical in MODE_ALIASES.items():
                matching = [name for name in results if canonical_mode(name) == canonical]
                if alias in results:
                    self.assertTrue(all(results[name] == results[alias] for name in matching))
            for filename in (
                "oracle_localization_results.json",
                "oracle_localization_results.csv",
                "oracle_localization_diagnostics.txt",
            ):
                self.assertTrue(os.path.isfile(os.path.join(directory, filename)))
            self.assertFalse(os.path.exists(os.path.join(directory, "oracle_results.json")))

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    @patch("oracle_evaluator._evaluate_mode", return_value={"ET": .3, "TC": .4, "WT": .8, "mean": .5})
    def test_multi_modality_outputs_are_separate_and_t1c_is_untouched(self, evaluate_mode):
        with tempfile.TemporaryDirectory() as directory:
            t1c_path = os.path.join(directory, "oracle_localization_t1c.json")
            with open(t1c_path, "w", encoding="utf-8") as stream:
                stream.write("completed-t1c")
            args = SimpleNamespace(
                eval_only=True, oracle_evaluation={
                    "enabled": True, "modes": ["no_comp", "teacher_full_reference"],
                    "missing_modalities": ["t1n", "t2w", "t2f"],
                    "localization": {"enabled": True, "progressive": True, "per_scale": True},
                    "student_checkpoint": "runs/b1_modality_dropout_weighted/fold_2/model.pt",
                    "teacher_checkpoint": "runs/b0_full_modalities/fold_2/model.pt",
                    "diagnostics": {"print_feature_shapes": False},
                }, logdir=directory, fold=2, roi_x=96, roi_y=96, roi_z=96,
                sw_batch_size=4, infer_overlap=.5, amp=False, rank=0,
            )
            results = run_oracle_evaluation(
                TinyOracleNet().eval(), self.teacher, [], object(), args, object(), object()
            )
            self.assertEqual(set(results), {"t1n", "t2w", "t2f"})
            self.assertEqual(evaluate_mode.call_count, 39)
            for modality in results:
                for suffix in ("json", "csv"):
                    self.assertTrue(os.path.isfile(os.path.join(
                        directory, f"oracle_localization_{modality}.{suffix}"
                    )))
                with open(
                    os.path.join(directory, f"oracle_localization_{modality}.json"),
                    encoding="utf-8",
                ) as stream:
                    payload = json.load(stream)
                self.assertEqual(payload["missing_modality"], modality)
                self.assertEqual(payload["missing_channel_index"], MODALITY_TO_CHANNEL[modality])
                self.assertEqual(payload["baseline_mode"], "no_comp")
                self.assertIn("teacher_full_reference", payload["metrics"])
            for suffix in ("json", "csv"):
                self.assertTrue(os.path.isfile(os.path.join(
                    directory, f"oracle_localization_all_modalities.{suffix}"
                )))
            with open(t1c_path, encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "completed-t1c")

    @patch("oracle_evaluator._evaluate_mode")
    def test_results_are_saved_after_each_mode_and_interrupted_runs_resume(self, evaluate_mode):
        metrics = {"ET": .3, "TC": .4, "WT": .8, "mean": .5}
        evaluate_mode.side_effect = [metrics, RuntimeError("interrupted")]
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                eval_only=True, oracle_evaluation={
                    "enabled": True, "modes": ["learned_comp", "no_comp"],
                    "missing_modality": "t1c", "t1c_channel_index": 1,
                    "student_checkpoint": "student.pt", "diagnostics": {"print_feature_shapes": False},
                }, logdir=directory, fold=2, roi_x=96, roi_y=96, roi_z=96,
                sw_batch_size=4, infer_overlap=.5, amp=False, rank=0,
            )
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_oracle_evaluation(self.student, None, [], object(), args, object(), object())
            result_path = os.path.join(directory, "oracle_results.json")
            with open(result_path, encoding="utf-8") as stream:
                partial = json.load(stream)
            self.assertEqual(partial["status"], "in_progress")
            self.assertEqual(partial["completed_modes"], ["learned_comp"])
            self.assertEqual(partial["metrics"], {"learned_comp": metrics})

            evaluate_mode.reset_mock(side_effect=True)
            evaluate_mode.return_value = metrics
            resumed = run_oracle_evaluation(
                self.student, None, [], object(), args, object(), object()
            )
            self.assertEqual(evaluate_mode.call_count, 1)
            self.assertEqual(set(resumed), {"learned_comp", "no_comp"})
            with open(result_path, encoding="utf-8") as stream:
                complete = json.load(stream)
            self.assertEqual(complete["status"], "complete")


class OracleCompatibilityTests(unittest.TestCase):
    def test_oracle_config_and_historical_config_parse(self):
        oracle = config_to_argparse_defaults(load_experiment_config("configs/b4c_oracle_fold2.yaml"))
        historical = config_to_argparse_defaults(load_experiment_config("configs/b0_full_modalities_fold2.yaml"))
        self.assertTrue(oracle["eval_only"])
        self.assertTrue(oracle["oracle_evaluation"]["enabled"])
        self.assertTrue(oracle["oracle_evaluation"]["localization"]["enabled"])
        self.assertNotIn("oracle_evaluation", historical)

    def test_oracle_config_without_localization_keeps_disabled_defaults(self):
        config = load_experiment_config("configs/b4c_oracle_fold2.yaml")
        config["oracle_evaluation"].pop("localization")
        validate_experiment_config(config)
        defaults = config_to_argparse_defaults(config)
        self.assertEqual(defaults["oracle_evaluation"]["localization"], {
            "enabled": False, "progressive": False, "per_scale": False,
        })

    def test_b4c_parameter_count_state_keys_and_checkpoint_load(self):
        defaults = config_to_argparse_defaults(load_experiment_config("configs/b4c_feature_compensation_fold2.yaml"))
        args = SimpleNamespace(**defaults)
        model = build_model(args)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 63_373_893)
        checkpoint_path = "runs/b4c_feature_compensation/fold_2/model.pt"
        if os.path.isfile(checkpoint_path):
            checkpoint = load_model_weights(checkpoint_path, model, fold=2, role="B4c compatibility test")
            self.assertEqual(set(checkpoint["state_dict"]), set(model.state_dict()))

    def test_multi_modality_config_loads_b1_weighted_student_and_b0_teacher_paths(self):
        defaults = config_to_argparse_defaults(
            load_experiment_config("configs/oracle_all_modalities_fold2.yaml")
        )
        oracle = defaults["oracle_evaluation"]
        self.assertEqual(
            oracle["student_checkpoint"],
            "./runs/b1_modality_dropout_weighted/fold_2/model.pt",
        )
        self.assertEqual(
            oracle["teacher_checkpoint"], "./runs/b0_full_modalities/fold_2/model.pt"
        )
        model = build_model(SimpleNamespace(**defaults))
        self.assertFalse(hasattr(model, "feature_compensation"))
        checkpoint = load_model_weights(
            oracle["student_checkpoint"], model, fold=2, role="B1 oracle compatibility test"
        )
        state = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
        self.assertEqual(set(state), set(model.state_dict()))
        teacher_checkpoint = load_model_weights(
            oracle["teacher_checkpoint"], model, fold=2, role="B0 oracle compatibility test"
        )
        teacher_state = teacher_checkpoint.get(
            "state_dict", teacher_checkpoint.get("model_state_dict")
        )
        self.assertEqual(set(teacher_state), set(model.state_dict()))


if __name__ == "__main__":
    unittest.main()
