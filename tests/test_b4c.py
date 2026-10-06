import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models import DeepFeatureCompensation, FeatureCompensatedSwinUNETR, build_model
from utils.checkpoint import load_model_weights
from trainer import residual_prediction_loss, train_epoch
from utils.config import config_to_argparse_defaults, load_experiment_config


class TinyB4cStudent(torch.nn.Module):
    """Cheap executable version of the B4c forward contract."""

    supports_modality_mask = True

    def __init__(self):
        super().__init__()
        self.encoder10 = torch.nn.Conv3d(4, 4, kernel_size=1)
        self.feature_compensation = DeepFeatureCompensation(4, zero_init_output=True)
        self.decoder5 = torch.nn.Conv3d(4, 4, kernel_size=1)
        self.out = torch.nn.Conv3d(4, 3, kernel_size=1)
        self.calls = 0
        self.last_input = None
        self.last_decoder5_input = None
        self.compensation_calls = 0

    def forward(self, inputs, modality_mask=None, return_compensation=False):
        self.calls += 1
        self.last_input = inputs.detach().clone()
        active = modality_mask.eq(modality_mask.new_tensor([1, 0, 1, 1])).all(dim=1)
        feature = self.encoder10(inputs)
        if active.any():
            indices = torch.nonzero(active, as_tuple=False).flatten()
            self.compensation_calls += 1
            selected_delta = self.feature_compensation(feature.index_select(0, indices))
            delta = torch.zeros_like(feature).index_copy(0, indices, selected_delta)
            compensated = feature + delta
        else:
            delta = torch.zeros_like(feature)
            compensated = feature
        self.last_decoder5_input = compensated
        logits = self.out(torch.relu(self.decoder5(compensated)))
        if return_compensation:
            return logits, {
                "active_mask": active,
                "student_feature": feature,
                "delta_pred": delta,
                "compensated_feature": compensated,
                "decoder5_input": self.last_decoder5_input,
            }
        return logits


class TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder10 = torch.nn.Conv3d(4, 4, kernel_size=1)
        self.out = torch.nn.Conv3d(4, 3, kernel_size=1)
        self.calls = 0
        self.last_input = None

    def forward(self, inputs):
        self.calls += 1
        self.last_input = inputs.detach().clone()
        return self.out(torch.relu(self.encoder10(inputs)))


def _args(name, values):
    return SimpleNamespace(
        rank=0,
        amp=False,
        distributed=False,
        batch_size=1,
        max_epochs=1,
        finetune={"enabled": True},
        missing_modality={
            "enabled": True,
            "training_masks": [{"name": name, "values": values, "probability": 1.0}],
        },
        knowledge_distillation={"enabled": False},
        feature_kd={"enabled": False},
        output_kd={"enabled": False},
        feature_compensation={
            "enabled": True,
            "lambda_delta": 0.1,
            "apply_only_when_missing": "t1c",
            "delta_loss": "l1",
            "feature_level": "deepest_encoder",
            "zero_init_output": True,
        },
    )


class B4cTests(unittest.TestCase):
    def test_config_preserves_b4_protocol_and_disables_b4a_b4b(self):
        control = load_experiment_config("configs/b4_control_fold2.yaml")
        config = load_experiment_config("configs/b4c_feature_compensation_fold2.yaml")
        for section in (
            "data", "training", "model", "finetune", "missing_modality", "validation", "checkpoint"
        ):
            self.assertEqual(control[section], config[section])
        defaults = config_to_argparse_defaults(config)
        self.assertTrue(defaults["feature_compensation"]["enabled"])
        self.assertEqual(defaults["feature_compensation"]["lambda_delta"], 0.1)
        self.assertFalse(defaults["feature_kd"]["enabled"])
        self.assertFalse(defaults["output_kd"]["enabled"])
        self.assertFalse(defaults["knowledge_distillation"]["enabled"])
        self.assertEqual(
            (defaults["feature_size"] * 16, defaults["roi_x"] // 32,
             defaults["roi_y"] // 32, defaults["roi_z"] // 32),
            (768, 3, 3, 3),
        )

    def test_compensation_architecture_count_and_zero_initialization(self):
        module = DeepFeatureCompensation(768, zero_init_output=True)
        self.assertEqual(sum(parameter.numel() for parameter in module.parameters()), 1_181_952)
        self.assertIsInstance(module.layers[0], torch.nn.Conv3d)
        self.assertFalse(module.layers[0].bias is not None)
        self.assertIsInstance(module.layers[1], torch.nn.InstanceNorm3d)
        self.assertTrue(module.layers[1].affine)
        self.assertIsInstance(module.layers[2], torch.nn.GELU)
        self.assertIsInstance(module.layers[3], torch.nn.Conv3d)
        feature = torch.randn(1, 768, 2, 2, 2)
        self.assertTrue(torch.equal(module(feature), torch.zeros_like(feature)))

    def test_residual_target_is_detached_but_prediction_and_student_receive_gradients(self):
        student = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        prediction = torch.randn_like(student, requires_grad=True)
        loss, target = residual_prediction_loss(prediction, teacher, student)
        self.assertFalse(target.requires_grad)
        self.assertTrue(torch.equal(target, (teacher - student).detach()))
        loss.backward()
        self.assertIsNotNone(prediction.grad)
        self.assertIsNone(student.grad)
        self.assertIsNone(teacher.grad)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_no_t1c_complete_smoke_contract(self):
        full_input = torch.randn(1, 4, 2, 2, 2)
        batch = {"image": full_input.clone(), "label": torch.randn(1, 3, 2, 2, 2)}
        student = TinyB4cStudent()
        teacher = TinyTeacher().requires_grad_(False).eval()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        before = {name: value.clone() for name, value in student.state_dict().items()}
        gradient_stats = {"student": False, "compensation": False}
        hooks = []
        for name, parameter in student.named_parameters():
            key = "compensation" if name.startswith("feature_compensation.") else "student"
            hooks.append(
                parameter.register_hook(
                    lambda gradient, key=key: gradient_stats.__setitem__(
                        key, gradient_stats[key] or bool(torch.count_nonzero(gradient).item())
                    )
                )
            )
        try:
            # Explicit initialization assertions before the optimizer step.
            masked = full_input.clone()
            masked[:, 1] = 0
            _, initial = student(
                masked, modality_mask=torch.tensor([[1, 0, 1, 1]]), return_compensation=True
            )
            self.assertTrue(torch.equal(initial["delta_pred"], torch.zeros_like(initial["delta_pred"])))
            self.assertTrue(torch.equal(initial["compensated_feature"], initial["student_feature"]))
            self.assertIs(initial["decoder5_input"], initial["compensated_feature"])

            train_epoch(
                student, [batch], optimizer, None, 0, torch.nn.MSELoss(),
                _args("no_t1c", [1, 0, 1, 1]), teacher=teacher,
            )
        finally:
            for hook in hooks:
                hook.remove()

        self.assertTrue(torch.equal(teacher.last_input, full_input))
        self.assertEqual(torch.count_nonzero(student.last_input[:, 1]).item(), 0)
        self.assertTrue(torch.equal(batch["image"], full_input))
        self.assertTrue(gradient_stats["student"])
        self.assertTrue(gradient_stats["compensation"])
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        changed = {name for name, value in student.state_dict().items() if not torch.equal(value, before[name])}
        self.assertTrue(any(name.startswith("feature_compensation.") for name in changed))
        self.assertTrue(any(not name.startswith("feature_compensation.") for name in changed))

        metrics = _args("no_t1c", [1, 0, 1, 1])
        # Run once more to expose and check the recorded scalar arithmetic.
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), metrics, teacher=teacher)
        result = metrics._last_train_metrics
        self.assertTrue(result["feature_compensation_active"])
        self.assertEqual(result["student_feature_shape"], result["teacher_feature_shape"])
        self.assertEqual(result["student_feature_shape"], (1, 4, 2, 2, 2))
        self.assertAlmostEqual(result["weighted_delta_loss"], 0.1 * result["delta_loss"], places=6)
        self.assertAlmostEqual(
            result["total_loss"], result["segmentation_loss"] + result["weighted_delta_loss"], places=6
        )

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_all_modal_bypasses_compensation_and_teacher(self):
        batch = {
            "image": torch.randn(1, 4, 2, 2, 2),
            "label": torch.randn(1, 3, 2, 2, 2),
        }
        student = TinyB4cStudent()
        teacher = TinyTeacher().requires_grad_(False).eval()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        args = _args("all", [1, 1, 1, 1])
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)
        result = args._last_train_metrics
        self.assertEqual(teacher.calls, 0)
        self.assertEqual(result["teacher_calls"], 0)
        self.assertFalse(result["feature_compensation_active"])
        self.assertEqual(student.compensation_calls, 0)
        self.assertEqual(result["kd_batches"], 0)
        self.assertEqual(result["delta_loss"], 0.0)
        self.assertEqual(result["weighted_delta_loss"], 0.0)
        self.assertEqual(result["total_loss"], result["segmentation_loss"])

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_other_missing_modalities_use_normal_path_without_teacher(self):
        for name, values in (
            ("no_t1n", [0, 1, 1, 1]),
            ("no_t2w", [1, 1, 0, 1]),
            ("no_t2f", [1, 1, 1, 0]),
        ):
            with self.subTest(condition=name):
                student = TinyB4cStudent()
                teacher = TinyTeacher().requires_grad_(False).eval()
                optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
                args = _args(name, values)
                batch = {
                    "image": torch.randn(1, 4, 2, 2, 2),
                    "label": torch.randn(1, 3, 2, 2, 2),
                }
                train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher)
                result = args._last_train_metrics
                self.assertEqual(teacher.calls, 0)
                self.assertEqual(student.compensation_calls, 0)
                self.assertFalse(result["feature_compensation_active"])
                self.assertEqual(result["delta_loss"], 0.0)
                self.assertEqual(result["weighted_delta_loss"], 0.0)
                self.assertEqual(result["total_loss"], result["segmentation_loss"])

    def test_all_modal_subclass_path_is_exact_stock_forward(self):
        # Isolate dispatch: an all-modal mask must call the inherited stock
        # forward directly and return its output unchanged.
        model = FeatureCompensatedSwinUNETR.__new__(FeatureCompensatedSwinUNETR)
        torch.nn.Module.__init__(model)
        expected = torch.randn(1, 3, 2, 2, 2)
        inputs = torch.randn(1, 4, 2, 2, 2)
        with patch("monai.networks.nets.SwinUNETR.forward", return_value=expected) as stock_forward:
            actual = model(inputs, modality_mask=torch.tensor([[1, 1, 1, 1]]))
        self.assertIs(actual, expected)
        stock_forward.assert_called_once_with(inputs)

    def test_b4c_checkpoint_is_self_contained_for_teacher_free_inference(self):
        model_args = SimpleNamespace(
            architecture="swinunetr",
            roi_x=64,
            roi_y=64,
            roi_z=64,
            in_channels=4,
            out_channels=3,
            feature_size=12,
            use_checkpoint=False,
            feature_compensation={"enabled": True, "zero_init_output": True},
        )
        student = build_model(model_args).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "b4c.pt")
            torch.save({"state_dict": student.state_dict(), "epoch": 0}, path)
            restored = build_model(model_args).eval()
            load_model_weights(path, restored, role="teacher-free B4c inference")
        self.assertTrue(
            any(name.startswith("feature_compensation.") for name in restored.state_dict())
        )
        compensation_calls = []
        hook = restored.feature_compensation.register_forward_hook(
            lambda _module, _inputs, _output: compensation_calls.append(1)
        )
        try:
            with torch.no_grad():
                for mask in (
                    [1, 1, 1, 1],
                    [0, 1, 1, 1],
                    [1, 0, 1, 1],
                    [1, 1, 0, 1],
                    [1, 1, 1, 0],
                ):
                    mask_tensor = torch.tensor([mask])
                    inputs = torch.randn(1, 4, 64, 64, 64)
                    inputs.mul_(mask_tensor.view(1, 4, 1, 1, 1))
                    logits = restored(inputs, modality_mask=mask_tensor)
                    self.assertEqual(logits.shape, (1, 3, 64, 64, 64))
        finally:
            hook.remove()
        self.assertEqual(len(compensation_calls), 1)


if __name__ == "__main__":
    unittest.main()
