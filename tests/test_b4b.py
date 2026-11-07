import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models import forward_with_deepest_feature
from trainer import feature_kd_loss, train_epoch
from utils.config import config_to_argparse_defaults, load_experiment_config


class FeatureNet(torch.nn.Module):
    """Tiny network with the same named bottleneck contract as SwinUNETR."""

    def __init__(self):
        super().__init__()
        self.encoder10 = torch.nn.Conv3d(4, 4, kernel_size=1)
        self.out = torch.nn.Conv3d(4, 3, kernel_size=1)
        self.calls = 0
        self.last_input = None

    def forward(self, inputs):
        self.calls += 1
        self.last_input = inputs.detach().clone()
        dec4 = self.encoder10(inputs)
        return self.out(torch.relu(dec4))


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
        feature_kd={
            "enabled": True,
            "lambda_feat": 0.1,
            "apply_only_when_missing": "t1c",
            "loss": "l1",
            "feature_level": "deepest_encoder",
        },
        output_kd={"enabled": False},
    )


class B4bTests(unittest.TestCase):
    def test_config_is_clean_ablation_of_b4_control(self):
        control = load_experiment_config("configs/b4_control_fold2.yaml")
        feature = load_experiment_config("configs/b4b_feature_kd_fold2.yaml")
        for section in (
            "data",
            "training",
            "model",
            "finetune",
            "missing_modality",
            "validation",
            "checkpoint",
        ):
            self.assertEqual(control[section], feature[section])
        defaults = config_to_argparse_defaults(feature)
        self.assertTrue(defaults["feature_kd"]["enabled"])
        self.assertEqual(defaults["feature_kd"]["lambda_feat"], 0.1)
        self.assertFalse(defaults["knowledge_distillation"]["enabled"])
        self.assertFalse(defaults["output_kd"]["enabled"])

    def test_hook_returns_encoder10_dec4_without_changing_normal_forward(self):
        model = FeatureNet()
        inputs = torch.randn(1, 4, 2, 2, 2)
        normal = model(inputs)
        logits, feature = forward_with_deepest_feature(model, inputs)
        self.assertTrue(torch.equal(logits, normal))
        self.assertTrue(torch.equal(feature, model.encoder10(inputs)))
        self.assertEqual(len(model.encoder10._forward_hooks), 0)

    def test_l1_feature_loss_detaches_teacher_and_backpropagates_student(self):
        student = torch.randn(1, 8, 2, 2, 2, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        loss = feature_kd_loss(student, teacher)
        self.assertTrue(torch.equal(loss, torch.mean(torch.abs(student - teacher))))
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_feature_kd_only_runs_for_no_t1c_and_uses_shared_crop(self):
        full_input = torch.randn(1, 4, 2, 2, 2)
        batch = {"image": full_input.clone(), "label": torch.randn(1, 3, 2, 2, 2)}

        student = FeatureNet()
        teacher = FeatureNet().requires_grad_(False).eval()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        before = {name: value.clone() for name, value in student.state_dict().items()}
        args = _args("no_t1c", [1, 0, 1, 1])
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)

        self.assertEqual(teacher.calls, 1)
        self.assertTrue(torch.equal(teacher.last_input, full_input))
        self.assertTrue(torch.equal(batch["image"], full_input))
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        self.assertTrue(any(not torch.equal(value, before[name]) for name, value in student.state_dict().items()))
        metrics = args._last_train_metrics
        self.assertEqual(metrics["student_feature_shape"], (1, 4, 2, 2, 2))
        self.assertEqual(metrics["teacher_feature_shape"], metrics["student_feature_shape"])
        self.assertAlmostEqual(
            metrics["weighted_feature_kd_loss"], 0.1 * metrics["feature_kd_loss"], places=6
        )
        self.assertAlmostEqual(
            metrics["total_loss"],
            metrics["segmentation_loss"] + metrics["weighted_feature_kd_loss"],
            places=6,
        )

        teacher.calls = 0
        args = _args("all", [1, 1, 1, 1])
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)
        self.assertEqual(teacher.calls, 0)
        self.assertEqual(args._last_train_metrics["feature_kd_loss"], 0.0)
        self.assertEqual(args._last_train_metrics["weighted_feature_kd_loss"], 0.0)
        self.assertIsNone(args._last_train_metrics["student_feature_shape"])
        self.assertEqual(args._last_train_metrics["total_loss"], args._last_train_metrics["segmentation_loss"])


if __name__ == "__main__":
    unittest.main()
