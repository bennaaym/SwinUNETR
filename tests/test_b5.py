import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models import DeepFeatureCompensation, build_model
from trainer import train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


class TinyB5Student(torch.nn.Module):
    supports_modality_mask = True

    def __init__(self):
        super().__init__()
        self.encoder1 = torch.nn.Conv3d(4, 4, 1)
        self.encoder2 = torch.nn.Conv3d(4, 4, 1)
        self.encoder3 = torch.nn.Conv3d(4, 4, 1)
        self.comp_24 = DeepFeatureCompensation(4)
        self.comp_48 = DeepFeatureCompensation(4)
        self.comp_96 = DeepFeatureCompensation(4)
        self.out = torch.nn.Conv3d(4, 3, 1)
        self.compensation_calls = {scale: 0 for scale in ("24", "48", "96")}

    def forward(self, inputs, modality_mask=None, return_compensation=False):
        features = {
            "96": self.encoder1(inputs),
            "48": self.encoder2(inputs),
            "24": self.encoder3(inputs),
        }
        active = modality_mask.eq(modality_mask.new_tensor([1, 0, 1, 1])).all(dim=1)
        deltas = {scale: torch.zeros_like(feature) for scale, feature in features.items()}
        used = dict(features)
        if active.any():
            indices = torch.nonzero(active, as_tuple=False).flatten()
            for scale in ("24", "48", "96"):
                self.compensation_calls[scale] += 1
                selected = getattr(self, f"comp_{scale}")(
                    features[scale].index_select(0, indices)
                )
                deltas[scale] = deltas[scale].index_copy(0, indices, selected)
                used[scale] = features[scale] + deltas[scale]
        logits = self.out(torch.relu(used["24"] + used["48"] + used["96"]))
        if return_compensation:
            return logits, {
                "active_mask": active,
                "student_features": features,
                "delta_preds": deltas,
                "compensated_features": used,
                "decoder_skips": used,
            }
        return logits


class TinyB5Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = torch.nn.Conv3d(4, 4, 1)
        self.encoder2 = torch.nn.Conv3d(4, 4, 1)
        self.encoder3 = torch.nn.Conv3d(4, 4, 1)
        self.out = torch.nn.Conv3d(4, 3, 1)
        self.calls = 0
        self.last_input = None

    def forward(self, inputs):
        self.calls += 1
        self.last_input = inputs.detach().clone()
        features = self.encoder1(inputs) + self.encoder2(inputs) + self.encoder3(inputs)
        return self.out(torch.relu(features))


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
        feature_compensation={"enabled": False},
        multi_scale_compensation={
            "enabled": True,
            "lambda_delta": 0.1,
            "scales": {
                "scale_24": {"enabled": True, "channels": 96, "weight": 0.40},
                "scale_48": {"enabled": True, "channels": 48, "weight": 0.26},
                "scale_96": {"enabled": True, "channels": 48, "weight": 1.00},
            },
        },
    )


class B5Tests(unittest.TestCase):
    def test_config_and_exact_parameter_counts(self):
        config = load_experiment_config("configs/b5_multiscale_compensation_fold2.yaml")
        defaults = config_to_argparse_defaults(config)
        self.assertTrue(defaults["multi_scale_compensation"]["enabled"])
        counts = {
            "24": sum(p.numel() for p in DeepFeatureCompensation(96).parameters()),
            "48": sum(p.numel() for p in DeepFeatureCompensation(48).parameters()),
            "96": sum(p.numel() for p in DeepFeatureCompensation(48).parameters()),
        }
        self.assertEqual(counts, {"24": 18_720, "48": 4_752, "96": 4_752})
        self.assertEqual(sum(counts.values()), 28_224)

    def test_zero_initialization_is_identity(self):
        for channels in (96, 48, 48):
            module = DeepFeatureCompensation(channels)
            feature = torch.randn(1, channels, 2, 2, 2)
            self.assertTrue(torch.equal(feature + module(feature), feature))

    def test_b1_checkpoint_initializes_backbone_and_leaves_only_b5_branches_new(self):
        common = dict(
            architecture="swinunetr", roi_x=64, roi_y=64, roi_z=64,
            in_channels=4, out_channels=3, feature_size=12, use_checkpoint=False,
            feature_compensation={"enabled": False},
        )
        b1_args = SimpleNamespace(
            **common, multi_scale_compensation={"enabled": False}
        )
        b5_args = SimpleNamespace(
            **common,
            multi_scale_compensation={"enabled": True, "zero_init_output": True},
        )
        b1 = build_model(b1_args)
        b5 = build_model(b5_args)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "b1.pt")
            torch.save({"state_dict": b1.state_dict()}, path)
            load_model_weights(path, b5, role="B5 student initialization")
        b5_state = b5.state_dict()
        for name, value in b1.state_dict().items():
            self.assertTrue(torch.equal(value, b5_state[name]))
        self.assertTrue(any(name.startswith("comp_24.") for name in b5_state))
        self.assertTrue(any(name.startswith("comp_48.") for name in b5_state))
        self.assertTrue(any(name.startswith("comp_96.") for name in b5_state))
        b1.eval()
        b5.eval()
        with torch.no_grad():
            for values in ([1, 1, 1, 1], [1, 0, 1, 1]):
                mask = torch.tensor([values])
                inputs = torch.randn(1, 4, 64, 64, 64)
                inputs.mul_(mask.view(1, 4, 1, 1, 1))
                expected = b1(inputs)
                actual = b5(inputs, modality_mask=mask)
                self.assertTrue(torch.equal(actual, expected))

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_no_t1c_loss_activation_and_gradient_contract(self):
        full = torch.randn(1, 4, 2, 2, 2)
        batch = {"image": full.clone(), "label": torch.randn(1, 3, 2, 2, 2)}
        student = TinyB5Student()
        teacher = TinyB5Teacher().requires_grad_(False).eval()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        gradients = {"backbone": False, "compensation": False}
        hooks = []
        for name, parameter in student.named_parameters():
            group = "compensation" if name.startswith("comp_") else "backbone"
            hooks.append(parameter.register_hook(
                lambda grad, group=group: gradients.__setitem__(
                    group, gradients[group] or bool(torch.count_nonzero(grad).item())
                )
            ))
        args = _args("no_t1c", [1, 0, 1, 1])
        try:
            train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher)
        finally:
            for hook in hooks:
                hook.remove()
        metrics = args._last_train_metrics
        self.assertEqual(student.compensation_calls, {"24": 1, "48": 1, "96": 1})
        self.assertEqual(teacher.calls, 1)
        self.assertTrue(torch.equal(teacher.last_input, full))
        self.assertTrue(gradients["backbone"])
        self.assertTrue(gradients["compensation"])
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        self.assertEqual(metrics["student_feature_shape"], metrics["teacher_feature_shape"])
        expected_delta = 0.40 * metrics["L24"] + 0.26 * metrics["L48"] + metrics["L96"]
        self.assertAlmostEqual(metrics["delta_loss"], expected_delta, places=6)
        self.assertAlmostEqual(metrics["weighted_delta_loss"], 0.1 * expected_delta, places=6)
        self.assertAlmostEqual(
            metrics["total_loss"], metrics["segmentation_loss"] + 0.1 * expected_delta, places=6
        )

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_non_t1c_conditions_bypass_all_compensation_and_teacher(self):
        for name, values in (
            ("all", [1, 1, 1, 1]),
            ("no_t1n", [0, 1, 1, 1]),
            ("no_t2w", [1, 1, 0, 1]),
            ("no_t2f", [1, 1, 1, 0]),
        ):
            student = TinyB5Student()
            teacher = TinyB5Teacher().requires_grad_(False).eval()
            optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
            args = _args(name, values)
            batch = {
                "image": torch.randn(1, 4, 2, 2, 2),
                "label": torch.randn(1, 3, 2, 2, 2),
            }
            train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher)
            metrics = args._last_train_metrics
            self.assertEqual(student.compensation_calls, {"24": 0, "48": 0, "96": 0})
            self.assertEqual(teacher.calls, 0)
            self.assertEqual(metrics["L24"], 0.0)
            self.assertEqual(metrics["L48"], 0.0)
            self.assertEqual(metrics["L96"], 0.0)
            self.assertEqual(metrics["total_loss"], metrics["segmentation_loss"])


if __name__ == "__main__":
    unittest.main()
