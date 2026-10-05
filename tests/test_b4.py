import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from monai.data import MetaTensor, list_data_collate

from models import build_model
from trainer import output_kd_loss, train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


class CountingTeacher(torch.nn.Conv3d):
    def __init__(self):
        super().__init__(4, 3, kernel_size=1)
        self.calls = 0
        self.last_input = None

    def forward(self, inputs):
        self.calls += 1
        self.last_input = inputs.detach().clone()
        return super().forward(inputs)


def _args(mask, kd_enabled):
    return SimpleNamespace(
        rank=0,
        amp=False,
        distributed=False,
        batch_size=1,
        max_epochs=1,
        finetune={"enabled": True},
        missing_modality={
            "enabled": True,
            "training_masks": [{"name": mask["name"], "values": mask["values"], "probability": 1.0}],
        },
        knowledge_distillation={
            "enabled": kd_enabled,
            "lambda_kd": 0.5,
            "region_weights": {"et": 1.0, "tc": 1.0, "wt": 0.25},
        },
    )


class B4Tests(unittest.TestCase):
    def test_teacher_checkpoint_override_leaves_student_and_config_unchanged(self):
        args = SimpleNamespace(
            architecture="swinunetr",
            roi_x=32,
            roi_y=32,
            roi_z=32,
            in_channels=4,
            out_channels=3,
            feature_size=12,
            use_checkpoint=True,
        )
        student = build_model(args)
        teacher = build_model(args, use_checkpoint=False)

        self.assertTrue(args.use_checkpoint)
        self.assertTrue(all(layer.use_checkpoint for layer in student.swinViT.layers1))
        self.assertFalse(any(layer.use_checkpoint for layer in teacher.swinViT.layers1))
        self.assertEqual(student.state_dict().keys(), teacher.state_dict().keys())
        for name, student_value in student.state_dict().items():
            self.assertEqual(student_value.shape, teacher.state_dict()[name].shape)

    def test_configs_share_every_setting_except_kd_and_output(self):
        control = load_experiment_config("configs/b4_control_fold2.yaml")
        kd = load_experiment_config("configs/b4a_logit_kd_fold2.yaml")
        for section in ("data", "training", "model", "finetune", "missing_modality", "validation", "checkpoint"):
            self.assertEqual(control[section], kd[section])
        self.assertFalse(control["knowledge_distillation"]["enabled"])
        self.assertTrue(kd["knowledge_distillation"]["enabled"])
        defaults = config_to_argparse_defaults(kd)
        self.assertEqual(defaults["knowledge_distillation"]["region_weights"]["wt"], 0.25)
        self.assertEqual(defaults["optim_lr"], 2e-5)
        self.assertEqual(defaults["warmup_epochs"], 5)
        self.assertEqual(defaults["val_every"], 5)

    def test_legacy_configs_default_to_no_finetune_and_no_kd(self):
        paths = [
            "configs/b0_full_modalities_fold2.yaml",
            "configs/b1_modality_dropout_weighted_fold2.yaml",
            "configs/b2_modality_specific_encoder_and_fixed_fusion_fold2.yaml",
            "configs/b3_moe_uniform_fold2.yaml",
            "configs/b3_moe_learned_fold2.yaml",
        ]
        for path in paths:
            with self.subTest(path=path):
                defaults = config_to_argparse_defaults(load_experiment_config(path))
                self.assertEqual(defaults["finetune"], {"enabled": False})
                self.assertFalse(defaults["knowledge_distillation"]["enabled"])
                self.assertNotIn("feature_kd", defaults)
                self.assertNotIn("output_kd", defaults)

    def test_kd_uses_project_channel_order_and_detaches_teacher(self):
        student = torch.tensor([[[[[0.2]]], [[[-0.4]]], [[[1.1]]]]], requires_grad=True)
        teacher = torch.tensor([[[[[1.0]]], [[[2.0]]], [[[3.0]]]]], requires_grad=True)
        total, losses = output_kd_loss(student, teacher, {"et": 1.0, "tc": 2.0, "wt": 4.0})
        per_channel = F.binary_cross_entropy_with_logits(
            student, torch.sigmoid(teacher), reduction="none"
        ).mean(dim=(0, 2, 3, 4))
        self.assertTrue(torch.equal(losses["tc"], per_channel[0]))
        self.assertTrue(torch.equal(losses["wt"], per_channel[1]))
        self.assertTrue(torch.equal(losses["et"], per_channel[2]))
        expected = losses["et"] + 2.0 * losses["tc"] + 4.0 * losses["wt"]
        self.assertTrue(torch.equal(total, expected))
        total.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    def test_weight_only_loading_does_not_restore_training_state(self):
        source = torch.nn.Linear(2, 1)
        target = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(target.parameters(), lr=2e-5, weight_decay=1e-5)
        with tempfile.TemporaryDirectory() as directory:
            fold_dir = os.path.join(directory, "fold_2")
            os.makedirs(fold_dir)
            path = os.path.join(fold_dir, "model.pt")
            torch.save(
                {
                    "state_dict": source.state_dict(),
                    "epoch": 99,
                    "best_acc": 0.8,
                    "optimizer": {"state": {"must": "not be loaded"}},
                },
                path,
            )
            checkpoint = load_model_weights(path, target, fold=2, role="test student")
        self.assertEqual(checkpoint["epoch"], 99)
        for expected, actual in zip(source.parameters(), target.parameters()):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(optimizer.state, {})
        self.assertEqual(optimizer.param_groups[0]["lr"], 2e-5)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 1e-5)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_teacher_runs_and_stays_frozen_only_for_missing_t1c(self):
        student = torch.nn.Conv3d(4, 3, kernel_size=1)
        teacher = CountingTeacher()
        teacher.requires_grad_(False)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        full_input = torch.randn(1, 4, 2, 2, 2)
        original_input = full_input.clone()
        batch = {"image": full_input, "label": torch.randn(1, 3, 2, 2, 2)}
        teacher_state = {name: value.clone() for name, value in teacher.state_dict().items()}
        student_before = {name: value.clone() for name, value in student.state_dict().items()}
        args = _args({"name": "no_t1c", "values": [1, 0, 1, 1]}, kd_enabled=True)
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)
        self.assertEqual(teacher.calls, 1)
        self.assertEqual(args._last_train_metrics["kd_batches"], 1)
        self.assertTrue(torch.equal(teacher.last_input, original_input))
        self.assertTrue(torch.equal(batch["image"], original_input))
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        self.assertTrue(
            any(not torch.equal(value, student_before[name]) for name, value in student.state_dict().items())
        )
        for name, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(value, teacher_state[name]))
        metrics = args._last_train_metrics
        self.assertAlmostEqual(metrics["weighted_kd_loss"], 0.5 * metrics["kd_loss"], places=6)
        self.assertAlmostEqual(
            metrics["total_loss"], metrics["segmentation_loss"] + metrics["weighted_kd_loss"], places=6
        )

        teacher.calls = 0
        args = _args({"name": "all", "values": [1, 1, 1, 1]}, kd_enabled=True)
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)
        self.assertEqual(teacher.calls, 0)
        self.assertEqual(args._last_train_metrics["kd_batches"], 0)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_every_modality_condition_updates_the_shared_student(self):
        masks = {
            "all": [1, 1, 1, 1],
            "no_t1n": [0, 1, 1, 1],
            "no_t1c": [1, 0, 1, 1],
            "no_t2w": [1, 1, 0, 1],
            "no_t2f": [1, 1, 1, 0],
        }
        for name, values in masks.items():
            with self.subTest(condition=name):
                torch.manual_seed(7)
                student = torch.nn.Conv3d(4, 3, kernel_size=1)
                teacher = CountingTeacher()
                teacher.requires_grad_(False)
                optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
                before = {key: value.clone() for key, value in student.state_dict().items()}
                batch = {
                    "image": torch.randn(1, 4, 2, 2, 2),
                    "label": torch.randn(1, 3, 2, 2, 2),
                }
                args = _args({"name": name, "values": values}, kd_enabled=True)

                train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)

                self.assertTrue(
                    any(not torch.equal(value, before[key]) for key, value in student.state_dict().items())
                )
                self.assertEqual(teacher.calls, int(name == "no_t1c"))

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_kd_accepts_collated_monai_meta_tensors(self):
        student = torch.nn.Conv3d(4, 3, kernel_size=1)
        teacher = CountingTeacher()
        teacher.requires_grad_(False)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        batch = list_data_collate(
            [
                {
                    "image": MetaTensor(
                        torch.randn(4, 2, 2, 2), meta={"filename_or_obj": "case_0"}
                    ),
                    "label": MetaTensor(torch.randn(3, 2, 2, 2)),
                }
            ]
        )
        self.assertTrue(batch["image"].is_batch)
        args = _args({"name": "no_t1c", "values": [1, 0, 1, 1]}, kd_enabled=True)

        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=teacher)

        self.assertEqual(teacher.calls, 1)
        self.assertEqual(args._last_train_metrics["kd_batches"], 1)

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_control_is_segmentation_only_and_has_no_teacher(self):
        student = torch.nn.Conv3d(4, 3, kernel_size=1)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        batch = {"image": torch.randn(1, 4, 2, 2, 2), "label": torch.randn(1, 3, 2, 2, 2)}
        args = _args({"name": "no_t1c", "values": [1, 0, 1, 1]}, kd_enabled=False)
        train_epoch(student, [batch], optimizer, None, 0, torch.nn.MSELoss(), args)
        self.assertEqual(args._last_train_metrics["kd_loss"], 0.0)
        self.assertEqual(args._last_train_metrics["weighted_kd_loss"], 0.0)
        self.assertEqual(args._last_train_metrics["total_loss"], args._last_train_metrics["segmentation_loss"])


if __name__ == "__main__":
    unittest.main()
