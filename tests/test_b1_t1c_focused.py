import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from monai.networks.nets import SwinUNETR

from models import build_model
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from trainer import (
    _primary_checkpoint_filename,
    _selected_validation_mean,
    _training_validation_conditions,
    train_epoch,
)
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config
from utils.modality import apply_random_modality_mask


CONFIG_PATH = "configs/b1_t1c_focused_50_50_fold2.yaml"
B1_CHECKPOINT = "./runs/b1_modality_dropout_weighted/fold_2/model.pt"


class TinyEndToEndStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.early_encoder = torch.nn.Conv3d(4, 5, 1)
        self.deep_encoder = torch.nn.Conv3d(5, 6, 1)
        self.decoder = torch.nn.Conv3d(6, 5, 1)
        self.segmentation_head = torch.nn.Conv3d(5, 3, 1)

    def forward(self, inputs):
        value = self.early_encoder(inputs)
        value = self.deep_encoder(value)
        value = self.decoder(value)
        return self.segmentation_head(value)


def _tiny_args(missing_modality):
    return SimpleNamespace(
        rank=0,
        amp=False,
        distributed=False,
        batch_size=2,
        max_epochs=1,
        finetune={"enabled": True, "train_all_parameters": True},
        missing_modality=missing_modality,
        knowledge_distillation={"enabled": False},
        feature_kd={"enabled": False},
        feature_compensation={"enabled": False},
        multi_scale_compensation={"enabled": False},
        cross_scale_compensation={"enabled": False},
    )


class T1cFocusedFineTuningTests(unittest.TestCase):
    def test_config_contract_masks_validation_and_disabled_auxiliaries(self):
        config = load_experiment_config(CONFIG_PATH)
        defaults = config_to_argparse_defaults(config)
        self.assertEqual(defaults["experiment_name"], "b1_t1c_focused_50_50")
        self.assertEqual(defaults["optim_name"], "adamw")
        self.assertEqual(defaults["optim_lr"], 2e-5)
        self.assertEqual(defaults["reg_weight"], 1e-5)
        self.assertEqual(defaults["warmup_epochs"], 5)
        self.assertEqual(defaults["max_epochs"], 100)
        self.assertEqual(defaults["training_validation_masks"], ["all", "no_t1c"])
        self.assertEqual(defaults["selection_condition"], "all")
        self.assertTrue(defaults["save_best_all"])
        self.assertEqual(
            defaults["missing_modality"]["training_masks"],
            [
                {"name": "all", "values": [1, 1, 1, 1], "probability": 0.5},
                {"name": "no_t1c", "values": [1, 0, 1, 1], "probability": 0.5},
            ],
        )
        for section in (
            "knowledge_distillation",
            "feature_kd",
            "output_kd",
            "feature_compensation",
            "multi_scale_compensation",
            "cross_scale_compensation",
        ):
            self.assertFalse(config[section]["enabled"])

    def test_b1_checkpoint_loads_into_unchanged_fully_trainable_architecture(self):
        self.assertTrue(os.path.isfile(B1_CHECKPOINT))
        defaults = config_to_argparse_defaults(load_experiment_config(CONFIG_PATH))
        args = SimpleNamespace(**defaults)
        model = build_model(args)
        self.assertIs(type(model), SwinUNETR)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 62_191_941)
        checkpoint = load_model_weights(B1_CHECKPOINT, model, fold=2, role="B1-weighted test")
        model.requires_grad_(True)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
        self.assertFalse(any(hasattr(model, name) for name in (
            "feature_compensation", "comp_24", "comp_48", "comp_96", "cross_scale_compensator"
        )))

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-5)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=5, max_epochs=100)
        self.assertEqual(len(optimizer.state), 0)
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertIn("state_dict", checkpoint)

    def test_sampling_is_approximately_half_and_half(self):
        missing = config_to_argparse_defaults(load_experiment_config(CONFIG_PATH))["missing_modality"]
        torch.manual_seed(12345)
        data = torch.ones(20_000, 4, 1, 1, 1)
        _masked, counts, masks = apply_random_modality_mask(data, missing, return_mask=True)
        self.assertEqual(set(counts), {"all", "no_t1c"})
        self.assertLess(abs(counts["all"] / len(data) - 0.5), 0.02)
        self.assertTrue(
            torch.logical_or(
                masks.eq(torch.tensor([1, 1, 1, 1])).all(dim=1),
                masks.eq(torch.tensor([1, 0, 1, 1])).all(dim=1),
            ).all()
        )

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_segmentation_is_the_only_loss_and_gradients_reach_every_stage(self):
        missing = {
            "enabled": True,
            "training_masks": [
                {"name": "no_t1c", "values": [1, 0, 1, 1], "probability": 1.0}
            ],
        }
        args = _tiny_args(missing)
        model = TinyEndToEndStudent()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-5)
        reached = {name: False for name in (
            "early_encoder", "deep_encoder", "decoder", "segmentation_head"
        )}
        hooks = []
        for name, module in (
            ("early_encoder", model.early_encoder),
            ("deep_encoder", model.deep_encoder),
            ("decoder", model.decoder),
            ("segmentation_head", model.segmentation_head),
        ):
            hooks.append(module.weight.register_hook(
                lambda gradient, name=name: reached.__setitem__(
                    name, bool(torch.count_nonzero(gradient).item())
                )
            ))
        batch = {
            "image": torch.randn(2, 4, 3, 3, 3),
            "label": torch.randn(2, 3, 3, 3, 3),
        }
        try:
            train_epoch(model, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=None)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(args._last_train_metrics["total_loss"], args._last_train_metrics["segmentation_loss"])
        self.assertEqual(args._last_train_metrics["teacher_calls"], 0)
        self.assertTrue(all(reached.values()), reached)

    def test_dual_validation_all_only_selection_and_best_all_post_training_path(self):
        defaults = config_to_argparse_defaults(load_experiment_config(CONFIG_PATH))
        args = SimpleNamespace(**defaults)
        conditions = _training_validation_conditions(args)
        self.assertEqual([name for name, _mask in conditions], ["all", "no_t1c"])
        self.assertEqual(_primary_checkpoint_filename(args), "best_all.pt")

        best = -float("inf")
        selected_epoch = None
        synthetic = [
            (4, 0.800, 0.540),
            (9, 0.805, 0.530),
            (14, 0.802, 0.560),
        ]
        for epoch, all_mean, no_t1c_mean in synthetic:
            results = {
                "all": np.array([all_mean, all_mean, all_mean]),
                "no_t1c": np.array([no_t1c_mean, no_t1c_mean, no_t1c_mean]),
            }
            value, improved = _selected_validation_mean(results, "all", best)
            if improved:
                best, selected_epoch = value, epoch
        self.assertEqual(selected_epoch, 9)
        self.assertAlmostEqual(best, 0.805)


if __name__ == "__main__":
    unittest.main()
