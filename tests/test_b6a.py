import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from monai.losses import DiceLoss

from models import T1cResidualCorrectionHead, build_model
from trainer import _selected_validation_mean, b6_segmentation_loss, train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


NO_T1C = [1, 0, 1, 1]
BYPASS_MASKS = ([1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0])


class TinyB6(torch.nn.Module):
    """Small contract model exercising B6a's mask/logit/freeze semantics."""

    allows_missing_compensation_weights = True
    compensation_state_prefixes = ("correction_head.",)

    def __init__(self):
        super().__init__()
        self.encoder1 = torch.nn.Conv3d(4, 4, 1)
        self.out = torch.nn.Conv3d(4, 3, 1)
        self.correction_head = T1cResidualCorrectionHead(4, (4, 4, 2))

    def freeze_backbone(self):
        self.requires_grad_(False)
        self.correction_head.requires_grad_(True)

    def forward(self, inputs, modality_mask, return_correction=False):
        feature = self.encoder1(inputs)
        base = self.out(feature)
        active = modality_mask.eq(modality_mask.new_tensor(NO_T1C)).all(dim=1)
        if not active.any():
            return (base, None) if return_correction else base
        indices = torch.nonzero(active, as_tuple=False).flatten()
        active_delta = self.correction_head(feature.index_select(0, indices))
        delta = torch.zeros(
            inputs.shape[0], 2, *inputs.shape[2:], dtype=inputs.dtype
        ).index_copy(0, indices, active_delta)
        logits = torch.cat(
            (base[:, 0:1] + delta[:, 0:1], base[:, 1:2], base[:, 2:3] + delta[:, 1:2]),
            dim=1,
        )
        state = {"base_logits": base, "delta_logits": delta, "active_mask": active}
        return (logits, state) if return_correction else logits


class B6aTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = TinyB6()
        self.inputs = torch.randn(1, 4, 6, 6, 6)

    def test_b1_checkpoint_loads_with_only_expected_head_keys_missing(self):
        state = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
            if not name.startswith("correction_head.")
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pt")
            torch.save({"state_dict": state}, path)
            load_model_weights(path, self.model, role="synthetic B1")

    @unittest.skipUnless(
        os.path.isfile("runs/b1_modality_dropout_weighted/fold_2/model.pt"),
        "fold-2 B1-weighted checkpoint is not available",
    )
    def test_real_fold2_b1_checkpoint_loads_into_b6a(self):
        defaults = config_to_argparse_defaults(
            load_experiment_config("configs/b6a_t1c_residual_head_fold2.yaml")
        )
        model = build_model(SimpleNamespace(**defaults))
        load_model_weights(defaults["b6"]["checkpoint"], model, fold=2, role="B6a B1")
        model.freeze_backbone()
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            83058,
        )

    def test_freezing_leaves_only_correction_head_trainable(self):
        self.model.freeze_backbone()
        self.assertTrue(all(p.requires_grad for p in self.model.correction_head.parameters()))
        self.assertTrue(
            all(
                not parameter.requires_grad
                for name, parameter in self.model.named_parameters()
                if not name.startswith("correction_head.")
            )
        )

    def test_final_conv_is_zero_initialized_and_head_has_two_outputs(self):
        head = self.model.correction_head
        self.assertEqual(head.out.out_channels, 2)
        self.assertEqual(torch.count_nonzero(head.out.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(head.out.bias).item(), 0)
        self.assertEqual(head(torch.randn(1, 4, 6, 6, 6)).shape[1], 2)

    def test_initial_no_t1c_logits_equal_base_and_wt_is_unchanged(self):
        logits, state = self.model(
            self.inputs, torch.tensor([NO_T1C]), return_correction=True
        )
        self.assertTrue(torch.equal(logits, state["base_logits"]))
        self.assertTrue(torch.equal(logits[:, 1], state["base_logits"][:, 1]))

    def test_all_non_target_conditions_bypass_exactly(self):
        for values in BYPASS_MASKS:
            logits, state = self.model(
                self.inputs, torch.tensor([values]), return_correction=True
            )
            expected = self.model.out(self.model.encoder1(self.inputs))
            self.assertIsNone(state)
            self.assertTrue(torch.equal(logits, expected))

    def test_no_t1c_activates_correction_and_never_changes_wt(self):
        with torch.no_grad():
            self.model.correction_head.out.bias.fill_(0.25)
        logits, state = self.model(
            self.inputs, torch.tensor([NO_T1C]), return_correction=True
        )
        self.assertTrue(state["active_mask"].all())
        self.assertFalse(torch.equal(logits[:, 0], state["base_logits"][:, 0]))
        self.assertFalse(torch.equal(logits[:, 2], state["base_logits"][:, 2]))
        self.assertTrue(torch.equal(logits[:, 1], state["base_logits"][:, 1]))

    def test_direct_loss_backpropagates_only_to_head(self):
        self.model.freeze_backbone()
        logits, state = self.model(
            self.inputs, torch.tensor([NO_T1C]), return_correction=True
        )
        target = torch.randint(0, 2, logits.shape, dtype=logits.dtype)
        loss, parts = b6_segmentation_loss(
            logits, target, state["delta_logits"], DiceLoss(sigmoid=True), 0.5, 1e-4
        )
        loss.backward()
        self.assertEqual(set(parts), {"dice", "bce", "delta_regularization"})
        self.assertTrue(all(p.grad is not None for p in self.model.correction_head.parameters()))
        self.assertTrue(
            all(
                parameter.grad is None
                for name, parameter in self.model.named_parameters()
                if not name.startswith("correction_head.")
            )
        )

    def test_wt_target_does_not_contribute_to_b6_loss(self):
        logits, state = self.model(
            self.inputs, torch.tensor([NO_T1C]), return_correction=True
        )
        target = torch.randint(0, 2, logits.shape, dtype=logits.dtype)
        changed_wt = target.clone()
        changed_wt[:, 1] = 1 - changed_wt[:, 1]
        dice = DiceLoss(sigmoid=True)
        first, _ = b6_segmentation_loss(logits, target, state["delta_logits"], dice)
        second, _ = b6_segmentation_loss(logits, changed_wt, state["delta_logits"], dice)
        self.assertTrue(torch.equal(first, second))

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_training_path_updates_only_the_correction_head_without_teacher(self):
        self.model.freeze_backbone()
        frozen_before = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
            if not name.startswith("correction_head.")
        }
        head_before = {
            name: parameter.detach().clone()
            for name, parameter in self.model.correction_head.named_parameters()
        }
        args = SimpleNamespace(
            rank=0,
            amp=False,
            distributed=False,
            batch_size=1,
            max_epochs=1,
            finetune={"enabled": False},
            missing_modality={
                "enabled": True,
                "training_masks": [
                    {"name": "no_t1c", "values": NO_T1C, "probability": 1.0}
                ],
            },
            knowledge_distillation={"enabled": False},
            feature_kd={"enabled": False},
            feature_compensation={"enabled": False},
            multi_scale_compensation={"enabled": False},
            cross_scale_compensation={"enabled": False},
            b6={"enabled": True, "bce_weight": 0.5, "delta_reg_weight": 1e-4},
        )
        optimizer = torch.optim.AdamW(self.model.correction_head.parameters(), lr=1e-3)
        batch = {
            "image": self.inputs,
            "label": torch.randint(0, 2, (1, 3, 6, 6, 6), dtype=self.inputs.dtype),
        }
        train_epoch(
            self.model,
            [batch],
            optimizer,
            None,
            0,
            DiceLoss(sigmoid=True),
            args,
            teacher=None,
        )
        self.assertEqual(args._last_train_metrics["teacher_calls"], 0)
        self.assertEqual(args._last_train_metrics["b6_active_batches"], 1)
        self.assertEqual(args._last_train_metrics["correction_gradient_batches"], 1)
        self.assertTrue(
            any(
                not torch.equal(parameter, head_before[name])
                for name, parameter in self.model.correction_head.named_parameters()
            )
        )
        self.assertTrue(
            all(
                torch.equal(parameter, frozen_before[name]) and parameter.grad is None
                for name, parameter in self.model.named_parameters()
                if name in frozen_before
            )
        )

    def test_config_uses_dual_validation_and_exact_training_mask(self):
        defaults = config_to_argparse_defaults(
            load_experiment_config("configs/b6a_t1c_residual_head_fold2.yaml")
        )
        self.assertEqual(defaults["training_validation_masks"], ["all", "no_t1c"])
        self.assertEqual(
            defaults["missing_modality"]["training_masks"],
            [{"name": "no_t1c", "values": NO_T1C, "probability": 1.0}],
        )
        self.assertEqual(defaults["selection_condition"], "no_t1c")
        self.assertEqual(defaults["selection_metric"], "et_tc_mean")

    def test_selection_score_is_no_t1c_et_tc_mean_not_full_mean(self):
        results = {
            "all": np.array([0.99, 0.99, 0.99]),
            "no_t1c": np.array([0.40, 0.95, 0.60]),  # TC, WT, ET
        }
        score, improved = _selected_validation_mean(
            results, "no_t1c", 0.49, "et_tc_mean"
        )
        self.assertAlmostEqual(score, 0.50)
        self.assertTrue(improved)
        self.assertNotAlmostEqual(score, float(np.mean(results["no_t1c"])))


if __name__ == "__main__":
    unittest.main()
