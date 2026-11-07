import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models import CrossScaleSpatialCompensator, build_model
from trainer import residual_prediction_loss, train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


class TinyCrossScaleStudent(torch.nn.Module):
    supports_modality_mask = True

    def __init__(self):
        super().__init__()
        self.encoder1 = torch.nn.Conv3d(4, 2, 1)
        self.encoder2 = torch.nn.Sequential(torch.nn.AvgPool3d(2), torch.nn.Conv3d(4, 2, 1))
        self.encoder3 = torch.nn.Sequential(torch.nn.AvgPool3d(4), torch.nn.Conv3d(4, 2, 1))
        self.decoder = torch.nn.Conv3d(2, 2, 1)
        self.out = torch.nn.Conv3d(2, 3, 1)
        self.cross_scale_compensator = CrossScaleSpatialCompensator(2, 2, 2, hidden_channels=2)
        self.freeze_backbone()

    def freeze_backbone(self):
        self.requires_grad_(False)
        self.cross_scale_compensator.requires_grad_(True)

    def forward(self, inputs, modality_mask=None, return_compensation=False):
        features = {
            "96": self.encoder1(inputs),
            "48": self.encoder2(inputs),
            "24": self.encoder3(inputs),
        }
        active = modality_mask.eq(modality_mask.new_tensor([1, 0, 1, 1])).all(dim=1)
        deltas = {scale: torch.zeros_like(feature) for scale, feature in features.items()}
        used = dict(features)
        hidden = None
        if active.any():
            indices = torch.nonzero(active, as_tuple=False).flatten()
            selected = {scale: feature.index_select(0, indices) for scale, feature in features.items()}
            predicted = self.cross_scale_compensator(
                selected["24"], selected["48"], selected["96"]
            )
            hidden = predicted["hidden_features"]
            for scale in ("24", "48", "96"):
                deltas[scale] = deltas[scale].index_copy(
                    0, indices, predicted["delta_preds"][scale]
                )
                used[scale] = features[scale] + deltas[scale]
        combined = used["96"] + F.interpolate(used["48"], size=(8, 8, 8), mode="trilinear", align_corners=False)
        combined = combined + F.interpolate(used["24"], size=(8, 8, 8), mode="trilinear", align_corners=False)
        logits = self.out(self.decoder(combined))
        if not return_compensation:
            return logits
        return logits, {
            "active_mask": active,
            "student_features": features,
            "delta_preds": deltas,
            "compensated_features": used,
            "decoder_skips": used,
            "hidden_features": hidden,
        }


class TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = torch.nn.Conv3d(4, 2, 1)
        self.encoder2 = torch.nn.Sequential(torch.nn.AvgPool3d(2), torch.nn.Conv3d(4, 2, 1))
        self.encoder3 = torch.nn.Sequential(torch.nn.AvgPool3d(4), torch.nn.Conv3d(4, 2, 1))
        self.out = torch.nn.Conv3d(2, 3, 1)

    def forward(self, inputs):
        feature96 = self.encoder1(inputs)
        feature48 = self.encoder2(inputs)
        feature24 = self.encoder3(inputs)
        combined = feature96 + F.interpolate(feature48, size=(8, 8, 8), mode="nearest")
        combined = combined + F.interpolate(feature24, size=(8, 8, 8), mode="nearest")
        return self.out(combined)


class FirstBatchOnlyLoss(torch.nn.Module):
    """Produce a useful first-batch gradient and a valid zero-gradient second batch."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, logits, _target):
        self.calls += 1
        if self.calls == 1:
            return logits.square().mean()
        return logits.sum() * 0.0


def _args():
    return SimpleNamespace(
        rank=0,
        amp=False,
        distributed=False,
        batch_size=1,
        max_epochs=1,
        finetune={"enabled": True},
        missing_modality={
            "enabled": True,
            "training_masks": [
                {"name": "no_t1c", "values": [1, 0, 1, 1], "probability": 1.0}
            ],
        },
        knowledge_distillation={"enabled": False},
        feature_kd={"enabled": False},
        feature_compensation={"enabled": False},
        multi_scale_compensation={"enabled": False},
        cross_scale_compensation={
            "enabled": True,
            "lambda_delta": 0.1,
            "residual_weights": {24: 0.40, 48: 0.26, 96: 1.0},
        },
    )


def _segonly_args():
    args = _args()
    args.cross_scale_compensation = {
        "enabled": True,
        "mode": "segmentation_only",
        "apply_only_when_missing": "t1c",
        "train_only_compensator": True,
        "hidden_channels": 48,
        "levels": [24, 48, 96],
    }
    return args


class FrozenCrossScaleTests(unittest.TestCase):
    @unittest.skipUnless(
        os.path.isfile("runs/b1_modality_dropout_weighted/fold_2/model.pt"),
        "fold-2 B1-weighted checkpoint is not available",
    )
    def test_real_fold2_b1_weighted_checkpoint_loads(self):
        defaults = config_to_argparse_defaults(
            load_experiment_config("configs/b5_cross_scale_frozen_t1c_fold2.yaml")
        )
        model = build_model(SimpleNamespace(**defaults))
        checkpoint = load_model_weights(
            defaults["finetune"]["checkpoint"],
            model,
            fold=2,
            role="real frozen cross-scale B1-weighted student",
        )
        self.assertEqual(checkpoint.get("epoch"), 249)
        model.freeze_backbone()
        self.assertTrue(
            all(
                not parameter.requires_grad
                for name, parameter in model.named_parameters()
                if not name.startswith("cross_scale_compensator.")
            )
        )

    def test_config_is_100_percent_no_t1c_and_selects_no_t1c(self):
        config = load_experiment_config("configs/b5_cross_scale_frozen_t1c_fold2.yaml")
        defaults = config_to_argparse_defaults(config)
        self.assertEqual(
            defaults["missing_modality"]["training_masks"],
            [{"name": "no_t1c", "values": [1, 0, 1, 1], "probability": 1.0}],
        )
        self.assertEqual(defaults["training_validation_mask"], "no_t1c")
        self.assertEqual(defaults["selection_condition"], "no_t1c")
        self.assertEqual(defaults["optim_lr"], 1e-4)

    def test_segmentation_only_config_has_no_teacher_or_residual_objective(self):
        config = load_experiment_config("configs/b5_cross_scale_segonly_fold2.yaml")
        defaults = config_to_argparse_defaults(config)
        cross = defaults["cross_scale_compensation"]
        self.assertEqual(cross["mode"], "segmentation_only")
        self.assertNotIn("teacher_checkpoint", cross)
        for residual_key in ("residual_weights", "lambda_delta", "delta_loss"):
            self.assertNotIn(residual_key, cross)
        self.assertEqual(
            defaults["missing_modality"]["training_masks"],
            [{"name": "no_t1c", "values": [1, 0, 1, 1], "probability": 1.0}],
        )
        self.assertEqual(defaults["training_validation_mask"], "no_t1c")
        self.assertEqual(defaults["selection_condition"], "no_t1c")

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_segmentation_only_training_needs_no_teacher_and_updates_only_compensator(self):
        model = TinyCrossScaleStudent()
        optimizer = torch.optim.AdamW(model.cross_scale_compensator.parameters(), lr=1e-4)
        batch = {
            "image": torch.randn(1, 4, 8, 8, 8),
            "label": torch.randn(1, 3, 8, 8, 8),
        }
        frozen_before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if not name.startswith("cross_scale_compensator.")
        }
        compensator_before = {
            name: parameter.detach().clone()
            for name, parameter in model.cross_scale_compensator.named_parameters()
        }

        args = _segonly_args()
        total = train_epoch(
            model, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher=None
        )
        train_metrics = args._last_train_metrics
        self.assertAlmostEqual(total, train_metrics["segmentation_loss"], places=7)
        self.assertAlmostEqual(total, train_metrics["total_loss"], places=7)
        self.assertEqual(train_metrics["teacher_calls"], 0)
        self.assertTrue(train_metrics["cross_scale_compensation_active"])
        for forbidden in (
            "delta_loss", "L24", "L48", "L96", "Lzero24", "Lzero48", "Lzero96",
            "relative_reduction24", "relative_reduction48", "relative_reduction96",
        ):
            self.assertNotIn(forbidden, train_metrics)
        self.assertTrue(
            any(
                not torch.equal(parameter, compensator_before[name])
                for name, parameter in model.cross_scale_compensator.named_parameters()
            )
        )
        self.assertTrue(
            all(
                torch.equal(parameter, frozen_before[name]) and parameter.grad is None
                for name, parameter in model.named_parameters()
                if name in frozen_before
            )
        )

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_segmentation_only_allows_an_individual_zero_gradient_batch(self):
        model = TinyCrossScaleStudent()
        optimizer = torch.optim.AdamW(model.cross_scale_compensator.parameters(), lr=1e-4)
        batches = [
            {
                "image": torch.randn(1, 4, 8, 8, 8),
                "label": torch.randn(1, 3, 8, 8, 8),
            }
            for _ in range(2)
        ]
        args = _segonly_args()
        train_epoch(
            model, batches, optimizer, None, 0, FirstBatchOnlyLoss(), args, teacher=None
        )
        self.assertEqual(args._last_train_metrics["compensator_gradient_batches"], 1)

    def test_parameter_counts_zero_heads_shapes_and_hierarchy(self):
        compensator = CrossScaleSpatialCompensator()
        counts = {
            name: sum(parameter.numel() for parameter in getattr(compensator, name).parameters())
            for name in ("stage24", "stage48", "stage96", "head24", "head48", "head96")
        }
        self.assertEqual(
            counts,
            {
                "stage24": 129_312,
                "stage48": 129_312,
                "stage96": 129_312,
                "head24": 4_704,
                "head48": 2_352,
                "head96": 2_352,
            },
        )
        self.assertEqual(sum(counts.values()), 397_344)
        features = (
            torch.randn(1, 96, 2, 2, 2),
            torch.randn(1, 48, 4, 4, 4),
            torch.randn(1, 48, 8, 8, 8),
        )
        result = compensator(*features)
        for scale, feature in zip(("24", "48", "96"), features):
            self.assertEqual(result["delta_preds"][scale].shape, feature.shape)
            self.assertTrue(torch.equal(result["delta_preds"][scale], torch.zeros_like(feature)))
        result["hidden_features"]["96"].square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in compensator.stage24.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in compensator.stage48.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in compensator.stage96.parameters()))

    def test_freezing_optimizer_and_segmentation_and_residual_gradients(self):
        model = TinyCrossScaleStudent()
        teacher = TinyTeacher().requires_grad_(False).eval()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-5)
        expected_ids = {id(parameter) for parameter in model.cross_scale_compensator.parameters()}
        actual_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        self.assertEqual(actual_ids, expected_ids)
        self.assertTrue(
            all(
                not parameter.requires_grad
                for name, parameter in model.named_parameters()
                if not name.startswith("cross_scale_compensator.")
            )
        )
        self.assertTrue(all(not parameter.requires_grad for parameter in teacher.parameters()))

        inputs = torch.randn(1, 4, 8, 8, 8)
        inputs[:, 1] = 0
        mask = torch.tensor([[1, 0, 1, 1]])
        logits = model(inputs, modality_mask=mask)
        logits.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable))
        self.assertTrue(
            all(parameter.grad is None for name, parameter in model.named_parameters() if not name.startswith("cross_scale_compensator."))
        )

        model.zero_grad(set_to_none=True)
        _, state = model(inputs, modality_mask=mask, return_compensation=True)
        residual = sum(
            residual_prediction_loss(
                state["delta_preds"][scale],
                torch.randn_like(state["student_features"][scale]),
                state["student_features"][scale],
            )[0]
            for scale in ("24", "48", "96")
        )
        residual.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable))
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))

    @patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    def test_training_diagnostics_and_only_no_t1c_activation(self):
        model = TinyCrossScaleStudent()
        teacher = TinyTeacher().requires_grad_(False).eval()
        optimizer = torch.optim.AdamW(model.cross_scale_compensator.parameters(), lr=1e-4)
        batch = {
            "image": torch.randn(1, 4, 8, 8, 8),
            "label": torch.randn(1, 3, 8, 8, 8),
        }
        args = _args()
        train_epoch(model, [batch], optimizer, None, 0, torch.nn.MSELoss(), args, teacher)
        metrics = args._last_train_metrics
        self.assertTrue(metrics["cross_scale_compensation_active"])
        self.assertEqual(metrics["mask_counts"], {"no_t1c": 1})
        for scale in ("24", "48", "96"):
            self.assertGreater(metrics[f"Lzero{scale}"], 0)
            self.assertIn(f"relative_reduction{scale}", metrics)
        self.assertAlmostEqual(
            metrics["delta_loss"],
            0.40 * metrics["L24"] + 0.26 * metrics["L48"] + metrics["L96"],
            places=5,
        )

    def test_exact_mask_activation(self):
        from models import FrozenCrossScaleCompensatedSwinUNETR

        masks = torch.tensor(
            [[1, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]
        )
        active = FrozenCrossScaleCompensatedSwinUNETR._active_mask(masks, 5, masks.device)
        self.assertEqual(active.tolist(), [False, False, True, False, False])

    def test_b1_checkpoint_compatibility_and_initial_identity(self):
        common = dict(
            architecture="swinunetr",
            roi_x=64,
            roi_y=64,
            roi_z=64,
            in_channels=4,
            out_channels=3,
            feature_size=12,
            use_checkpoint=False,
            feature_compensation={"enabled": False},
            multi_scale_compensation={"enabled": False},
        )
        baseline = build_model(SimpleNamespace(**common, cross_scale_compensation={"enabled": False}))
        compensated = build_model(
            SimpleNamespace(
                **common,
                cross_scale_compensation={"enabled": True, "hidden_channels": 48},
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "fold_2", "model.pt")
            os.makedirs(os.path.dirname(path))
            torch.save({"state_dict": baseline.state_dict(), "fold": 2}, path)
            load_model_weights(path, compensated, fold=2, role="frozen cross-scale B1 student")
        compensated.freeze_backbone()
        baseline.eval()
        compensated.eval()
        inputs = torch.randn(1, 4, 64, 64, 64)
        mask = torch.tensor([[1, 0, 1, 1]])
        inputs[:, 1] = 0
        with torch.no_grad():
            expected = baseline(inputs)
            actual, state = compensated(inputs, modality_mask=mask, return_compensation=True)
            bypass = compensated(
                inputs, modality_mask=torch.tensor([[1, 1, 1, 1]])
            )
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(bypass, expected))
        for scale in ("24", "48", "96"):
            self.assertTrue(torch.equal(state["delta_preds"][scale], torch.zeros_like(state["delta_preds"][scale])))


if __name__ == "__main__":
    unittest.main()
