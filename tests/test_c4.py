import os
import tempfile
import unittest
from argparse import Namespace

import torch
from monai.data import MetaTensor, list_data_collate

from c4 import (
    MultiPrototypeLoss,
    OnlineHardMiner,
    SampledSupConLoss,
    exclusive_tissue_labels,
    gather_spatial,
)
from models import C4SwinUNETR, build_model
from utils.c4_visualization import export_embedding_snapshot
from utils.checkpoint import export_inference_only_specialist, load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


ROOT = os.path.dirname(os.path.dirname(__file__))
CONFIG = os.path.join(ROOT, "configs", "c4_proto_supcon_hardmining_fold2.yaml")
CHECKPOINT = os.path.join(ROOT, "runs", "t1c_missing_3ch_specialist", "fold_2", "best_et_tc.pt")


class TestC4Labels(unittest.TestCase):
    def test_nested_masks(self):
        target = torch.zeros(1, 3, 2, 2, 2)
        target[:, 1] = 1  # WT
        target[:, 0, 0] = 1  # TC
        target[:, 2, 0, 0] = 1  # ET
        labels, valid = exclusive_tissue_labels(target)
        self.assertTrue(valid.all())
        self.assertEqual(labels[0, 0, 0, 0].item(), 3)
        self.assertEqual(labels[0, 0, 1, 1].item(), 2)
        self.assertEqual(labels[0, 1, 1, 1].item(), 1)

    def test_empty_tumor(self):
        labels, valid = exclusive_tissue_labels(torch.zeros(2, 3, 4, 4, 4))
        self.assertTrue(valid.all())
        self.assertEqual(torch.count_nonzero(labels).item(), 0)

    def test_inconsistent_nesting_is_invalid(self):
        target = torch.zeros(1, 3, 2, 2, 2)
        target[:, 2, 0, 0, 0] = 1
        _labels, valid = exclusive_tissue_labels(target)
        self.assertFalse(valid[0, 0, 0, 0])


class TestC4Objectives(unittest.TestCase):
    def test_prototype_forward_backward_finite(self):
        module = MultiPrototypeLoss(8, classes=4, prototypes_per_class=2)
        embeddings = torch.randn(20, 8, requires_grad=True)
        labels = torch.arange(20) % 4
        loss, diversity, occupancy, assignments = module(embeddings, labels)
        (loss + 0.01 * diversity).backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertEqual(tuple(occupancy.shape), (4, 2))
        self.assertEqual(assignments.shape[0], 20)

    def test_supcon_batch_one_and_no_pairs(self):
        loss_fn = SampledSupConLoss()
        embeddings = torch.randn(1, 8, requires_grad=True)
        loss, stats = loss_fn(embeddings, torch.tensor([3]))
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(stats["valid_anchors"], 0)
        self.assertIsNotNone(embeddings.grad)

    def test_supcon_finite_backward(self):
        embeddings = torch.randn(12, 8, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        loss, stats = SampledSupConLoss()(embeddings, labels)
        loss.backward()
        self.assertGreater(stats["valid_anchors"], 0)
        self.assertTrue(torch.isfinite(embeddings.grad).all())

    def test_miner_unique_and_absent_classes(self):
        labels = torch.zeros(1, 3, 3, 3, dtype=torch.long)
        labels[:, 0] = 1
        valid = torch.ones_like(labels, dtype=torch.bool)
        result = OnlineHardMiner(20, 0.5, 0.5)(labels, valid)
        self.assertEqual(result.indices.unique().numel(), result.indices.numel())
        self.assertLessEqual(result.indices.numel(), 20)
        empty = OnlineHardMiner(20, 0.5, 0.5)(labels, torch.zeros_like(valid))
        self.assertEqual(empty.indices.numel(), 0)


class TestBalancedSupCon(unittest.TestCase):
    def test_equal_weight_to_classes_with_valid_anchors(self):
        torch.manual_seed(7)
        embeddings = torch.randn(8, 6, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 0, 0, 2, 2, 3])
        normalized = torch.nn.functional.normalize(embeddings, dim=1)
        similarity = normalized @ normalized.T / .1
        nonself = ~torch.eye(len(labels), dtype=torch.bool)
        target = (labels[:, None] == labels) & nonself
        log_prob = similarity - similarity.masked_fill(~nonself, -torch.inf).logsumexp(1, keepdim=True)
        anchor_loss = -log_prob.masked_fill(~target, 0).sum(1) / target.sum(1).clamp_min(1)
        balanced, stats = SampledSupConLoss(class_balanced_anchors=True)(embeddings, labels)
        expected = (anchor_loss[:5].mean() + anchor_loss[5:7].mean()) * .5
        self.assertTrue(torch.allclose(balanced, expected))
        self.assertEqual(stats["valid_anchors"], 7)
        balanced.backward()
        self.assertTrue(torch.isfinite(embeddings.grad).all())

    def test_et_core_focus_retains_budget_and_handles_absent_peer(self):
        labels = torch.zeros(1, 1, 1, 160, dtype=torch.long)
        labels[..., 80:120] = 2
        labels[..., 120:] = 3
        embeddings = torch.zeros(1, 2, 1, 1, 160)
        embeddings[:, 0] = 1
        miner = OnlineHardMiner(samples_per_crop=32, et_core_hard_fraction=1)
        result = miner(labels, torch.ones_like(labels, dtype=torch.bool), embeddings)
        self.assertEqual(result.indices.unique().numel(), 32)
        self.assertGreaterEqual(result.class_counts[2], 12)
        self.assertGreaterEqual(result.class_counts[3], 12)
        labels[labels == 3] = 0
        result = miner(labels, torch.ones_like(labels, dtype=torch.bool), embeddings)
        self.assertEqual(result.indices.unique().numel(), 32)
        self.assertEqual(result.class_counts[3], 0)

    def test_balanced_config_matches_control_protocol(self):
        config_dir = os.path.join(ROOT, "configs")
        balanced = load_experiment_config(os.path.join(config_dir, "c4_tumor_aware_crops_balanced_fold2.yaml"))
        control = load_experiment_config(os.path.join(config_dir, "c4_tumor_aware_crops_seg_only_fold2.yaml"))
        for field in ("crop_sampling", "training", "model", "finetune", "validation", "data"):
            self.assertEqual(balanced[field], control[field])


class TestC4Integration(unittest.TestCase):
    @staticmethod
    def _small_model():
        return C4SwinUNETR(
            img_size=(64, 64, 64), in_channels=3, out_channels=3,
            feature_size=12, use_checkpoint=False,
            contrastive={
                "feature_level": "48", "embedding_dim": 8,
                "prototypes": {"classes": 4, "prototypes_per_class": 2},
                "supcon": {"temperature": .1},
                "mining": {"samples_per_crop": 32, "random_fraction": .5, "hard_fraction": .5},
            },
        )

    def test_yaml(self):
        defaults = config_to_argparse_defaults(load_experiment_config(CONFIG))
        self.assertEqual(defaults["max_epochs"], 100)
        self.assertTrue(defaults["contrastive"]["enabled"])
        self.assertEqual(defaults["in_channels"], 3)
        self.assertEqual(defaults["finetune"]["checkpoint"], "./runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt")

    def test_normal_forward_is_unchanged_and_encoder_updates(self):
        torch.manual_seed(7)
        model = self._small_model().eval()
        inputs = torch.randn(1, 3, 64, 64, 64)
        with torch.no_grad():
            ordinary = model(inputs)
            auxiliary = model(inputs, return_c4=True)
        self.assertTrue(torch.equal(ordinary, auxiliary["logits"]))
        self.assertEqual(tuple(auxiliary["feature"].shape), (1, 12, 32, 32, 32))

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        outputs = model(inputs, return_c4=True)
        indices = torch.arange(32)
        labels = torch.arange(32) % 4
        proto_embeddings = gather_spatial(outputs["prototype_embedding"], indices)
        supcon_embeddings = gather_spatial(outputs["supcon_embedding"], indices)
        proto, diversity, _occupancy, assignments = model.prototype_loss(proto_embeddings, labels)
        supcon, _stats = model.supcon_loss(supcon_embeddings, labels, assignments)
        segmentation = outputs["logits"].square().mean()
        before = model.swinViT.patch_embed.proj.weight.detach().clone()
        (segmentation + .05 * proto + .05 * supcon + .001 * diversity).backward()
        self.assertTrue(torch.isfinite(model.swinViT.patch_embed.proj.weight.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.swinViT.patch_embed.proj.weight))

    def test_embedding_export_accepts_collated_monai_batch(self):
        model = self._small_model().train()
        batch = list_data_collate([{
            "image": MetaTensor(torch.ones(3, 64, 64, 64)),
            "label": MetaTensor(torch.zeros(3, 64, 64, 64)),
        }])
        self.assertTrue(batch["image"].is_batch)
        with tempfile.TemporaryDirectory() as directory:
            baseline = os.path.join(directory, "baseline.pt")
            torch.save({"state_dict": model.state_dict(), "fold": 2}, baseline)
            args = Namespace(
                logdir=directory, roi_x=64, roi_y=64, roi_z=64, fold=2,
                contrastive={"visualization": {"max_embeddings": 16}},
                finetune={"checkpoint": baseline},
            )
            export_embedding_snapshot(model, batch, args, epoch=4)
            for kind in ("prototype_space", "supcon_space", "segmentation"):
                self.assertTrue(os.path.isfile(os.path.join(
                    directory, "visualizations", kind, "epoch_0004.png"
                )))
        self.assertTrue(model.training)

    @unittest.skipUnless(os.path.isfile(CHECKPOINT), "specialist checkpoint unavailable")
    def test_real_checkpoint_load_and_inference_export(self):
        defaults = config_to_argparse_defaults(load_experiment_config(CONFIG))
        defaults["use_checkpoint"] = False
        model = build_model(Namespace(**defaults))
        self.assertIsInstance(model, C4SwinUNETR)
        checkpoint = load_model_weights(CHECKPOINT, model, fold=2, role="C4 test")
        self.assertEqual(checkpoint["epoch"], 279)
        self.assertEqual(model.swinViT.patch_embed.proj.in_channels, 3)
        self.assertEqual(model.c4_feature_channels, 48)
        with tempfile.TemporaryDirectory() as directory:
            path = export_inference_only_specialist(model, os.path.join(directory, "inference.pt"), fold=2)
            base_args = Namespace(**{**defaults, "contrastive": {"enabled": False}})
            base = build_model(base_args)
            load_model_weights(path, base, fold=2, role="exported specialist")
            self.assertEqual(set(base.state_dict()), set(torch.load(path, weights_only=False)["state_dict"]))


if __name__ == "__main__":
    unittest.main()
