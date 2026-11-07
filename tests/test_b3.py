import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from models import (
    AdaptiveExpertSwinUNETR,
    ExpertFusionPatchEmbed,
    ModalitySpecificPatchEmbed,
    build_model,
)
from utils.checkpoint import atomic_save_checkpoint, build_training_checkpoint, load_training_checkpoint
from utils.config import config_to_argparse_defaults, load_experiment_config


CONFIGS = {
    "uniform": "configs/b3_moe_uniform_fold2.yaml",
    "learned": "configs/b3_moe_learned_fold2.yaml",
}


def _patch_embed(mode="learned", num_experts=4):
    return ExpertFusionPatchEmbed(
        patch_size=(2, 2, 2),
        feature_size=48,
        num_modalities=4,
        spatial_dims=3,
        norm_layer=None,
        num_experts=num_experts,
        fusion_mode=mode,
        gate_hidden_dim=16,
    )


def _model_args(config_path):
    defaults = config_to_argparse_defaults(load_experiment_config(config_path))
    return SimpleNamespace(**defaults)


class B3FusionTests(unittest.TestCase):
    def test_b3_configs_construct_both_modes_through_shared_factory(self):
        for mode, path in CONFIGS.items():
            model = build_model(_model_args(path))
            self.assertIsInstance(model, AdaptiveExpertSwinUNETR)
            self.assertEqual(model.swinViT.patch_embed.fusion_mode, mode)
            self.assertEqual(model.swinViT.patch_embed.num_experts, 4)
            del model

    def test_b3_reuses_exact_b2_embeddings_and_feature_masking(self):
        torch.manual_seed(7)
        b2 = ModalitySpecificPatchEmbed((2, 2, 2), 48)
        b3 = _patch_embed()
        b3.embeddings.load_state_dict(b2.embeddings.state_dict())
        mask = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 0]])
        inputs = torch.randn(2, 4, 9, 11, 13)
        b2.set_modality_mask(mask)
        b3.set_modality_mask(mask)

        expected = b2(inputs)
        actual = ModalitySpecificPatchEmbed.forward(b3, inputs)

        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.shape, torch.Size([2, 48, 5, 6, 7]))
        self.assertEqual(torch.count_nonzero(actual[0, 12:24]).item(), 0)
        self.assertEqual(torch.count_nonzero(actual[1, 36:48]).item(), 0)

    def test_experts_preserve_shape_and_num_experts_is_configurable(self):
        patch_embed = _patch_embed(mode="uniform", num_experts=3)
        inputs = torch.randn(2, 4, 8, 10, 12)
        b2_features = ModalitySpecificPatchEmbed.forward(patch_embed, inputs)
        outputs = [expert(b2_features) for expert in patch_embed.experts]
        self.assertEqual(len(outputs), 3)
        self.assertTrue(all(output.shape == b2_features.shape for output in outputs))
        for expert in patch_embed.experts:
            first_conv, norm, activation, second_conv = expert.block
            self.assertEqual(first_conv.kernel_size, (3, 3, 3))
            self.assertEqual(first_conv.stride, (1, 1, 1))
            self.assertEqual(first_conv.padding, (1, 1, 1))
            self.assertIsNone(first_conv.bias)
            self.assertIsInstance(norm, torch.nn.InstanceNorm3d)
            self.assertTrue(norm.affine)
            self.assertIsInstance(activation, torch.nn.GELU)
            self.assertEqual(second_conv.kernel_size, (3, 3, 3))
            self.assertEqual(second_conv.stride, (1, 1, 1))
            self.assertEqual(second_conv.padding, (1, 1, 1))
            self.assertIsNone(second_conv.bias)
        self.assertEqual(patch_embed(inputs).shape, b2_features.shape)

    def test_expert_residual_addition_is_exact(self):
        expert = _patch_embed(mode="uniform", num_experts=1).experts[0]
        inputs = torch.randn(2, 48, 4, 5, 6)
        with torch.no_grad():
            expert.block[-1].weight.zero_()
        self.assertTrue(torch.equal(expert(inputs), inputs))

    def test_uniform_weights_and_broadcasting_for_batch_greater_than_one(self):
        patch_embed = _patch_embed(mode="uniform")
        inputs = torch.randn(2, 4, 8, 8, 8)
        weights = patch_embed.fusion_weights(inputs)
        self.assertEqual(weights.shape, torch.Size([2, 4]))
        self.assertTrue(torch.equal(weights, torch.full_like(weights, 0.25)))
        self.assertTrue(torch.equal(weights.sum(dim=1), torch.ones(2)))
        self.assertIsNone(patch_embed.gate)
        self.assertEqual(patch_embed(inputs).shape, torch.Size([2, 48, 4, 4, 4]))

    def test_learned_gate_shape_mask_conditioning_and_broadcasting(self):
        patch_embed = _patch_embed(mode="learned")
        first, last = patch_embed.gate[0], patch_embed.gate[2]
        with torch.no_grad():
            first.weight.zero_()
            first.bias.zero_()
            first.weight[:4, :4].copy_(torch.eye(4))
            last.weight.zero_()
            last.bias.zero_()
            last.weight[:, :4].copy_(torch.eye(4))

        inputs = torch.randn(2, 4, 8, 8, 8)
        patch_embed.set_modality_mask(torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]]))
        weights = patch_embed.fusion_weights(inputs)
        self.assertEqual(weights.shape, torch.Size([2, 4]))
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(2)))
        self.assertFalse(torch.equal(weights[0], weights[1]))
        self.assertEqual(patch_embed(inputs).shape, torch.Size([2, 48, 4, 4, 4]))

        patch_embed.set_modality_mask(torch.tensor([1, 0, 1, 1]))
        single_weights = patch_embed.fusion_weights(inputs[:1])
        self.assertEqual(single_weights.shape, torch.Size([1, 4]))
        self.assertEqual(patch_embed(inputs[:1]).shape, torch.Size([1, 48, 4, 4, 4]))

    def test_invalid_fusion_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fusion_mode"):
            _patch_embed(mode="unsupported")

    def test_existing_checkpoint_code_round_trips_both_b3_modes(self):
        for mode in CONFIGS:
            model = _patch_embed(mode=mode)
            args = SimpleNamespace(
                distributed=False,
                amp=False,
                fold=2,
                experiment_name=f"b3_{mode}_checkpoint_test",
                max_epochs=2,
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
            checkpoint = build_training_checkpoint(
                model, optimizer, scheduler, None, epoch=0, best_metric=0.2, best_epoch=0, args=args
            )
            keys = checkpoint["model_state_dict"]
            self.assertTrue(any(key.startswith("embeddings.") for key in keys))
            self.assertTrue(any(key.startswith("experts.") for key in keys))
            self.assertEqual(any(key.startswith("gate.") for key in keys), mode == "learned")

            restored = _patch_embed(mode=mode)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
            restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer, T_max=2)
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "checkpoint_latest.pt")
                atomic_save_checkpoint(checkpoint, path)
                state = load_training_checkpoint(
                    path, restored, restored_optimizer, restored_scheduler, None, args
                )
            self.assertEqual(state["start_epoch"], 1)
            for saved, loaded in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(saved, loaded))


if __name__ == "__main__":
    unittest.main()
