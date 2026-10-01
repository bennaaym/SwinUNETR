import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from monai.networks.blocks import PatchEmbed

from models import ModalitySpecificSwinUNETR, build_model
from utils.checkpoint import atomic_save_checkpoint, build_training_checkpoint, load_training_checkpoint
from utils.config import config_to_argparse_defaults, load_experiment_config


def _model_args(architecture):
    return SimpleNamespace(
        architecture=architecture,
        roi_x=96,
        roi_y=96,
        roi_z=96,
        in_channels=4,
        out_channels=3,
        feature_size=48,
        use_checkpoint=True,
    )


class B2ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(_model_args("swinunetr_b2"))
        cls.patch_embed = cls.model.swinViT.patch_embed

    def tearDown(self):
        self.patch_embed.set_modality_mask(None)

    def test_existing_architecture_still_builds_stock_swinunetr(self):
        model = build_model(_model_args("swinunetr"))
        self.assertEqual(type(model).__name__, "SwinUNETR")
        self.assertNotIsInstance(model, ModalitySpecificSwinUNETR)
        self.assertEqual(model.swinViT.patch_embed.proj.in_channels, 4)
        self.assertEqual(model.swinViT.patch_embed.proj.out_channels, 48)

    def test_b2_config_builds_four_matching_patch_embeddings(self):
        config = load_experiment_config("configs/b2_modality_specific_encoder_and_fixed_fusion_fold2.yaml")
        defaults = config_to_argparse_defaults(config)
        self.assertEqual(defaults["architecture"], "swinunetr_b2")
        self.assertEqual(len(self.patch_embed.embeddings), 4)
        for branch in self.patch_embed.embeddings:
            self.assertEqual(branch.proj.in_channels, 1)
            self.assertEqual(branch.proj.out_channels, 12)
            self.assertEqual(branch.proj.kernel_size, (2, 2, 2))
            self.assertEqual(branch.proj.stride, (2, 2, 2))
            self.assertEqual(branch.proj.padding, (0, 0, 0))
            self.assertIsNone(branch.norm)

    def test_embedding_shapes_and_per_sample_feature_masks(self):
        inputs = torch.randn(2, 4, 17, 19, 21)
        received_shapes = []
        hooks = [
            branch.register_forward_pre_hook(lambda _, args: received_shapes.append(args[0].shape))
            for branch in self.patch_embed.embeddings
        ]
        original = PatchEmbed(patch_size=(2, 2, 2), in_chans=4, embed_dim=48, norm_layer=None, spatial_dims=3)
        original_shape = original(inputs).shape
        branch_shapes = [
            branch(inputs[:, index : index + 1]).shape
            for index, branch in enumerate(self.patch_embed.embeddings)
        ]
        received_shapes.clear()
        self.assertEqual(branch_shapes, [torch.Size([2, 12, 9, 10, 11])] * 4)

        self.patch_embed.set_modality_mask(torch.tensor([[1, 0, 1, 1], [1, 1, 1, 0]]))
        fused = self.patch_embed(inputs)
        for hook in hooks:
            hook.remove()
        self.assertEqual(received_shapes, [torch.Size([2, 1, 17, 19, 21])] * 4)
        self.assertEqual(fused.shape, original_shape)
        self.assertEqual(torch.count_nonzero(fused[0, 12:24]).item(), 0)
        self.assertEqual(torch.count_nonzero(fused[1, 36:48]).item(), 0)

    def test_all_ones_mask_matches_unmasked_embedding(self):
        inputs = torch.randn(1, 4, 16, 18, 20)
        self.patch_embed.set_modality_mask(torch.ones(1, 4))
        with_mask = self.patch_embed(inputs)
        self.patch_embed.set_modality_mask(None)
        without_mask = self.patch_embed(inputs)
        self.assertTrue(torch.equal(with_mask, without_mask))

    def test_b2_checkpoint_round_trip(self):
        args = SimpleNamespace(
            distributed=False,
            amp=False,
            fold=2,
            experiment_name="b2_checkpoint_test",
            max_epochs=2,
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        checkpoint = build_training_checkpoint(
            self.model, optimizer, scheduler, None, epoch=0, best_metric=0.2, best_epoch=0, args=args
        )
        restored = build_model(_model_args("swinunetr_b2"))
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
        restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer, T_max=2)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint_latest.pt")
            atomic_save_checkpoint(checkpoint, path)
            state = load_training_checkpoint(
                path, restored, restored_optimizer, restored_scheduler, None, args
            )
        self.assertEqual(state["start_epoch"], 1)
        for saved, loaded in zip(self.model.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(saved, loaded))


if __name__ == "__main__":
    unittest.main()
