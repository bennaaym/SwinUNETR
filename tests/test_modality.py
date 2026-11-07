import unittest

import torch

from utils.config import config_to_argparse_defaults, load_experiment_config, validate_experiment_config
from utils.modality import apply_fixed_modality_mask, apply_random_modality_mask


class ModalityMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_experiment_config("configs/b1_modality_dropout_fold2.yaml")["missing_modality"]

    def test_fixed_mask_is_exact_and_does_not_mutate_input(self):
        images = torch.randn(2, 4, 3, 3, 3)
        original = images.clone()
        masked = apply_fixed_modality_mask(images, [1, 0, 1, 1])
        self.assertTrue(torch.equal(images, original))
        self.assertEqual(torch.count_nonzero(masked[:, 1]).item(), 0)
        self.assertTrue(torch.equal(masked[:, 0], images[:, 0]))

    def test_all_mask_is_numerically_unchanged(self):
        images = torch.randn(2, 4, 2, 2, 2)
        self.assertTrue(torch.equal(apply_fixed_modality_mask(images, [1, 1, 1, 1]), images))

    def test_disabled_random_mask_returns_unchanged_tensor(self):
        images = torch.randn(2, 4, 2, 2, 2)
        result, counts = apply_random_modality_mask(images, {"enabled": False})
        self.assertIs(result, images)
        self.assertFalse(counts)

    def test_random_mask_can_return_the_exact_per_sample_mask_for_b2(self):
        images = torch.ones(8, 4, 1, 1, 1)
        masked, _, sample_masks = apply_random_modality_mask(images, self.config, return_mask=True)
        self.assertEqual(sample_masks.shape, torch.Size([8, 4]))
        self.assertTrue(torch.equal(masked.view(8, 4), sample_masks))

    def test_random_mask_probabilities_and_per_sample_masks(self):
        torch.manual_seed(12345)
        images = torch.ones(20000, 4, 1, 1, 1)
        masked, counts = apply_random_modality_mask(images, self.config)
        expected = {"all": 0.5, "no_t1n": 0.125, "no_t1c": 0.125, "no_t2w": 0.125, "no_t2f": 0.125}
        for name, probability in expected.items():
            self.assertAlmostEqual(counts[name] / len(images), probability, delta=0.015)
        self.assertGreater(torch.unique(masked.view(len(images), 4), dim=0).shape[0], 1)
        self.assertTrue(torch.all((masked == 0) | (masked == 1)))

    def test_invalid_probabilities_are_rejected_without_renormalizing(self):
        config = {
            "missing_modality": {
                **self.config,
                "training_masks": [dict(mask) for mask in self.config["training_masks"]],
            }
        }
        config["missing_modality"]["training_masks"][0]["probability"] = 0.4
        with self.assertRaisesRegex(ValueError, "must sum to 1.0"):
            validate_experiment_config(config)

    def test_invalid_channel_order_is_rejected(self):
        config = {"missing_modality": {**self.config, "channel_order": ["t2f", "t2w", "t1c", "t1n"]}}
        with self.assertRaisesRegex(ValueError, "channel_order"):
            validate_experiment_config(config)

    def test_b1_validation_schedule_is_configured_for_all_then_five(self):
        config = load_experiment_config("configs/b1_modality_dropout_fold2.yaml")
        defaults = config_to_argparse_defaults(config)
        self.assertEqual(defaults["training_validation_mask"], "all")
        self.assertTrue(defaults["evaluate_modality_masks_after_training"])
        self.assertEqual(
            list(defaults["validation_modality_masks"]),
            ["all", "no_t1n", "no_t1c", "no_t2w", "no_t2f"],
        )
        self.assertEqual(defaults["selection_condition"], "all")
        self.assertEqual(defaults["warmup_epochs"], 50)


if __name__ == "__main__":
    unittest.main()
