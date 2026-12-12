import copy
import unittest
from pathlib import Path

import torch
from monai.transforms import Compose, RandFlipd, RandShiftIntensityd, SpatialPadd

from c4 import OnlineHardMiner, SampledSupConLoss, exclusive_tissue_labels
from utils.c4_support import C4ImageSupportd, SUPPORT_KEY, feature_support, plain
from utils.config import load_experiment_config, validate_experiment_config


ROOT = Path(__file__).resolve().parents[1]


class C4SupportTests(unittest.TestCase):
    def test_padding_and_flip_align_masks_with_images_and_labels(self):
        image = torch.zeros(3, 8, 8, 8)
        image[0, 0, 0, 0] = 4
        image[2, 6, 6, 6] = 8
        keys = ("image", "label", SUPPORT_KEY)
        pipeline = Compose([
            C4ImageSupportd(),
            SpatialPadd(keys, (12, 12, 12)),
            RandFlipd(keys, prob=1, spatial_axis=0),
        ])
        before = pipeline({"image": image, "label": image.ne(0).any(0, keepdim=True)})
        after = RandShiftIntensityd("image", offsets=(.2, .2), prob=1)(before)
        mask = plain(after[SUPPORT_KEY])
        self.assertTrue(torch.equal(before[SUPPORT_KEY], after[SUPPORT_KEY]))
        self.assertTrue(torch.equal(mask[2].bool(), plain(after["label"])[0]))
        self.assertTrue(torch.equal(mask[2].bool(), plain(before["image"]).ne(0).any(0)))
        self.assertTrue((plain(after["image"]) != 0).all())
        self.assertFalse(mask[1, 0].any())
        self.assertTrue(mask[0, 5, 5, 5])  # Interior zero remains eligible.
        self.assertFalse(mask[2, 5, 5, 5])
        self.assertFalse(mask[0, 0, 0, 0])

    def test_feature_grid_matches_nearest_labels_and_intersection(self):
        image = torch.zeros(3, 96, 96, 96)
        image[0, 2, 2, 2] = 1
        image[2, 90, 90, 90] = 1
        mask = C4ImageSupportd()({"image": image})[SUPPORT_KEY]
        mask[1, 20, 20, 20] = 0  # Simulate known invalid spatial support.
        support, fov, signal = feature_support(mask[None], (48, 48, 48), "cpu")
        self.assertTrue(torch.equal(support[0], (mask[0].bool() & mask[1].bool())[::2, ::2, ::2]))
        self.assertFalse(fov[0, 10, 10, 10])
        self.assertFalse(support[0, 10, 10, 10])
        self.assertTrue(support[0, 20, 20, 20] and not signal[0, 20, 20, 20])
        target = torch.zeros(1, 3, 96, 96, 96)
        target[:, :, 40, 40, 40] = 1  # A mixed boundary cell fails the tissue filter.
        labels, eligible = exclusive_tissue_labels(target, (48, 48, 48), exclude_ambiguous_boundaries=True)
        self.assertEqual(int(labels[0, 20, 20, 20]), 3)
        self.assertFalse(eligible[0, 20, 20, 20])
        mined = OnlineHardMiner(fair_random_allocation=True)(labels, eligible & support)
        self.assertTrue(support.flatten()[mined.indices].all())
        self.assertTrue(eligible.flatten()[mined.indices].all())
        self.assertEqual(mined.indices.unique().numel(), mined.indices.numel())
        self.assertLessEqual(mined.indices.numel(), 1024)

    def test_fair_quotas_and_tiny_batches(self):
        self.assertEqual(OnlineHardMiner.random_quotas([900, 0, 1, 900], 7), [3, 0, 1, 3])
        tiny = torch.arange(4).reshape(1, 1, 1, 4)
        miner = OnlineHardMiner(samples_per_crop=1, fair_random_allocation=True)
        selected = miner(tiny, torch.ones_like(tiny, dtype=torch.bool))
        self.assertEqual(len(selected.indices), 1)

    def test_details_do_not_change_supcon_loss(self):
        criterion = SampledSupConLoss(class_balanced_anchors=True)
        embeddings = torch.randn(4, 8, requires_grad=True)
        labels = torch.tensor([2, 2, 3, 3])
        loss, stats = criterion(embeddings, labels, return_details=True)
        self.assertTrue(torch.equal(loss, criterion(embeddings, labels)[0]))
        self.assertEqual(stats["details"]["et_core_negative_pairs"], 8)
        zero, stats = criterion(embeddings, torch.zeros_like(labels), return_details=True)
        self.assertEqual(float(zero), 0)
        self.assertFalse(torch.autograd.grad(zero, embeddings)[0].any())
        self.assertEqual(stats["details"]["et_core_negative_pairs"], 0)
        self.assertIsNone(stats["details"]["hardest_negative_cosine_p99"])

    def test_matched_configs_and_legacy_validation(self):
        configs = ROOT / "configs"
        corrected = load_experiment_config(configs / "c4_tumor_aware_crops_balanced_corrected_fold2.yaml")
        control = load_experiment_config(configs / "c4_tumor_aware_crops_seg_only_corrected_fold2.yaml")
        legacy = load_experiment_config(configs / "c4_tumor_aware_crops_fold2.yaml")
        for key in ("data", "training", "model", "finetune", "specialist", "crop_sampling", "validation", "checkpoint"):
            self.assertEqual(corrected[key], control[key])
        self.assertNotEqual(corrected["output"], control["output"])
        self.assertIs(legacy["contrastive"]["prototypes"]["occupancy_regularization"], True)
        bad = copy.deepcopy(corrected)
        bad["contrastive"]["prototypes"]["occupancy_regularization"] = True
        with self.assertRaisesRegex(ValueError, "no occupancy penalty"):
            validate_experiment_config(bad)
