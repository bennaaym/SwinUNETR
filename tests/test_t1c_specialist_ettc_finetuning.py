import os
import unittest
from argparse import Namespace
from copy import deepcopy

import numpy as np
import torch

from models import LesionPresenceSwinUNETR, build_model
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config, validate_experiment_config
from utils.data_utils import RandETTCAwareCropd, _brats_label_transform


ROOT = os.path.dirname(os.path.dirname(__file__))
S1_CONFIG = os.path.join(ROOT, "configs", "t1c_specialist_ettc_sampling_fold2.yaml")
S2_CONFIG = os.path.join(ROOT, "configs", "t1c_specialist_ettc_sampling_presence_fold2.yaml")


class TestETTCAwareSpecialistFineTuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1 = load_experiment_config(S1_CONFIG)
        cls.s2 = load_experiment_config(S2_CONFIG)

    def test_controlled_ablation_configs(self):
        s1 = config_to_argparse_defaults(self.s1)
        s2 = config_to_argparse_defaults(self.s2)
        common = (
            "fold", "seed", "in_channels", "out_channels", "roi_x", "roi_y", "roi_z",
            "max_epochs", "batch_size", "workers", "optim_name", "optim_lr", "reg_weight",
            "lrschedule", "warmup_epochs", "squared_dice", "val_every", "sw_batch_size",
            "infer_overlap", "selection_condition", "selection_metric", "crop_sampling",
            "finetune", "missing_modality",
        )
        for key in common:
            self.assertEqual(s1[key], s2[key], key)
        self.assertEqual(s1["finetune"]["required_epoch"], 279)
        self.assertEqual(s1["optim_lr"], 2e-5)
        self.assertFalse(s1["lesion_presence"]["enabled"])
        self.assertTrue(s2["lesion_presence"]["enabled"])
        self.assertEqual(s2["lesion_presence"]["loss_weight"], 0.1)

    def test_raw_label_center_categories_and_conversion(self):
        raw = torch.zeros(1, 12, 12, 12)
        raw[0, 2, 2, 2] = 3
        raw[0, 6, 6, 6] = 1
        image = torch.arange(3 * 12**3).reshape(3, 12, 12, 12)
        expected_labels = {"et": 3, "tc_non_et": 1, "background": 0}
        for category in RandETTCAwareCropd.categories:
            ratios = {name: float(name == category) for name in RandETTCAwareCropd.categories}
            transform = RandETTCAwareCropd(
                keys=["image", "label"], label_key="label", spatial_size=(8, 8, 8), ratios=ratios
            )
            cropped = transform({"image": image, "label": raw})
            self.assertEqual(cropped["crop_requested_category"], category)
            self.assertEqual(cropped["crop_category"], category)
            self.assertFalse(cropped["crop_fallback"])
            self.assertEqual(cropped["crop_fallback_transition"], "none")
            self.assertTrue(cropped["crop_center_sanity_ok"])
            self.assertEqual(cropped["crop_center_raw_label"], expected_labels[category])
            self.assertEqual(tuple(cropped["image"].shape), (3, 8, 8, 8))
            mapped = _brats_label_transform("brats2024")(cropped)["label"]
            self.assertEqual(tuple(mapped.shape), (3, 8, 8, 8))

    def test_absent_tc_non_et_prefers_et_fallback(self):
        raw = np.zeros((1, 8, 8, 8), dtype=np.int16)
        raw[0, 4, 4, 4] = 3
        transform = RandETTCAwareCropd(
            keys=["image", "label"],
            label_key="label",
            spatial_size=(8, 8, 8),
            ratios={"et": 0.0, "tc_non_et": 1.0, "background": 0.0},
        )
        cropped = transform({"image": np.zeros((3, 8, 8, 8)), "label": raw})
        self.assertEqual(cropped["crop_requested_category"], "tc_non_et")
        self.assertEqual(cropped["crop_category"], "et")
        self.assertTrue(cropped["crop_fallback"])
        self.assertEqual(cropped["crop_fallback_transition"], "tc_non_et_to_et")
        self.assertEqual(cropped["crop_center_raw_label"], 3)

    def test_tumor_first_fallback_chain(self):
        cases = (
            ("et", {1}, "tc_non_et", "et_to_tc_non_et", 1),
            ("et", set(), "background", "et_to_background", 0),
            ("tc_non_et", {3}, "et", "tc_non_et_to_et", 3),
            ("tc_non_et", set(), "background", "tc_non_et_to_background", 0),
        )
        for requested, present_labels, actual, transition, center_label in cases:
            with self.subTest(requested=requested, present_labels=present_labels):
                raw = np.zeros((1, 8, 8, 8), dtype=np.int16)
                for offset, label in enumerate(sorted(present_labels), start=2):
                    raw[0, offset, offset, offset] = label
                transform = RandETTCAwareCropd(
                    keys=["image", "label"],
                    label_key="label",
                    spatial_size=(8, 8, 8),
                    ratios={
                        name: float(name == requested)
                        for name in RandETTCAwareCropd.categories
                    },
                )
                cropped = transform({"image": np.zeros((3, 8, 8, 8)), "label": raw})
                self.assertEqual(cropped["crop_requested_category"], requested)
                self.assertEqual(cropped["crop_category"], actual)
                self.assertEqual(cropped["crop_fallback_transition"], transition)
                self.assertEqual(cropped["crop_center_raw_label"], center_label)
                self.assertTrue(cropped["crop_center_sanity_ok"])

    def test_presence_head_uses_inferred_deep_width_and_backbone_checkpoint(self):
        args = Namespace(**config_to_argparse_defaults(self.s2))
        model = build_model(args)
        self.assertIsInstance(model, LesionPresenceSwinUNETR)
        self.assertEqual(model.presence_feature_channels, 768)
        self.assertEqual(model.presence_head(torch.zeros(2, 768, 3, 3, 3)).shape, (2, 2))
        checkpoint = load_model_weights(args.finetune["checkpoint"], model, fold=2, role="test S2")
        self.assertEqual(checkpoint["epoch"], 279)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_validator_rejects_ablation_drift(self):
        cases = [
            (("training", "optim_lr"), 1e-4),
            (("crop_sampling", "et_ratio"), 0.4),
            (("finetune", "required_epoch"), 278),
            (("specialist", "lesion_presence"), True),
        ]
        for path, value in cases:
            with self.subTest(path=path):
                config = deepcopy(self.s1)
                config[path[0]][path[1]] = value
                with self.assertRaises(ValueError):
                    validate_experiment_config(config)


if __name__ == "__main__":
    unittest.main()
