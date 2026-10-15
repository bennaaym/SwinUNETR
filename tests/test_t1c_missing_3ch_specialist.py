import os
import unittest
from argparse import Namespace
from copy import deepcopy

import numpy as np
import torch
from models import build_model
from trainer import (
    _assert_specialist_output,
    _assert_specialist_tensor,
    _metrics_record,
    _primary_checkpoint_filename,
    _selected_validation_mean,
)
from utils.config import config_to_argparse_defaults, load_experiment_config, validate_experiment_config
from utils.data_utils import _brats_label_transform, datafold_read, select_input_modalities


ROOT = os.path.dirname(os.path.dirname(__file__))
CONFIG = os.path.join(ROOT, "configs", "t1c_missing_3ch_specialist_fold2.yaml")


class TestT1cMissingThreeChannelSpecialist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_experiment_config(CONFIG)

    def test_config_is_controlled_three_channel_scratch_experiment(self):
        defaults = config_to_argparse_defaults(self.config)
        self.assertEqual(defaults["in_channels"], 3)
        self.assertEqual(defaults["out_channels"], 3)
        self.assertEqual(defaults["specialist"]["input_modalities"], ["t1n", "t2w", "t2f"])
        self.assertTrue(defaults["specialist"]["initialize_from_scratch"])
        self.assertFalse(defaults["missing_modality"]["enabled"])
        self.assertEqual(defaults["selection_metric"], "et_tc_mean")
        self.assertEqual(_primary_checkpoint_filename(Namespace(specialist=defaults["specialist"])), "best_et_tc.pt")
        for section in (
            "finetune",
            "knowledge_distillation",
            "feature_kd",
            "feature_compensation",
            "multi_scale_compensation",
            "cross_scale_compensation",
            "b6",
        ):
            self.assertFalse(defaults.get(section, {"enabled": False}).get("enabled", False))

    def test_model_has_three_input_and_output_channels(self):
        args = Namespace(**config_to_argparse_defaults(self.config))
        model = build_model(args)
        self.assertEqual(model.swinViT.patch_embed.proj.in_channels, 3)
        self.assertEqual(model.out.conv.conv.out_channels, 3)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 62_190_213)

    def test_t1c_path_is_physically_removed_and_order_is_preserved(self):
        sample = {
            "image": [
                "/case/case-t1n.nii.gz",
                "/case/case-t1c.nii.gz",
                "/case/case-t2w.nii.gz",
                "/case/case-t2f.nii.gz",
            ],
            "label": "/case/case-seg.nii.gz",
        }
        selected = select_input_modalities([sample], ["t1n", "t2w", "t2f"])
        self.assertEqual(
            selected[0]["image"],
            [sample["image"][0], sample["image"][2], sample["image"][3]],
        )
        self.assertNotIn(sample["image"][1], selected[0]["image"])
        self.assertEqual(len(sample["image"]), 4)

    def test_runtime_tensor_and_output_metric_assertions(self):
        args = Namespace(specialist={"enabled": True, "input_modalities": ["t1n", "t2w", "t2f"]})
        _assert_specialist_tensor(torch.zeros(1, 3, 4, 4, 4), args)
        with self.assertRaisesRegex(RuntimeError, "expects"):
            _assert_specialist_tensor(torch.zeros(1, 4, 4, 4, 4), args)
        _assert_specialist_output(torch.zeros(1, 3, 4, 4, 4), args)
        with self.assertRaisesRegex(RuntimeError, "segmentation outputs"):
            _assert_specialist_output(torch.zeros(1, 4, 4, 4, 4), args)
        results = {"all": np.asarray([0.4, 0.8, 0.6])}  # repository order: TC, WT, ET
        score, improved = _selected_validation_mean(results, "all", 0.49, "et_tc_mean")
        self.assertAlmostEqual(score, 0.5)
        self.assertTrue(improved)
        record = _metrics_record(9, results, include_selection_score=True)
        self.assertEqual(record["all"]["ET"], 0.6)
        self.assertEqual(record["all"]["TC"], 0.4)
        self.assertEqual(record["all"]["WT"], 0.8)
        self.assertAlmostEqual(record["all"]["mean"], 0.6)
        self.assertAlmostEqual(record["selection_score"], 0.5)

    def test_brats2024_target_mapping_excludes_resection_cavity(self):
        label = torch.tensor([[[1, 2, 3, 4]]])
        mapped = _brats_label_transform("brats2024")({"label": label})["label"]
        self.assertEqual(mapped.shape[0], 3)
        self.assertEqual(mapped[:, 0, 0, 3].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(mapped[:, 0, 0, 0].tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(mapped[:, 0, 0, 1].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(mapped[:, 0, 0, 2].tolist(), [1.0, 1.0, 1.0])

    def test_fold_two_is_validation_only_with_no_patient_overlap(self):
        train, validation = datafold_read(
            os.path.join(ROOT, "jsons", "brats2024_folds.json"), basedir="", fold=2
        )
        self.assertEqual(sorted({item["fold"] for item in train}), [0, 1, 3, 4])
        self.assertEqual({item["fold"] for item in validation}, {2})
        self.assertFalse({item["patient"] for item in train} & {item["patient"] for item in validation})

    def test_validator_rejects_forbidden_or_changed_controls(self):
        cases = [
            (("model", "in_channels"), 4),
            (("missing_modality", "enabled"), True),
            (("checkpoint", "selection_metric"), "mean_dice"),
            (("specialist", "input_modalities"), ["t1n", "t2f", "t2w"]),
        ]
        for path, value in cases:
            with self.subTest(path=path):
                config = deepcopy(self.config)
                config[path[0]][path[1]] = value
                with self.assertRaises(ValueError):
                    validate_experiment_config(config)


if __name__ == "__main__":
    unittest.main()
