import os
import unittest
from argparse import Namespace

import torch
import numpy as np

from trainer import _assert_specialist_tensor, _primary_checkpoint_filename, _selected_validation_mean
from utils.config import config_to_argparse_defaults, load_experiment_config
from utils.data_utils import select_input_modalities


ROOT = os.path.dirname(os.path.dirname(__file__))
SOURCE_MODALITIES = ["t1n", "t1c", "t2w", "t2f"]
EXPECTED = {
    "t1n": (["t1c", "t2w", "t2f"], "mean_dice", "best_mean_dice.pt", 0.6),
    "t2w": (["t1n", "t1c", "t2f"], "mean_dice", "best_mean_dice.pt", 0.6),
    "t2f": (["t1n", "t1c", "t2w"], "wt_dice", "best_wt.pt", 0.8),
}


class TestMissingModalityThreeChannelSpecialists(unittest.TestCase):
    def test_configs_and_physical_channel_selection(self):
        sample = {
            "image": [f"/case/case-{name}.nii.gz" for name in SOURCE_MODALITIES],
            "label": "/case/case-seg.nii.gz",
        }
        metrics = {"all": np.asarray([0.4, 0.8, 0.6])}  # TC, WT, ET
        for excluded, (expected, selection_metric, filename, expected_score) in EXPECTED.items():
            with self.subTest(excluded=excluded):
                path = os.path.join(ROOT, "configs", f"{excluded}_missing_3ch_specialist_fold2.yaml")
                defaults = config_to_argparse_defaults(load_experiment_config(path))
                specialist = defaults["specialist"]
                self.assertEqual(specialist["excluded_modality"], excluded)
                self.assertEqual(specialist["input_modalities"], expected)
                self.assertTrue(specialist["initialize_from_scratch"])
                self.assertFalse(specialist["ettc_aware_sampling"])
                self.assertFalse(defaults["crop_sampling"]["enabled"])
                self.assertFalse(defaults["lesion_presence"]["enabled"])
                self.assertEqual(defaults["selection_metric"], selection_metric)
                self.assertEqual(
                    _primary_checkpoint_filename(
                        Namespace(specialist=specialist, selection_metric=selection_metric)
                    ),
                    filename,
                )
                score, improved = _selected_validation_mean(
                    metrics, "all", -float("inf"), selection_metric
                )
                self.assertAlmostEqual(score, expected_score)
                self.assertTrue(improved)
                selected = select_input_modalities([sample], expected)[0]["image"]
                self.assertEqual(selected, [sample["image"][SOURCE_MODALITIES.index(name)] for name in expected])
                self.assertFalse(any(f"-{excluded}.nii.gz" in value for value in selected))
                _assert_specialist_tensor(
                    torch.zeros(1, 3, 4, 4, 4), Namespace(specialist=specialist)
                )


if __name__ == "__main__":
    unittest.main()
