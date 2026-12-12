import csv
import json
import tempfile
import unittest
import warnings
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.transforms import Compose, RandFlipd
from tensorboardX import SummaryWriter

from utils.config import (
    CROP_DIAGNOSTIC_DEFAULTS, CROP_TISSUES, config_to_argparse_defaults,
    load_experiment_config, validate_experiment_config,
)
from utils.crop_diagnostics import CropDiagnostics, crop_content
from utils.data_utils import RandETTCAwareCropd, RandTumorAwareCropd, _brats_label_transform, get_loader


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "c4_tumor_aware_crops_fold2.yaml"


def sampler_for(category, fallback=None):
    return RandTumorAwareCropd(
        ("label",), "label", (96, 96, 96),
        {tissue: float(tissue == category) for tissue in CROP_TISSUES}, fallback,
    )


class CropSamplingTests(unittest.TestCase):
    def test_config_and_matched_control(self):
        config = load_experiment_config(CONFIG)
        control = load_experiment_config(ROOT / "configs" / "c4_tumor_aware_crops_seg_only_fold2.yaml")
        for key in ("crop_sampling", "diagnostics", "data", "training", "model", "finetune", "validation"):
            self.assertEqual(config[key], control[key])
        self.assertNotEqual(config["output"], control["output"])
        self.assertFalse(control["contrastive"]["enabled"])
        config["crop_sampling"]["probabilities"]["et"] = .50
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            validate_experiment_config(config)

    def test_each_class_and_crop_edges(self):
        label = np.zeros((104, 104, 104), dtype=np.uint8)
        label[0, 0, 0] = 3
        label[-1, -1, -1] = 1
        label[103, 0, 103] = 2
        label[0, 103, 103] = 4  # Resection cavity is outside WT in BraTS 2024.
        for tissue, raw_label in zip(CROP_TISSUES, (3, 1, 2, 0)):
            with self.subTest(tissue=tissue):
                result = sampler_for(tissue)({"label": label})
                self.assertEqual(result["crop_category"], tissue)
                self.assertEqual(result["label"].shape, (96, 96, 96))
                selected = result["crop_selected_voxel_in_roi"]
                self.assertTrue(((0 <= selected) & (selected < 96)).all())
                actual = result["label"][tuple(selected)]
                self.assertEqual(actual, result["crop_center_raw_label"])
                self.assertIn(actual, (0, 4) if tissue == "background" else (raw_label,))

    def test_validation_and_inference_preserve_split_and_pipeline(self):
        baseline = ROOT / "configs" / "c4_proto_supcon_hardmining_fold2.yaml"

        def loaders(config_path, test_mode):
            defaults = config_to_argparse_defaults(load_experiment_config(config_path))
            defaults["json_list"] = str(ROOT / defaults["json_list"])
            defaults["workers"] = 0
            return get_loader(Namespace(**defaults, rank=0, distributed=False, test_mode=test_mode))

        def transform_types(loader):
            return [type(transform) for transform in loader.dataset.transform.transforms]

        new_train, new_val = loaders(CONFIG, False)
        old_train, old_val = loaders(baseline, False)
        self.assertEqual(new_train.dataset.data, old_train.dataset.data)
        self.assertEqual(new_val.dataset.data, old_val.dataset.data)
        self.assertNotEqual(transform_types(new_train), transform_types(old_train))
        self.assertEqual(transform_types(new_val), transform_types(old_val))
        new_test = loaders(CONFIG, True)
        old_test = loaders(baseline, True)
        self.assertEqual(new_test.dataset.data, old_test.dataset.data)
        self.assertEqual(transform_types(new_test), transform_types(old_test))
        self.assertFalse(
            {item["patient"] for item in new_train.dataset.data}
            & {item["patient"] for item in new_val.dataset.data}
        )

    def test_fallbacks_and_legacy(self):
        label = np.zeros((96, 96, 96), dtype=np.uint8)
        for requested, available_id, actual in (
            ("et", 1, "non_enhancing_core"), ("non_enhancing_core", 3, "et"),
            ("edema", 1, "non_enhancing_core"), ("et", 2, "edema"),
            ("et", 0, "background"),
        ):
            label[0, 0, 0] = available_id
            result = sampler_for(requested)({"label": label})
            self.assertEqual(result["crop_fallback_transition"], f"{requested}_to_{actual}")
        label[0, 0, 0] = 1
        label[0, 1, 0] = 2
        custom = sampler_for("et", {"et": ["edema", "non_enhancing_core", "background"]})
        self.assertEqual(custom({"label": label})["crop_category"], "edema")
        legacy = RandETTCAwareCropd(("label",), "label", (96,) * 3,
                                   {"et": 1, "tc_non_et": 0, "background": 0})
        self.assertEqual(legacy({"label": label})["crop_category"], "tc_non_et")

    def test_content_counts_and_low_tumor(self):
        raw = torch.tensor([[[0, 1, 2, 3, 4]]])
        target = _brats_label_transform("brats2024")({"label": raw})["label"]
        counts = crop_content(target, 100)
        self.assertEqual((counts["et_voxels"], counts["non_enhancing_core_voxels"],
                          counts["edema_voxels"], counts["background_voxels"]), (1, 1, 1, 2))
        self.assertEqual(counts["total_voxels"], 5)
        self.assertEqual(counts["tumor_occupancy"], 60)
        self.assertTrue(counts["has_multiple_tumor_classes"])
        self.assertTrue(counts["is_low_tumor"])
        self.assertFalse(crop_content(torch.zeros_like(target), 100)["is_low_tumor"])

    def test_multiworker_parent_csv_figures_and_tensorboard(self):
        sampler = sampler_for("et")
        raw = torch.zeros(100, 100, 100, dtype=torch.uint8)
        raw[99, 99, 99] = 3
        dataset = Dataset([{"label": raw, "patient": f"case_{i}", "timepoint": "100"} for i in range(4)],
                          Compose([sampler, _brats_label_transform("brats2024"),
                                   RandFlipd("label", prob=1, spatial_axis=0)]))
        loader = DataLoader(dataset, num_workers=2, batch_size=1, timeout=20)
        with tempfile.TemporaryDirectory() as output:
            options = {**CROP_DIAGNOSTIC_DEFAULTS, "max_examples_per_category": 1}
            config = load_experiment_config(CONFIG)
            logger = CropDiagnostics(output, options, config["crop_sampling"], 0, 5, True)
            with SummaryWriter(output) as writer, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for index, batch in enumerate(loader):
                    target = batch["label"][0].as_tensor()
                    self.assertEqual(int(target[2].sum()), 1)
                    selected = batch["crop_selected_voxel_in_roi"][0].tolist()
                    self.assertEqual(int(target[2, 95 - selected[0], selected[1], selected[2]]), 1)
                    logger.record(index, batch, target, torch.zeros_like(target), .8, .2, .3,
                                  {"valid_anchors": 2, "valid_positive_pairs": 2, "valid_negative_pairs": 2}, 3, 1)
                summary = logger.finish(writer)
            with (logger.directory / "crop_statistics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["patient_id"] for row in rows}, {f"case_{i}" for i in range(4)})
            self.assertEqual([row["batch"] for row in rows], ["0", "1", "2", "3"])
            for row in rows:
                self.assertEqual(int(row["wt_voxels"]), 1)
                self.assertEqual(int(row["background_voxels"]) + 1, 96 ** 3)
                self.assertEqual(len(json.loads(row["selected_voxel_in_roi_pre_augmentation"])), 3)
            self.assertEqual(summary["valid_negative_pairs_batch_pct"], 100)
            self.assertEqual(len(list(logger.directory.glob("plots/*/*.png"))), 7)
            self.assertEqual(len(list(logger.directory.glob("examples/*/*.png"))), 2)
            self.assertTrue(any(f.stat().st_size for f in Path(output).glob("events.out.tfevents.*")))
