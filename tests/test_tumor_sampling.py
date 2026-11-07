import copy
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import torch
from monai import transforms
from monai.losses import DiceLoss

from utils.config import config_to_argparse_defaults, load_experiment_config, log_experiment_config
from utils.data_utils import _brats_label_transform, _training_crop_transforms, get_loader
from utils.modality import apply_fixed_modality_mask


BASE_CONFIG = "configs/b1_modality_dropout_weighted_fold2.yaml"
TUMOR_CONFIG = "configs/b1_weighted_tumor_sampling_fold2.yaml"


def _args(path):
    return SimpleNamespace(**config_to_argparse_defaults(load_experiment_config(path)))


class TumorAwareSamplingTests(unittest.TestCase):
    def test_new_config_is_only_the_controlled_sampling_ablation(self):
        base = load_experiment_config(BASE_CONFIG)
        tumor = load_experiment_config(TUMOR_CONFIG)
        self.assertEqual(tumor["sampling"], {"strategy": "tumor_aware", "pos": 3, "neg": 1})

        comparable_tumor = copy.deepcopy(tumor)
        comparable_tumor.pop("sampling")
        comparable_tumor["experiment"]["name"] = base["experiment"]["name"]
        comparable_tumor["output"]["logdir"] = base["output"]["logdir"]
        self.assertEqual(comparable_tumor, base)

        probabilities = {
            item["name"]: item["probability"]
            for item in tumor["missing_modality"]["training_masks"]
        }
        self.assertEqual(
            probabilities,
            {"all": 0.50, "no_t1n": 0.08, "no_t1c": 0.17, "no_t2w": 0.08, "no_t2f": 0.17},
        )
        self.assertTrue(tumor["training"]["squared_dice"])
        self.assertIsInstance(
            DiceLoss(to_onehot_y=False, sigmoid=True, squared_pred=True), DiceLoss
        )

    def test_legacy_and_tumor_aware_crop_transform_selection(self):
        legacy = _training_crop_transforms(_args(BASE_CONFIG))
        self.assertEqual(
            [type(transform).__name__ for transform in legacy],
            ["CropForegroundd", "RandSpatialCropd"],
        )

        tumor = _training_crop_transforms(_args(TUMOR_CONFIG))
        names = [type(transform).__name__ for transform in tumor]
        self.assertEqual(
            names,
            ["CopyItemsd", "Lambdad", "CropForegroundd", "RandCropByPosNegLabeld", "DeleteItemsd"],
        )
        sampler = tumor[3]
        self.assertEqual(sampler.label_key, "sampling_label")
        self.assertEqual(sampler.cropper.spatial_size, [96, 96, 96])
        self.assertEqual(sampler.cropper.pos_ratio, 0.75)
        self.assertEqual(sampler.cropper.num_samples, 1)

    def test_tumor_aware_crop_preserves_image_and_three_channel_target_shapes(self):
        crop = transforms.Compose(_training_crop_transforms(_args(TUMOR_CONFIG)))
        crop.set_random_state(seed=12345)
        image = torch.ones(4, 96, 96, 96)
        label = torch.zeros(3, 96, 96, 96)
        label[0, 44:52, 44:52, 44:52] = 1
        sample = crop({"image": image, "label": label})[0]
        self.assertEqual(tuple(sample["image"].shape), (4, 96, 96, 96))
        self.assertEqual(tuple(sample["label"].shape), (3, 96, 96, 96))
        self.assertNotIn("sampling_label", sample)

    def test_no_t1c_mask_still_zeros_exact_channel_one(self):
        image = torch.randn(2, 4, 5, 5, 5)
        masked = apply_fixed_modality_mask(image, [1, 0, 1, 1])
        self.assertEqual(torch.count_nonzero(masked[:, 1]).item(), 0)
        self.assertTrue(torch.equal(masked[:, 0], image[:, 0]))
        self.assertTrue(torch.equal(masked[:, 2:], image[:, 2:]))

    def test_brats_2024_mapping_excludes_label_four(self):
        label = torch.tensor([[[1, 2, 3, 4]]])
        mapped = _brats_label_transform("brats2024")({"label": label})["label"]
        self.assertEqual(mapped[:, 0, 0].tolist(), [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])

    @patch("utils.data_utils.datafold_read")
    def test_validation_and_test_transforms_are_unchanged(self, read_folds):
        read_folds.return_value = (
            [{"image": [], "label": "train.nii.gz", "fold": 0, "patient": "train"}],
            [{"image": [], "label": "val.nii.gz", "fold": 2, "patient": "val"}],
        )
        expected = ["LoadImaged", "Lambdad", "NormalizeIntensityd", "ToTensord"]
        for args in (_args(BASE_CONFIG), _args(TUMOR_CONFIG)):
            args.rank = 0
            args.distributed = False
            args.workers = 0
            args.test_mode = False
            _train_loader, val_loader = get_loader(args)
            self.assertEqual(
                [type(transform).__name__ for transform in val_loader.dataset.transform.transforms],
                expected,
            )
            args.test_mode = True
            test_loader = get_loader(args)
            self.assertEqual(
                [type(transform).__name__ for transform in test_loader.dataset.transform.transforms],
                expected,
            )

    def test_startup_logging_describes_the_controlled_experiment(self):
        output = io.StringIO()
        with redirect_stdout(output):
            log_experiment_config(_args(TUMOR_CONFIG))
        logged = output.getvalue()
        for line in (
            "Experiment: b1_weighted_tumor_sampling",
            "Training crop strategy: tumor-aware",
            "Tumor/background sampling ratio: 3:1",
            "ROI: 96x96x96",
            "Segmentation loss: Dice",
        ):
            self.assertIn(line, logged)


if __name__ == "__main__":
    unittest.main()
