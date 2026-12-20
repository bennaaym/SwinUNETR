# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import math
import os
from copy import deepcopy

import numpy as np
import torch

from monai import data, transforms
from monai.transforms import MapTransform, Randomizable
from utils.config import C4_MATCHED_CORRECTED_EXPERIMENTS, CROP_TISSUES
from utils.c4_support import C4ImageSupportd, SUPPORT_KEY


_SOURCE_MODALITIES = ("t1n", "t1c", "t2w", "t2f")


class RandETTCAwareCropd(Randomizable, MapTransform):
    """Crop around a raw-label ET, TC-non-ET, or background voxel."""

    categories = ("et", "tc_non_et", "background")
    raw_ids = {"et": 3, "tc_non_et": 1}
    fallback = {"et": ("tc_non_et", "background"), "tc_non_et": ("et", "background")}

    def __init__(self, keys, label_key, spatial_size, ratios):
        MapTransform.__init__(self, keys)
        Randomizable.__init__(self)
        self.label_key = label_key
        self.spatial_size = tuple(int(value) for value in spatial_size)
        self.ratios = np.asarray([float(ratios[name]) for name in self.categories], dtype=float)
        self.ratios /= self.ratios.sum()

    @staticmethod
    def _raw_label(label):
        if label.ndim == 4:
            if label.shape[0] != 1:
                raise ValueError(f"Expected one raw label channel, got {tuple(label.shape)}")
            return label[0]
        if label.ndim == 3:
            return label
        raise ValueError(f"Expected a 3D raw label, got {tuple(label.shape)}")

    def _choose_category(self, masks):
        requested_index = int(self.R.choice(len(self.categories), p=self.ratios))
        requested = self.categories[requested_index]
        fallback_order = (requested, *self.fallback.get(requested, ()))
        for actual in fallback_order:
            if np.any(masks[actual]):
                transition = "none" if actual == requested else f"{requested}_to_{actual}"
                return requested, actual, transition
        raise RuntimeError(
            f"No valid crop-center voxels are available for requested category '{requested}'"
        )

    def _center_masks(self, raw_array):
        masks = {tissue: raw_array == label for tissue, label in self.raw_ids.items()}
        masks["background"] = ~np.isin(raw_array, (1, 2, 3))
        return masks

    def __call__(self, data):
        result = dict(data)
        raw = self._raw_label(result[self.label_key])
        raw_array = raw.detach().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
        masks = self._center_masks(raw_array)
        requested, category, fallback_transition = self._choose_category(masks)
        candidates = np.argwhere(masks[category])
        center = candidates[int(self.R.randint(len(candidates)))]
        center_label = int(raw_array[tuple(center)])
        center_is_valid = bool(masks[category][tuple(center)])
        if not center_is_valid:
            raise RuntimeError(
                f"Selected {category} crop center failed its raw-label sanity check: "
                f"label={center_label}, center={tuple(int(value) for value in center)}"
            )

        spatial_shape = raw_array.shape
        starts = []
        for coordinate, image_size, crop_size in zip(center, spatial_shape, self.spatial_size):
            if image_size < crop_size:
                raise ValueError(
                    f"Input spatial shape {spatial_shape} is smaller than crop {self.spatial_size}"
                )
            starts.append(min(max(int(coordinate) - crop_size // 2, 0), image_size - crop_size))
        slices = tuple(slice(start, start + size) for start, size in zip(starts, self.spatial_size))
        for key in self.key_iterator(result):
            result[key] = result[key][(...,) + slices]
        if result[self.label_key].ndim == 4 and result[self.label_key].shape[0] == 1:
            # The repository's BraTS conversion expects a scalar raw-label
            # volume and creates the TC/WT/ET channel dimension itself.
            result[self.label_key] = result[self.label_key][0]
        result["crop_requested_category"] = requested
        result["crop_category"] = category
        result["crop_fallback"] = fallback_transition != "none"
        result["crop_fallback_transition"] = fallback_transition
        result["crop_center_raw_label"] = center_label
        result["crop_center_sanity_ok"] = True
        result["source_et_voxels"] = int((raw_array == 3).sum())
        result["source_tc_voxels"] = int(np.isin(raw_array, (1, 3)).sum())
        result["source_wt_voxels"] = int(np.isin(raw_array, (1, 2, 3)).sum())
        # Coordinates refer to the unaugmented, foreground-cropped volume and ROI.
        result["crop_selected_voxel"] = np.asarray(center, dtype=np.int64)
        result["crop_selected_voxel_in_roi"] = np.asarray(center - starts, dtype=np.int64)
        return result


class RandTumorAwareCropd(RandETTCAwareCropd):
    """Four-category extension of the legacy raw-label center sampler."""

    categories = CROP_TISSUES
    raw_ids = {"et": 3, "non_enhancing_core": 1, "edema": 2}
    fallback = {
        "et": ("non_enhancing_core", "edema", "background"),
        "non_enhancing_core": ("et", "edema", "background"),
        "edema": ("non_enhancing_core", "et", "background"),
        "background": ("edema", "non_enhancing_core", "et"),
    }

    def __init__(self, keys, label_key, spatial_size, ratios, fallback=None):
        super().__init__(keys, label_key, spatial_size, ratios)
        self.fallback = {**type(self).fallback, **(fallback or {})}


class RandE2Cropd(RandETTCAwareCropd):
    """Exclusive ET, TC-only and non-target center sampling.

    If the requested class is absent, use the first present class in its
    fallback list. The crop is clamped to image bounds by the parent sampler.
    """

    categories = ("et", "tc_non_et", "non_target")
    raw_ids = {"et": 3, "tc_non_et": 1}
    fallback = {
        "et": ("tc_non_et", "non_target"),
        "tc_non_et": ("et", "non_target"),
        "non_target": ("tc_non_et", "et"),
    }

    def _center_masks(self, raw_array):
        return {"et": raw_array == 3, "tc_non_et": raw_array == 1,
                "non_target": ~np.isin(raw_array, (1, 3))}


def select_input_modalities(files, modalities, expose_t1c_target=False):
    """Physically remove unrequested MRI files before MONAI builds the image tensor."""
    modalities = tuple(modalities)
    if len(modalities) != 3 or len(set(modalities)) != 3:
        raise ValueError(f"A specialist requires exactly three unique modalities, got {modalities}")
    unknown = set(modalities) - set(_SOURCE_MODALITIES)
    if unknown:
        raise ValueError(f"Unknown specialist modalities: {sorted(unknown)}")
    excluded = tuple(name for name in _SOURCE_MODALITIES if name not in modalities)
    expected = tuple(name for name in _SOURCE_MODALITIES if name not in excluded)
    if len(excluded) != 1 or modalities != expected:
        raise ValueError(
            f"Specialist modalities must preserve source order after excluding one channel; got {modalities}"
        )
    selected = []
    indices = [_SOURCE_MODALITIES.index(name) for name in modalities]
    for item in files:
        images = item.get("image")
        if not isinstance(images, list) or len(images) != len(_SOURCE_MODALITIES):
            raise ValueError("Expected each BraTS sample to contain four ordered modality files")
        for index, (path, modality) in enumerate(zip(images, _SOURCE_MODALITIES)):
            if not os.path.basename(path).endswith(f"-{modality}.nii.gz"):
                raise ValueError(
                    f"BraTS image order mismatch: expected {modality} at source channel "
                    f"{index}, got '{path}'"
                )
        new_item = deepcopy(item)
        new_item["image"] = [images[index] for index in indices]
        if expose_t1c_target:
            if excluded != ("t1c",):
                raise ValueError("T1c reconstruction supervision requires a T1c-missing specialist")
            new_item["t1c_target"] = images[_SOURCE_MODALITIES.index("t1c")]
        if any(f"-{excluded[0]}.nii.gz" in path for path in new_item["image"]):
            raise RuntimeError(f"Excluded modality {excluded[0]} remained in a specialist sample")
        selected.append(new_item)
    return selected


class Sampler(torch.utils.data.Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, make_even=True):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.shuffle = shuffle
        self.make_even = make_even
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        indices = list(range(len(self.dataset)))
        self.valid_length = len(indices[self.rank : self.total_size : self.num_replicas])

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        if self.make_even:
            if len(indices) < self.total_size:
                if self.total_size - len(indices) < len(indices):
                    indices += indices[: (self.total_size - len(indices))]
                else:
                    extra_ids = np.random.randint(low=0, high=len(indices), size=self.total_size - len(indices))
                    indices += [indices[ids] for ids in extra_ids]
            assert len(indices) == self.total_size
        indices = indices[self.rank : self.total_size : self.num_replicas]
        self.num_samples = len(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def datafold_read(datalist, basedir, fold=0, key="training"):
    with open(datalist) as f:
        json_data = json.load(f)

    json_data = json_data[key]

    for d in json_data:
        for k, v in d.items():
            if isinstance(d[k], list):
                d[k] = [os.path.join(basedir, iv) for iv in d[k]]
            elif isinstance(d[k], str):
                d[k] = os.path.join(basedir, d[k]) if len(d[k]) > 0 else d[k]

    tr = []
    val = []
    for d in json_data:
        if "fold" in d and d["fold"] == fold:
            val.append(d)
        else:
            tr.append(d)

    return tr, val


def _brats_label_transform(dataset: str) -> transforms.MapTransform:
    """
    Return the correct label-to-multichannel transform for the given BraTS dataset.

    BraTS2021 : ET = label 4  (original pipeline)
    BraTS2023 : ET = label 3  (label 4 does not exist)
    BraTS2024 : ET = label 3, RC (Resection Cavity) = label 4
                RC is excluded from TC, WT, and ET

    Output channels in all cases: [TC, WT, ET]
    """
    if dataset == "brats2021":
        return transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label")

    if dataset == "brats2023":
        return transforms.Lambdad(
            keys="label",
            func=lambda x: torch.stack(
                [
                    (x == 1) | (x == 3),                         # TC : NCR + ET
                    (x == 1) | (x == 2) | (x == 3),              # WT : NCR + Edema + ET
                    x == 3,                                       # ET
                ],
                dim=0,
            ).float(),
        )

    if dataset == "brats2024":
        return transforms.Lambdad(
            keys="label",
            func=lambda x: torch.stack(
                [
                    (x == 1) | (x == 3),                         # TC : NETC + ET
                    (x == 1) | (x == 2) | (x == 3),              # WT : NETC + SNFH + ET
                    x == 3,                                       # ET
                ],
                dim=0,
            ).float(),
        )

    raise ValueError(
        f"Unknown dataset '{dataset}'. Choose from: brats2021, brats2023, brats2024"
    )


def _union_sampling_label(label):
    """Binary TC/WT/ET union used only to select tumor-aware crop centers."""
    if isinstance(label, torch.Tensor):
        return torch.any(label != 0, dim=0, keepdim=True).to(dtype=label.dtype)
    return np.any(label != 0, axis=0, keepdims=True).astype(label.dtype)


def _training_crop_transforms(args, spatial_keys=None):
    roi = [args.roi_x, args.roi_y, args.roi_z]
    spatial_keys = list(spatial_keys or ["image", "label"])
    sampling = getattr(args, "sampling", {})
    if sampling.get("strategy") != "tumor_aware":
        return [
            transforms.CropForegroundd(
                keys=spatial_keys,
                source_key="image",
                k_divisible=roi,
                allow_smaller=True,
            ),
            transforms.RandSpatialCropd(
                keys=spatial_keys, roi_size=roi, random_size=False
            ),
        ]

    return [
        transforms.CopyItemsd(keys="label", names="sampling_label"),
        transforms.Lambdad(keys="sampling_label", func=_union_sampling_label),
        transforms.CropForegroundd(
            keys=[*spatial_keys, "sampling_label"],
            source_key="image",
            k_divisible=roi,
            allow_smaller=True,
        ),
        transforms.RandCropByPosNegLabeld(
            keys=[*spatial_keys, "sampling_label"],
            label_key="sampling_label",
            spatial_size=roi,
            pos=float(sampling["pos"]),
            neg=float(sampling["neg"]),
            num_samples=1,
            allow_smaller=False,
        ),
        transforms.DeleteItemsd(keys="sampling_label"),
    ]


def get_loader(args):
    data_dir = args.data_dir
    datalist_json = args.json_list
    train_files, validation_files = datafold_read(datalist=datalist_json, basedir=data_dir, fold=args.fold)
    specialist = getattr(args, "specialist", {"enabled": False})
    specialist_enabled = specialist.get("enabled", False)
    recon_refine = getattr(args, "t1c_recon_refine", {})
    reconstruction_enabled = recon_refine.get("enabled", False) and recon_refine.get(
        "enable_t1c_reconstruction", False
    )
    reconstruction_enabled = reconstruction_enabled or getattr(
        args, "latent_t1c_completion", {}
    ).get("enabled", False)
    train_folds = sorted({item["fold"] for item in train_files if "fold" in item})
    validation_folds = sorted({item["fold"] for item in validation_files if "fold" in item})
    if validation_folds != [args.fold]:
        raise ValueError(
            f"Expected validation fold [{args.fold}], but loader contains folds {validation_folds}"
        )
    train_patients = {item["patient"] for item in train_files if "patient" in item}
    validation_patients = {item["patient"] for item in validation_files if "patient" in item}
    if (getattr(args, "missing_modality", {}).get("enabled", False) or specialist_enabled) and not all(
        "patient" in item for item in train_files + validation_files
    ):
        raise ValueError("Patient-overlap verification requires a patient field for every sample")
    patient_overlap = train_patients & validation_patients
    if patient_overlap:
        examples = sorted(patient_overlap)[:5]
        raise ValueError(f"Patient overlap between training and validation: {examples}")
    if getattr(args, "rank", 0) == 0:
        print("Training folds:", train_folds)
        print("Validation fold:", args.fold)
        if train_patients or validation_patients:
            print("Patient overlap: none")
    if specialist_enabled:
        if train_folds != [0, 1, 3, 4] or validation_folds != [2]:
            raise ValueError(
                f"3-channel specialist requires training folds [0, 1, 3, 4] and validation fold [2], "
                f"got {train_folds} and {validation_folds}"
            )
        modalities = specialist["input_modalities"]
        train_files = select_input_modalities(
            train_files, modalities, expose_t1c_target=reconstruction_enabled
        )
        validation_files = select_input_modalities(
            validation_files, modalities, expose_t1c_target=reconstruction_enabled
        )
        if getattr(args, "rank", 0) == 0:
            print(f"3-channel {specialist['excluded_modality']}-missing specialist enabled")
            print("Input modalities:", modalities)
            print("Input channels: 3")
            print(f"{specialist['excluded_modality']} excluded from model input")
    label_transform = _brats_label_transform(getattr(args, "dataset", "brats2021"))
    image_keys = ["image", "t1c_target"] if reconstruction_enabled else ["image"]
    load_keys = [*image_keys, "label"]
    spatial_keys = [*image_keys, "label"]
    corrected_support = getattr(args, "contrastive", {}).get("image_support") == "pre_intensity_bbox"
    support_transforms = [C4ImageSupportd()] if corrected_support else []
    if corrected_support:
        spatial_keys.append(SUPPORT_KEY)
    target_channel_transform = (
        [transforms.EnsureChannelFirstd(keys="t1c_target", channel_dim="no_channel")]
        if reconstruction_enabled
        else []
    )
    crop_sampling = getattr(args, "crop_sampling", {"enabled": False})
    if crop_sampling.get("enabled", False):
        roi = [args.roi_x, args.roi_y, args.roi_z]
        sampler_options = dict(keys=spatial_keys, label_key="label", spatial_size=roi)
        if crop_sampling.get("strategy") == "e2":
            sampler = RandE2Cropd(**sampler_options, ratios=crop_sampling["probabilities"])
        elif crop_sampling.get("strategy") == "tumor_aware":
            sampler = RandTumorAwareCropd(
                **sampler_options, ratios=crop_sampling["probabilities"],
                fallback=crop_sampling.get("fallback"),
            )
        else:
            sampler = RandETTCAwareCropd(**sampler_options, ratios={
                "et": crop_sampling["et_ratio"],
                "tc_non_et": crop_sampling["tc_non_et_ratio"],
                "background": crop_sampling["background_ratio"],
            })
        training_prefix = [
            transforms.LoadImaged(keys=load_keys),
            *support_transforms,
            transforms.EnsureChannelFirstd(keys="label", channel_dim="no_channel"),
            *target_channel_transform,
            transforms.CropForegroundd(
                keys=spatial_keys, source_key="image", k_divisible=roi, allow_smaller=True
            ),
            sampler,
            label_transform,
        ]
    else:
        training_prefix = [
            transforms.LoadImaged(keys=load_keys),
            *support_transforms,
            *target_channel_transform,
            label_transform,
            *_training_crop_transforms(args, spatial_keys=spatial_keys),
        ]
    train_transform = transforms.Compose(
        [
            *training_prefix,
            transforms.RandFlipd(keys=spatial_keys, prob=0.5, spatial_axis=0),
            transforms.RandFlipd(keys=spatial_keys, prob=0.5, spatial_axis=1),
            transforms.RandFlipd(keys=spatial_keys, prob=0.5, spatial_axis=2),
            transforms.NormalizeIntensityd(keys=image_keys, nonzero=True, channel_wise=True),
            transforms.RandScaleIntensityd(keys=image_keys, factors=0.1, prob=1.0),
            transforms.RandShiftIntensityd(keys=image_keys, offsets=0.1, prob=1.0),
            transforms.ToTensord(keys=spatial_keys),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=load_keys),
            *target_channel_transform,
            label_transform,
            transforms.NormalizeIntensityd(keys=image_keys, nonzero=True, channel_wise=True),
            transforms.ToTensord(keys=load_keys),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=load_keys),
            *target_channel_transform,
            label_transform,
            transforms.NormalizeIntensityd(keys=image_keys, nonzero=True, channel_wise=True),
            transforms.ToTensord(keys=load_keys),
        ]
    )

    if args.test_mode:
        val_ds = data.Dataset(data=validation_files, transform=test_transform)
        val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
        test_loader = data.DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=args.workers, sampler=val_sampler, pin_memory=True
        )

        loader = test_loader
    else:
        train_ds = data.Dataset(data=train_files, transform=train_transform)

        train_sampler = Sampler(train_ds) if args.distributed else None
        matched = getattr(args, "experiment_name", None) in C4_MATCHED_CORRECTED_EXPERIMENTS
        train_loader = data.DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.workers,
            sampler=train_sampler,
            pin_memory=True,
            **({"generator": torch.Generator().manual_seed(args.seed)}
               if matched or getattr(args, "experiment_name", None) in ("E2", "E3", "E5", "E5-LowSupCon") else {}),
        )
        val_ds = data.Dataset(data=validation_files, transform=val_transform)
        val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
        val_loader = data.DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=args.workers, sampler=val_sampler, pin_memory=True
        )
        loader = [train_loader, val_loader]

    return loader
