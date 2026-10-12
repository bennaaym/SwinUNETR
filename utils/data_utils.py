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

import numpy as np
import torch

from monai import data, transforms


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


def _training_crop_transforms(args):
    roi = [args.roi_x, args.roi_y, args.roi_z]
    sampling = getattr(args, "sampling", {})
    if sampling.get("strategy") != "tumor_aware":
        return [
            transforms.CropForegroundd(
                keys=["image", "label"],
                source_key="image",
                k_divisible=roi,
                allow_smaller=True,
            ),
            transforms.RandSpatialCropd(
                keys=["image", "label"], roi_size=roi, random_size=False
            ),
        ]

    return [
        transforms.CopyItemsd(keys="label", names="sampling_label"),
        transforms.Lambdad(keys="sampling_label", func=_union_sampling_label),
        transforms.CropForegroundd(
            keys=["image", "label", "sampling_label"],
            source_key="image",
            k_divisible=roi,
            allow_smaller=True,
        ),
        transforms.RandCropByPosNegLabeld(
            keys=["image", "label", "sampling_label"],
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
    train_folds = sorted({item["fold"] for item in train_files if "fold" in item})
    validation_folds = sorted({item["fold"] for item in validation_files if "fold" in item})
    if validation_folds != [args.fold]:
        raise ValueError(
            f"Expected validation fold [{args.fold}], but loader contains folds {validation_folds}"
        )
    train_patients = {item["patient"] for item in train_files if "patient" in item}
    validation_patients = {item["patient"] for item in validation_files if "patient" in item}
    if getattr(args, "missing_modality", {}).get("enabled", False) and not all(
        "patient" in item for item in train_files + validation_files
    ):
        raise ValueError("B1 patient-overlap verification requires a patient field for every sample")
    patient_overlap = train_patients & validation_patients
    if patient_overlap:
        examples = sorted(patient_overlap)[:5]
        raise ValueError(f"Patient overlap between training and validation: {examples}")
    if getattr(args, "rank", 0) == 0:
        print("Training folds:", train_folds)
        print("Validation fold:", args.fold)
        if train_patients or validation_patients:
            print("Patient overlap: none")
    label_transform = _brats_label_transform(getattr(args, "dataset", "brats2021"))
    train_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            label_transform,
            *_training_crop_transforms(args),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            transforms.ToTensord(keys=["image", "label"]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            label_transform,
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            transforms.ToTensord(keys=["image", "label"]),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            label_transform,
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            transforms.ToTensord(keys=["image", "label"]),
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
        train_loader = data.DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.workers,
            sampler=train_sampler,
            pin_memory=True,
        )
        val_ds = data.Dataset(data=validation_files, transform=val_transform)
        val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
        val_loader = data.DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=args.workers, sampler=val_sampler, pin_memory=True
        )
        loader = [train_loader, val_loader]

    return loader
